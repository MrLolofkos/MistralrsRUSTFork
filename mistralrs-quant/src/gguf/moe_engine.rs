//! 3-Tier Datacenter MoE Engine for Q6_K models (Qwen4-35B-A3B).
//!
//! Architecture:
//! - Tier 1 (GPU VRAM Hot Bank, CUDA): Global contiguous Q6_K expert bank across all layers
//!   executing hits via native `cp.async` staged decode (`launch_gguf_moe_staged` /
//!   `launch_moe_gemv_fused_gate_up_q6k_prefetch` + `launch_moe_gemv_down_aggregate_q6k_prefetch`)
//!   and grouped prefill (`launch_moe_grouped_gemm_q6k`), overlapped with GPU `shared_expert`.
//! - Tier 2 (Host RAM Q6_K_R4 Pool): Dynamically budgeted via OS commit headroom
//!   (`GlobalMemoryStatusEx` on Windows), storing 64-byte aligned `BlockQ6KR4` slabs with
//!   zero RAM expansion and executing misses on a 12-thread Zen 3 spin-then-park pool using
//!   our AVX2+FMA+F16C inline-ASM kernels.
//! - Tier 3 (NVMe Streaming): Per-thread read-only file handles (`seek_read`) feeding parallel
//!   repack into RAM R4 on cold misses, governed by ClassLRU with exponentially decayed CRF
//!   (`half_life = 128.0`) and non-blocking periodic VRAM promotion.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::{RefCell, UnsafeCell};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use candle_core::{DType, Result, Tensor};

use super::archive::GgufArchive;
use super::direct_io::{DirectIoRequest, DirectNvmeReader};
use super::q6k_r4::{
    gemm_q6k_r4_q8k_batch, gemm_q6k_raw_q8k_batch, gemv_q6k_r4_q8k, gemv_q6k_raw_q8k,
    quantize_row_q8_k, repack_q6_k_to_r4, silu_mul_slice, BlockQ6KR4, BlockQ8K, Q6K_BLOCK_BYTES,
    QK_K,
};

#[cfg(feature = "cuda")]
use candle_core::{
    cuda::cudarc::driver::{sys, CudaSlice, DeviceRepr, PinnedHostSlice, ValidAsZeroBits},
    CudaDevice, CudaStorage, Device, Shape, Storage,
};

const INVALID_SLOT: u32 = u32::MAX;
const DECAY_HALF_LIFE: f64 = 128.0;
const DECAY_LAMBDA: f64 = std::f64::consts::LN_2 / DECAY_HALF_LIFE;
const LRU_CLASSES: usize = 8;
const SPIN_POOL_ITERS: usize = 120_000;
const RAM_SAFETY_MARGIN_BYTES: usize = 3_500_000_000;
const PREFILL_STRIPE_LOCKS: usize = 64;
const DEFAULT_HOT_RAM_SLOTS: usize = 512;
const HOT_RAM_MIN_AVAIL_BYTES: usize = 10usize << 30;
const HOT_RAM_COMMIT_FLOOR_BYTES: usize = 4usize << 30;
#[cfg(feature = "cuda")]
const MAX_VERIFY_BATCH: usize = 16;

#[cfg(target_os = "windows")]
mod win_mem {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    /// Returns conservative safe available host bytes: min(avail_phys, avail_commit).
    pub fn available_host_bytes() -> usize {
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 {
            let safe = status.ull_avail_phys.min(status.ull_avail_page_file);
            safe.min(usize::MAX as u64) as usize
        } else {
            4usize << 30
        }
    }

    /// Returns available OS commit headroom (`ull_avail_page_file`). Unlike `ull_avail_phys`,
    /// this is NOT artificially depressed by read-only `mmap` pages sitting in Working Set,
    /// which Windows instantly reclaims when private R4 slabs are allocated.
    pub fn available_commit_bytes() -> usize {
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 {
            status.ull_avail_page_file.min(usize::MAX as u64) as usize
        } else {
            4usize << 30
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod win_mem {
    pub fn available_host_bytes() -> usize {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        sys.available_memory().min(usize::MAX as u64) as usize
    }

    pub fn available_commit_bytes() -> usize {
        available_host_bytes()
    }
}

/// Raw storage location for one MoE projection stack `[num_experts, out_dim, in_dim]` in Q6_K.
#[derive(Clone, Debug)]
pub enum ExpertBacking {
    File {
        path: PathBuf,
        base_offset: u64,
    },
    /// Pure-Rust Win32 `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` + IOCP Direct NVMe reader.
    /// Completely bypasses `mmap` and Windows Standby Cache (zero OS page-cache pollution, QD=64 async DMA).
    DirectNvme {
        reader: Arc<DirectNvmeReader>,
        base_offset: u64,
    },
    /// Zero-copy read-only OS file mapping owned by `GgufArchive` (uses 0 bytes of Windows commit,
    /// streams directly from OS physical file cache at 46 GB/s via 4-row inline-ASM raw Q6_K!).
    Mmap {
        archive: Arc<GgufArchive>,
        shard_index: usize,
        base_offset: usize,
    },
    Memory {
        data: Arc<Vec<u8>>,
        base_offset: usize,
    },
}

impl ExpertBacking {
    #[inline]
    fn as_mmap_slice(&self, expert_idx: usize, expert_bytes: usize) -> Option<&[u8]> {
        match self {
            ExpertBacking::Mmap {
                archive,
                shard_index,
                base_offset,
            } => {
                let bytes = archive.shard_bytes(*shard_index)?;
                let start = base_offset + expert_idx * expert_bytes;
                let end = start + expert_bytes;
                bytes.get(start..end)
            }
            _ => None,
        }
    }
}

/// File/memory backing locations for all three Q6_K expert stacks of one transformer layer.
#[derive(Clone, Debug)]
pub struct LayerExpertSource {
    pub gate: ExpertBacking,
    pub up: ExpertBacking,
    pub down: ExpertBacking,
}

impl LayerExpertSource {
    #[inline]
    fn raw_mmap_ptrs(
        &self,
        expert_idx: usize,
        gate_bytes: usize,
        down_bytes: usize,
    ) -> Option<(*const u8, *const u8, *const u8)> {
        let g = self.gate.as_mmap_slice(expert_idx, gate_bytes)?;
        let u = self.up.as_mmap_slice(expert_idx, gate_bytes)?;
        let d = self.down.as_mmap_slice(expert_idx, down_bytes)?;
        Some((g.as_ptr(), u.as_ptr(), d.as_ptr()))
    }
}

/// Configuration for `MoeTieredEngine`.
#[derive(Clone, Debug)]
pub struct MoeEngineConfig {
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub topk: usize,
    /// Optional explicit cap on RAM R4 pool bytes; if `None`, computed dynamically from OS headroom.
    pub ram_budget_bytes: Option<usize>,
    /// Optional explicit CPU worker thread count; if `None`, tuned for Zen 3 (12 on 16-thread CPU).
    pub num_threads: Option<usize>,
}

/// Snapshot of runtime counters for profiling and diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeEngineStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub mmap_hits: u64,
    pub ssd_misses: u64,
    pub ram_evictions: u64,
    pub vram_promotions: u64,
    pub vram_evictions: u64,
    pub resident_ram_slots: usize,
    pub max_ram_slots: usize,
    pub resident_vram_slots: usize,
    pub max_vram_slots: usize,
}

// ============================================================================
// Thread-local per-shard file handles & raw read scratch (parallel NVMe I/O)
// ============================================================================

struct ThreadIoScratch {
    files: HashMap<PathBuf, File>,
    raw_buf: Vec<u8>,
}

thread_local! {
    static THREAD_IO: RefCell<ThreadIoScratch> = RefCell::new(ThreadIoScratch {
        files: HashMap::new(),
        raw_buf: Vec::new(),
    });
}

#[cfg(target_os = "windows")]
fn seek_read_exact(file: &File, offset: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut pos = offset;
    while !dst.is_empty() {
        let n = file.seek_read(dst, pos)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading Q6_K expert from GGUF",
            ));
        }
        pos += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn seek_read_exact(file: &File, offset: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut pos = offset;
    while !dst.is_empty() {
        let n = file.read_at(dst, pos)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF reading Q6_K expert from GGUF",
            ));
        }
        pos += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn open_random_access_file(path: &Path) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_RANDOM_ACCESS)
        .open(path)
}

#[cfg(not(target_os = "windows"))]
fn open_random_access_file(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

fn read_expert_raw_into(
    backing: &ExpertBacking,
    expert_idx: usize,
    expert_bytes: usize,
    dst: &mut [u8],
) -> Result<()> {
    debug_assert_eq!(dst.len(), expert_bytes);
    match backing {
        ExpertBacking::Mmap {
            archive,
            shard_index,
            base_offset,
        } => {
            let bytes = archive
                .shard_bytes(*shard_index)
                .ok_or_else(|| candle_core::Error::msg("invalid GGUF shard index for mmap"))?;
            let start = base_offset + expert_idx * expert_bytes;
            let end = start + expert_bytes;
            if end > bytes.len() {
                candle_core::bail!("mmap expert read out of bounds: {end} > {}", bytes.len());
            }
            dst.copy_from_slice(&bytes[start..end]);
            Ok(())
        }
        ExpertBacking::Memory { data, base_offset } => {
            let start = base_offset + expert_idx * expert_bytes;
            let end = start + expert_bytes;
            if end > data.len() {
                candle_core::bail!(
                    "in-memory expert read out of bounds: {end} > {}",
                    data.len()
                );
            }
            dst.copy_from_slice(&data[start..end]);
            Ok(())
        }
        ExpertBacking::DirectNvme {
            reader,
            base_offset,
        } => {
            let offset = *base_offset + (expert_idx as u64) * (expert_bytes as u64);
            reader
                .read_exact_at(offset, dst)
                .map_err(candle_core::Error::wrap)
        }
        ExpertBacking::File { path, base_offset } => {
            let offset = *base_offset + (expert_idx as u64) * (expert_bytes as u64);
            THREAD_IO.with(|cell| {
                let mut scratch = cell.borrow_mut();
                if !scratch.files.contains_key(path) {
                    let f = open_random_access_file(path).map_err(candle_core::Error::wrap)?;
                    scratch.files.insert(path.clone(), f);
                }
                let file = scratch.files.get(path).unwrap();
                seek_read_exact(file, offset, dst).map_err(candle_core::Error::wrap)
            })
        }
    }
}

fn read_proj_with_cache(
    files: &mut HashMap<PathBuf, File>,
    backing: &ExpertBacking,
    expert_idx: usize,
    dst: &mut [u8],
) -> Result<()> {
    let bytes = dst.len();
    match backing {
        ExpertBacking::Mmap {
            archive,
            shard_index,
            base_offset,
        } => {
            let data = archive
                .shard_bytes(*shard_index)
                .ok_or_else(|| candle_core::Error::msg("invalid GGUF shard index for mmap"))?;
            let start = base_offset + expert_idx * bytes;
            let end = start + bytes;
            if end > data.len() {
                candle_core::bail!("mmap expert read out of bounds");
            }
            dst.copy_from_slice(&data[start..end]);
            Ok(())
        }
        ExpertBacking::Memory { data, base_offset } => {
            let start = base_offset + expert_idx * bytes;
            let end = start + bytes;
            if end > data.len() {
                candle_core::bail!("in-memory expert read out of bounds");
            }
            dst.copy_from_slice(&data[start..end]);
            Ok(())
        }
        ExpertBacking::DirectNvme {
            reader,
            base_offset,
        } => {
            let offset = *base_offset + (expert_idx as u64) * (bytes as u64);
            reader
                .read_exact_at(offset, dst)
                .map_err(candle_core::Error::wrap)
        }
        ExpertBacking::File { path, base_offset } => {
            if !files.contains_key(path) {
                let f = open_random_access_file(path).map_err(candle_core::Error::wrap)?;
                files.insert(path.clone(), f);
            }
            let file = files.get(path).unwrap();
            let offset = *base_offset + (expert_idx as u64) * (bytes as u64);
            seek_read_exact(file, offset, dst).map_err(candle_core::Error::wrap)
        }
    }
}

/// Reads and repacks one expert's `gate`, `up`, and `down` projections into `slab`.
fn load_and_repack_expert(
    src: &LayerExpertSource,
    expert_idx: usize,
    hidden: usize,
    inter: usize,
    gate_bytes: usize,
    down_bytes: usize,
    gate_r4_blocks: usize,
    down_r4_blocks: usize,
    slab_ptr: *mut BlockQ6KR4,
) -> Result<()> {
    // Fast Direct NVMe path: submit all 3 projections (`gate`, `up`, `down`) in ONE concurrent
    // Win32 IOCP overlapped batch (`QD=3` per expert, zero Windows Standby Cache pollution!).
    if let (
        ExpertBacking::DirectNvme {
            reader: r_g,
            base_offset: off_g,
        },
        ExpertBacking::DirectNvme {
            reader: r_u,
            base_offset: off_u,
        },
        ExpertBacking::DirectNvme {
            reader: r_d,
            base_offset: off_d,
        },
    ) = (&src.gate, &src.up, &src.down)
    {
        if Arc::ptr_eq(r_g, r_u) && Arc::ptr_eq(r_g, r_d) {
            let total_bytes = gate_bytes * 2 + down_bytes;
            return THREAD_IO.with(|cell| {
                let mut scratch = cell.borrow_mut();
                if scratch.raw_buf.len() < total_bytes {
                    scratch.raw_buf.resize(total_bytes, 0);
                }
                let (g_buf, rest) = scratch.raw_buf[..total_bytes].split_at_mut(gate_bytes);
                let (u_buf, d_buf) = rest.split_at_mut(gate_bytes);
                let mut reqs = [
                    DirectIoRequest {
                        offset: *off_g + (expert_idx as u64) * (gate_bytes as u64),
                        dst: g_buf,
                    },
                    DirectIoRequest {
                        offset: *off_u + (expert_idx as u64) * (gate_bytes as u64),
                        dst: u_buf,
                    },
                    DirectIoRequest {
                        offset: *off_d + (expert_idx as u64) * (down_bytes as u64),
                        dst: d_buf,
                    },
                ];
                r_g.read_batch_async(&mut reqs)
                    .map_err(candle_core::Error::wrap)?;
                let gate_dst = unsafe { std::slice::from_raw_parts_mut(slab_ptr, gate_r4_blocks) };
                repack_q6_k_to_r4(inter, hidden, &scratch.raw_buf[..gate_bytes], gate_dst);
                let up_dst = unsafe {
                    std::slice::from_raw_parts_mut(slab_ptr.add(gate_r4_blocks), gate_r4_blocks)
                };
                repack_q6_k_to_r4(
                    inter,
                    hidden,
                    &scratch.raw_buf[gate_bytes..gate_bytes * 2],
                    up_dst,
                );
                let down_dst = unsafe {
                    std::slice::from_raw_parts_mut(slab_ptr.add(gate_r4_blocks * 2), down_r4_blocks)
                };
                repack_q6_k_to_r4(
                    hidden,
                    inter,
                    &scratch.raw_buf[gate_bytes * 2..total_bytes],
                    down_dst,
                );
                Ok(())
            });
        }
    }

    let max_bytes = gate_bytes.max(down_bytes);
    THREAD_IO.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let ThreadIoScratch { files, raw_buf } = &mut *scratch;
        if raw_buf.len() < max_bytes {
            raw_buf.resize(max_bytes, 0);
        }

        // Gate: [inter, hidden]
        read_proj_with_cache(files, &src.gate, expert_idx, &mut raw_buf[..gate_bytes])?;
        let gate_dst = unsafe { std::slice::from_raw_parts_mut(slab_ptr, gate_r4_blocks) };
        repack_q6_k_to_r4(inter, hidden, &raw_buf[..gate_bytes], gate_dst);

        // Up: [inter, hidden]
        read_proj_with_cache(files, &src.up, expert_idx, &mut raw_buf[..gate_bytes])?;
        let up_dst =
            unsafe { std::slice::from_raw_parts_mut(slab_ptr.add(gate_r4_blocks), gate_r4_blocks) };
        repack_q6_k_to_r4(inter, hidden, &raw_buf[..gate_bytes], up_dst);

        // Down: [hidden, inter]
        read_proj_with_cache(files, &src.down, expert_idx, &mut raw_buf[..down_bytes])?;
        let down_dst = unsafe {
            std::slice::from_raw_parts_mut(slab_ptr.add(gate_r4_blocks * 2), down_r4_blocks)
        };
        repack_q6_k_to_r4(hidden, inter, &raw_buf[..down_bytes], down_dst);

        Ok(())
    })
}

// ============================================================================
// 64-byte aligned R4 slab (fallible allocation -> never panics on OS OOM)
// ============================================================================

struct AlignedR4Slab {
    ptr: NonNull<BlockQ6KR4>,
    len_blocks: usize,
    layout: Layout,
}

// SAFETY: Slab owns disjoint heap memory; concurrent reads are safe when pinned.
unsafe impl Send for AlignedR4Slab {}
unsafe impl Sync for AlignedR4Slab {}

impl AlignedR4Slab {
    fn try_alloc(len_blocks: usize) -> Option<Self> {
        let bytes = len_blocks.checked_mul(std::mem::size_of::<BlockQ6KR4>())?;
        let layout = Layout::from_size_align(bytes.max(64), 64).ok()?;
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw.cast::<BlockQ6KR4>())?;
        Some(Self {
            ptr,
            len_blocks,
            layout,
        })
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const BlockQ6KR4 {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    fn as_mut_ptr(&mut self) -> *mut BlockQ6KR4 {
        self.ptr.as_ptr()
    }
}

impl Drop for AlignedR4Slab {
    fn drop(&mut self) {
        let _ = self.len_blocks;
        unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout) };
    }
}

// ============================================================================
// Low-latency Zen 3 Spin-Then-Park Worker Pool (< 1 us layer wakeup)
// ============================================================================

struct SpinJob {
    func: fn(*const (), usize, usize),
    ctx: *const (),
    n_active: usize,
}

unsafe impl Sync for SpinJob {}
unsafe impl Send for SpinJob {}

struct SpinPoolShared {
    epoch: AtomicU64,
    done_count: AtomicUsize,
    parked_count: AtomicUsize,
    shutdown: AtomicBool,
    job: UnsafeCell<SpinJob>,
    park_mtx: Mutex<()>,
    park_cv: Condvar,
}

unsafe impl Sync for SpinPoolShared {}
unsafe impl Send for SpinPoolShared {}

#[cfg(target_os = "windows")]
mod strata_affinity {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadAffinityMask(h_thread: *mut c_void, dw_thread_affinity_mask: usize) -> usize;
    }

    pub fn pin_current_thread_to_logical(logical_cpu: usize) {
        if logical_cpu >= usize::BITS as usize {
            return;
        }
        let mask = 1usize << logical_cpu;
        unsafe {
            let _ = SetThreadAffinityMask(GetCurrentThread(), mask);
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod strata_affinity {
    pub fn pin_current_thread_to_logical(_logical_cpu: usize) {}
}

fn strata_core_affinity_enabled() -> bool {
    std::env::var("MISTRALRS_STRATA_CORE_AFFINITY")
        .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")))
        .unwrap_or(cfg!(target_os = "windows"))
}

/// STRATA-Rust runtime configuration (ported from Niko1221/Strata):
/// - `pcie_frac`: fraction of VRAM-missed experts streamed over PCIe DMA to GPU in parallel with CPU (`0.0..=0.85`).
/// - `adapt_fetch`: inline zero-overhead VRAM admission during PCIe streaming (`0` = off, `1`/`2` = on).
/// - `prefill_cpu_nt`: during prefill chunks (`batch > MAX_VERIFY_BATCH`), missed experts with `> nt` tokens
///   stream over PCIe into the STRATA GPU prefill ring while `<= nt` run simultaneously on CPU (`0` = off).
/// - `l3_prefetch`: cooperative Zen 3 L3 software prefetch of layer `L+1`'s predicted misses during idle GPU wait.
/// - `route_tail_skip`: opt-in rank threshold (`1..=7`, `0` = bit-exact off) to skip lowest-weight VRAM misses & renorm.
/// - `scratch_slots`: number of VRAM slots reserved at the top of `VramHotBank` for PCIe streaming & prefill waves.
#[derive(Clone, Copy, Debug)]
struct StrataConfig {
    pcie_frac: f32,
    adapt_fetch: u8,
    prefill_cpu_nt: usize,
    l3_prefetch: bool,
    route_tail_skip: usize,
    scratch_slots: usize,
    core_affinity: bool,
}

impl StrataConfig {
    fn from_env() -> Self {
        let pcie_frac = std::env::var("MISTRALRS_STRATA_PCIE_FRAC")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .map(|v| v.clamp(0.0, 0.85))
            .unwrap_or(0.35);
        let adapt_fetch = std::env::var("MISTRALRS_STRATA_ADAPT_FETCH")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(2);
        let prefill_cpu_nt = std::env::var("MISTRALRS_STRATA_PREFILL_CPU_NT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16);
        let l3_prefetch = std::env::var("MISTRALRS_STRATA_L3_PF")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")))
            .unwrap_or(true);
        let route_tail_skip = std::env::var("MISTRALRS_STRATA_ROUTE_TAIL_SKIP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let scratch_slots = std::env::var("MISTRALRS_STRATA_SCRATCH_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(0, 32))
            .unwrap_or(16);
        let core_affinity = strata_core_affinity_enabled();
        Self {
            pcie_frac,
            adapt_fetch,
            prefill_cpu_nt,
            l3_prefetch,
            route_tail_skip,
            scratch_slots,
            core_affinity,
        }
    }
}

pub struct SpinPool {
    total_threads: usize,
    shared: Arc<SpinPoolShared>,
    dispatch_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
    host_pin_cpu: Option<usize>,
}

impl SpinPool {
    pub fn new(total_threads: usize) -> Self {
        let total_threads = total_threads.max(1);
        let logical = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        // STRATA Physical-Core Pinning (`STRATA_HOST_CORE=last` + 1 worker per physical core, no SMT collisions):
        // On a 2-way SMT CPU like Ryzen 7 5800X (8C/16T), logical CPUs 0,2,4,6,8,10,12,14 are distinct physical cores.
        // Pin host thread to the last physical core (`14`, away from GPU IRQ core `0`) and background workers to
        // distinct physical cores counting down from `12, 10, 8, 6, 4, 2, 0` (leaving core 0 free when `threads <= 7`!).
        let use_phys_pin = strata_core_affinity_enabled() && logical >= 8 && total_threads <= (logical / 2);
        let phys_cores = logical / 2;
        let host_pin_cpu = use_phys_pin.then_some((phys_cores - 1) * 2);

        let shared = Arc::new(SpinPoolShared {
            epoch: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            parked_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(SpinJob {
                func: |_, _, _| {},
                ctx: std::ptr::null(),
                n_active: 1,
            }),
            park_mtx: Mutex::new(()),
            park_cv: Condvar::new(),
        });

        let n_bg = total_threads - 1;
        let mut workers = Vec::with_capacity(n_bg);
        for worker_id in 1..=n_bg {
            let shared_c = Arc::clone(&shared);
            let pin_cpu = if use_phys_pin && worker_id < phys_cores {
                Some((phys_cores - 1 - worker_id) * 2)
            } else {
                None
            };
            let handle = thread::Builder::new()
                .name(format!("moe-r4-{worker_id}"))
                .spawn(move || {
                    if let Some(cpu) = pin_cpu {
                        strata_affinity::pin_current_thread_to_logical(cpu);
                    }
                    let mut last_epoch = 0u64;
                    loop {
                        let mut cur = shared_c.epoch.load(Ordering::Acquire);
                        if cur == last_epoch {
                            for _ in 0..SPIN_POOL_ITERS {
                                std::hint::spin_loop();
                                cur = shared_c.epoch.load(Ordering::Acquire);
                                if cur != last_epoch {
                                    break;
                                }
                            }
                        }
                        if cur == last_epoch {
                            // SeqCst Dekker pair with execute(): store parked_count before checking
                            // epoch so main thread cannot miss a newly parking worker (Bug #4 fix).
                            shared_c.parked_count.fetch_add(1, Ordering::SeqCst);
                            let mut guard = shared_c.park_mtx.lock().unwrap();
                            loop {
                                cur = shared_c.epoch.load(Ordering::SeqCst);
                                if cur != last_epoch || shared_c.shutdown.load(Ordering::SeqCst) {
                                    break;
                                }
                                guard = shared_c.park_cv.wait(guard).unwrap();
                            }
                            drop(guard);
                            shared_c.parked_count.fetch_sub(1, Ordering::SeqCst);
                        }
                        if shared_c.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        last_epoch = cur;
                        let (func, ctx, n_active) = unsafe {
                            let j = &*shared_c.job.get();
                            (j.func, j.ctx, j.n_active)
                        };
                        if worker_id < n_active {
                            func(ctx, worker_id, n_active);
                        }
                        shared_c.done_count.fetch_add(1, Ordering::Release);
                    }
                })
                .expect("failed to spawn moe spin-pool worker thread");
            workers.push(handle);
        }

        Self {
            total_threads,
            shared,
            dispatch_lock: Mutex::new(()),
            workers,
            host_pin_cpu,
        }
    }

    #[inline]
    pub fn pin_host_thread_once(&self) {
        if let Some(cpu) = self.host_pin_cpu {
            thread_local! {
                static PINNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            }
            PINNED.with(|cell| {
                if !cell.get() {
                    strata_affinity::pin_current_thread_to_logical(cpu);
                    cell.set(true);
                }
            });
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub fn num_threads(&self) -> usize {
        self.total_threads
    }

    /// Executes `f(thread_id, n_active)` across `n_active = max_workers.min(self.total_threads)`.
    /// Main thread participates as `thread_id = 0`.
    pub fn execute<F>(&self, max_workers: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.pin_host_thread_once();
        let n_active = max_workers.clamp(1, self.total_threads);
        if n_active <= 1 || self.workers.is_empty() {
            f(0, 1);
            return;
        }

        fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, n: usize) {
            let f = unsafe { &*(ctx.cast::<F>()) };
            f(tid, n);
        }

        let _dispatch_guard = self.dispatch_lock.lock().unwrap();
        let n_bg = self.workers.len();
        unsafe {
            *self.shared.job.get() = SpinJob {
                func: trampoline::<F>,
                ctx: (&f as *const F).cast::<()>(),
                n_active,
            };
        }
        self.shared.done_count.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);

        if self.shared.parked_count.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.park_mtx.lock().unwrap();
            self.shared.park_cv.notify_all();
        }

        // Main thread runs shard 0 immediately.
        f(0, n_active);

        while self.shared.done_count.load(Ordering::Acquire) < n_bg {
            std::hint::spin_loop();
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        {
            let _g = self.shared.park_mtx.lock().unwrap();
            self.shared.park_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

// ============================================================================
// ClassLRU with Exponentially Decayed CRF (ik_llama.cpp cache policy)
// ============================================================================

#[derive(Clone, Copy)]
struct ExpertMeta {
    crf: f32,
    last_decay_step: u64,
    last_touch_tick: u64,
    ram_slot: u32,
    vram_slot: u32,
    pin_count: u32,
}

impl Default for ExpertMeta {
    fn default() -> Self {
        Self {
            crf: 0.0,
            last_decay_step: 0,
            last_touch_tick: 0,
            ram_slot: INVALID_SLOT,
            vram_slot: INVALID_SLOT,
            pin_count: 0,
        }
    }
}

impl ExpertMeta {
    #[inline(always)]
    fn decayed_crf(&self, step: u64) -> f32 {
        let dt = step.saturating_sub(self.last_decay_step);
        if dt == 0 || self.crf == 0.0 {
            self.crf
        } else {
            (f64::from(self.crf) * (-DECAY_LAMBDA * dt as f64).exp()) as f32
        }
    }

    #[inline(always)]
    fn touch(&mut self, step: u64, tick: u64, weight: f32) {
        let cur = self.decayed_crf(step);
        self.crf = cur + weight;
        self.last_decay_step = step;
        self.last_touch_tick = tick;
    }

    #[inline(always)]
    fn class_lru_eviction_score(&self, step: u64, now_tick: u64) -> f64 {
        let crf = self.decayed_crf(step);
        let class = if crf <= 0.0 {
            0usize
        } else {
            ((f64::from(crf) + 1.0).log2() as usize).min(LRU_CLASSES - 1)
        };
        let age = now_tick.saturating_sub(self.last_touch_tick).max(1) as f64;
        age * (1.0f64 / ((1u64 << class) as f64))
    }
}

struct RamSlotEntry {
    slab: AlignedR4Slab,
    owner_global_eid: u32,
}

struct CacheState {
    meta: Vec<ExpertMeta>,
    ram_slots: Vec<RamSlotEntry>,
    free_ram_slots: Vec<u32>,
    max_ram_slots: usize,
    vram_slot_owners: Vec<u32>,
    max_vram_slots: usize,
    step_clock: u64,
    steps_since_prefill: u64,
    touch_tick: u64,
    /// Global expert IDs touched on CPU during the current step (candidates for VRAM / RAM R4 promotion).
    step_cpu_candidates: Vec<u32>,
    /// Global expert IDs recently evicted from Tier-1 VRAM (priority handoff to Tier-2 RAM R4).
    step_ram_demote_candidates: Vec<u32>,
    vram_hits: u64,
    ram_hits: u64,
    mmap_hits: u64,
    ssd_misses: u64,
    /// Windowed counters (reset every 16 steps) so logs show live decode VRAM/R4 hit rate
    /// without being diluted by 10K-token prefills.
    win_vram_hits: u64,
    win_ram_hits: u64,
    win_mmap_hits: u64,
    win_ssd_misses: u64,
    ram_evictions: u64,
    vram_promotions: u64,
    vram_evictions: u64,
    /// Exponential moving average of decode VRAM hit rate (always updated regardless of stats logging).
    ema_vram_hit: f32,
    ema_prev_vram_hits: u64,
    ema_prev_total_hits: u64,
}

impl CacheState {
    fn new(total_experts: usize, max_ram_slots: usize) -> Self {
        Self {
            meta: vec![ExpertMeta::default(); total_experts],
            ram_slots: Vec::with_capacity(max_ram_slots.min(1024)),
            free_ram_slots: Vec::new(),
            max_ram_slots,
            vram_slot_owners: Vec::new(),
            max_vram_slots: 0,
            step_clock: 1,
            steps_since_prefill: 0,
            touch_tick: 1,
            step_cpu_candidates: Vec::with_capacity(512),
            step_ram_demote_candidates: Vec::with_capacity(32),
            vram_hits: 0,
            ram_hits: 0,
            mmap_hits: 0,
            ssd_misses: 0,
            win_vram_hits: 0,
            win_ram_hits: 0,
            win_mmap_hits: 0,
            win_ssd_misses: 0,
            ram_evictions: 0,
            vram_promotions: 0,
            vram_evictions: 0,
            ema_vram_hit: 0.0,
            ema_prev_vram_hits: 0,
            ema_prev_total_hits: 0,
        }
    }

    /// Exclusively releases an expert's Tier-2 RAM R4 slot once promoted into Tier-1 VRAM,
    /// eliminating duplicate storage between VRAM and DDR4 RAM.
    #[inline]
    fn release_ram_slot_for_vram_promotion(&mut self, global_eid: usize) {
        let rslot = self.meta[global_eid].ram_slot;
        if rslot != INVALID_SLOT && self.meta[global_eid].pin_count == 0 {
            self.meta[global_eid].ram_slot = INVALID_SLOT;
            self.ram_slots[rslot as usize].owner_global_eid = INVALID_SLOT;
            self.free_ram_slots.push(rslot);
        }
    }

    /// Tries to reserve one recycled or fresh (non-evicting) RAM R4 slot without publishing
    /// ownership in `meta` yet — caller MUST populate the slab first and then publish or recycle
    /// it on error (Bug #5 fix).
    fn try_reserve_ram_slot_for_promo(
        &mut self,
        total_r4_blocks: usize,
    ) -> Option<(usize, *mut BlockQ6KR4)> {
        if let Some(slot_u32) = self.free_ram_slots.pop() {
            let slot_idx = slot_u32 as usize;
            self.ram_slots[slot_idx].owner_global_eid = INVALID_SLOT;
            let ptr = self.ram_slots[slot_idx].slab.as_mut_ptr();
            return Some((slot_idx, ptr));
        }
        if self.ram_slots.len() >= self.max_ram_slots {
            return None;
        }
        if let Some(mut slab) = AlignedR4Slab::try_alloc(total_r4_blocks) {
            let ptr = slab.as_mut_ptr();
            let slot_idx = self.ram_slots.len();
            self.ram_slots.push(RamSlotEntry {
                slab,
                owner_global_eid: INVALID_SLOT,
            });
            Some((slot_idx, ptr))
        } else {
            self.max_ram_slots = self.ram_slots.len();
            tracing::warn!(
                "MoE RAM R4 pool hit OS commit limit at {} slots; cold experts route via zero-copy Mmap AVX2",
                self.max_ram_slots
            );
            None
        }
    }

    /// Allocates or evicts one RAM R4 slot for `global_eid`, pins it, and returns `(slot_idx, ptr)`.
    fn acquire_ram_slot_for_miss(
        &mut self,
        global_eid: usize,
        total_r4_blocks: usize,
    ) -> Result<(usize, *mut BlockQ6KR4)> {
        if let Some(slot_u32) = self.free_ram_slots.pop() {
            let slot_idx = slot_u32 as usize;
            self.ram_slots[slot_idx].owner_global_eid = global_eid as u32;
            let ptr = self.ram_slots[slot_idx].slab.as_mut_ptr();
            let m = &mut self.meta[global_eid];
            m.ram_slot = slot_u32;
            m.pin_count += 1;
            return Ok((slot_idx, ptr));
        }
        // First try lazy allocation if under budget.
        if self.ram_slots.len() < self.max_ram_slots {
            if let Some(mut slab) = AlignedR4Slab::try_alloc(total_r4_blocks) {
                let ptr = slab.as_mut_ptr();
                let slot_idx = self.ram_slots.len();
                self.ram_slots.push(RamSlotEntry {
                    slab,
                    owner_global_eid: global_eid as u32,
                });
                let m = &mut self.meta[global_eid];
                m.ram_slot = slot_idx as u32;
                m.pin_count += 1;
                return Ok((slot_idx, ptr));
            } else {
                // OS declined allocation: tighten cap cleanly to avoid ever OOMing.
                self.max_ram_slots = self.ram_slots.len();
                tracing::warn!(
                    "MoE RAM R4 pool hit OS allocation limit at {} slots; switching to ClassLRU eviction",
                    self.max_ram_slots
                );
            }
        }

        // Pool full: pick best unpinned ClassLRU victim.
        let step = self.step_clock;
        let tick = self.touch_tick;
        let mut best_slot: Option<usize> = None;
        let mut best_score = -1.0f64;

        for (slot_idx, entry) in self.ram_slots.iter().enumerate() {
            if entry.owner_global_eid == INVALID_SLOT {
                best_slot = Some(slot_idx);
                break;
            }
            let owner = entry.owner_global_eid as usize;
            let om = &self.meta[owner];
            if om.pin_count > 0 {
                continue;
            }
            let score = om.class_lru_eviction_score(step, tick);
            if score > best_score {
                best_score = score;
                best_slot = Some(slot_idx);
            }
        }

        let slot_idx = if let Some(idx) = best_slot {
            let old_owner = self.ram_slots[idx].owner_global_eid;
            if old_owner != INVALID_SLOT {
                self.meta[old_owner as usize].ram_slot = INVALID_SLOT;
                self.ram_evictions += 1;
            }
            self.ram_slots[idx].owner_global_eid = global_eid as u32;
            idx
        } else {
            // All currently allocated slots are pinned (e.g., giant prefill with tiny RAM budget):
            // allocate an emergency overflow slot so we never deadlock.
            let slab = AlignedR4Slab::try_alloc(total_r4_blocks)
                .ok_or_else(|| candle_core::Error::msg("MoE RAM pool exhausted while all slots pinned"))?;
            let idx = self.ram_slots.len();
            self.ram_slots.push(RamSlotEntry {
                slab,
                owner_global_eid: global_eid as u32,
            });
            self.max_ram_slots = self.max_ram_slots.max(self.ram_slots.len());
            idx
        };

        let ptr = self.ram_slots[slot_idx].slab.as_mut_ptr();
        let m = &mut self.meta[global_eid];
        m.ram_slot = slot_idx as u32;
        m.pin_count += 1;
        Ok((slot_idx, ptr))
    }
}

/// RAII guard ensuring every pinned expert's `pin_count` is decremented even on early error.
/// Uses inline stack storage for `<= 16` experts so decode does zero heap allocations.
struct PinGuard<'a> {
    cache: &'a Mutex<CacheState>,
    inline: [usize; 16],
    inline_len: usize,
    overflow: Vec<usize>,
}

impl<'a> PinGuard<'a> {
    fn new(cache: &'a Mutex<CacheState>, pinned_eids: Vec<usize>) -> Self {
        Self {
            cache,
            inline: [0; 16],
            inline_len: 0,
            overflow: pinned_eids,
        }
    }

    fn new_inline(cache: &'a Mutex<CacheState>, inline: [usize; 16], inline_len: usize) -> Self {
        Self {
            cache,
            inline,
            inline_len,
            overflow: Vec::new(),
        }
    }
}

impl Drop for PinGuard<'_> {
    fn drop(&mut self) {
        if self.inline_len == 0 && self.overflow.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.cache.lock() {
            for &eid in &self.inline[..self.inline_len] {
                guard.meta[eid].pin_count = guard.meta[eid].pin_count.saturating_sub(1);
            }
            for &eid in &self.overflow {
                guard.meta[eid].pin_count = guard.meta[eid].pin_count.saturating_sub(1);
            }
        }
    }
}

// ============================================================================
// Tier 1: GPU VRAM Hot Expert Bank + Pinned Staging Buffers (CUDA)
// ============================================================================

#[cfg(feature = "cuda")]
struct PinnedBuf<T> {
    alloc: PinnedHostSlice<T>,
    ptr: NonNull<T>,
}

#[cfg(feature = "cuda")]
unsafe impl<T: Send> Send for PinnedBuf<T> {}
#[cfg(feature = "cuda")]
unsafe impl<T: Sync> Sync for PinnedBuf<T> {}

#[cfg(feature = "cuda")]
impl<T: DeviceRepr + ValidAsZeroBits> PinnedBuf<T> {
    fn new(dev: &CudaDevice, len: usize) -> Result<Self> {
        let len = len.max(1);
        let stream = dev.cuda_stream();
        let mut alloc =
            unsafe { stream.context().alloc_pinned::<T>(len) }.map_err(candle_core::Error::wrap)?;
        let ptr = NonNull::new(alloc.as_mut_ptr().map_err(candle_core::Error::wrap)?)
            .ok_or_else(|| candle_core::Error::msg("CUDA returned null pinned host pointer"))?;
        Ok(Self { alloc, ptr })
    }

    #[inline]
    fn len(&self) -> usize {
        self.alloc.len()
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.alloc.len()) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.alloc.len()) }
    }

    #[inline]
    fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }
}

#[cfg(feature = "cuda")]
fn check_cu(status: sys::CUresult, op: &str) -> Result<()> {
    if status == sys::cudaError_enum::CUDA_SUCCESS {
        Ok(())
    } else {
        candle_core::bail!("CUDA driver error in {op}: {status:?}")
    }
}

/// Low-latency user-space spin-wait on a CUDA event before falling back to blocking OS sleep.
/// Eliminates Windows WDDM kernel-mode DPC wakeup latency (~40-80 us/layer x 40 layers = 1.6-3.2 ms/tok).
#[cfg(feature = "cuda")]
#[inline]
fn wait_event_low_latency(event: sys::CUevent) -> Result<()> {
    const MAX_SPIN_QUERIES: usize = 64_000;
    for _ in 0..MAX_SPIN_QUERIES {
        let st = unsafe { sys::cuEventQuery(event) };
        if st == sys::cudaError_enum::CUDA_SUCCESS {
            return Ok(());
        }
        if st != sys::cudaError_enum::CUDA_ERROR_NOT_READY {
            return check_cu(st, "decode_event_query");
        }
        std::hint::spin_loop();
    }
    check_cu(unsafe { sys::cuEventSynchronize(event) }, "decode_event_sync")
}

#[cfg(feature = "cuda")]
struct VramCudaGraph {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
}

#[cfg(feature = "cuda")]
unsafe impl Send for VramCudaGraph {}
#[cfg(feature = "cuda")]
unsafe impl Sync for VramCudaGraph {}

#[cfg(feature = "cuda")]
struct VramHotBank {
    dev: CudaDevice,
    /// Total allocated slots (`cache_slots + scratch_slots`).
    num_slots: usize,
    /// Resident Tier-1 cache slots (`0..cache_slots`).
    cache_slots: usize,
    /// STRATA PCIe streaming & prefill ring scratch slots (`cache_slots..num_slots`).
    scratch_slots: usize,
    gate_bytes: usize,
    down_bytes: usize,
    hidden: usize,
    inter: usize,
    /// Contiguous device banks: `[num_slots, gate_bytes]`, `[num_slots, gate_bytes]`, `[num_slots, down_bytes]`.
    gate_bank: CudaSlice<u8>,
    up_bank: CudaSlice<u8>,
    down_bank: CudaSlice<u8>,
    /// Packed `[u32; max_k] || [f32; max_k]` device metadata (128 B = single H2D outside graph!).
    _d_slot_meta: CudaSlice<u8>,
    meta_max_k: usize,
    meta_bytes: usize,
    _d_q8_ws: CudaSlice<u8>,
    _d_inter_f32: CudaSlice<f32>,
    /// Fixed BF16 input staging buffer `[hidden]` for 8-bucket decode CUDA Graphs.
    _d_xs_in_u16: CudaSlice<u16>,
    /// Packed device buffer `[bf16 x hidden | u32 x topk | f32 x topk]` filled via pure D2D inside
    /// Pre-MoE graphs so ONE single `cuMemcpyDtoHAsync_v2` outside the graph pulls all 4,160 B!
    _d_d2h_pack: CudaSlice<u8>,
    d2h_pack_topk: usize,
    d2h_pack_bytes: usize,
    /// Persistent `[1, hidden]` F32 decode partial tensors (eliminates 80 allocs + 160 events/tok).
    d_gpu_out_f32: Tensor,
    d_cpu_out_f32: Tensor,
    /// Persistent zero-alloc workspaces for fast speculative verify (`batch <= MAX_VERIFY_BATCH`).
    _d_verify_slot_meta: CudaSlice<u8>,
    _d_verify_q8_ws: CudaSlice<u8>,
    _d_verify_inter_f32: CudaSlice<f32>,
    _d_verify_d2h_pack: CudaSlice<u8>,
    verify_d2h_pack_bytes: usize,
    d_verify_gpu_out_f32: Tensor,
    d_verify_cpu_out_f32: Tensor,
    d_verify_cpu_out_bf16: Tensor,
    /// Cached device pointers for fixed single-stream buffers (eliminates ~400 driver event ops/tok).
    gate_ptr: sys::CUdeviceptr,
    up_ptr: sys::CUdeviceptr,
    down_ptr: sys::CUdeviceptr,
    d_slot_meta_ptr: sys::CUdeviceptr,
    d_slot_ids_ptr: sys::CUdeviceptr,
    d_weights_ptr: sys::CUdeviceptr,
    d_q8_ws_ptr: sys::CUdeviceptr,
    d_inter_f32_ptr: sys::CUdeviceptr,
    d_xs_in_ptr: sys::CUdeviceptr,
    d_d2h_pack_ptr: sys::CUdeviceptr,
    d_gpu_out_ptr: sys::CUdeviceptr,
    d_cpu_out_ptr: sys::CUdeviceptr,
    d_verify_slot_meta_ptr: sys::CUdeviceptr,
    d_verify_q8_ws_ptr: sys::CUdeviceptr,
    d_verify_inter_f32_ptr: sys::CUdeviceptr,
    d_verify_d2h_pack_ptr: sys::CUdeviceptr,
    d_verify_gpu_out_ptr: sys::CUdeviceptr,
    d_verify_cpu_out_ptr: sys::CUdeviceptr,
    d_verify_cpu_out_bf16_ptr: sys::CUdeviceptr,
    /// Single reusable CUDA event (eliminates 40 cuEventCreate + 40 cuEventDestroy per token).
    sync_event: sys::CUevent,
    /// 8-bucket pure device-only BF16 decode CUDA Graphs (`k_gpu = 1..=max_k`, zero host nodes!).
    decode_graphs_bf16: Vec<Option<VramCudaGraph>>,
    decode_graphs_enabled: bool,
    /// Fixed BF16 input device pointer captured directly into `decode_graphs_bf16` (0 D2D copies when constant!).
    captured_xs_ptr: sys::CUdeviceptr,
    xs_ptr_changes: u32,
    /// Reusable pinned host staging buffers for sub-5us async D2H/H2D.
    h_d2h_pack: PinnedBuf<u8>,
    h_x_u16: PinnedBuf<u16>,
    h_x_f32: PinnedBuf<f32>,
    h_ids: PinnedBuf<u32>,
    h_weights: PinnedBuf<f32>,
    /// Packed `[u32; max_k] || [f32; max_k]` pinned host metadata (128 B = single H2D!).
    h_gpu_meta: PinnedBuf<u8>,
    h_cpu_out_f32: PinnedBuf<f32>,
    /// Reusable pinned staging buffers for `batch <= MAX_VERIFY_BATCH` speculative verify steps.
    h_verify_d2h_pack: PinnedBuf<u8>,
    h_verify_x_u16: PinnedBuf<u16>,
    h_verify_ids: PinnedBuf<u32>,
    h_verify_weights: PinnedBuf<f32>,
    h_verify_gpu_meta: PinnedBuf<u8>,
    h_verify_cpu_out: PinnedBuf<f32>,
    /// Pre-allocated host F32 scratch `[MAX_VERIFY_BATCH * hidden]` for BF16->F32 unpack on verify.
    verify_x_f32: Vec<f32>,
    /// 4-deep pinned staging ring + completion events so STRATA PCIe miss-split (`pcie_k <= 4`)
    /// and prefill wave uploads overlap H2D DMA with host mmap reads with zero mid-layer sync stalls.
    h_promo_raw: [PinnedBuf<u8>; 4],
    promo_events: [sys::CUevent; 4],
    promo_event_recorded: [bool; 4],
    promo_buf_cursor: usize,
    prefers_prefetch: bool,
}

#[cfg(feature = "cuda")]
unsafe impl Send for VramHotBank {}
#[cfg(feature = "cuda")]
unsafe impl Sync for VramHotBank {}

#[cfg(feature = "cuda")]
impl Drop for VramHotBank {
    fn drop(&mut self) {
        let stream = self.dev.cuda_stream();
        let _ = stream.synchronize();
        let _ = stream.context().bind_to_thread();
        for g in self.decode_graphs_bf16.drain(..).flatten() {
            unsafe {
                if !g.exec.is_null() {
                    let _ = sys::cuGraphExecDestroy(g.exec);
                }
                if !g.graph.is_null() {
                    let _ = sys::cuGraphDestroy(g.graph);
                }
            }
        }
        if !self.sync_event.is_null() {
            unsafe {
                let _ = sys::cuEventDestroy_v2(self.sync_event);
            }
            self.sync_event = std::ptr::null_mut();
        }
        for ev in &mut self.promo_events {
            if !ev.is_null() {
                unsafe {
                    let _ = sys::cuEventDestroy_v2(*ev);
                }
                *ev = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl VramHotBank {
    fn new(
        dev: &CudaDevice,
        budget_bytes: usize,
        max_total_experts: usize,
        hidden: usize,
        inter: usize,
        topk: usize,
        requested_scratch_slots: usize,
    ) -> Result<Option<Self>> {
        let gate_bytes = inter * (hidden / QK_K) * Q6K_BLOCK_BYTES;
        let down_bytes = hidden * (inter / QK_K) * Q6K_BLOCK_BYTES;
        let slot_total_bytes = gate_bytes * 2 + down_bytes;

        // Reserve 32 MiB inside the requested VRAM budget for workspaces & stream safety.
        let workspace_reserve = 32usize << 20;
        let usable = budget_bytes.saturating_sub(workspace_reserve);
        let num_slots = (usable / slot_total_bytes).min(max_total_experts);
        if num_slots == 0 {
            return Ok(None);
        }
        // Carve STRATA PCIe streaming & prefill ring scratch slots from the top of the bank
        // when the bank is meaningfully sized (>= 64 slots) and not holding 100% of all experts.
        let scratch_slots = if num_slots >= 64 && num_slots < max_total_experts {
            requested_scratch_slots.min(num_slots / 8)
        } else {
            0
        };
        let cache_slots = num_slots - scratch_slots;

        let gate_bank = unsafe { dev.alloc::<u8>(num_slots * gate_bytes)? };
        let up_bank = unsafe { dev.alloc::<u8>(num_slots * gate_bytes)? };
        let down_bank = unsafe { dev.alloc::<u8>(num_slots * down_bytes)? };

        let max_k = topk.max(16);
        let meta_bytes = max_k * 8; // [u32; max_k] followed by [f32; max_k]
        let d_slot_meta = unsafe { dev.alloc::<u8>(meta_bytes)? };

        let pad_h = super::q8_1::ROW_PADDING;
        let k_gate_padded = hidden.div_ceil(pad_h) * pad_h;
        let k_down_padded = inter.div_ceil(pad_h) * pad_h;
        let q8_bs = candle_core::quantized::GgmlDType::Q8_1.block_size();
        let q8_ts = candle_core::quantized::GgmlDType::Q8_1.type_size();
        let gate_q8_bytes = (k_gate_padded / q8_bs) * q8_ts;
        let down_q8_bytes = max_k * (k_down_padded / q8_bs) * q8_ts;
        let d_q8_ws = unsafe { dev.alloc::<u8>(gate_q8_bytes.max(down_q8_bytes))? };
        let d_inter_f32 = unsafe { dev.alloc::<f32>(max_k * inter)? };
        let d_xs_in_u16 = unsafe { dev.alloc::<u16>(hidden)? };
        let d2h_pack_topk = topk.max(1);
        let d2h_pack_bytes = hidden * 2 + d2h_pack_topk * 8;
        let d_d2h_pack = unsafe { dev.alloc::<u8>(d2h_pack_bytes)? };
        let d_gpu_out_slice = unsafe { dev.alloc::<f32>(hidden)? };
        let d_cpu_out_slice = unsafe { dev.alloc::<f32>(hidden)? };
        let verify_meta_bytes = MAX_VERIFY_BATCH * max_k * 8;
        let d_verify_slot_meta = unsafe { dev.alloc::<u8>(verify_meta_bytes)? };
        let verify_gate_q8_bytes = MAX_VERIFY_BATCH * gate_q8_bytes;
        let verify_down_q8_bytes = MAX_VERIFY_BATCH * down_q8_bytes;
        let d_verify_q8_ws =
            unsafe { dev.alloc::<u8>(verify_gate_q8_bytes.max(verify_down_q8_bytes))? };
        let d_verify_inter_f32 = unsafe { dev.alloc::<f32>(MAX_VERIFY_BATCH * max_k * inter)? };
        let verify_d2h_pack_bytes = MAX_VERIFY_BATCH * (hidden * 2 + max_k * 8);
        let d_verify_d2h_pack = unsafe { dev.alloc::<u8>(verify_d2h_pack_bytes)? };
        let d_verify_gpu_out_slice = unsafe { dev.alloc::<f32>(MAX_VERIFY_BATCH * hidden)? };
        let d_verify_cpu_out_slice = unsafe { dev.alloc::<f32>(MAX_VERIFY_BATCH * hidden)? };
        let d_verify_cpu_out_bf16_slice =
            unsafe { dev.alloc::<half::bf16>(MAX_VERIFY_BATCH * hidden)? };

        let stream = dev.cuda_stream();
        let gate_ptr = crate::utils::slice_ptr_on_stream(&gate_bank, 0, &stream).0;
        let up_ptr = crate::utils::slice_ptr_on_stream(&up_bank, 0, &stream).0;
        let down_ptr = crate::utils::slice_ptr_on_stream(&down_bank, 0, &stream).0;
        let d_slot_meta_ptr = crate::utils::slice_ptr_on_stream(&d_slot_meta, 0, &stream).0;
        let d_slot_ids_ptr = d_slot_meta_ptr;
        let d_weights_ptr = d_slot_meta_ptr + (max_k * 4) as u64;
        let d_q8_ws_ptr = crate::utils::slice_ptr_on_stream(&d_q8_ws, 0, &stream).0;
        let d_inter_f32_ptr = crate::utils::slice_ptr_on_stream(&d_inter_f32, 0, &stream).0;
        let d_xs_in_ptr = crate::utils::slice_ptr_on_stream(&d_xs_in_u16, 0, &stream).0;
        let d_d2h_pack_ptr = crate::utils::slice_ptr_on_stream(&d_d2h_pack, 0, &stream).0;
        let d_gpu_out_ptr = crate::utils::slice_ptr_on_stream(&d_gpu_out_slice, 0, &stream).0;
        let d_cpu_out_ptr = crate::utils::slice_ptr_on_stream(&d_cpu_out_slice, 0, &stream).0;
        let d_verify_slot_meta_ptr =
            crate::utils::slice_ptr_on_stream(&d_verify_slot_meta, 0, &stream).0;
        let d_verify_q8_ws_ptr = crate::utils::slice_ptr_on_stream(&d_verify_q8_ws, 0, &stream).0;
        let d_verify_inter_f32_ptr =
            crate::utils::slice_ptr_on_stream(&d_verify_inter_f32, 0, &stream).0;
        let d_verify_d2h_pack_ptr =
            crate::utils::slice_ptr_on_stream(&d_verify_d2h_pack, 0, &stream).0;
        let d_verify_gpu_out_ptr =
            crate::utils::slice_ptr_on_stream(&d_verify_gpu_out_slice, 0, &stream).0;
        let d_verify_cpu_out_ptr =
            crate::utils::slice_ptr_on_stream(&d_verify_cpu_out_slice, 0, &stream).0;
        let d_verify_cpu_out_bf16_ptr =
            crate::utils::slice_ptr_on_stream(&d_verify_cpu_out_bf16_slice, 0, &stream).0;

        let d_gpu_out_f32 = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(d_gpu_out_slice, dev.clone())),
            Shape::from((1, hidden)),
        ));
        let d_cpu_out_f32 = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(d_cpu_out_slice, dev.clone())),
            Shape::from((1, hidden)),
        ));
        let d_verify_gpu_out_f32 = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(
                d_verify_gpu_out_slice,
                dev.clone(),
            )),
            Shape::from((MAX_VERIFY_BATCH, hidden)),
        ));
        let d_verify_cpu_out_f32 = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(
                d_verify_cpu_out_slice,
                dev.clone(),
            )),
            Shape::from((MAX_VERIFY_BATCH, hidden)),
        ));
        let d_verify_cpu_out_bf16 = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(
                d_verify_cpu_out_bf16_slice,
                dev.clone(),
            )),
            Shape::from((MAX_VERIFY_BATCH, hidden)),
        ));

        let mut sync_event: sys::CUevent = std::ptr::null_mut();
        check_cu(
            unsafe {
                sys::cuEventCreate(
                    &mut sync_event,
                    sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32,
                )
            },
            "vram_bank_event_create",
        )?;

        let decode_graphs_enabled = std::env::var("MISTRALRS_MOE_CUDA_GRAPH")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true);
        let decode_graphs_bf16 = (0..max_k).map(|_| None).collect();

        let h_d2h_pack = PinnedBuf::<u8>::new(dev, d2h_pack_bytes)?;
        let h_x_u16 = PinnedBuf::<u16>::new(dev, hidden)?;
        let h_x_f32 = PinnedBuf::<f32>::new(dev, hidden)?;
        let h_ids = PinnedBuf::<u32>::new(dev, max_k)?;
        let h_weights = PinnedBuf::<f32>::new(dev, max_k)?;
        let h_gpu_meta = PinnedBuf::<u8>::new(dev, meta_bytes)?;
        let h_cpu_out_f32 = PinnedBuf::<f32>::new(dev, hidden)?;
        let h_verify_d2h_pack = PinnedBuf::<u8>::new(dev, verify_d2h_pack_bytes)?;
        let h_verify_x_u16 = PinnedBuf::<u16>::new(dev, MAX_VERIFY_BATCH * hidden)?;
        let h_verify_ids = PinnedBuf::<u32>::new(dev, MAX_VERIFY_BATCH * max_k)?;
        let h_verify_weights = PinnedBuf::<f32>::new(dev, MAX_VERIFY_BATCH * max_k)?;
        let h_verify_gpu_meta = PinnedBuf::<u8>::new(dev, verify_meta_bytes)?;
        let h_verify_cpu_out = PinnedBuf::<f32>::new(dev, MAX_VERIFY_BATCH * hidden)?;
        let verify_x_f32 = vec![0.0f32; MAX_VERIFY_BATCH * hidden];
        let h_promo_raw = [
            PinnedBuf::<u8>::new(dev, slot_total_bytes)?,
            PinnedBuf::<u8>::new(dev, slot_total_bytes)?,
            PinnedBuf::<u8>::new(dev, slot_total_bytes)?,
            PinnedBuf::<u8>::new(dev, slot_total_bytes)?,
        ];
        let mut promo_events: [sys::CUevent; 4] = [std::ptr::null_mut(); 4];
        for ev in &mut promo_events {
            check_cu(
                unsafe {
                    sys::cuEventCreate(ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
                },
                "vram_bank_promo_event_create",
            )?;
        }
        let prefers_prefetch = super::fast_mmvq::prefers_weight_prefetch(dev);

        Ok(Some(Self {
            dev: dev.clone(),
            num_slots,
            cache_slots,
            scratch_slots,
            gate_bytes,
            down_bytes,
            hidden,
            inter,
            gate_bank,
            up_bank,
            down_bank,
            _d_slot_meta: d_slot_meta,
            meta_max_k: max_k,
            meta_bytes,
            _d_q8_ws: d_q8_ws,
            _d_inter_f32: d_inter_f32,
            _d_xs_in_u16: d_xs_in_u16,
            _d_d2h_pack: d_d2h_pack,
            d2h_pack_topk,
            d2h_pack_bytes,
            d_gpu_out_f32,
            d_cpu_out_f32,
            _d_verify_slot_meta: d_verify_slot_meta,
            _d_verify_q8_ws: d_verify_q8_ws,
            _d_verify_inter_f32: d_verify_inter_f32,
            _d_verify_d2h_pack: d_verify_d2h_pack,
            verify_d2h_pack_bytes,
            d_verify_gpu_out_f32,
            d_verify_cpu_out_f32,
            d_verify_cpu_out_bf16,
            gate_ptr,
            up_ptr,
            down_ptr,
            d_slot_meta_ptr,
            d_slot_ids_ptr,
            d_weights_ptr,
            d_q8_ws_ptr,
            d_inter_f32_ptr,
            d_xs_in_ptr,
            d_d2h_pack_ptr,
            d_gpu_out_ptr,
            d_cpu_out_ptr,
            d_verify_slot_meta_ptr,
            d_verify_q8_ws_ptr,
            d_verify_inter_f32_ptr,
            d_verify_d2h_pack_ptr,
            d_verify_gpu_out_ptr,
            d_verify_cpu_out_ptr,
            d_verify_cpu_out_bf16_ptr,
            sync_event,
            decode_graphs_bf16,
            decode_graphs_enabled,
            captured_xs_ptr: 0,
            xs_ptr_changes: 0,
            h_d2h_pack,
            h_x_u16,
            h_x_f32,
            h_ids,
            h_weights,
            h_gpu_meta,
            h_cpu_out_f32,
            h_verify_d2h_pack,
            h_verify_x_u16,
            h_verify_ids,
            h_verify_weights,
            h_verify_gpu_meta,
            h_verify_cpu_out,
            verify_x_f32,
            h_promo_raw,
            promo_events,
            promo_event_recorded: [false; 4],
            promo_buf_cursor: 0,
            prefers_prefetch,
        }))
    }

    /// Uploads raw Q6_K bytes of one expert into `vram_slot` via double-buffered pinned DMA.
    /// Synchronizes only the target staging slot before refilling so disk/mmap reads overlap with
    /// the previous expert's async H2D transfer (no per-expert tail stall; CUDA stream order
    /// guarantees subsequent kernels see completed weights).
    fn upload_expert_slot(
        &mut self,
        vram_slot: usize,
        src: &LayerExpertSource,
        expert_idx: usize,
    ) -> Result<()> {
        debug_assert!(vram_slot < self.num_slots);
        let stream = self.dev.cuda_stream();
        let cu_stream = stream.cu_stream();

        let buf_idx = self.promo_buf_cursor & 3;
        if self.promo_event_recorded[buf_idx] {
            check_cu(
                unsafe { sys::cuEventSynchronize(self.promo_events[buf_idx]) },
                "vram_promo_event_sync",
            )?;
            self.promo_event_recorded[buf_idx] = false;
        }

        let gate_dst = self.gate_ptr + (vram_slot * self.gate_bytes) as u64;
        let up_dst = self.up_ptr + (vram_slot * self.gate_bytes) as u64;
        let down_dst = self.down_ptr + (vram_slot * self.down_bytes) as u64;

        // Read all three projections into one contiguous pinned buffer, then enqueue 3 async DMAs.
        let gate_off = 0usize;
        let up_off = self.gate_bytes;
        let down_off = self.gate_bytes * 2;
        {
            let buf = self.h_promo_raw[buf_idx].as_mut_slice();
            if let (
                ExpertBacking::DirectNvme {
                    reader: r_g,
                    base_offset: off_g,
                },
                ExpertBacking::DirectNvme {
                    reader: r_u,
                    base_offset: off_u,
                },
                ExpertBacking::DirectNvme {
                    reader: r_d,
                    base_offset: off_d,
                },
            ) = (&src.gate, &src.up, &src.down)
            {
                if Arc::ptr_eq(r_g, r_u) && Arc::ptr_eq(r_g, r_d) {
                    let (g_buf, rest) =
                        buf[..down_off + self.down_bytes].split_at_mut(self.gate_bytes);
                    let (u_buf, d_buf) = rest.split_at_mut(self.gate_bytes);
                    let mut reqs = [
                        DirectIoRequest {
                            offset: *off_g + (expert_idx as u64) * (self.gate_bytes as u64),
                            dst: g_buf,
                        },
                        DirectIoRequest {
                            offset: *off_u + (expert_idx as u64) * (self.gate_bytes as u64),
                            dst: u_buf,
                        },
                        DirectIoRequest {
                            offset: *off_d + (expert_idx as u64) * (self.down_bytes as u64),
                            dst: d_buf,
                        },
                    ];
                    r_g.read_batch_async(&mut reqs)
                        .map_err(candle_core::Error::wrap)?;
                } else {
                    read_expert_raw_into(
                        &src.gate,
                        expert_idx,
                        self.gate_bytes,
                        &mut buf[gate_off..up_off],
                    )?;
                    read_expert_raw_into(
                        &src.up,
                        expert_idx,
                        self.gate_bytes,
                        &mut buf[up_off..down_off],
                    )?;
                    read_expert_raw_into(
                        &src.down,
                        expert_idx,
                        self.down_bytes,
                        &mut buf[down_off..down_off + self.down_bytes],
                    )?;
                }
            } else {
                read_expert_raw_into(
                    &src.gate,
                    expert_idx,
                    self.gate_bytes,
                    &mut buf[gate_off..up_off],
                )?;
                read_expert_raw_into(
                    &src.up,
                    expert_idx,
                    self.gate_bytes,
                    &mut buf[up_off..down_off],
                )?;
                read_expert_raw_into(
                    &src.down,
                    expert_idx,
                    self.down_bytes,
                    &mut buf[down_off..down_off + self.down_bytes],
                )?;
            }
        }

        let base_host = self.h_promo_raw[buf_idx].as_ptr();
        check_cu(
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    gate_dst,
                    base_host.add(gate_off).cast(),
                    self.gate_bytes,
                    cu_stream,
                )
            },
            "vram_promo_gate",
        )?;
        check_cu(
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    up_dst,
                    base_host.add(up_off).cast(),
                    self.gate_bytes,
                    cu_stream,
                )
            },
            "vram_promo_up",
        )?;
        check_cu(
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    down_dst,
                    base_host.add(down_off).cast(),
                    self.down_bytes,
                    cu_stream,
                )
            },
            "vram_promo_down",
        )?;
        check_cu(
            unsafe { sys::cuEventRecord(self.promo_events[buf_idx], cu_stream) },
            "vram_promo_event_record",
        )?;
        self.promo_event_recorded[buf_idx] = true;
        self.promo_buf_cursor = self.promo_buf_cursor.wrapping_add(1);

        Ok(())
    }

    /// Destroys cached BF16 decode graphs (called only if the fixed input pointer changes).
    fn clear_decode_graphs(&mut self) {
        let stream = self.dev.cuda_stream();
        let _ = stream.synchronize();
        let _ = stream.context().bind_to_thread();
        for slot in &mut self.decode_graphs_bf16 {
            if let Some(g) = slot.take() {
                unsafe {
                    if !g.exec.is_null() {
                        let _ = sys::cuGraphExecDestroy(g.exec);
                    }
                    if !g.graph.is_null() {
                        let _ = sys::cuGraphDestroy(g.graph);
                    }
                }
            }
        }
    }

    /// Enqueues the pure device-only BF16 VRAM-bank decode compute ops reading from `d_slot_ids_ptr`,
    /// `d_weights_ptr` (populated via 1 packed 128B H2D outside the graph!), and `xs_ptr` -> writing
    /// weighted sum to `d_gpu_out_ptr`. Keeping host-pinned H2D OUT of the graph eliminates WDDM's
    /// mixed Compute+Copy-Engine ~20 us kernel submission penalty per launch!
    fn enqueue_decode_subset_bf16(
        &self,
        k_gpu: usize,
        xs_ptr: sys::CUdeviceptr,
        cu_stream: sys::CUstream,
    ) -> Result<()> {
        let raw_stream = cu_stream as *mut std::ffi::c_void;
        let pad_h = super::q8_1::ROW_PADDING;
        let k_gate_padded = self.hidden.div_ceil(pad_h) * pad_h;
        let k_down_padded = self.inter.div_ceil(pad_h) * pad_h;
        let q6k_code = super::ggml_dtype_to_uqff_code(candle_core::quantized::GgmlDType::Q6K) as i32;

        // 1. Quantize fixed BF16 input xs_ptr -> Q8_1 in d_q8_ws.
        unsafe {
            super::ffi::launch_quantize_q8_1_bf16(
                xs_ptr as *const std::ffi::c_void,
                self.d_q8_ws_ptr as *mut std::ffi::c_void,
                self.hidden as i32,
                k_gate_padded as i32,
                1,
                raw_stream,
            );
        }

        // 3. Fused gate + up + SiLU -> d_inter_f32 [k_gpu, inter].
        let staged_gu = self.prefers_prefetch
            && unsafe {
                super::ffi::launch_gguf_moe_staged(
                    &super::ffi::MoeDecodeArgs {
                        weights: self.gate_ptr as *const std::ffi::c_void,
                        up: self.up_ptr as *const std::ffi::c_void,
                        input: self.d_q8_ws_ptr as *const std::ffi::c_void,
                        indices: self.d_slot_ids_ptr as *const u32,
                        routing: std::ptr::null(),
                        output: self.d_inter_f32_ptr as *mut f32,
                        rows: self.inter as i32,
                        columns: self.hidden as i32,
                        topk: k_gpu as i32,
                        input_stride: k_gate_padded as i32,
                        activation: super::cuda::ACT_SILU,
                    },
                    q6k_code,
                    true,
                    raw_stream,
                )
            };
        if !staged_gu {
            unsafe {
                if self.prefers_prefetch {
                    super::ffi::launch_moe_gemv_fused_gate_up_q6k_prefetch(
                        self.gate_ptr as *const std::ffi::c_void,
                        self.up_ptr as *const std::ffi::c_void,
                        self.d_q8_ws_ptr as *const std::ffi::c_void,
                        self.d_slot_ids_ptr as *const u32,
                        self.d_inter_f32_ptr as *mut f32,
                        self.inter as i32,
                        self.hidden as i32,
                        1,
                        k_gpu as i32,
                        k_gate_padded as i32,
                        super::cuda::ACT_SILU,
                        raw_stream,
                    );
                } else {
                    super::ffi::launch_moe_gemv_fused_gate_up_q6k_q8_1(
                        self.gate_ptr as *const std::ffi::c_void,
                        self.up_ptr as *const std::ffi::c_void,
                        self.d_q8_ws_ptr as *const std::ffi::c_void,
                        self.d_slot_ids_ptr as *const u32,
                        self.d_inter_f32_ptr as *mut f32,
                        self.inter as i32,
                        self.hidden as i32,
                        1,
                        k_gpu as i32,
                        k_gate_padded as i32,
                        super::cuda::ACT_SILU,
                        raw_stream,
                    );
                }
            }
        }

        // 4. Quantize d_inter_f32 [k_gpu, inter] -> Q8_1 in d_q8_ws.
        let num_blocks = k_down_padded.div_ceil(super::cuda::CUDA_QUANTIZE_BLOCK_SIZE);
        unsafe {
            super::ffi::launch_quantize_q8_1(
                self.d_inter_f32_ptr as *const f32,
                self.d_q8_ws_ptr as *mut std::ffi::c_void,
                self.inter as i32,
                k_down_padded as i32,
                num_blocks as i32,
                k_gpu as i32,
                raw_stream,
            );
        }

        // 5. Fused down + weighted atomicAdd into persistent d_gpu_out_f32 [1, hidden].
        check_cu(
            unsafe { sys::cuMemsetD32Async(self.d_gpu_out_ptr, 0, self.hidden, cu_stream) },
            "vram_decode_zero_out",
        )?;
        let staged_dn = self.prefers_prefetch
            && unsafe {
                super::ffi::launch_gguf_moe_staged(
                    &super::ffi::MoeDecodeArgs {
                        weights: self.down_ptr as *const std::ffi::c_void,
                        up: self.down_ptr as *const std::ffi::c_void,
                        input: self.d_q8_ws_ptr as *const std::ffi::c_void,
                        indices: self.d_slot_ids_ptr as *const u32,
                        routing: self.d_weights_ptr as *const f32,
                        output: self.d_gpu_out_ptr as *mut f32,
                        rows: self.hidden as i32,
                        columns: self.inter as i32,
                        topk: k_gpu as i32,
                        input_stride: k_down_padded as i32,
                        activation: super::cuda::ACT_SILU,
                    },
                    q6k_code,
                    false,
                    raw_stream,
                )
            };
        if !staged_dn {
            unsafe {
                if self.prefers_prefetch {
                    super::ffi::launch_moe_gemv_down_aggregate_q6k_prefetch(
                        self.down_ptr as *const std::ffi::c_void,
                        self.d_q8_ws_ptr as *const std::ffi::c_void,
                        self.d_slot_ids_ptr as *const u32,
                        self.d_weights_ptr as *const f32,
                        self.d_gpu_out_ptr as *mut f32,
                        self.hidden as i32,
                        self.inter as i32,
                        1,
                        k_gpu as i32,
                        k_down_padded as i32,
                        raw_stream,
                    );
                } else {
                    super::ffi::launch_moe_gemv_down_aggregate_q6k_q8_1(
                        self.down_ptr as *const std::ffi::c_void,
                        self.d_q8_ws_ptr as *const std::ffi::c_void,
                        self.d_slot_ids_ptr as *const u32,
                        self.d_weights_ptr as *const f32,
                        self.d_gpu_out_ptr as *mut f32,
                        self.hidden as i32,
                        self.inter as i32,
                        1,
                        k_gpu as i32,
                        k_down_padded as i32,
                        raw_stream,
                    );
                }
            }
        }
        Ok(())
    }

    fn try_capture_decode_graph_bf16(
        &self,
        k_gpu: usize,
        xs_ptr: sys::CUdeviceptr,
    ) -> Option<VramCudaGraph> {
        let stream = self.dev.cuda_stream();
        let cu_stream = stream.cu_stream();
        if stream.synchronize().is_err() {
            return None;
        }
        let begin_res = unsafe {
            sys::cuStreamBeginCapture_v2(
                cu_stream,
                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
            )
        };
        if begin_res != sys::cudaError_enum::CUDA_SUCCESS {
            tracing::warn!("VramHotBank: cuStreamBeginCapture_v2 failed for k={k_gpu}: {begin_res:?}");
            return None;
        }
        let record_res = self.enqueue_decode_subset_bf16(k_gpu, xs_ptr, cu_stream);
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let end_res = unsafe { sys::cuStreamEndCapture(cu_stream, &mut graph) };
        if record_res.is_err() || end_res != sys::cudaError_enum::CUDA_SUCCESS || graph.is_null() {
            if !graph.is_null() {
                unsafe {
                    let _ = sys::cuGraphDestroy(graph);
                }
            }
            tracing::warn!(
                "VramHotBank: CUDA graph capture failed for k={k_gpu} (record={:?}, end={end_res:?})",
                record_res.err()
            );
            return None;
        }
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        // Pure device-only graph with zero cuMemAllocAsync nodes: flags = 0 minimizes launch overhead.
        let inst_res = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        if inst_res != sys::cudaError_enum::CUDA_SUCCESS || exec.is_null() {
            unsafe {
                let _ = sys::cuGraphDestroy(graph);
            }
            tracing::warn!("VramHotBank: cuGraphInstantiateWithFlags failed for k={k_gpu}: {inst_res:?}");
            return None;
        }
        let _ = unsafe { sys::cuGraphUpload(exec, cu_stream) };
        tracing::debug!("VramHotBank: captured pure-device BF16 decode CUDA Graph for k_gpu={k_gpu}");
        Some(VramCudaGraph { graph, exec })
    }

    /// Launches async fused Q6_K MoE decode on `dev.cuda_stream()` for `k_gpu` VRAM-resident experts.
    /// Writes the weighted GPU partial sum directly into persistent `self.d_gpu_out_f32` (`[1, hidden]`).
    fn launch_decode_subset(
        &mut self,
        xs_contig: &Tensor,
        known_xs_ptr: Option<sys::CUdeviceptr>,
        gpu_slots: &[u32],
        gpu_weights: &[f32],
    ) -> Result<()> {
        let k_gpu = gpu_slots.len();
        debug_assert!(k_gpu > 0 && k_gpu == gpu_weights.len());
        debug_assert!(k_gpu <= self.meta_max_k);

        // Pack `[u32; k_gpu]` + `[f32; k_gpu]` into one 128 B pinned staging block & upload in 1 H2D!
        let meta = self.h_gpu_meta.as_mut_slice();
        let ids_bytes = unsafe {
            std::slice::from_raw_parts(gpu_slots.as_ptr().cast::<u8>(), k_gpu * 4)
        };
        let w_bytes = unsafe {
            std::slice::from_raw_parts(gpu_weights.as_ptr().cast::<u8>(), k_gpu * 4)
        };
        meta[..k_gpu * 4].copy_from_slice(ids_bytes);
        let w_off = self.meta_max_k * 4;
        meta[w_off..w_off + k_gpu * 4].copy_from_slice(w_bytes);

        let stream = self.dev.cuda_stream();
        let cu_stream = stream.cu_stream();

        check_cu(
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    self.d_slot_meta_ptr,
                    self.h_gpu_meta.as_ptr().cast(),
                    self.meta_bytes,
                    cu_stream,
                )
            },
            "vram_decode_meta_h2d",
        )?;

        // Fast pure device-only BF16 8-bucket CUDA Graph path: 1 H2D (128 B) + 1 pure cuGraphLaunch!
        // When caller passes `known_xs_ptr` (e.g., `d_d2h_pack_ptr` which holds `h_mlp` at offset 0),
        // we skip `Tensor::storage_and_layout()` RwLocks entirely across all 40 layers.
        if self.decode_graphs_enabled
            && (known_xs_ptr.is_some() || xs_contig.dtype() == DType::BF16)
            && k_gpu >= 1
            && k_gpu <= self.decode_graphs_bf16.len()
        {
            let xp = if let Some(p) = known_xs_ptr {
                p
            } else {
                let (xs_storage, xs_layout) = xs_contig.storage_and_layout();
                let Storage::Cuda(xs_cuda) = &*xs_storage else {
                    candle_core::bail!("VramHotBank::launch_decode_subset expects CUDA input");
                };
                let s = xs_cuda.as_cuda_slice::<half::bf16>()?;
                let (xp, _xg) =
                    crate::utils::slice_ptr_on_stream(s, xs_layout.start_offset(), &stream);
                xp
            };
            let graph_xs_ptr = if known_xs_ptr.is_some() {
                // Steady-state graphed decode passes a persistent device pointer (`d_d2h_pack_ptr`):
                // ALWAYS bind it directly (ignoring any earlier eager-warmup `xs_ptr_changes`) so
                // steady-state decode incurs ZERO extra D2D copies across all 40 layers (Bug #6 fix).
                if self.captured_xs_ptr != xp {
                    if self.captured_xs_ptr != 0 {
                        self.clear_decode_graphs();
                    }
                    self.captured_xs_ptr = xp;
                }
                xp
            } else if self.captured_xs_ptr == 0 {
                self.captured_xs_ptr = xp;
                xp
            } else if self.captured_xs_ptr == xp {
                xp
            } else if self.xs_ptr_changes < 2 {
                // First pointer transition (e.g., eager warmup step -> persistent scratch buffer):
                // re-bind direct pointer so steady-state decode does 0 D2D copies!
                self.xs_ptr_changes += 1;
                self.clear_decode_graphs();
                self.captured_xs_ptr = xp;
                xp
            } else {
                // Caller uses dynamic per-call tensors: stage via fixed d_xs_in_ptr.
                if self.captured_xs_ptr != self.d_xs_in_ptr {
                    self.clear_decode_graphs();
                    self.captured_xs_ptr = self.d_xs_in_ptr;
                }
                if xp != self.d_xs_in_ptr {
                    check_cu(
                        unsafe {
                            sys::cuMemcpyDtoDAsync_v2(
                                self.d_xs_in_ptr,
                                xp,
                                self.hidden * 2,
                                cu_stream,
                            )
                        },
                        "vram_decode_xs_d2d",
                    )?;
                }
                self.d_xs_in_ptr
            };

            if let Some(g) = &self.decode_graphs_bf16[k_gpu - 1] {
                check_cu(
                    unsafe { sys::cuGraphLaunch(g.exec, cu_stream) },
                    "vram_decode_graph_launch",
                )?;
                return Ok(());
            }
            // First time for this k_gpu: execute eagerly (produces exact result & warms kernels), then capture.
            self.enqueue_decode_subset_bf16(k_gpu, graph_xs_ptr, cu_stream)?;
            if let Some(captured) = self.try_capture_decode_graph_bf16(k_gpu, graph_xs_ptr) {
                self.decode_graphs_bf16[k_gpu - 1] = Some(captured);
            } else {
                self.decode_graphs_enabled = false;
            }
            return Ok(());
        }

        let raw_stream = cu_stream as *mut std::ffi::c_void;

        // 2. Quantize input xs [1, hidden] -> Q8_1 in d_q8_ws.
        let pad_h = super::q8_1::ROW_PADDING;
        let k_gate_padded = self.hidden.div_ceil(pad_h) * pad_h;
        {
            let (xs_storage, xs_layout) = xs_contig.storage_and_layout();
            let Storage::Cuda(xs_cuda) = &*xs_storage else {
                candle_core::bail!("VramHotBank::launch_decode_subset expects CUDA input");
            };
            let q8_ptr = self.d_q8_ws_ptr;
            match xs_contig.dtype() {
                DType::BF16 => {
                    let s = xs_cuda.as_cuda_slice::<half::bf16>()?;
                    let (xp, _xg) =
                        crate::utils::slice_ptr_on_stream(s, xs_layout.start_offset(), &stream);
                    unsafe {
                        super::ffi::launch_quantize_q8_1_bf16(
                            xp as *const std::ffi::c_void,
                            q8_ptr as *mut std::ffi::c_void,
                            self.hidden as i32,
                            k_gate_padded as i32,
                            1,
                            raw_stream,
                        );
                    }
                }
                DType::F16 => {
                    let s = xs_cuda.as_cuda_slice::<half::f16>()?;
                    let (xp, _xg) =
                        crate::utils::slice_ptr_on_stream(s, xs_layout.start_offset(), &stream);
                    unsafe {
                        super::ffi::launch_quantize_q8_1_f16(
                            xp as *const std::ffi::c_void,
                            q8_ptr as *mut std::ffi::c_void,
                            self.hidden as i32,
                            k_gate_padded as i32,
                            1,
                            raw_stream,
                        );
                    }
                }
                DType::F32 => {
                    let s = xs_cuda.as_cuda_slice::<f32>()?;
                    let (xp, _xg) =
                        crate::utils::slice_ptr_on_stream(s, xs_layout.start_offset(), &stream);
                    let num_blocks = k_gate_padded.div_ceil(super::cuda::CUDA_QUANTIZE_BLOCK_SIZE);
                    unsafe {
                        super::ffi::launch_quantize_q8_1(
                            xp as *const f32,
                            q8_ptr as *mut std::ffi::c_void,
                            self.hidden as i32,
                            k_gate_padded as i32,
                            num_blocks as i32,
                            1,
                            raw_stream,
                        );
                    }
                }
                dt => candle_core::bail!("VramHotBank unsupported input dtype: {dt:?}"),
            }
        }

        // 3. Fused gate + up + SiLU -> d_inter_f32 [k_gpu, inter].
        let q6k_code = super::ggml_dtype_to_uqff_code(candle_core::quantized::GgmlDType::Q6K) as i32;
        {
            let gate_ptr = self.gate_ptr;
            let up_ptr = self.up_ptr;
            let inp_ptr = self.d_q8_ws_ptr;
            let ids_ptr = self.d_slot_ids_ptr;
            let out_ptr = self.d_inter_f32_ptr;

            let staged = self.prefers_prefetch
                && unsafe {
                    super::ffi::launch_gguf_moe_staged(
                        &super::ffi::MoeDecodeArgs {
                            weights: gate_ptr as *const std::ffi::c_void,
                            up: up_ptr as *const std::ffi::c_void,
                            input: inp_ptr as *const std::ffi::c_void,
                            indices: ids_ptr as *const u32,
                            routing: std::ptr::null(),
                            output: out_ptr as *mut f32,
                            rows: self.inter as i32,
                            columns: self.hidden as i32,
                            topk: k_gpu as i32,
                            input_stride: k_gate_padded as i32,
                            activation: super::cuda::ACT_SILU,
                        },
                        q6k_code,
                        true,
                        raw_stream,
                    )
                };
            if !staged {
                unsafe {
                    if self.prefers_prefetch {
                        super::ffi::launch_moe_gemv_fused_gate_up_q6k_prefetch(
                            gate_ptr as *const std::ffi::c_void,
                            up_ptr as *const std::ffi::c_void,
                            inp_ptr as *const std::ffi::c_void,
                            ids_ptr as *const u32,
                            out_ptr as *mut f32,
                            self.inter as i32,
                            self.hidden as i32,
                            1,
                            k_gpu as i32,
                            k_gate_padded as i32,
                            super::cuda::ACT_SILU,
                            raw_stream,
                        );
                    } else {
                        super::ffi::launch_moe_gemv_fused_gate_up_q6k_q8_1(
                            gate_ptr as *const std::ffi::c_void,
                            up_ptr as *const std::ffi::c_void,
                            inp_ptr as *const std::ffi::c_void,
                            ids_ptr as *const u32,
                            out_ptr as *mut f32,
                            self.inter as i32,
                            self.hidden as i32,
                            1,
                            k_gpu as i32,
                            k_gate_padded as i32,
                            super::cuda::ACT_SILU,
                            raw_stream,
                        );
                    }
                }
            }
        }

        // 4. Quantize d_inter_f32 [k_gpu, inter] -> Q8_1 in d_q8_ws.
        let k_down_padded = self.inter.div_ceil(pad_h) * pad_h;
        {
            let num_blocks = k_down_padded.div_ceil(super::cuda::CUDA_QUANTIZE_BLOCK_SIZE);
            unsafe {
                super::ffi::launch_quantize_q8_1(
                    self.d_inter_f32_ptr as *const f32,
                    self.d_q8_ws_ptr as *mut std::ffi::c_void,
                    self.inter as i32,
                    k_down_padded as i32,
                    num_blocks as i32,
                    k_gpu as i32,
                    raw_stream,
                );
            }
        }

        // 5. Fused down + weighted atomicAdd into persistent d_gpu_out_f32 [1, hidden] (0 allocs!).
        {
            let down_ptr = self.down_ptr;
            let inp_ptr = self.d_q8_ws_ptr;
            let ids_ptr = self.d_slot_ids_ptr;
            let w_ptr = self.d_weights_ptr;
            let out_ptr = self.d_gpu_out_ptr;
            check_cu(
                unsafe { sys::cuMemsetD32Async(out_ptr, 0, self.hidden, cu_stream) },
                "vram_decode_zero_out",
            )?;

            let staged = self.prefers_prefetch
                && unsafe {
                    super::ffi::launch_gguf_moe_staged(
                        &super::ffi::MoeDecodeArgs {
                            weights: down_ptr as *const std::ffi::c_void,
                            up: down_ptr as *const std::ffi::c_void,
                            input: inp_ptr as *const std::ffi::c_void,
                            indices: ids_ptr as *const u32,
                            routing: w_ptr as *const f32,
                            output: out_ptr as *mut f32,
                            rows: self.hidden as i32,
                            columns: self.inter as i32,
                            topk: k_gpu as i32,
                            input_stride: k_down_padded as i32,
                            activation: super::cuda::ACT_SILU,
                        },
                        q6k_code,
                        false,
                        raw_stream,
                    )
                };
            if !staged {
                unsafe {
                    if self.prefers_prefetch {
                        super::ffi::launch_moe_gemv_down_aggregate_q6k_prefetch(
                            down_ptr as *const std::ffi::c_void,
                            inp_ptr as *const std::ffi::c_void,
                            ids_ptr as *const u32,
                            w_ptr as *const f32,
                            out_ptr as *mut f32,
                            self.hidden as i32,
                            self.inter as i32,
                            1,
                            k_gpu as i32,
                            k_down_padded as i32,
                            raw_stream,
                        );
                    } else {
                        super::ffi::launch_moe_gemv_down_aggregate_q6k_q8_1(
                            down_ptr as *const std::ffi::c_void,
                            inp_ptr as *const std::ffi::c_void,
                            ids_ptr as *const u32,
                            w_ptr as *const f32,
                            out_ptr as *mut f32,
                            self.hidden as i32,
                            self.inter as i32,
                            1,
                            k_gpu as i32,
                            k_down_padded as i32,
                            raw_stream,
                        );
                    }
                }
            }
        }

        Ok(())
    }

    /// Zero-alloc async multi-token Q6_K MoE verify path (`batch <= MAX_VERIFY_BATCH`, BF16 input).
    /// Eliminates `launch_prefill_subset`'s 8 `cuMemAlloc`, 2 blocking `memcpy_htod`, and `span=1558`
    /// empty-expert grid launches by running fused `launch_moe_gemv_fused_gate_up_q6k_prefetch` +
    /// `launch_moe_gemv_down_aggregate_q6k_prefetch` over compact `[batch, max_k_gpu]` padded slots
    /// (unused per-token slots carry `weight = 0.0f32` -> exact `0.0` contribution in atomicAdd).
    fn launch_verify_subset_bf16(
        &mut self,
        xs_contig: &Tensor,
        batch: usize,
        max_k_gpu: usize,
        slots_padded: &[u32],
        weights_padded: &[f32],
    ) -> Result<Tensor> {
        let n_gpu = batch * max_k_gpu;
        debug_assert!(batch > 0 && batch <= MAX_VERIFY_BATCH);
        debug_assert!(max_k_gpu > 0 && max_k_gpu <= self.meta_max_k);
        debug_assert_eq!(slots_padded.len(), n_gpu);
        debug_assert_eq!(weights_padded.len(), n_gpu);
        debug_assert_eq!(xs_contig.dtype(), DType::BF16);

        // 1. Pack `[u32; n_gpu] || [f32; n_gpu]` into pinned host buffer & upload in ONE async H2D.
        let ids_bytes = n_gpu * 4;
        let meta = self.h_verify_gpu_meta.as_mut_slice();
        unsafe {
            std::ptr::copy_nonoverlapping(
                slots_padded.as_ptr().cast::<u8>(),
                meta.as_mut_ptr(),
                ids_bytes,
            );
            std::ptr::copy_nonoverlapping(
                weights_padded.as_ptr().cast::<u8>(),
                meta.as_mut_ptr().add(ids_bytes),
                ids_bytes,
            );
        }

        let stream = self.dev.cuda_stream();
        let cu_stream = stream.cu_stream();
        let raw_stream = cu_stream as *mut std::ffi::c_void;

        check_cu(
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    self.d_verify_slot_meta_ptr,
                    self.h_verify_gpu_meta.as_ptr().cast(),
                    ids_bytes * 2,
                    cu_stream,
                )
            },
            "vram_verify_meta_h2d",
        )?;

        let d_ids_ptr = self.d_verify_slot_meta_ptr;
        let d_w_ptr = self.d_verify_slot_meta_ptr + ids_bytes as u64;

        // 2. Quantize input xs [batch, hidden] BF16 -> Q8_1 in persistent d_verify_q8_ws.
        let pad_h = super::q8_1::ROW_PADDING;
        let k_gate_padded = self.hidden.div_ceil(pad_h) * pad_h;
        let k_down_padded = self.inter.div_ceil(pad_h) * pad_h;
        {
            let (xs_storage, xs_layout) = xs_contig.storage_and_layout();
            let Storage::Cuda(xs_cuda) = &*xs_storage else {
                candle_core::bail!("VramHotBank::launch_verify_subset_bf16 expects CUDA input");
            };
            let s = xs_cuda.as_cuda_slice::<half::bf16>()?;
            let (xp, _xg) =
                crate::utils::slice_ptr_on_stream(s, xs_layout.start_offset(), &stream);
            unsafe {
                super::ffi::launch_quantize_q8_1_bf16(
                    xp as *const std::ffi::c_void,
                    self.d_verify_q8_ws_ptr as *mut std::ffi::c_void,
                    self.hidden as i32,
                    k_gate_padded as i32,
                    batch as i32,
                    raw_stream,
                );
            }
        }

        // 3. Fused gate + up + SiLU -> persistent d_verify_inter_f32 [batch * max_k_gpu, inter].
        unsafe {
            if self.prefers_prefetch {
                super::ffi::launch_moe_gemv_fused_gate_up_q6k_prefetch(
                    self.gate_ptr as *const std::ffi::c_void,
                    self.up_ptr as *const std::ffi::c_void,
                    self.d_verify_q8_ws_ptr as *const std::ffi::c_void,
                    d_ids_ptr as *const u32,
                    self.d_verify_inter_f32_ptr as *mut f32,
                    self.inter as i32,
                    self.hidden as i32,
                    batch as i32,
                    max_k_gpu as i32,
                    k_gate_padded as i32,
                    super::cuda::ACT_SILU,
                    raw_stream,
                );
            } else {
                super::ffi::launch_moe_gemv_fused_gate_up_q6k_q8_1(
                    self.gate_ptr as *const std::ffi::c_void,
                    self.up_ptr as *const std::ffi::c_void,
                    self.d_verify_q8_ws_ptr as *const std::ffi::c_void,
                    d_ids_ptr as *const u32,
                    self.d_verify_inter_f32_ptr as *mut f32,
                    self.inter as i32,
                    self.hidden as i32,
                    batch as i32,
                    max_k_gpu as i32,
                    k_gate_padded as i32,
                    super::cuda::ACT_SILU,
                    raw_stream,
                );
            }
        }

        // 4. Quantize d_verify_inter_f32 [batch * max_k_gpu, inter] -> Q8_1 in d_verify_q8_ws.
        let num_blocks = k_down_padded.div_ceil(super::cuda::CUDA_QUANTIZE_BLOCK_SIZE);
        unsafe {
            super::ffi::launch_quantize_q8_1(
                self.d_verify_inter_f32_ptr as *const f32,
                self.d_verify_q8_ws_ptr as *mut std::ffi::c_void,
                self.inter as i32,
                k_down_padded as i32,
                num_blocks as i32,
                n_gpu as i32,
                raw_stream,
            );
        }

        // 5. Zero persistent d_verify_gpu_out_f32 [batch, hidden] + fused weighted down-aggregate!
        check_cu(
            unsafe { sys::cuMemsetD32Async(self.d_verify_gpu_out_ptr, 0, batch * self.hidden, cu_stream) },
            "vram_verify_zero_out",
        )?;
        unsafe {
            if self.prefers_prefetch {
                super::ffi::launch_moe_gemv_down_aggregate_q6k_prefetch(
                    self.down_ptr as *const std::ffi::c_void,
                    self.d_verify_q8_ws_ptr as *const std::ffi::c_void,
                    d_ids_ptr as *const u32,
                    d_w_ptr as *const f32,
                    self.d_verify_gpu_out_ptr as *mut f32,
                    self.hidden as i32,
                    self.inter as i32,
                    batch as i32,
                    max_k_gpu as i32,
                    k_down_padded as i32,
                    raw_stream,
                );
            } else {
                super::ffi::launch_moe_gemv_down_aggregate_q6k_q8_1(
                    self.down_ptr as *const std::ffi::c_void,
                    self.d_verify_q8_ws_ptr as *const std::ffi::c_void,
                    d_ids_ptr as *const u32,
                    d_w_ptr as *const f32,
                    self.d_verify_gpu_out_ptr as *mut f32,
                    self.hidden as i32,
                    self.inter as i32,
                    batch as i32,
                    max_k_gpu as i32,
                    k_down_padded as i32,
                    raw_stream,
                );
            }
        }

        self.d_verify_gpu_out_f32.narrow(0, 0, batch)
    }

    /// Launches async grouped Q6_K MoE GEMM on GPU for all VRAM-resident prefill assignments.
    /// `gpu_hits` contains `(vram_slot, flat_idx = tok * topk + k)`.
    fn launch_prefill_subset(
        &self,
        xs_contig: &Tensor,
        topk_weights_f32_cuda: &Tensor,
        batch: usize,
        topk: usize,
        gpu_hits: &[(u32, i32)],
    ) -> Result<Option<Tensor>> {
        if gpu_hits.is_empty() {
            return Ok(None);
        }

        let mut min_slot = u32::MAX;
        let mut max_slot = 0u32;
        for &(slot, _) in gpu_hits {
            min_slot = min_slot.min(slot);
            max_slot = max_slot.max(slot);
        }
        let span = (max_slot - min_slot + 1) as usize;
        let total_assign = gpu_hits.len();

        // Build compact CSR (expert_bounds, sorted_token_ids) over [min_slot..=max_slot].
        let mut counts = vec![0i32; span];
        for &(slot, _) in gpu_hits {
            counts[(slot - min_slot) as usize] += 1;
        }
        let mut bounds = vec![0i32; span + 1];
        for i in 0..span {
            bounds[i + 1] = bounds[i] + counts[i];
        }
        let mut cursors = bounds[..span].to_vec();
        let mut sorted_ids = vec![0i32; total_assign];
        for &(slot, flat_idx) in gpu_hits {
            let b = (slot - min_slot) as usize;
            let pos = cursors[b] as usize;
            sorted_ids[pos] = flat_idx;
            cursors[b] += 1;
        }

        let mut d_bounds = unsafe { self.dev.alloc::<i32>(bounds.len())? };
        self.dev.memcpy_htod(&bounds, &mut d_bounds)?;
        let mut d_sorted = unsafe { self.dev.alloc::<i32>(sorted_ids.len())? };
        self.dev.memcpy_htod(&sorted_ids, &mut d_sorted)?;

        let (input_quant, k_in, k_in_padded) = super::cuda::quantize_input_q8_1(xs_contig, &self.dev)?;
        debug_assert_eq!(k_in, self.hidden);

        let stream = self.dev.cuda_stream();
        let raw_stream = stream.cu_stream() as *mut std::ffi::c_void;

        let gate_out = self.dev.alloc_zeros::<f32>(total_assign * self.inter)?;
        let up_out = self.dev.alloc_zeros::<f32>(total_assign * self.inter)?;

        let gate_off = (min_slot as usize) * self.gate_bytes;
        let down_off = (min_slot as usize) * self.down_bytes;

        {
            let (gate_ptr, _gg) =
                crate::utils::slice_ptr_on_stream(&self.gate_bank, gate_off, &stream);
            let (up_ptr, _ug) = crate::utils::slice_ptr_on_stream(&self.up_bank, gate_off, &stream);
            let (in_ptr, _ig) = crate::utils::slice_ptr_on_stream(&input_quant, 0, &stream);
            let (b_ptr, _bg) = crate::utils::slice_ptr_on_stream(&d_bounds, 0, &stream);
            let (s_ptr, _sg) = crate::utils::slice_ptr_on_stream(&d_sorted, 0, &stream);
            let (go_ptr, _gog) = crate::utils::slice_ptr_on_stream(&gate_out, 0, &stream);
            let (uo_ptr, _uog) = crate::utils::slice_ptr_on_stream(&up_out, 0, &stream);

            unsafe {
                super::ffi::launch_moe_grouped_gemm_q6k(
                    gate_ptr as *const std::ffi::c_void,
                    in_ptr as *const std::ffi::c_void,
                    b_ptr as *const i32,
                    s_ptr as *const i32,
                    std::ptr::null(),
                    go_ptr as *mut f32,
                    self.inter as i32,
                    self.hidden as i32,
                    k_in_padded as i32,
                    span as i32,
                    topk as i32,
                    1,
                    raw_stream,
                );
                super::ffi::launch_moe_grouped_gemm_q6k(
                    up_ptr as *const std::ffi::c_void,
                    in_ptr as *const std::ffi::c_void,
                    b_ptr as *const i32,
                    s_ptr as *const i32,
                    std::ptr::null(),
                    uo_ptr as *mut f32,
                    self.inter as i32,
                    self.hidden as i32,
                    k_in_padded as i32,
                    span as i32,
                    topk as i32,
                    1,
                    raw_stream,
                );
            }
        }

        let gate_t = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(gate_out, self.dev.clone())),
            Shape::from((total_assign, self.inter)),
        ));
        let up_t = Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(up_out, self.dev.clone())),
            Shape::from((total_assign, self.inter)),
        ));
        let inter_t = (candle_nn::ops::silu(&gate_t)? * up_t)?;

        let (inter_quant, k_inter, k_inter_padded) =
            super::cuda::quantize_input_q8_1(&inter_t, &self.dev)?;
        debug_assert_eq!(k_inter, self.inter);

        let final_out = self.dev.alloc_zeros::<f32>(batch * self.hidden)?;
        let tw_contig = topk_weights_f32_cuda.flatten_all()?.contiguous()?;
        let (tw_storage, tw_layout) = tw_contig.storage_and_layout();
        let Storage::Cuda(tw_cuda) = &*tw_storage else {
            candle_core::bail!("VramHotBank::launch_prefill_subset expects CUDA topk_weights");
        };
        let tw_slice = tw_cuda.as_cuda_slice::<f32>()?;

        {
            let (down_ptr, _dg) =
                crate::utils::slice_ptr_on_stream(&self.down_bank, down_off, &stream);
            let (in_ptr, _ig) = crate::utils::slice_ptr_on_stream(&inter_quant, 0, &stream);
            let (b_ptr, _bg) = crate::utils::slice_ptr_on_stream(&d_bounds, 0, &stream);
            let (s_ptr, _sg) = crate::utils::slice_ptr_on_stream(&d_sorted, 0, &stream);
            let (tw_ptr, _twg) =
                crate::utils::slice_ptr_on_stream(tw_slice, tw_layout.start_offset(), &stream);
            let (fo_ptr, _fog) = crate::utils::slice_ptr_on_stream(&final_out, 0, &stream);

            unsafe {
                super::ffi::launch_moe_grouped_gemm_q6k(
                    down_ptr as *const std::ffi::c_void,
                    in_ptr as *const std::ffi::c_void,
                    b_ptr as *const i32,
                    s_ptr as *const i32,
                    tw_ptr as *const f32,
                    fo_ptr as *mut f32,
                    self.hidden as i32,
                    self.inter as i32,
                    k_inter_padded as i32,
                    span as i32,
                    topk as i32,
                    0, // input_dim1 == 0 -> reads compacted inter row `ti`
                    raw_stream,
                );
            }
        }

        Ok(Some(Tensor::from((
            Storage::Cuda(CudaStorage::wrap_cuda_slice(final_out, self.dev.clone())),
            Shape::from((batch, self.hidden)),
        ))))
    }
}

// ============================================================================
// Unified 3-Tier Datacenter MoE Engine
// ============================================================================

#[derive(Clone, Copy)]
enum CpuExpertRef {
    R4(*const BlockQ6KR4),
    RawMmap {
        gate: *const u8,
        up: *const u8,
        down: *const u8,
    },
}
unsafe impl Send for CpuExpertRef {}
unsafe impl Sync for CpuExpertRef {}

struct SyncMutPtr(*mut BlockQ6KR4);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

#[inline]
fn bf16_u16_to_f32_fast(src: &[u16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                bf16_u16_to_f32_avx2(src, dst);
            }
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32::from_bits(u32::from(s) << 16);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bf16_u16_to_f32_avx2(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 16 <= n {
        let v0 = _mm_loadu_si128(sp.add(i).cast::<__m128i>());
        let v1 = _mm_loadu_si128(sp.add(i + 8).cast::<__m128i>());
        let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v0), 16));
        let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v1), 16));
        _mm256_storeu_ps(dp.add(i), f0);
        _mm256_storeu_ps(dp.add(i + 8), f1);
        i += 16;
    }
    while i + 8 <= n {
        let v0 = _mm_loadu_si128(sp.add(i).cast::<__m128i>());
        let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v0), 16));
        _mm256_storeu_ps(dp.add(i), f0);
        i += 8;
    }
    while i < n {
        *dp.add(i) = f32::from_bits(u32::from(*sp.add(i)) << 16);
        i += 1;
    }
}

struct SyncF32MutPtr(*mut f32);
unsafe impl Send for SyncF32MutPtr {}
unsafe impl Sync for SyncF32MutPtr {}
impl SyncF32MutPtr {
    #[inline(always)]
    fn ptr(&self) -> *mut f32 {
        self.0
    }
}

pub struct MoeTieredEngine {
    num_layers: usize,
    num_experts: usize,
    hidden: usize,
    inter: usize,
    topk: usize,
    nb_hidden: usize,
    nb_inter: usize,
    gate_bytes: usize,
    down_bytes: usize,
    gate_r4_blocks: usize,
    down_r4_blocks: usize,
    total_r4_blocks: usize,
    layers: Vec<LayerExpertSource>,
    pool: SpinPool,
    cache: Mutex<CacheState>,
    prefill_stripes: Vec<Mutex<()>>,
    #[cfg(feature = "cuda")]
    vram: Mutex<Option<VramHotBank>>,
    #[cfg(feature = "cuda")]
    wddm_doorbell: bool,
    strata: StrataConfig,
    /// Per-layer predicted non-VRAM expert IDs (up to 4) from the previous decode step for STRATA L3 prefetch.
    last_layer_misses: Mutex<Vec<[u32; 4]>>,
    stats_log_enabled: bool,
    prof_layers: AtomicU64,
    prof_d2h_us: AtomicU64,
    prof_ssd_us: AtomicU64,
    prof_cpu_us: AtomicU64,
    prof_gpu_launch_us: AtomicU64,
    prof_promo_us: AtomicU64,
}

fn default_zen3_threads() -> usize {
    if let Ok(val) = std::env::var("MISTRALRS_MOE_THREADS") {
        if let Ok(n) = val.trim().parse::<usize>() {
            return n.clamp(1, 64);
        }
    }
    let logical = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    // STRATA physical-core rule: 1 spinning worker per physical core (never SMT siblings!)
    // so AVX2 FMA units & L1/L2 caches have zero sibling contention and zero 15.6ms barrier stalls.
    if logical >= 16 {
        (logical / 2).saturating_sub(1).max(7)
    } else if logical >= 8 {
        (logical / 2).max(4)
    } else {
        logical.max(1)
    }
}

fn resolve_ram_budget_bytes(
    override_bytes: Option<usize>,
    total_experts: usize,
    expert_total_bytes: usize,
    has_mmap: bool,
) -> usize {
    let max_needed = total_experts.saturating_mul(expert_total_bytes);
    if let Ok(slots_str) = std::env::var("MISTRALRS_MOE_HOT_RAM_SLOTS") {
        if let Ok(slots) = slots_str.trim().parse::<usize>() {
            return slots.min(total_experts).saturating_mul(expert_total_bytes);
        }
    }
    if let Ok(mb_str) = std::env::var("MISTRALRS_MOE_RAM_MB") {
        if let Ok(mb) = mb_str.trim().parse::<usize>() {
            return (mb << 20).min(max_needed);
        }
    }
    if let Some(b) = override_bytes {
        return b.min(max_needed);
    }
    let avail = win_mem::available_host_bytes();
    if has_mmap {
        // Smart CRF-only Tier-2 RAM R4 pinning: cap tightly to DEFAULT_HOT_RAM_SLOTS (512 = ~1.25 GiB)
        // when ample headroom exists (>10 GiB), preserving 20+ GiB of Windows Standby File Cache for
        // our 46.14 GB/s 4-row Inline-ASM RawMmap path!
        if avail >= HOT_RAM_MIN_AVAIL_BYTES {
            DEFAULT_HOT_RAM_SLOTS
                .min(total_experts)
                .saturating_mul(expert_total_bytes)
        } else {
            0
        }
    } else {
        let safe = avail.saturating_sub(RAM_SAFETY_MARGIN_BYTES);
        let min_floor = (256usize * expert_total_bytes).min(avail / 2);
        safe.max(min_floor).min(max_needed)
    }
}

#[inline]
fn vram_promo_policy(
    step: u64,
    steps_since_prefill: u64,
    ema_vram_hit: f32,
) -> (u64, usize, f32, f32) {
    // STRATA Exchange-Rotation 3-tier EMA-adaptive decode/verify VRAM policy:
    // - Tier 1 (cold warmup `step <= 96`, post-prefill topic switch `steps_since_prefill <= 32 && ema < 0.65`,
    //   OR severe domain-shift drop `ema < 0.45`): bounded rotation (`cadence=3`, `<= 4` swaps,
    //   CRF >= 2.0, > 1.35x victim) -> climbs quickly without thrashing core experts during MTP verify!
    // - Tier 2 (steady climb `0.45 <= ema < 0.68`): calm rotation (`cadence=6`, `<= 2` swaps,
    //   CRF >= 2.8, > 1.55x victim, `promo ~ 0.25 ms/step`) locking core hot experts in VRAM!
    // - Tier 3 (locked hot core `ema >= 0.68`): zero-thrash steady lock (`cadence=12`, `<= 1` swap,
    //   CRF >= 4.2, > 1.80x victim, `promo ~ 0.05 ms/step`).
    if step <= 96
        || (steps_since_prefill <= 32 && ema_vram_hit < 0.65)
        || (ema_vram_hit > 0.0 && ema_vram_hit < 0.45)
    {
        (3u64, 4usize, 2.0f32, 1.35f32)
    } else if ema_vram_hit < 0.68 {
        (6u64, 2usize, 2.8f32, 1.55f32)
    } else {
        (12u64, 1usize, 4.2f32, 1.80f32)
    }
}

impl MoeTieredEngine {
    pub fn new(config: MoeEngineConfig, layers: Vec<LayerExpertSource>) -> Result<Arc<Self>> {
        if layers.len() != config.num_layers {
            candle_core::bail!(
                "MoeTieredEngine layer count mismatch: {} != {}",
                layers.len(),
                config.num_layers
            );
        }
        if config.hidden_size % QK_K != 0 || config.intermediate_size % QK_K != 0 {
            candle_core::bail!(
                "MoeTieredEngine requires hidden ({}) and inter ({}) divisible by {QK_K}",
                config.hidden_size,
                config.intermediate_size
            );
        }
        if config.hidden_size % 4 != 0 || config.intermediate_size % 4 != 0 {
            candle_core::bail!("MoeTieredEngine requires dims divisible by 4");
        }

        let nb_hidden = config.hidden_size / QK_K;
        let nb_inter = config.intermediate_size / QK_K;
        let gate_bytes = config.intermediate_size * nb_hidden * Q6K_BLOCK_BYTES;
        let down_bytes = config.hidden_size * nb_inter * Q6K_BLOCK_BYTES;
        let gate_r4_blocks = (config.intermediate_size / 4) * nb_hidden;
        let down_r4_blocks = (config.hidden_size / 4) * nb_inter;
        let total_r4_blocks = gate_r4_blocks * 2 + down_r4_blocks;
        let expert_total_bytes = total_r4_blocks * std::mem::size_of::<BlockQ6KR4>();
        let total_experts = config.num_layers * config.num_experts;

        let has_mmap = layers
            .first()
            .is_some_and(|l| matches!(l.gate, ExpertBacking::Mmap { .. }));
        let ram_budget = resolve_ram_budget_bytes(
            config.ram_budget_bytes,
            total_experts,
            expert_total_bytes,
            has_mmap,
        );
        let max_ram_slots = if has_mmap {
            (ram_budget / expert_total_bytes).min(total_experts)
        } else {
            (ram_budget / expert_total_bytes)
                .max(config.topk * 2)
                .min(total_experts)
        };

        let num_threads = config.num_threads.unwrap_or_else(default_zen3_threads);
        let strata = StrataConfig::from_env();
        let stats_log_enabled = std::env::var("MISTRALRS_MOE_STATS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        #[cfg(feature = "cuda")]
        let wddm_doorbell = std::env::var("MISTRALRS_MOE_WDDM_DOORBELL")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true);

        tracing::info!(
            "MoeTieredEngine initialized: layers={} experts/layer={} hidden={} inter={} topk={} | CPU threads={} (phys_pin={}) | RAM R4 cap={} slots ({:.2} GiB) | STRATA: pcie_frac={:.2} adapt_fetch={} prefill_cpu_nt={} l3_pf={} tail_skip={} scratch={}",
            config.num_layers,
            config.num_experts,
            config.hidden_size,
            config.intermediate_size,
            config.topk,
            num_threads,
            strata.core_affinity,
            max_ram_slots,
            (max_ram_slots * expert_total_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            strata.pcie_frac,
            strata.adapt_fetch,
            strata.prefill_cpu_nt,
            strata.l3_prefetch,
            strata.route_tail_skip,
            strata.scratch_slots,
        );

        let prefill_stripes = (0..PREFILL_STRIPE_LOCKS).map(|_| Mutex::new(())).collect();
        let last_layer_misses = Mutex::new(vec![[u32::MAX; 4]; config.num_layers]);

        Ok(Arc::new(Self {
            num_layers: config.num_layers,
            num_experts: config.num_experts,
            hidden: config.hidden_size,
            inter: config.intermediate_size,
            topk: config.topk,
            nb_hidden,
            nb_inter,
            gate_bytes,
            down_bytes,
            gate_r4_blocks,
            down_r4_blocks,
            total_r4_blocks,
            layers,
            pool: SpinPool::new(num_threads),
            cache: Mutex::new(CacheState::new(total_experts, max_ram_slots)),
            prefill_stripes,
            #[cfg(feature = "cuda")]
            vram: Mutex::new(None),
            #[cfg(feature = "cuda")]
            wddm_doorbell,
            strata,
            last_layer_misses,
            stats_log_enabled,
            prof_layers: AtomicU64::new(0),
            prof_d2h_us: AtomicU64::new(0),
            prof_ssd_us: AtomicU64::new(0),
            prof_cpu_us: AtomicU64::new(0),
            prof_gpu_launch_us: AtomicU64::new(0),
            prof_promo_us: AtomicU64::new(0),
        }))
    }

    /// Initializes the Tier-1 GPU VRAM Hot Expert Bank on `dev` within `budget_bytes`.
    /// Respects `MISTRALRS_MOE_VRAM_MB` override (`0` disables VRAM bank).
    /// Returns the number of expert slots allocated in VRAM.
    #[cfg(feature = "cuda")]
    pub fn init_vram_bank(&self, dev: &CudaDevice, default_budget_bytes: usize) -> Result<usize> {
        let mut budget = match std::env::var("MISTRALRS_MOE_VRAM_MB") {
            Ok(s) => match s.trim().parse::<usize>() {
                Ok(mb) => mb << 20,
                Err(_) => default_budget_bytes,
            },
            Err(_) => default_budget_bytes,
        };
        if budget == 0 {
            return Ok(0);
        }
        // WDDM Anti-Spill Defense: never allow `MISTRALRS_MOE_VRAM_MB` to leave less than
        // 950 MiB of live free Dedicated VRAM for QSA GPU KV + prefill activations + CUDA Graphs.
        let _ = dev.cuda_stream().context().bind_to_thread();
        if let Ok((live_free, _)) = candle_core::cuda::cudarc::driver::result::mem_get_info() {
            let wddm_reserve = std::env::var("MISTRALRS_MOE_VRAM_RESERVE_MB")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(950)
                << 20;
            let safe_cap = live_free.saturating_sub(wddm_reserve);
            if budget > safe_cap {
                tracing::info!(
                    "MoeTieredEngine WDDM anti-spill clamp: requested {} MiB > safe cap {} MiB (live_free={} MiB, reserve={} MiB)",
                    budget >> 20,
                    safe_cap >> 20,
                    live_free >> 20,
                    wddm_reserve >> 20,
                );
                budget = safe_cap;
            }
        }
        if budget == 0 {
            return Ok(0);
        }

        let total_experts = self.num_layers * self.num_experts;
        let bank = VramHotBank::new(
            dev,
            budget,
            total_experts,
            self.hidden,
            self.inter,
            self.topk,
            self.strata.scratch_slots,
        )?;
        let Some(bank) = bank else {
            return Ok(0);
        };
        let slots = bank.cache_slots;
        let scratch = bank.scratch_slots;
        let total_vram_slots = bank.num_slots;
        let slot_bytes = self.gate_bytes * 2 + self.down_bytes;
        {
            let mut vguard = self.vram.lock().unwrap();
            *vguard = Some(bank);
        }
        {
            let mut cguard = self.cache.lock().unwrap();
            cguard.max_vram_slots = slots;
            cguard.vram_slot_owners = vec![INVALID_SLOT; slots];
        }
        tracing::info!(
            "MoeTieredEngine Tier-1 VRAM Hot Bank active: {} cache slots + {} STRATA PCIe scratch slots ({:.2} GiB / {} total experts = {:.1}%)",
            slots,
            scratch,
            (total_vram_slots * slot_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            total_experts,
            100.0 * slots as f64 / total_experts as f64,
        );
        Ok(slots)
    }

    /// Manually pre-loads a specific `(layer_idx, expert_idx)` into a free VRAM slot (useful for
    /// tests or pre-warming hot experts). Returns `Ok(Some(vram_slot))` if placed.
    #[cfg(feature = "cuda")]
    pub fn promote_expert_to_vram(
        &self,
        layer_idx: usize,
        expert_idx: usize,
    ) -> Result<Option<usize>> {
        let global_eid = layer_idx * self.num_experts + expert_idx;
        let mut vguard = self.vram.lock().unwrap();
        let Some(bank) = vguard.as_mut() else {
            return Ok(None);
        };
        let target_slot = {
            let cguard = self.cache.lock().unwrap();
            if cguard.meta[global_eid].vram_slot != INVALID_SLOT {
                return Ok(Some(cguard.meta[global_eid].vram_slot as usize));
            }
            cguard
                .vram_slot_owners
                .iter()
                .position(|&o| o == INVALID_SLOT)
        };
        let Some(slot) = target_slot else {
            return Ok(None);
        };
        bank.upload_expert_slot(slot, &self.layers[layer_idx], expert_idx)?;
        let mut cguard = self.cache.lock().unwrap();
        cguard.vram_slot_owners[slot] = global_eid as u32;
        cguard.meta[global_eid].vram_slot = slot as u32;
        cguard.release_ram_slot_for_vram_promotion(global_eid);
        cguard.vram_promotions += 1;
        Ok(Some(slot))
    }

    pub fn stats(&self) -> MoeEngineStats {
        let c = self.cache.lock().unwrap();
        let resident_vram = c
            .vram_slot_owners
            .iter()
            .filter(|&&o| o != INVALID_SLOT)
            .count();
        MoeEngineStats {
            vram_hits: c.vram_hits,
            ram_hits: c.ram_hits,
            mmap_hits: c.mmap_hits,
            ssd_misses: c.ssd_misses,
            ram_evictions: c.ram_evictions,
            vram_promotions: c.vram_promotions,
            vram_evictions: c.vram_evictions,
            resident_ram_slots: c.ram_slots.len().saturating_sub(c.free_ram_slots.len()),
            max_ram_slots: c.max_ram_slots,
            resident_vram_slots: resident_vram,
            max_vram_slots: c.max_vram_slots,
        }
    }

    /// End-of-step hook (call after the last MoE layer of a forward pass):
    /// advances CRF decay clock and performs bounded non-blocking VRAM promotion of the hottest
    /// CPU-observed experts.
    pub fn end_step(&self, is_prefill: bool) {
        let t_promo = if self.stats_log_enabled {
            Some(std::time::Instant::now())
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        {
            if let Err(err) = self.run_periodic_vram_promotion(is_prefill) {
                tracing::warn!("MoE VRAM promotion failed: {err}");
            }
        }
        if let Err(err) = self.run_periodic_ram_r4_promotion(is_prefill) {
            tracing::warn!("MoE RAM R4 promotion failed: {err}");
        }
        if let Some(t0) = t_promo {
            self.prof_promo_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        let mut c = self.cache.lock().unwrap();
        let total_hits = c.vram_hits + c.ram_hits + c.mmap_hits + c.ssd_misses;
        let dv = c.vram_hits.saturating_sub(c.ema_prev_vram_hits);
        let dt = total_hits.saturating_sub(c.ema_prev_total_hits);
        c.ema_prev_vram_hits = c.vram_hits;
        c.ema_prev_total_hits = total_hits;
        c.step_clock += 1;
        if is_prefill {
            c.steps_since_prefill = 0;
        } else {
            c.steps_since_prefill = c.steps_since_prefill.saturating_add(1);
            if dt > 0 {
                let step_rate = dv as f32 / dt as f32;
                c.ema_vram_hit = if c.ema_vram_hit == 0.0 {
                    step_rate
                } else if step_rate < c.ema_vram_hit {
                    // Fast downward response on domain shifts (e.g. prose -> MASM assembly)
                    c.ema_vram_hit * 0.72 + step_rate * 0.28
                } else {
                    c.ema_vram_hit * 0.85 + step_rate * 0.15
                };
            }
        }
        c.step_cpu_candidates.clear();
        c.step_ram_demote_candidates.clear();

        if self.stats_log_enabled && (c.step_clock % 16 == 0 || is_prefill) {
            let win_total =
                (c.win_vram_hits + c.win_ram_hits + c.win_mmap_hits + c.win_ssd_misses).max(1)
                    as f64;
            let wv = c.win_vram_hits;
            let wr = c.win_ram_hits;
            let wm = c.win_mmap_hits;
            let ws = c.win_ssd_misses;
            c.win_vram_hits = 0;
            c.win_ram_hits = 0;
            c.win_mmap_hits = 0;
            c.win_ssd_misses = 0;
            let res_vram = c
                .vram_slot_owners
                .iter()
                .filter(|&&o| o != INVALID_SLOT)
                .count();
            let res_ram = c.ram_slots.len().saturating_sub(c.free_ram_slots.len());
            let steps_in_window = (self.prof_layers.swap(0, Ordering::Relaxed)
                / self.num_layers.max(1) as u64)
                .max(1) as f64;
            let d2h_ms =
                self.prof_d2h_us.swap(0, Ordering::Relaxed) as f64 / (1000.0 * steps_in_window);
            let ssd_ms =
                self.prof_ssd_us.swap(0, Ordering::Relaxed) as f64 / (1000.0 * steps_in_window);
            let cpu_ms =
                self.prof_cpu_us.swap(0, Ordering::Relaxed) as f64 / (1000.0 * steps_in_window);
            let gpul_ms = self.prof_gpu_launch_us.swap(0, Ordering::Relaxed) as f64
                / (1000.0 * steps_in_window);
            let promo_ms =
                self.prof_promo_us.swap(0, Ordering::Relaxed) as f64 / (1000.0 * steps_in_window);
            tracing::info!(
                "MoE step={} | win VRAM={:.1}% ({}/{}) R4={:.1}% ({}/{}) MMAP={:.1}% SSD={:.1}% | promos={} evict(V/R)={}/{} | per-tok(ms): d2h={:.2} gpu_launch={:.2} ssd={:.2} cpu={:.2} promo={:.2}",
                c.step_clock,
                100.0 * wv as f64 / win_total,
                res_vram,
                c.max_vram_slots,
                100.0 * wr as f64 / win_total,
                res_ram,
                c.max_ram_slots,
                100.0 * wm as f64 / win_total,
                100.0 * ws as f64 / win_total,
                c.vram_promotions,
                c.vram_evictions,
                c.ram_evictions,
                d2h_ms,
                gpul_ms,
                ssd_ms,
                cpu_ms,
                promo_ms,
            );
        }
    }

    #[cfg(feature = "cuda")]
    fn run_periodic_vram_promotion(&self, is_prefill: bool) -> Result<()> {
        // NEVER seed Tier-1 VRAM from prompt prefill! On 8K-64K OpenCode prompts, prefill routes
        // through JSON tool-schema / system-prompt experts that almost never fire during decode;
        // seeding VRAM at prefill end filled 100% of slots with cold prefill experts (0% benefit
        // to prefill since `end_step(true)` runs AFTER prefill, while stranding decode at 26-38%
        // VRAM hit!). Leaving slots free lets decode fill 100% of VRAM with true hot decode
        // experts in the first ~20 tokens (~0.5s) and keeps Turn 2+ hot cores untouched!
        if is_prefill {
            return Ok(());
        }
        let mut vguard = self.vram.lock().unwrap();
        let Some(bank) = vguard.as_mut() else {
            return Ok(());
        };

        // Select bounded batch of (global_eid, target_vram_slot, evicted_old_owner) under cache lock.
        let plan: Vec<(usize, usize, Option<usize>)> = {
            let c = self.cache.lock().unwrap();
            if c.max_vram_slots == 0 || c.step_cpu_candidates.is_empty() {
                return Ok(());
            }
            let step = c.step_clock;
            let tick = c.touch_tick;

            // Deduplicate & rank step candidates by decayed CRF descending.
            let mut cands = c.step_cpu_candidates.clone();
            cands.sort_unstable();
            cands.dedup();
            cands.retain(|&eid| c.meta[eid as usize].vram_slot == INVALID_SLOT);
            if cands.is_empty() {
                return Ok(());
            }
            cands.sort_unstable_by(|&a, &b| {
                let ca = c.meta[a as usize].decayed_crf(step);
                let cb = c.meta[b as usize].decayed_crf(step);
                cb.total_cmp(&ca)
            });

            // Count free VRAM slots.
            let mut free_slots: Vec<usize> = c
                .vram_slot_owners
                .iter()
                .enumerate()
                .filter_map(|(i, &o)| (o == INVALID_SLOT).then_some(i))
                .collect();

            let mut planned = Vec::new();
            if !free_slots.is_empty() {
                // Fast initial decode fill: populate up to 96 free VRAM slots per decode token
                // (~15 tokens = 0.35s to fill 1,450 slots with 100% pure decode experts).
                let fill_limit = if is_prefill { free_slots.len() } else { 96 };
                for &eid in cands.iter().take(fill_limit) {
                    if let Some(slot) = free_slots.pop() {
                        planned.push((eid as usize, slot, None));
                    } else {
                        break;
                    }
                }
            } else if !is_prefill {
                let (cadence, max_swaps, min_crf, dominance) =
                    vram_promo_policy(step, c.steps_since_prefill, c.ema_vram_hit);
                if step % cadence == 0 {
                    let mut used_victims: Vec<usize> = Vec::with_capacity(max_swaps);
                    for &eid in cands.iter().take(max_swaps) {
                        let cand_crf = c.meta[eid as usize].decayed_crf(step);
                        if cand_crf < min_crf {
                            break;
                        }
                        let mut best_slot: Option<usize> = None;
                        let mut best_score = -1.0f64;
                        let mut best_victim_crf = f32::MAX;
                        for (slot, &owner) in c.vram_slot_owners.iter().enumerate() {
                            if owner == INVALID_SLOT || used_victims.contains(&slot) {
                                continue;
                            }
                            let om = &c.meta[owner as usize];
                            if om.pin_count > 0 {
                                continue;
                            }
                            let victim_crf = om.decayed_crf(step);
                            let score = om.class_lru_eviction_score(step, tick);
                            if score > best_score {
                                best_score = score;
                                best_slot = Some(slot);
                                best_victim_crf = victim_crf;
                            }
                        }
                        if let Some(slot) = best_slot {
                            if cand_crf > best_victim_crf * dominance {
                                let old_owner = c.vram_slot_owners[slot] as usize;
                                used_victims.push(slot);
                                planned.push((eid as usize, slot, Some(old_owner)));
                            } else {
                                break;
                            }
                        }
                    }
                }
            }
            planned
        };

        if plan.is_empty() {
            return Ok(());
        }

        // Perform DMA uploads cleanly outside the cache lock.
        // Invalidate `old_owner` BEFORE overwriting the VRAM slot so an I/O or DMA error can never
        // leave `old_owner` pointing to half-overwritten weights (Bug #9 fix).
        for (global_eid, slot, old_owner) in plan {
            if let Some(prev) = old_owner {
                let mut c = self.cache.lock().unwrap();
                if c.meta[prev].vram_slot == slot as u32 {
                    c.meta[prev].vram_slot = INVALID_SLOT;
                    c.vram_slot_owners[slot] = INVALID_SLOT;
                    c.vram_evictions += 1;
                    // Demotion handoff: evicted hot VRAM victims stay eligible for Tier-2 RAM R4!
                    if c.max_ram_slots > 0 && c.meta[prev].ram_slot == INVALID_SLOT {
                        c.step_ram_demote_candidates.push(prev as u32);
                    }
                }
            }
            let layer_idx = global_eid / self.num_experts;
            let expert_idx = global_eid % self.num_experts;
            if let Err(err) = bank.upload_expert_slot(slot, &self.layers[layer_idx], expert_idx) {
                tracing::warn!(
                    "MoE VRAM promotion upload failed for expert {global_eid} (slot {slot}): {err}"
                );
                let mut c = self.cache.lock().unwrap();
                c.vram_slot_owners[slot] = INVALID_SLOT;
                return Err(err);
            }

            let mut c = self.cache.lock().unwrap();
            c.vram_slot_owners[slot] = global_eid as u32;
            c.meta[global_eid].vram_slot = slot as u32;
            c.release_ram_slot_for_vram_promotion(global_eid);
            c.vram_promotions += 1;
        }
        Ok(())
    }

    /// Smart CRF-only Tier-2 RAM R4 promotion (runs AFTER VRAM promotion).
    /// Only pins truly recurring experts (`decayed_crf >= 4.0` decode / `6.0` prefill) or hot
    /// VRAM-eviction victims (`>= 3.0`), respecting live OS commit floor (`6 GiB`), so cold
    /// one-shot experts NEVER pollute R4 slots or displace Windows Standby File Cache.
    fn run_periodic_ram_r4_promotion(&self, is_prefill: bool) -> Result<()> {
        let has_mmap = self
            .layers
            .first()
            .is_some_and(|l| matches!(l.gate, ExpertBacking::Mmap { .. }));
        if !has_mmap {
            return Ok(());
        }

        let plan: Vec<(usize, usize, SyncMutPtr)> = {
            let mut c = self.cache.lock().unwrap();
            if c.max_ram_slots == 0 {
                return Ok(());
            }
            // Wait until Tier-1 VRAM has finished its initial warmup fill before spending RAM R4.
            if c.max_vram_slots > 0
                && c.vram_slot_owners.iter().any(|&o| o == INVALID_SLOT)
            {
                return Ok(());
            }
            let step = c.step_clock;
            let can_grow_new = win_mem::available_commit_bytes() >= HOT_RAM_COMMIT_FLOOR_BYTES;
            let filling_r4 = !c.free_ram_slots.is_empty()
                || (can_grow_new && c.ram_slots.len() < c.max_ram_slots);
            // Fast parallel 7-core locked R4 RAM fill while slots are free (`<= 7` already-hot-in-RAM
            // missed experts per step, repacked in parallel across all 7 Zen 3 cores in ~0.35 ms
            // overlapped with GPU `lm_head`!), eliminating Windows Standby NVMe page-fault spikes!
            let r4_cadence = if filling_r4 { 1u64 } else { 12u64 };
            if !is_prefill && step % r4_cadence != 0 {
                return Ok(());
            }

            let min_crf = if is_prefill {
                6.0f32
            } else if filling_r4 {
                1.0f32
            } else {
                4.5f32
            };
            let demote_min_crf = if filling_r4 { 1.0f32 } else { 2.5f32 };
            let swap_ratio = if is_prefill { 2.0f32 } else { 1.8f32 };
            let max_promos = if is_prefill {
                4usize
            } else if filling_r4 {
                self.pool.num_threads().min(7).max(2)
            } else {
                1usize
            };

            let mut cands: Vec<(u32, f32)> = Vec::new();
            for &eid in &c.step_ram_demote_candidates {
                let m = &c.meta[eid as usize];
                if m.vram_slot == INVALID_SLOT && m.ram_slot == INVALID_SLOT {
                    let crf = m.decayed_crf(step);
                    if crf >= demote_min_crf {
                        cands.push((eid, crf));
                    }
                }
            }
            for &eid in &c.step_cpu_candidates {
                let m = &c.meta[eid as usize];
                if m.vram_slot == INVALID_SLOT && m.ram_slot == INVALID_SLOT {
                    let crf = m.decayed_crf(step);
                    if crf >= min_crf {
                        cands.push((eid, crf));
                    }
                }
            }
            if cands.is_empty() {
                return Ok(());
            }
            cands.sort_unstable_by_key(|&(eid, _)| eid);
            cands.dedup_by_key(|&mut (eid, _)| eid);
            cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

            let tick = c.touch_tick;
            let mut planned: Vec<(usize, usize, SyncMutPtr)> = Vec::with_capacity(max_promos);

            for (eid_u32, cand_crf) in cands.into_iter().take(max_promos) {
                let global_eid = eid_u32 as usize;
                // 1. Reserve a free/recycled or fresh slot WITHOUT publishing `meta.ram_slot` yet
                //    so an I/O failure never leaves a corrupted/zeroed slab published (Bug #5 fix).
                if !c.free_ram_slots.is_empty()
                    || (can_grow_new && c.ram_slots.len() < c.max_ram_slots)
                {
                    if let Some((slot_idx, mut_ptr)) =
                        c.try_reserve_ram_slot_for_promo(self.total_r4_blocks)
                    {
                        planned.push((global_eid, slot_idx, SyncMutPtr(mut_ptr)));
                        continue;
                    }
                }
                // 2. Pool full: evict coldest ClassLRU victim only once pool is meaningfully sized
                // (prevents thrashing a tiny sub-128-slot pool when OS standby RAM temporarily dips).
                if c.ram_slots.len() < c.max_ram_slots.min(128) {
                    continue;
                }
                let mut best_slot: Option<usize> = None;
                let mut best_score = -1.0f64;
                let mut best_victim_crf = f32::MAX;
                for (slot_idx, entry) in c.ram_slots.iter().enumerate() {
                    if entry.owner_global_eid == INVALID_SLOT {
                        continue;
                    }
                    let owner = entry.owner_global_eid as usize;
                    let om = &c.meta[owner];
                    if om.pin_count > 0 {
                        continue;
                    }
                    let score = om.class_lru_eviction_score(step, tick);
                    if score > best_score {
                        best_score = score;
                        best_slot = Some(slot_idx);
                        best_victim_crf = om.decayed_crf(step);
                    }
                }
                if let Some(slot_idx) = best_slot {
                    if cand_crf > best_victim_crf * swap_ratio {
                        let old_owner = c.ram_slots[slot_idx].owner_global_eid as usize;
                        c.meta[old_owner].ram_slot = INVALID_SLOT;
                        c.ram_evictions += 1;
                        // Keep slot reserved (`INVALID_SLOT` and NOT in `free_ram_slots`) until
                        // `load_and_repack_expert` completes cleanly outside the lock.
                        c.ram_slots[slot_idx].owner_global_eid = INVALID_SLOT;
                        let mut_ptr = c.ram_slots[slot_idx].slab.as_mut_ptr();
                        planned.push((global_eid, slot_idx, SyncMutPtr(mut_ptr)));
                    }
                }
            }
            planned
        };

        if plan.is_empty() {
            return Ok(());
        }
        let n_plan = plan.len();
        let mut results: Vec<Result<()>> = (0..n_plan).map(|_| Ok(())).collect();
        if n_plan == 1 {
            let (global_eid, _, ref dst_ptr) = plan[0];
            let layer_idx = global_eid / self.num_experts;
            let expert_idx = global_eid % self.num_experts;
            results[0] = load_and_repack_expert(
                &self.layers[layer_idx],
                expert_idx,
                self.hidden,
                self.inter,
                self.gate_bytes,
                self.down_bytes,
                self.gate_r4_blocks,
                self.down_r4_blocks,
                dst_ptr.0,
            );
        } else {
            // Parallel repack across all physical Zen 3 cores (7 experts in ~0.35 ms total!).
            let res_addr = results.as_mut_ptr() as usize;
            let plan_ref = &plan;
            let layers_ref = &self.layers;
            let num_experts = self.num_experts;
            let hidden = self.hidden;
            let inter = self.inter;
            let gate_bytes = self.gate_bytes;
            let down_bytes = self.down_bytes;
            let gate_r4 = self.gate_r4_blocks;
            let down_r4 = self.down_r4_blocks;
            self.pool.execute(n_plan, |tid, n_act| {
                let mut i = tid;
                while i < n_plan {
                    let (global_eid, _, ref dst_ptr) = plan_ref[i];
                    let layer_idx = global_eid / num_experts;
                    let expert_idx = global_eid % num_experts;
                    let r = load_and_repack_expert(
                        &layers_ref[layer_idx],
                        expert_idx,
                        hidden,
                        inter,
                        gate_bytes,
                        down_bytes,
                        gate_r4,
                        down_r4,
                        dst_ptr.0,
                    );
                    unsafe {
                        *(res_addr as *mut Result<()>).add(i) = r;
                    }
                    i += n_act;
                }
            });
        }

        let mut first_err: Option<candle_core::Error> = None;
        {
            let mut c = self.cache.lock().unwrap();
            for ((global_eid, slot_idx, _), res) in plan.into_iter().zip(results.into_iter()) {
                match res {
                    Ok(()) => {
                        if c.meta[global_eid].vram_slot == INVALID_SLOT
                            && c.meta[global_eid].ram_slot == INVALID_SLOT
                        {
                            c.ram_slots[slot_idx].owner_global_eid = global_eid as u32;
                            c.meta[global_eid].ram_slot = slot_idx as u32;
                        } else {
                            c.ram_slots[slot_idx].owner_global_eid = INVALID_SLOT;
                            c.free_ram_slots.push(slot_idx as u32);
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            "MoE RAM R4 promotion repack failed for expert {global_eid} (slot {slot_idx}): {err}"
                        );
                        c.ram_slots[slot_idx].owner_global_eid = INVALID_SLOT;
                        c.free_ram_slots.push(slot_idx as u32);
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // CPU Compute: Decode (batch == 1, zero-alloc stack path, R4 + RawMmap)
    // ------------------------------------------------------------------------

    fn compute_cpu_decode(
        &self,
        x_f32: &[f32],
        cpu_refs: &[CpuExpertRef],
        cpu_weights: &[f32],
        out_f32: &mut [f32],
    ) {
        let k_cpu = cpu_refs.len();
        if k_cpu == 0 {
            out_f32.fill(0.0);
            return;
        }
        debug_assert_eq!(x_f32.len(), self.hidden);
        debug_assert_eq!(out_f32.len(), self.hidden);

        // Step 1: quantize x once into 32-byte aligned Q8_K super-blocks (stack fast path).
        let mut x_q8k_stack = [BlockQ8K::default(); 16];
        let mut x_q8k_heap;
        let x_q8k: &mut [BlockQ8K] = if self.nb_hidden <= 16 {
            &mut x_q8k_stack[..self.nb_hidden]
        } else {
            x_q8k_heap = vec![BlockQ8K::default(); self.nb_hidden];
            &mut x_q8k_heap
        };
        quantize_row_q8_k(x_f32, x_q8k);
        let x_q8k: &[BlockQ8K] = x_q8k;

        // Step 2: Phase 1 — Fused Gate + Up + SiLU across SpinPool (zero heap alloc for <= 8x512).
        // Uses two clean SpinPool dispatches (no intra-pool spin-barriers) so SMT threads (> 8 cores)
        // never suffer Windows lock-holder preemption convoy!
        let inter_quads = self.inter / 4;
        let total_p1_quads = k_cpu * inter_quads;
        let inter_elems = k_cpu * self.inter;
        let mut inter_stack = [0.0f32; 8 * 512];
        let mut inter_heap;
        let inter_buf: &mut [f32] = if inter_elems <= inter_stack.len() {
            &mut inter_stack[..inter_elems]
        } else {
            inter_heap = vec![0.0f32; inter_elems];
            &mut inter_heap
        };
        let inter_base = SyncF32MutPtr(inter_buf.as_mut_ptr());
        let gate_r4 = self.gate_r4_blocks;
        let nb_hidden = self.nb_hidden;
        let gate_row_bytes = nb_hidden * Q6K_BLOCK_BYTES;
        let inter = self.inter;

        self.pool.execute(total_p1_quads, |tid, n_threads| {
            let q_start = (tid * total_p1_quads) / n_threads;
            let q_end = ((tid + 1) * total_p1_quads) / n_threads;
            if q_start >= q_end {
                return;
            }
            let mut g_tmp = [0.0f32; 512];
            let mut u_tmp = [0.0f32; 512];

            let mut cur = q_start;
            while cur < q_end {
                let e = cur / inter_quads;
                let iq_start = cur % inter_quads;
                let iq_end = (q_end - e * inter_quads).min(inter_quads);
                let chunk_quads = iq_end - iq_start;

                let mut off_q = 0usize;
                while off_q < chunk_quads {
                    let take_q = (chunk_quads - off_q).min(128);
                    let take_r = take_q * 4;
                    let row0 = (iq_start + off_q) * 4;
                    match cpu_refs[e] {
                        CpuExpertRef::R4(base) => {
                            let g_sub = unsafe {
                                std::slice::from_raw_parts(
                                    base.add((iq_start + off_q) * nb_hidden),
                                    take_q * nb_hidden,
                                )
                            };
                            let u_sub = unsafe {
                                std::slice::from_raw_parts(
                                    base.add(gate_r4 + (iq_start + off_q) * nb_hidden),
                                    take_q * nb_hidden,
                                )
                            };
                            gemv_q6k_r4_q8k(nb_hidden, g_sub, x_q8k, &mut g_tmp[..take_r]);
                            gemv_q6k_r4_q8k(nb_hidden, u_sub, x_q8k, &mut u_tmp[..take_r]);
                        }
                        CpuExpertRef::RawMmap { gate, up, .. } => {
                            let g_bytes = unsafe {
                                std::slice::from_raw_parts(
                                    gate.add(row0 * gate_row_bytes),
                                    take_r * gate_row_bytes,
                                )
                            };
                            let u_bytes = unsafe {
                                std::slice::from_raw_parts(
                                    up.add(row0 * gate_row_bytes),
                                    take_r * gate_row_bytes,
                                )
                            };
                            gemv_q6k_raw_q8k(nb_hidden, g_bytes, x_q8k, &mut g_tmp[..take_r]);
                            gemv_q6k_raw_q8k(nb_hidden, u_bytes, x_q8k, &mut u_tmp[..take_r]);
                        }
                    }
                    let dst_off = e * inter + row0;
                    let dst_slice = unsafe {
                        std::slice::from_raw_parts_mut(inter_base.ptr().add(dst_off), take_r)
                    };
                    silu_mul_slice(&g_tmp[..take_r], &u_tmp[..take_r], dst_slice);
                    off_q += take_q;
                }
                cur = e * inter_quads + iq_end;
            }
        });

        // Step 3: Quantize intermediate `[k_cpu, inter]` -> Q8_K (stack fast path, fits in L1!).
        let inter_q8_len = k_cpu * self.nb_inter;
        let mut inter_q8_stack = [BlockQ8K::default(); 8 * 4];
        let mut inter_q8_heap;
        let inter_q8k: &mut [BlockQ8K] = if inter_q8_len <= inter_q8_stack.len() {
            &mut inter_q8_stack[..inter_q8_len]
        } else {
            inter_q8_heap = vec![BlockQ8K::default(); inter_q8_len];
            &mut inter_q8_heap
        };
        for e in 0..k_cpu {
            quantize_row_q8_k(
                &inter_buf[e * self.inter..(e + 1) * self.inter],
                &mut inter_q8k[e * self.nb_inter..(e + 1) * self.nb_inter],
            );
        }
        let inter_q8k: &[BlockQ8K] = inter_q8k;

        // Step 4: Phase 2 — Fused Down + Weighted Accumulate across SpinPool.
        let hidden_quads = self.hidden / 4;
        let out_base = SyncF32MutPtr(out_f32.as_mut_ptr());
        let down_off_blocks = self.gate_r4_blocks * 2;
        let nb_inter = self.nb_inter;
        let down_row_bytes = nb_inter * Q6K_BLOCK_BYTES;

        self.pool.execute(hidden_quads, |tid, n_threads| {
            let hq_start = (tid * hidden_quads) / n_threads;
            let hq_end = ((tid + 1) * hidden_quads) / n_threads;
            if hq_start >= hq_end {
                return;
            }
            let n_quads = hq_end - hq_start;
            let n_rows = n_quads * 4;
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(out_base.ptr().add(hq_start * 4), n_rows) };
            out_slice.fill(0.0);

            let mut tmp = [0.0f32; 512];
            for e in 0..k_cpu {
                let w = cpu_weights[e];
                let iq = &inter_q8k[e * nb_inter..(e + 1) * nb_inter];

                let mut off_q = 0usize;
                while off_q < n_quads {
                    let take_q = (n_quads - off_q).min(128);
                    let take_r = take_q * 4;
                    let row0 = (hq_start + off_q) * 4;
                    match cpu_refs[e] {
                        CpuExpertRef::R4(base) => {
                            let w_sub = unsafe {
                                std::slice::from_raw_parts(
                                    base.add(down_off_blocks + (hq_start + off_q) * nb_inter),
                                    take_q * nb_inter,
                                )
                            };
                            gemv_q6k_r4_q8k(nb_inter, w_sub, iq, &mut tmp[..take_r]);
                        }
                        CpuExpertRef::RawMmap { down, .. } => {
                            let d_bytes = unsafe {
                                std::slice::from_raw_parts(
                                    down.add(row0 * down_row_bytes),
                                    take_r * down_row_bytes,
                                )
                            };
                            gemv_q6k_raw_q8k(nb_inter, d_bytes, iq, &mut tmp[..take_r]);
                        }
                    }
                    let dst = &mut out_slice[off_q * 4..off_q * 4 + take_r];
                    for i in 0..take_r {
                        dst[i] = tmp[i].mul_add(w, dst[i]);
                    }
                    off_q += take_q;
                }
            }
        });
    }

    // ------------------------------------------------------------------------
    // CPU Compute: Prefill (batch > 1, multi-token GEMM on R4 and RawMmap)
    // ------------------------------------------------------------------------

    /// Row-striped, lock-free 7-core verify MoE path for small batches (`batch <= MAX_VERIFY_BATCH`,
    /// e.g. MTP speculative verify `batch=2..=8`).
    ///
    /// Unlike `compute_cpu_prefill` (which hands 1 whole expert per worker and leaves 2–6 of 7
    /// physical cores idle on wave 2 when `buckets.len() = 8..12`), this splits:
    /// - Phase 1 (Gate+Up+SiLU+Q8K): `nb_inter` (= 2) chunks of `QK_K=256` rows per bucket ->
    ///   `2 * buckets.len()` LPT-ordered L1-resident tasks (~95% 7-core utilization, 0 locks).
    /// - Phase 2 (Down+Accumulate): `n_threads` (= 7) exact 4-row-aligned disjoint output stripes
    ///   of `hidden=2048` across all buckets, writing directly into `out_f32` (100% 7-core
    ///   utilization, 0 mutexes, 0 atomics, 0 heap allocs!).
    fn compute_cpu_verify(
        &self,
        x_f32: &[f32],
        batch: usize,
        buckets: &[(CpuExpertRef, Vec<(usize, f32)>)],
        out_f32: &mut [f32],
    ) {
        if buckets.is_empty() {
            out_f32.fill(0.0);
            return;
        }
        if self.inter % QK_K != 0 || self.hidden % 4 != 0 || buckets.len() > 256 {
            self.compute_cpu_prefill(x_f32, batch, buckets, out_f32);
            return;
        }

        #[derive(Default)]
        struct VerifyThreadScratch {
            y_ptrs: Vec<*const BlockQ8K>,
            gate_buf: Vec<f32>,
            up_buf: Vec<f32>,
            mid_buf: Vec<f32>,
            gate_ptrs: Vec<*mut f32>,
            up_ptrs: Vec<*mut f32>,
            inter_ptrs: Vec<*const BlockQ8K>,
            down_buf: Vec<f32>,
            down_ptrs: Vec<*mut f32>,
        }
        thread_local! {
            static VERIFY_XQ8K: RefCell<Vec<BlockQ8K>> = const { RefCell::new(Vec::new()) };
            static VERIFY_INTER_Q8K: RefCell<Vec<BlockQ8K>> = const { RefCell::new(Vec::new()) };
            static VERIFY_THREAD_SCRATCH: RefCell<VerifyThreadScratch> = RefCell::new(VerifyThreadScratch::default());
        }

        let hidden = self.hidden;
        let nb_hidden = self.nb_hidden;
        let gate_r4 = self.gate_r4_blocks;
        let nb_inter = self.nb_inter;
        let gate_row_bytes = nb_hidden * Q6K_BLOCK_BYTES;
        let down_row_bytes = nb_inter * Q6K_BLOCK_BYTES;
        let out_base = SyncF32MutPtr(out_f32.as_mut_ptr());

        // Precompute flat assignment offsets per bucket + LPT ordering (largest `m` first).
        let n_buckets = buckets.len();
        let mut b_assign_off = [0usize; 256];
        let mut order = [0usize; 256];
        let mut total_assigns = 0usize;
        for b in 0..n_buckets {
            b_assign_off[b] = total_assigns;
            total_assigns += buckets[b].1.len();
            order[b] = b;
        }
        if n_buckets > 1 {
            order[..n_buckets]
                .sort_unstable_by(|&a, &b| buckets[b].1.len().cmp(&buckets[a].1.len()));
        }
        let b_assign_off_ref = &b_assign_off[..n_buckets];
        let order_ref = &order[..n_buckets];

        VERIFY_XQ8K.with(|xq_cell| {
            VERIFY_INTER_Q8K.with(|iq_cell| {
                let mut x_q8k_all = xq_cell.borrow_mut();
                let need_q8 = batch * nb_hidden;
                if x_q8k_all.len() < need_q8 {
                    x_q8k_all.resize(need_q8, BlockQ8K::default());
                }
                for t in 0..batch {
                    quantize_row_q8_k(
                        &x_f32[t * hidden..(t + 1) * hidden],
                        &mut x_q8k_all[t * nb_hidden..(t + 1) * nb_hidden],
                    );
                }

                let mut inter_q8k_slab = iq_cell.borrow_mut();
                let need_inter = total_assigns * nb_inter;
                if inter_q8k_slab.len() < need_inter {
                    inter_q8k_slab.resize(need_inter, BlockQ8K::default());
                }

                let x_q8k_const_ptr = x_q8k_all.as_ptr() as usize;
                let inter_q8k_mut_ptr = inter_q8k_slab.as_mut_ptr() as usize;

                // Phase 1: Fine-grained 256-row chunks for Gate + Up + SiLU + Q8K quantization.
                let total_p1 = n_buckets * nb_inter;
                let p1_cursor = AtomicUsize::new(0);
                self.pool.execute(total_p1, |_tid, _n_act| {
                    VERIFY_THREAD_SCRATCH.with(|s_cell| {
                        let sc = &mut *s_cell.borrow_mut();
                        let x_q8k_base = x_q8k_const_ptr as *const BlockQ8K;
                        let inter_slab_base = inter_q8k_mut_ptr as *mut BlockQ8K;
                        loop {
                            let task_i = p1_cursor.fetch_add(1, Ordering::Relaxed);
                            if task_i >= total_p1 {
                                break;
                            }
                            let b_idx = order_ref[task_i / nb_inter];
                            let h = task_i % nb_inter;
                            let (exp_ref, ref assigns) = buckets[b_idx];
                            let m = assigns.len();
                            if m == 0 {
                                continue;
                            }

                            sc.y_ptrs.clear();
                            for &(tok, _) in assigns {
                                sc.y_ptrs.push(unsafe { x_q8k_base.add(tok * nb_hidden) });
                            }
                            let m_chunk = m * QK_K;
                            if sc.gate_buf.len() < m_chunk {
                                sc.gate_buf.resize(m_chunk, 0.0);
                                sc.up_buf.resize(m_chunk, 0.0);
                                sc.mid_buf.resize(m_chunk, 0.0);
                            }
                            sc.gate_ptrs.clear();
                            sc.up_ptrs.clear();
                            let g_ptr = sc.gate_buf.as_mut_ptr();
                            let u_ptr = sc.up_buf.as_mut_ptr();
                            for i in 0..m {
                                sc.gate_ptrs.push(unsafe { g_ptr.add(i * QK_K) });
                                sc.up_ptrs.push(unsafe { u_ptr.add(i * QK_K) });
                            }

                            match exp_ref {
                                CpuExpertRef::R4(base) => {
                                    let r4_chunk = (QK_K / 4) * nb_hidden;
                                    let r4_off = h * r4_chunk;
                                    let gate_w = unsafe {
                                        std::slice::from_raw_parts(base.add(r4_off), r4_chunk)
                                    };
                                    let up_w = unsafe {
                                        std::slice::from_raw_parts(
                                            base.add(gate_r4 + r4_off),
                                            r4_chunk,
                                        )
                                    };
                                    gemm_q6k_r4_q8k_batch(
                                        nb_hidden,
                                        gate_w,
                                        &sc.y_ptrs,
                                        &mut sc.gate_ptrs,
                                        QK_K,
                                    );
                                    gemm_q6k_r4_q8k_batch(
                                        nb_hidden,
                                        up_w,
                                        &sc.y_ptrs,
                                        &mut sc.up_ptrs,
                                        QK_K,
                                    );
                                }
                                CpuExpertRef::RawMmap { gate, up, .. } => {
                                    let byte_chunk = QK_K * gate_row_bytes;
                                    let byte_off = h * byte_chunk;
                                    let g_bytes = unsafe {
                                        std::slice::from_raw_parts(gate.add(byte_off), byte_chunk)
                                    };
                                    let u_bytes = unsafe {
                                        std::slice::from_raw_parts(up.add(byte_off), byte_chunk)
                                    };
                                    gemm_q6k_raw_q8k_batch(
                                        nb_hidden,
                                        g_bytes,
                                        &sc.y_ptrs,
                                        &mut sc.gate_ptrs,
                                        QK_K,
                                    );
                                    gemm_q6k_raw_q8k_batch(
                                        nb_hidden,
                                        u_bytes,
                                        &sc.y_ptrs,
                                        &mut sc.up_ptrs,
                                        QK_K,
                                    );
                                }
                            }
                            silu_mul_slice(
                                &sc.gate_buf[..m_chunk],
                                &sc.up_buf[..m_chunk],
                                &mut sc.mid_buf[..m_chunk],
                            );
                            let b_off = b_assign_off_ref[b_idx];
                            for i in 0..m {
                                let dst_blk = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        inter_slab_base.add((b_off + i) * nb_inter + h),
                                        1,
                                    )
                                };
                                quantize_row_q8_k(
                                    &sc.mid_buf[i * QK_K..(i + 1) * QK_K],
                                    dst_blk,
                                );
                            }
                        }
                    });
                });

                // Phase 2: Exact 4-row-aligned disjoint output-row stripes across all 7 cores!
                // Zero locks, zero atomics, zero tail stragglers!
                let r4_groups = hidden / 4;
                let n_workers = self.pool.num_threads().min(r4_groups).max(1);
                let inter_q8k_const_ptr = inter_q8k_slab.as_ptr() as usize;
                self.pool.execute(n_workers, |tid, n_act| {
                    let g_start = (tid * r4_groups) / n_act;
                    let g_end = ((tid + 1) * r4_groups) / n_act;
                    if g_start >= g_end {
                        return;
                    }
                    let r_start = g_start * 4;
                    let r_end = g_end * 4;
                    let n_rows = r_end - r_start;

                    // Zero ONLY our disjoint stripe in `out_f32` (saves a full serial memset!).
                    for t in 0..batch {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                out_base.ptr().add(t * hidden + r_start),
                                n_rows,
                            )
                        };
                        dst.fill(0.0);
                    }

                    VERIFY_THREAD_SCRATCH.with(|s_cell| {
                        let sc = &mut *s_cell.borrow_mut();
                        let inter_slab_base = inter_q8k_const_ptr as *const BlockQ8K;
                        for (b_idx, &(exp_ref, ref assigns)) in buckets.iter().enumerate() {
                            let m = assigns.len();
                            if m == 0 {
                                continue;
                            }
                            let b_off = b_assign_off_ref[b_idx];
                            sc.inter_ptrs.clear();
                            for i in 0..m {
                                sc.inter_ptrs.push(unsafe {
                                    inter_slab_base.add((b_off + i) * nb_inter)
                                });
                            }
                            let m_rows = m * n_rows;
                            if sc.down_buf.len() < m_rows {
                                sc.down_buf.resize(m_rows, 0.0);
                            }
                            sc.down_ptrs.clear();
                            let d_ptr = sc.down_buf.as_mut_ptr();
                            for i in 0..m {
                                sc.down_ptrs.push(unsafe { d_ptr.add(i * n_rows) });
                            }

                            match exp_ref {
                                CpuExpertRef::R4(base) => {
                                    let down_w = unsafe {
                                        std::slice::from_raw_parts(
                                            base.add(gate_r4 * 2 + g_start * nb_inter),
                                            (g_end - g_start) * nb_inter,
                                        )
                                    };
                                    gemm_q6k_r4_q8k_batch(
                                        nb_inter,
                                        down_w,
                                        &sc.inter_ptrs,
                                        &mut sc.down_ptrs,
                                        n_rows,
                                    );
                                }
                                CpuExpertRef::RawMmap { down, .. } => {
                                    let d_bytes = unsafe {
                                        std::slice::from_raw_parts(
                                            down.add(r_start * down_row_bytes),
                                            n_rows * down_row_bytes,
                                        )
                                    };
                                    gemm_q6k_raw_q8k_batch(
                                        nb_inter,
                                        d_bytes,
                                        &sc.inter_ptrs,
                                        &mut sc.down_ptrs,
                                        n_rows,
                                    );
                                }
                            }

                            for (i, &(tok, w)) in assigns.iter().enumerate() {
                                let src = &sc.down_buf[i * n_rows..(i + 1) * n_rows];
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        out_base.ptr().add(tok * hidden + r_start),
                                        n_rows,
                                    )
                                };
                                for r in 0..n_rows {
                                    dst[r] = src[r].mul_add(w, dst[r]);
                                }
                            }
                        }
                    });
                });
            });
        });
    }

    fn compute_cpu_prefill(
        &self,
        x_f32: &[f32],
        batch: usize,
        buckets: &[(CpuExpertRef, Vec<(usize, f32)>)],
        out_f32: &mut [f32],
    ) {
        #[derive(Default)]
        struct PrefillThreadScratch {
            y_ptrs: Vec<*const BlockQ8K>,
            gate_buf: Vec<f32>,
            up_buf: Vec<f32>,
            mid_buf: Vec<f32>,
            gate_ptrs: Vec<*mut f32>,
            up_ptrs: Vec<*mut f32>,
            inter_q8k: Vec<BlockQ8K>,
            inter_ptrs: Vec<*const BlockQ8K>,
            down_buf: Vec<f32>,
            down_ptrs: Vec<*mut f32>,
        }
        thread_local! {
            static PREFILL_XQ8K: RefCell<Vec<BlockQ8K>> = const { RefCell::new(Vec::new()) };
            static PREFILL_THREAD_SCRATCH: RefCell<PrefillThreadScratch> = RefCell::new(PrefillThreadScratch::default());
        }

        out_f32.fill(0.0);
        if buckets.is_empty() {
            return;
        }
        debug_assert_eq!(x_f32.len(), batch * self.hidden);
        debug_assert_eq!(out_f32.len(), batch * self.hidden);

        let hidden = self.hidden;
        let nb_hidden = self.nb_hidden;
        let gate_r4 = self.gate_r4_blocks;
        let down_r4 = self.down_r4_blocks;
        let gate_bytes = self.gate_bytes;
        let down_bytes = self.down_bytes;
        let inter = self.inter;
        let nb_inter = self.nb_inter;
        let stripes = &self.prefill_stripes;
        let out_base = SyncF32MutPtr(out_f32.as_mut_ptr());

        PREFILL_XQ8K.with(|xq_cell| {
            let mut x_q8k_all = xq_cell.borrow_mut();
            let need_q8 = batch * nb_hidden;
            if x_q8k_all.len() < need_q8 {
                x_q8k_all.resize(need_q8, BlockQ8K::default());
            }
            let x_q8k_ptr = x_q8k_all.as_mut_ptr() as usize;

            // Step 1: Parallel quantize all `batch` input rows to Q8_K once (0 heap allocs after warmup).
            if batch >= 4 {
                self.pool.execute(batch, |tid, n_threads| {
                    let t_start = (tid * batch) / n_threads;
                    let t_end = ((tid + 1) * batch) / n_threads;
                    for t in t_start..t_end {
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (x_q8k_ptr as *mut BlockQ8K).add(t * nb_hidden),
                                nb_hidden,
                            )
                        };
                        quantize_row_q8_k(&x_f32[t * hidden..(t + 1) * hidden], dst);
                    }
                });
            } else {
                for t in 0..batch {
                    quantize_row_q8_k(
                        &x_f32[t * hidden..(t + 1) * hidden],
                        &mut x_q8k_all[t * nb_hidden..(t + 1) * nb_hidden],
                    );
                }
            }

            // Step 2: Longest-Processing-Time (LPT) work-stealing across active experts
            // (R4 NY=8/4/2/1 + Zen 3 inline-ASM RawMmap NY=4/2/1) using persistent TLS scratch.
            // Dispatching multi-token buckets first prevents tail-latency stalls on verify batches!
            let mut order_stack = [0usize; 256];
            let mut order_heap = if buckets.len() > 256 {
                Vec::with_capacity(buckets.len())
            } else {
                Vec::new()
            };
            let order: &mut [usize] = if buckets.len() <= 256 {
                for i in 0..buckets.len() {
                    order_stack[i] = i;
                }
                &mut order_stack[..buckets.len()]
            } else {
                order_heap.extend(0..buckets.len());
                &mut order_heap
            };
            if buckets.len() > 1 {
                order.sort_unstable_by(|&a, &b| buckets[b].1.len().cmp(&buckets[a].1.len()));
            }
            let order_ref: &[usize] = order;

            let cursor = AtomicUsize::new(0);
            let x_q8k_const_ptr = x_q8k_all.as_ptr() as usize;

            self.pool.execute(buckets.len(), |_tid, _n_threads| {
                PREFILL_THREAD_SCRATCH.with(|s_cell| {
                    let sc = &mut *s_cell.borrow_mut();
                    let x_q8k_base = x_q8k_const_ptr as *const BlockQ8K;

                    loop {
                        let slot_i = cursor.fetch_add(1, Ordering::Relaxed);
                        if slot_i >= order_ref.len() {
                            break;
                        }
                        let b_idx = order_ref[slot_i];
                        let (exp_ref, ref assignments) = buckets[b_idx];
                        let m = assignments.len();
                        if m == 0 {
                            continue;
                        }

                        sc.y_ptrs.clear();
                        for &(tok, _) in assignments {
                            sc.y_ptrs.push(unsafe { x_q8k_base.add(tok * nb_hidden) });
                        }

                        let m_inter = m * inter;
                        if sc.gate_buf.len() < m_inter {
                            sc.gate_buf.resize(m_inter, 0.0);
                            sc.up_buf.resize(m_inter, 0.0);
                            sc.mid_buf.resize(m_inter, 0.0);
                        }
                        sc.gate_ptrs.clear();
                        sc.up_ptrs.clear();
                        let g_ptr = sc.gate_buf.as_mut_ptr();
                        let u_ptr = sc.up_buf.as_mut_ptr();
                        for i in 0..m {
                            sc.gate_ptrs.push(unsafe { g_ptr.add(i * inter) });
                            sc.up_ptrs.push(unsafe { u_ptr.add(i * inter) });
                        }

                        match exp_ref {
                            CpuExpertRef::R4(base) => {
                                let gate_w = unsafe { std::slice::from_raw_parts(base, gate_r4) };
                                let up_w = unsafe {
                                    std::slice::from_raw_parts(base.add(gate_r4), gate_r4)
                                };
                                gemm_q6k_r4_q8k_batch(
                                    nb_hidden,
                                    gate_w,
                                    &sc.y_ptrs,
                                    &mut sc.gate_ptrs,
                                    inter,
                                );
                                gemm_q6k_r4_q8k_batch(
                                    nb_hidden,
                                    up_w,
                                    &sc.y_ptrs,
                                    &mut sc.up_ptrs,
                                    inter,
                                );
                            }
                            CpuExpertRef::RawMmap { gate, up, .. } => {
                                let g_bytes =
                                    unsafe { std::slice::from_raw_parts(gate, gate_bytes) };
                                let u_bytes =
                                    unsafe { std::slice::from_raw_parts(up, gate_bytes) };
                                gemm_q6k_raw_q8k_batch(
                                    nb_hidden,
                                    g_bytes,
                                    &sc.y_ptrs,
                                    &mut sc.gate_ptrs,
                                    inter,
                                );
                                gemm_q6k_raw_q8k_batch(
                                    nb_hidden,
                                    u_bytes,
                                    &sc.y_ptrs,
                                    &mut sc.up_ptrs,
                                    inter,
                                );
                            }
                        }
                        silu_mul_slice(
                            &sc.gate_buf[..m_inter],
                            &sc.up_buf[..m_inter],
                            &mut sc.mid_buf[..m_inter],
                        );

                        let m_nb_inter = m * nb_inter;
                        if sc.inter_q8k.len() < m_nb_inter {
                            sc.inter_q8k.resize(m_nb_inter, BlockQ8K::default());
                        }
                        sc.inter_ptrs.clear();
                        {
                            let PrefillThreadScratch {
                                ref mid_buf,
                                ref mut inter_q8k,
                                ref mut inter_ptrs,
                                ..
                            } = *sc;
                            for i in 0..m {
                                quantize_row_q8_k(
                                    &mid_buf[i * inter..(i + 1) * inter],
                                    &mut inter_q8k[i * nb_inter..(i + 1) * nb_inter],
                                );
                                inter_ptrs.push(unsafe { inter_q8k.as_ptr().add(i * nb_inter) });
                            }
                        }

                        let m_hidden = m * hidden;
                        if sc.down_buf.len() < m_hidden {
                            sc.down_buf.resize(m_hidden, 0.0);
                        }
                        sc.down_ptrs.clear();
                        let d_ptr = sc.down_buf.as_mut_ptr();
                        for i in 0..m {
                            sc.down_ptrs.push(unsafe { d_ptr.add(i * hidden) });
                        }

                        match exp_ref {
                            CpuExpertRef::R4(base) => {
                                let down_w = unsafe {
                                    std::slice::from_raw_parts(base.add(gate_r4 * 2), down_r4)
                                };
                                gemm_q6k_r4_q8k_batch(
                                    nb_inter,
                                    down_w,
                                    &sc.inter_ptrs,
                                    &mut sc.down_ptrs,
                                    hidden,
                                );
                            }
                            CpuExpertRef::RawMmap { down, .. } => {
                                let d_bytes =
                                    unsafe { std::slice::from_raw_parts(down, down_bytes) };
                                gemm_q6k_raw_q8k_batch(
                                    nb_inter,
                                    d_bytes,
                                    &sc.inter_ptrs,
                                    &mut sc.down_ptrs,
                                    hidden,
                                );
                            }
                        }

                        // Weighted scatter-add into `out_f32[tok]` under striped per-token lock (0 extra RAM).
                        for (i, &(tok, w)) in assignments.iter().enumerate() {
                            let src_row = &sc.down_buf[i * hidden..(i + 1) * hidden];
                            let _guard =
                                stripes[tok & (PREFILL_STRIPE_LOCKS - 1)].lock().unwrap();
                            let dst_row = unsafe {
                                std::slice::from_raw_parts_mut(
                                    out_base.ptr().add(tok * hidden),
                                    hidden,
                                )
                            };
                            for c in 0..hidden {
                                dst_row[c] = src_row[c].mul_add(w, dst_row[c]);
                            }
                        }
                    }
                });
            });
        });
    }

    // ------------------------------------------------------------------------
    // Cache Resolution (Tier 1 + Tier 2 + Parallel Tier 3 SSD Fill)
    // ------------------------------------------------------------------------

    fn fill_ssd_misses_parallel(
        &self,
        layer_idx: usize,
        misses: &[(usize /*expert_idx*/, SyncMutPtr)],
    ) -> Result<()> {
        if misses.is_empty() {
            return Ok(());
        }
        let layer_src = &self.layers[layer_idx];
        let hidden = self.hidden;
        let inter = self.inter;
        let gate_bytes = self.gate_bytes;
        let down_bytes = self.down_bytes;
        let gate_r4 = self.gate_r4_blocks;
        let down_r4 = self.down_r4_blocks;

        if misses.len() == 1 {
            let eid = misses[0].0;
            if let Err(err) = load_and_repack_expert(
                layer_src,
                eid,
                hidden,
                inter,
                gate_bytes,
                down_bytes,
                gate_r4,
                down_r4,
                misses[0].1 .0,
            ) {
                let mut c = self.cache.lock().unwrap();
                let global_eid = layer_idx * self.num_experts + eid;
                let slot = c.meta[global_eid].ram_slot;
                if slot != INVALID_SLOT {
                    c.meta[global_eid].ram_slot = INVALID_SLOT;
                    c.ram_slots[slot as usize].owner_global_eid = INVALID_SLOT;
                    c.free_ram_slots.push(slot);
                }
                return Err(err);
            }
            return Ok(());
        }

        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let failed_eids: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let cursor = AtomicUsize::new(0);
        self.pool.execute(misses.len(), |_tid, _n| loop {
            let i = cursor.fetch_add(1, Ordering::Relaxed);
            if i >= misses.len() {
                break;
            }
            let (eid, ref dst) = misses[i];
            if let Err(e) = load_and_repack_expert(
                layer_src, eid, hidden, inter, gate_bytes, down_bytes, gate_r4, down_r4, dst.0,
            ) {
                failed_eids.lock().unwrap().push(eid);
                let mut g = first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(e.to_string());
                }
            }
        });
        let failed = failed_eids.into_inner().unwrap();
        if !failed.is_empty() {
            let mut c = self.cache.lock().unwrap();
            for eid in failed {
                let global_eid = layer_idx * self.num_experts + eid;
                let slot = c.meta[global_eid].ram_slot;
                if slot != INVALID_SLOT {
                    c.meta[global_eid].ram_slot = INVALID_SLOT;
                    c.ram_slots[slot as usize].owner_global_eid = INVALID_SLOT;
                    c.free_ram_slots.push(slot);
                }
            }
        }
        if let Some(msg) = first_err.into_inner().unwrap() {
            candle_core::bail!("parallel SSD expert load failed: {msg}");
        }
        Ok(())
    }

    /// Pure-CPU forward path (Tier 2 RAM R4 + Tier 2.5 Zero-Copy Mmap + Tier 3 SSD).
    pub fn forward_cpu_only(
        &self,
        layer_idx: usize,
        x_f32: &[f32],
        topk_ids: &[u32],
        topk_weights: &[f32],
        batch: usize,
        topk: usize,
        out_f32: &mut [f32],
    ) -> Result<()> {
        if batch == 0 || topk == 0 {
            out_f32.fill(0.0);
            return Ok(());
        }
        let layer_src = &self.layers[layer_idx];
        if batch == 1 {
            let mut cpu_refs = Vec::with_capacity(topk);
            let mut cpu_weights = Vec::with_capacity(topk);
            let mut misses: Vec<(usize, SyncMutPtr)> = Vec::new();
            let mut pinned = Vec::with_capacity(topk);

            {
                let mut c = self.cache.lock().unwrap();
                c.touch_tick += 1;
                let step = c.step_clock;
                let tick = c.touch_tick;

                for k in 0..topk {
                    let eid = topk_ids[k] as usize;
                    let w = topk_weights[k];
                    let global_eid = layer_idx * self.num_experts + eid;
                    c.meta[global_eid].touch(step, tick, 1.0);
                    let ram_slot = c.meta[global_eid].ram_slot;
                    if ram_slot != INVALID_SLOT {
                        c.meta[global_eid].pin_count += 1;
                        c.ram_hits += 1;
                        pinned.push(global_eid);
                        let ptr = c.ram_slots[ram_slot as usize].slab.as_ptr();
                        cpu_refs.push(CpuExpertRef::R4(ptr));
                        cpu_weights.push(w);
                    } else if let Some((gate, up, down)) =
                        layer_src.raw_mmap_ptrs(eid, self.gate_bytes, self.down_bytes)
                    {
                        c.step_cpu_candidates.push(global_eid as u32);
                        c.mmap_hits += 1;
                        cpu_refs.push(CpuExpertRef::RawMmap { gate, up, down });
                        cpu_weights.push(w);
                    } else {
                        c.ssd_misses += 1;
                        let (_, mut_ptr) =
                            c.acquire_ram_slot_for_miss(global_eid, self.total_r4_blocks)?;
                        pinned.push(global_eid);
                        misses.push((eid, SyncMutPtr(mut_ptr)));
                        cpu_refs.push(CpuExpertRef::R4(mut_ptr as *const BlockQ6KR4));
                        cpu_weights.push(w);
                    }
                }
            }

            let _pin_guard = PinGuard::new(&self.cache, pinned);
            self.fill_ssd_misses_parallel(layer_idx, &misses)?;
            self.compute_cpu_decode(x_f32, &cpu_refs, &cpu_weights, out_f32);
            return Ok(());
        }

        // Prefill (batch > 1): group assignments by expert_id.
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.num_experts];
        for t in 0..batch {
            for k in 0..topk {
                let idx = t * topk + k;
                let eid = topk_ids[idx] as usize;
                by_expert[eid].push((t, topk_weights[idx]));
            }
        }

        let mut buckets: Vec<(CpuExpertRef, Vec<(usize, f32)>)> = Vec::new();
        let mut misses: Vec<(usize, SyncMutPtr)> = Vec::new();
        let mut pinned = Vec::new();

        {
            let mut c = self.cache.lock().unwrap();
            c.touch_tick += 1;
            let step = c.step_clock;
            let tick = c.touch_tick;

            for (eid, assigns) in by_expert.into_iter().enumerate() {
                if assigns.is_empty() {
                    continue;
                }
                let global_eid = layer_idx * self.num_experts + eid;
                // Do NOT touch CRF or push candidates during large prompt prefill (`batch > MAX_VERIFY_BATCH`):
                // OpenCode's 8K+ JSON tool schemas route to completely different experts than decode.
                let ram_slot = c.meta[global_eid].ram_slot;
                if ram_slot != INVALID_SLOT {
                    c.meta[global_eid].pin_count += 1;
                    c.ram_hits += assigns.len() as u64;
                    pinned.push(global_eid);
                    let ptr = c.ram_slots[ram_slot as usize].slab.as_ptr();
                    buckets.push((CpuExpertRef::R4(ptr), assigns));
                } else if let Some((gate, up, down)) =
                    layer_src.raw_mmap_ptrs(eid, self.gate_bytes, self.down_bytes)
                {
                    c.mmap_hits += assigns.len() as u64;
                    buckets.push((CpuExpertRef::RawMmap { gate, up, down }, assigns));
                } else {
                    c.ssd_misses += assigns.len() as u64;
                    let (_, mut_ptr) =
                        c.acquire_ram_slot_for_miss(global_eid, self.total_r4_blocks)?;
                    pinned.push(global_eid);
                    misses.push((eid, SyncMutPtr(mut_ptr)));
                    buckets.push((CpuExpertRef::R4(mut_ptr as *const BlockQ6KR4), assigns));
                }
            }
        }

        let _pin_guard = PinGuard::new(&self.cache, pinned);
        self.fill_ssd_misses_parallel(layer_idx, &misses)?;
        self.compute_cpu_prefill(x_f32, batch, &buckets, out_f32);
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Hybrid CUDA + CPU Overlapped Forward (GPU Shared + Tier 1 VRAM || Tier 2 RAM R4)
    // ------------------------------------------------------------------------

    /// Executes routed MoE across Tier 1 (GPU VRAM Hot Bank) and Tier 2/3 (CPU Q6_K_R4 + NVMe)
    /// while overlapping `launch_gpu_overlap` (typically `shared_expert` + gate) on RTX 4060.
    ///
    /// Returns `(routed_out, overlap_result)` with `routed_out` on CUDA in `xs_flat.dtype()`.
    #[cfg(feature = "cuda")]
    pub fn forward_overlapped_cuda<T, F>(
        &self,
        layer_idx: usize,
        xs_flat: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
        launch_gpu_overlap: F,
    ) -> Result<(Tensor, T)>
    where
        F: FnOnce() -> Result<T>,
    {
        let (batch, hidden) = xs_flat.dims2()?;
        debug_assert_eq!(hidden, self.hidden);
        let (_, topk) = topk_ids.dims2()?;
        let out_dtype = xs_flat.dtype();
        let Device::Cuda(dev) = xs_flat.device() else {
            candle_core::bail!("forward_overlapped_cuda requires CUDA input tensor");
        };

        let xs_contig = xs_flat.contiguous()?;
        let ids_u32 = if topk_ids.dtype() == DType::U32 {
            topk_ids.contiguous()?
        } else {
            topk_ids.to_dtype(DType::U32)?.contiguous()?
        };
        let weights_f32 = if topk_weights.dtype() == DType::F32 {
            topk_weights.contiguous()?
        } else {
            topk_weights.to_dtype(DType::F32)?.contiguous()?
        };

        if batch == 1 {
            return self.forward_overlapped_cuda_decode(
                dev,
                layer_idx,
                &xs_contig,
                &ids_u32,
                &weights_f32,
                topk,
                out_dtype,
                launch_gpu_overlap,
            );
        }

        self.forward_overlapped_cuda_prefill(
            dev,
            layer_idx,
            &xs_contig,
            &ids_u32,
            &weights_f32,
            batch,
            topk,
            out_dtype,
            launch_gpu_overlap,
        )
    }

    /// Returns handles to the persistent `[1, hidden]` F32 `(d_gpu_out_f32, d_cpu_out_f32)` buffers
    /// inside `VramHotBank`, enabling callers to capture the final `(gpu + cpu) -> BF16 + shared_add + hc_combine`
    /// stage directly inside a per-layer CUDA Graph with zero allocations.
    /// Returns handles to the persistent `[batch, hidden]` F32 `(d_verify_gpu_out_f32, d_verify_cpu_out_f32)`
    /// buffers inside `VramHotBank` (`batch <= MAX_VERIFY_BATCH`) so Piecewise Verify CUDA Graphs
    /// can fuse `(gpu + cpu) -> BF16 + sigmoid_gated_add + mlp_hc.combine + next_attn_hc` with zero
    /// eager allocations!
    #[cfg(feature = "cuda")]
    pub fn vram_verify_d2h_pack_ptr(&self) -> Option<(u64, usize)> {
        let vguard = self.vram.lock().unwrap();
        let b = vguard.as_ref()?;
        Some((b.d_verify_d2h_pack_ptr, b.verify_d2h_pack_bytes))
    }

    #[cfg(feature = "cuda")]
    pub fn vram_verify_partial_tensors(&self, batch: usize) -> Result<Option<(Tensor, Tensor)>> {
        if batch == 0 || batch > MAX_VERIFY_BATCH {
            return Ok(None);
        }
        let vguard = self.vram.lock().unwrap();
        let Some(b) = vguard.as_ref() else {
            return Ok(None);
        };
        Ok(Some((
            b.d_verify_gpu_out_f32.narrow(0, 0, batch)?,
            b.d_verify_cpu_out_f32.narrow(0, 0, batch)?,
        )))
    }

    /// Executes multi-token speculative verify (`batch <= MAX_VERIFY_BATCH`, BF16) using a single
    /// contiguous packed D2H buffer `[h_mlp_bf16 || topk_ids_u32 || topk_weights_f32]` written by
    /// the caller's `post_mixer_router` CUDA Graph (40 PCIe DMAs/step instead of 120!).
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_overlapped_cuda_verify_partials_packed<T, F>(
        &self,
        layer_idx: usize,
        xs_contig: &Tensor,
        ids_u32: &Tensor,
        weights_f32: &Tensor,
        batch: usize,
        topk: usize,
        launch_gpu_overlap: F,
    ) -> Result<Option<T>>
    where
        F: FnOnce() -> Result<T>,
    {
        if batch == 0 || batch > MAX_VERIFY_BATCH || topk > 16 || xs_contig.dtype() != DType::BF16 {
            return Ok(None);
        }
        let Device::Cuda(dev) = xs_contig.device() else {
            return Ok(None);
        };
        let mut vguard = self.vram.lock().unwrap();
        let Some(bank) = vguard.as_mut() else {
            return Ok(None);
        };
        if topk > bank.meta_max_k {
            return Ok(None);
        }
        let stream = dev.cuda_stream();
        let cu_stream = stream.cu_stream();
        let n_x = batch * self.hidden;
        let (shared_out, gpu_has_hits, cpu_has_hits) = self.run_verify_with_bank(
            bank,
            layer_idx,
            xs_contig,
            ids_u32,
            weights_f32,
            batch,
            topk,
            cu_stream,
            &stream,
            true,
            launch_gpu_overlap,
        )?;
        if !gpu_has_hits {
            check_cu(
                unsafe { sys::cuMemsetD32Async(bank.d_verify_gpu_out_ptr, 0, n_x, cu_stream) },
                "verify_partials_zero_gpu",
            )?;
        }
        if !cpu_has_hits {
            check_cu(
                unsafe { sys::cuMemsetD32Async(bank.d_verify_cpu_out_ptr, 0, n_x, cu_stream) },
                "verify_partials_zero_cpu",
            )?;
        }
        drop(vguard);
        self.strata_prefetch_next_layer_l3(layer_idx + 1);
        if self.stats_log_enabled {
            self.prof_layers.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(shared_out))
    }

    /// Executes multi-token speculative verify (`batch <= MAX_VERIFY_BATCH`, BF16) writing the GPU
    /// partial into `VramHotBank::d_verify_gpu_out_f32[..batch]` and the CPU partial into
    /// `VramHotBank::d_verify_cpu_out_f32[..batch]` (zeroed when a side has 0 hits), eliminating all
    /// eager `(g + c)` / `.to_dtype(BF16)` allocations so a captured Post-MoE Verify CUDA Graph can
    /// consume them directly!
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_overlapped_cuda_verify_partials<T, F>(
        &self,
        layer_idx: usize,
        xs_contig: &Tensor,
        ids_u32: &Tensor,
        weights_f32: &Tensor,
        batch: usize,
        topk: usize,
        launch_gpu_overlap: F,
    ) -> Result<Option<T>>
    where
        F: FnOnce() -> Result<T>,
    {
        if batch == 0 || batch > MAX_VERIFY_BATCH || topk > 16 || xs_contig.dtype() != DType::BF16 {
            return Ok(None);
        }
        let Device::Cuda(dev) = xs_contig.device() else {
            return Ok(None);
        };
        let mut vguard = self.vram.lock().unwrap();
        let Some(bank) = vguard.as_mut() else {
            return Ok(None);
        };
        if topk > bank.meta_max_k {
            return Ok(None);
        }
        let stream = dev.cuda_stream();
        let cu_stream = stream.cu_stream();
        let n_x = batch * self.hidden;
        let (shared_out, gpu_has_hits, cpu_has_hits) = self.run_verify_with_bank(
            bank,
            layer_idx,
            xs_contig,
            ids_u32,
            weights_f32,
            batch,
            topk,
            cu_stream,
            &stream,
            false,
            launch_gpu_overlap,
        )?;
        if !gpu_has_hits {
            check_cu(
                unsafe { sys::cuMemsetD32Async(bank.d_verify_gpu_out_ptr, 0, n_x, cu_stream) },
                "verify_partials_zero_gpu",
            )?;
        }
        if !cpu_has_hits {
            check_cu(
                unsafe { sys::cuMemsetD32Async(bank.d_verify_cpu_out_ptr, 0, n_x, cu_stream) },
                "verify_partials_zero_cpu",
            )?;
        }
        drop(vguard);
        self.strata_prefetch_next_layer_l3(layer_idx + 1);
        if self.stats_log_enabled {
            self.prof_layers.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(shared_out))
    }

    #[cfg(feature = "cuda")]
    pub fn vram_decode_partial_tensors(&self) -> Option<(Tensor, Tensor)> {
        let vguard = self.vram.lock().unwrap();
        vguard
            .as_ref()
            .map(|b| (b.d_gpu_out_f32.clone(), b.d_cpu_out_f32.clone()))
    }

    /// Returns the packed device staging pointer & layout `(d_d2h_pack_ptr, total_bytes, topk)` so
    /// pure device-only Pre-MoE CUDA Graphs can pack `[bf16 x hidden | u32 x topk | f32 x topk]`
    /// via pure D2D copies inside the graph (ZERO host-pinned nodes inside the graph!), and then
    /// `forward_overlapped_cuda_decode_partials_pre_d2h` pulls all 4,160 B in ONE async D2H outside.
    #[cfg(feature = "cuda")]
    pub fn vram_decode_d2h_pack_info(&self) -> Option<(u64, usize, usize)> {
        let vguard = self.vram.lock().unwrap();
        vguard
            .as_ref()
            .map(|b| (b.d_d2h_pack_ptr, b.d2h_pack_bytes, b.d2h_pack_topk))
    }

    /// Executes single-token hybrid decode (`batch == 1`) writing the GPU partial into
    /// `VramHotBank::d_gpu_out_f32` (zeroed if 0 GPU hits) and the CPU partial into
    /// `VramHotBank::d_cpu_out_f32` (zeroed if 0 CPU hits), without allocating or running the
    /// eager combine tensor ops — designed to be followed immediately by a captured Post-MoE CUDA Graph.
    ///
    /// Returns `Ok(None)` if no Tier-1 VRAM bank is active (caller should fall back to `forward_overlapped_cuda`).
    #[cfg(feature = "cuda")]
    pub fn forward_overlapped_cuda_decode_partials<T, F>(
        &self,
        layer_idx: usize,
        xs_contig: &Tensor,
        ids_u32: &Tensor,
        weights_f32: &Tensor,
        topk: usize,
        launch_gpu_overlap: F,
    ) -> Result<Option<T>>
    where
        F: FnOnce() -> Result<T>,
    {
        self.forward_overlapped_cuda_decode_partials_impl(
            layer_idx,
            xs_contig,
            ids_u32,
            weights_f32,
            topk,
            false,
            launch_gpu_overlap,
        )
    }

    /// Same as `forward_overlapped_cuda_decode_partials`, except the caller's Pre-MoE CUDA Graph
    /// already enqueued the 3 async D2H copies into `vram_decode_d2h_host_ptrs()` on the CUDA stream.
    #[cfg(feature = "cuda")]
    pub fn forward_overlapped_cuda_decode_partials_pre_d2h<T, F>(
        &self,
        layer_idx: usize,
        xs_contig: &Tensor,
        ids_u32: &Tensor,
        weights_f32: &Tensor,
        topk: usize,
        launch_gpu_overlap: F,
    ) -> Result<Option<T>>
    where
        F: FnOnce() -> Result<T>,
    {
        self.forward_overlapped_cuda_decode_partials_impl(
            layer_idx,
            xs_contig,
            ids_u32,
            weights_f32,
            topk,
            true,
            launch_gpu_overlap,
        )
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_overlapped_cuda_decode_partials_impl<T, F>(
        &self,
        layer_idx: usize,
        xs_contig: &Tensor,
        ids_u32: &Tensor,
        weights_f32: &Tensor,
        topk: usize,
        pre_d2h: bool,
        launch_gpu_overlap: F,
    ) -> Result<Option<T>>
    where
        F: FnOnce() -> Result<T>,
    {
        let Device::Cuda(dev) = xs_contig.device() else {
            candle_core::bail!("forward_overlapped_cuda_decode_partials requires CUDA input");
        };
        let out_dtype = xs_contig.dtype();
        let mut vguard = self.vram.lock().unwrap();
        let Some(bank) = vguard.as_mut() else {
            return Ok(None);
        };
        let stream = dev.cuda_stream();
        let cu_stream = stream.cu_stream();
        let (shared_out, gpu_has_hits, cpu_has_hits) = self.run_decode_with_bank(
            bank,
            layer_idx,
            xs_contig,
            ids_u32,
            weights_f32,
            topk,
            out_dtype,
            pre_d2h,
            cu_stream,
            &stream,
            launch_gpu_overlap,
        )?;
        if !gpu_has_hits {
            check_cu(
                unsafe { sys::cuMemsetD32Async(bank.d_gpu_out_ptr, 0, self.hidden, cu_stream) },
                "decode_partials_zero_gpu",
            )?;
        }
        if !cpu_has_hits {
            check_cu(
                unsafe { sys::cuMemsetD32Async(bank.d_cpu_out_ptr, 0, self.hidden, cu_stream) },
                "decode_partials_zero_cpu",
            )?;
        }
        Ok(Some(shared_out))
    }

    /// STRATA `STRATA_ADAPT_FETCH=2` + PCIe scratch streaming helper:
    /// Streams one VRAM-missed expert `(layer_idx, eid)` over PCIe 4.0 DMA into either:
    /// - A permanent Tier-1 VRAM slot (if `adapt_fetch >= 1` and there is a free slot or an unpinned
    ///   cold victim beaten by `1.45x` with `cand_crf >= 2.2` — combining GPU compute + VRAM promotion
    ///   in ONE single DMA transfer!), OR
    /// - A temporary STRATA PCIe scratch slot (`bank.cache_slots + scratch_idx`).
    ///
    /// Returns `(vram_slot_u32, optional_newly_pinned_global_eid)`.
    #[cfg(feature = "cuda")]
    fn strata_stream_miss_to_vram(
        &self,
        bank: &mut VramHotBank,
        layer_idx: usize,
        eid: usize,
        global_eid: usize,
        scratch_idx: usize,
    ) -> Result<(u32, Option<usize>)> {
        let layer_src = &self.layers[layer_idx];
        let mut perm_target: Option<(usize, Option<usize>)> = None;

        if self.strata.adapt_fetch >= 1 && bank.cache_slots > 0 {
            let mut c = self.cache.lock().unwrap();
            let existing = c.meta[global_eid].vram_slot;
            if existing != INVALID_SLOT {
                c.meta[global_eid].pin_count += 1;
                return Ok((existing, Some(global_eid)));
            }
            let step = c.step_clock;
            let tick = c.touch_tick;
            let cand_crf = c.meta[global_eid].decayed_crf(step);
            if let Some(free_slot) = c
                .vram_slot_owners
                .iter()
                .position(|&o| o == INVALID_SLOT)
            {
                // Reserve free slot by marking invalid until upload completes; no victim needed.
                perm_target = Some((free_slot, None));
            } else if cand_crf >= 2.2 {
                let mut best_slot: Option<usize> = None;
                let mut best_score = -1.0f64;
                let mut best_victim_crf = f32::MAX;
                for (slot, &owner) in c.vram_slot_owners.iter().enumerate() {
                    if owner == INVALID_SLOT {
                        continue;
                    }
                    let om = &c.meta[owner as usize];
                    if om.pin_count > 0 {
                        continue;
                    }
                    let score = om.class_lru_eviction_score(step, tick);
                    if score > best_score {
                        best_score = score;
                        best_slot = Some(slot);
                        best_victim_crf = om.decayed_crf(step);
                    }
                }
                if let Some(slot) = best_slot {
                    if cand_crf > best_victim_crf * 1.45 {
                        let old_owner = c.vram_slot_owners[slot] as usize;
                        // Invalidate old owner BEFORE DMA overwrite (Bug #9 invariant).
                        c.meta[old_owner].vram_slot = INVALID_SLOT;
                        c.vram_slot_owners[slot] = INVALID_SLOT;
                        c.vram_evictions += 1;
                        if c.max_ram_slots > 0 && c.meta[old_owner].ram_slot == INVALID_SLOT {
                            c.step_ram_demote_candidates.push(old_owner as u32);
                        }
                        perm_target = Some((slot, Some(old_owner)));
                    }
                }
            }
        }

        if let Some((perm_slot, _)) = perm_target {
            bank.upload_expert_slot(perm_slot, layer_src, eid)?;
            let mut c = self.cache.lock().unwrap();
            c.vram_slot_owners[perm_slot] = global_eid as u32;
            c.meta[global_eid].vram_slot = perm_slot as u32;
            c.meta[global_eid].pin_count += 1;
            c.release_ram_slot_for_vram_promotion(global_eid);
            c.vram_promotions += 1;
            return Ok((perm_slot as u32, Some(global_eid)));
        }

        let scratch_slot = bank.cache_slots + (scratch_idx % bank.scratch_slots.max(1));
        bank.upload_expert_slot(scratch_slot, layer_src, eid)?;
        Ok((scratch_slot as u32, None))
    }

    /// STRATA `STRATA_L3_PF=1`: zero-barrier host-thread L3 software prefetch of layer `L+1`'s top
    /// predicted Tier-2 R4 RAM misses (never triggers spin-pool barriers or cold mmap page faults;
    /// ~0.2 us/layer = 0.008 ms/tok total overhead).
    #[cfg(feature = "cuda")]
    fn strata_prefetch_next_layer_l3(&self, next_layer_idx: usize) {
        if !self.strata.l3_prefetch || next_layer_idx >= self.num_layers {
            return;
        }
        let predicted = match self.last_layer_misses.try_lock() {
            Ok(g) => g[next_layer_idx],
            Err(_) => return,
        };
        let mut ptrs: [usize; 2] = [0; 2];
        let mut n_ptrs = 0usize;
        if let Ok(c) = self.cache.try_lock() {
            for &eid_u32 in &predicted {
                if eid_u32 == u32::MAX || n_ptrs >= 2 {
                    break;
                }
                let global_eid = next_layer_idx * self.num_experts + (eid_u32 as usize);
                if c.meta[global_eid].vram_slot != INVALID_SLOT {
                    continue;
                }
                let rslot = c.meta[global_eid].ram_slot;
                if rslot != INVALID_SLOT {
                    ptrs[n_ptrs] = c.ram_slots[rslot as usize].slab.as_ptr() as usize;
                    n_ptrs += 1;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if n_ptrs > 0 {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            for &base in &ptrs[..n_ptrs] {
                let p = base as *const i8;
                let mut off = 0usize;
                while off < 16384 {
                    unsafe {
                        _mm_prefetch(p.add(off), _MM_HINT_T0);
                    }
                    off += 256;
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn run_decode_with_bank<T, F>(
        &self,
        bank: &mut VramHotBank,
        layer_idx: usize,
        xs_contig: &Tensor,
        ids_u32: &Tensor,
        weights_f32: &Tensor,
        topk: usize,
        out_dtype: DType,
        pre_d2h: bool,
        cu_stream: sys::CUstream,
        stream: &Arc<candle_core::cuda::cudarc::driver::CudaStream>,
        launch_gpu_overlap: F,
    ) -> Result<(T, bool, bool)>
    where
        F: FnOnce() -> Result<T>,
    {
        let layer_src = &self.layers[layer_idx];

        let mut x_stack = [0.0f32; 2048];
        let mut x_heap;
        let host_x_f32: &mut [f32] = if self.hidden <= x_stack.len() {
            &mut x_stack[..self.hidden]
        } else {
            x_heap = vec![0.0f32; self.hidden];
            &mut x_heap
        };
        let mut ids_stack = [0u32; 16];
        let mut ids_heap;
        let host_ids: &mut [u32] = if topk <= ids_stack.len() {
            &mut ids_stack[..topk]
        } else {
            ids_heap = vec![0u32; topk];
            &mut ids_heap
        };
        let mut w_stack = [0.0f32; 16];
        let mut w_heap;
        let host_weights: &mut [f32] = if topk <= w_stack.len() {
            &mut w_stack[..topk]
        } else {
            w_heap = vec![0.0f32; topk];
            &mut w_heap
        };

        let t_d2h_start = self.stats_log_enabled.then(std::time::Instant::now);
        let use_packed_d2h = pre_d2h && out_dtype == DType::BF16 && topk == bank.d2h_pack_topk;
        if use_packed_d2h {
            // Pure device-only Pre-MoE graph already packed [bf16 x hidden | u32 x topk | f32 x topk]
            // into `bank.d_d2h_pack_ptr`: pull all 4,160 bytes in ONE async D2H outside the graph!
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_d2h_pack.as_mut_ptr().cast(),
                        bank.d_d2h_pack_ptr,
                        bank.d2h_pack_bytes,
                        cu_stream,
                    )
                },
                "decode_packed_d2h",
            )?;
        } else {
            let (xs_s, xs_l) = xs_contig.storage_and_layout();
            let Storage::Cuda(xs_c) = &*xs_s else {
                unreachable!()
            };
            match out_dtype {
                DType::BF16 => {
                    let s = xs_c.as_cuda_slice::<half::bf16>()?;
                    let (xp, _xg) =
                        crate::utils::slice_ptr_on_stream(s, xs_l.start_offset(), stream);
                    check_cu(
                        unsafe {
                            sys::cuMemcpyDtoHAsync_v2(
                                bank.h_x_u16.as_mut_ptr().cast(),
                                xp,
                                self.hidden * 2,
                                cu_stream,
                            )
                        },
                        "decode_x_bf16_d2h",
                    )?;
                }
                DType::F16 => {
                    let s = xs_c.as_cuda_slice::<half::f16>()?;
                    let (xp, _xg) =
                        crate::utils::slice_ptr_on_stream(s, xs_l.start_offset(), stream);
                    check_cu(
                        unsafe {
                            sys::cuMemcpyDtoHAsync_v2(
                                bank.h_x_u16.as_mut_ptr().cast(),
                                xp,
                                self.hidden * 2,
                                cu_stream,
                            )
                        },
                        "decode_x_f16_d2h",
                    )?;
                }
                DType::F32 => {
                    let s = xs_c.as_cuda_slice::<f32>()?;
                    let (xp, _xg) =
                        crate::utils::slice_ptr_on_stream(s, xs_l.start_offset(), stream);
                    check_cu(
                        unsafe {
                            sys::cuMemcpyDtoHAsync_v2(
                                bank.h_x_f32.as_mut_ptr().cast(),
                                xp,
                                self.hidden * 4,
                                cu_stream,
                            )
                        },
                        "decode_x_f32_d2h",
                    )?;
                }
                dt => candle_core::bail!("unsupported MoE input dtype: {dt:?}"),
            }

            let (id_s, id_l) = ids_u32.storage_and_layout();
            let Storage::Cuda(id_c) = &*id_s else {
                unreachable!()
            };
            let (idp, _idg) = crate::utils::slice_ptr_on_stream(
                id_c.as_cuda_slice::<u32>()?,
                id_l.start_offset(),
                stream,
            );
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_ids.as_mut_ptr().cast(),
                        idp,
                        topk * 4,
                        cu_stream,
                    )
                },
                "decode_ids_d2h",
            )?;

            let (w_s, w_l) = weights_f32.storage_and_layout();
            let Storage::Cuda(w_c) = &*w_s else {
                unreachable!()
            };
            let (wp, _wg) = crate::utils::slice_ptr_on_stream(
                w_c.as_cuda_slice::<f32>()?,
                w_l.start_offset(),
                stream,
            );
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_weights.as_mut_ptr().cast(),
                        wp,
                        topk * 4,
                        cu_stream,
                    )
                },
                "decode_weights_d2h",
            )?;
        }

        check_cu(
            unsafe { sys::cuEventRecord(bank.sync_event, cu_stream) },
            "decode_d2h_event_record",
        )?;
        // Kick WDDM immediately when doorbell is enabled so Pre-MoE + D2H flushes to RTX 4060
        // without waiting for the driver's batch timer while SharedExpert is queued.
        if self.wddm_doorbell {
            let _ = unsafe { sys::cuStreamQuery(cu_stream) };
        }

        // Launch shared_expert on GPU IMMEDIATELY while 4KB D2H finishes!
        let shared_out = launch_gpu_overlap()?;

        // Spin-poll in user space (sub-microsecond latency vs 40-80us WDDM OS sleep!).
        wait_event_low_latency(bank.sync_event)?;

        if use_packed_d2h {
            let pack = bank.h_d2h_pack.as_slice();
            let x_bytes = self.hidden * 2;
            let ids_bytes = topk * 4;
            let x_u16 = unsafe {
                std::slice::from_raw_parts(pack.as_ptr().cast::<u16>(), self.hidden)
            };
            bf16_u16_to_f32_fast(x_u16, host_x_f32);
            let ids_src = unsafe {
                std::slice::from_raw_parts(pack.as_ptr().add(x_bytes).cast::<u32>(), topk)
            };
            let w_src = unsafe {
                std::slice::from_raw_parts(
                    pack.as_ptr().add(x_bytes + ids_bytes).cast::<f32>(),
                    topk,
                )
            };
            host_ids.copy_from_slice(ids_src);
            host_weights.copy_from_slice(w_src);
        } else {
            host_ids.copy_from_slice(&bank.h_ids.as_slice()[..topk]);
            host_weights.copy_from_slice(&bank.h_weights.as_slice()[..topk]);
            match out_dtype {
                DType::BF16 => {
                    let src = &bank.h_x_u16.as_slice()[..self.hidden];
                    bf16_u16_to_f32_fast(src, host_x_f32);
                }
                DType::F16 => {
                    let src = &bank.h_x_u16.as_slice()[..self.hidden];
                    for i in 0..self.hidden {
                        host_x_f32[i] = half::f16::from_bits(src[i]).to_f32();
                    }
                }
                DType::F32 => {
                    host_x_f32.copy_from_slice(&bank.h_x_f32.as_slice()[..self.hidden]);
                }
                _ => unreachable!(),
            }
        }
        if let Some(t0) = t_d2h_start {
            self.prof_layers.fetch_add(1, Ordering::Relaxed);
            self.prof_d2h_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        // Stack-allocated resolution arrays (zero heap allocations for topk <= 16!).
        let mut gpu_slots_arr = [0u32; 16];
        let mut gpu_weights_arr = [0.0f32; 16];
        let mut gpu_len = 0usize;
        let mut cpu_refs_arr = [CpuExpertRef::R4(std::ptr::null()); 16];
        let mut cpu_weights_arr = [0.0f32; 16];
        let mut cpu_len = 0usize;
        let mut pinned_arr = [0usize; 16];
        let mut pinned_len = 0usize;
        let mut gpu_slots_vec: Vec<u32> = Vec::new();
        let mut gpu_weights_vec: Vec<f32> = Vec::new();
        let mut cpu_refs_vec: Vec<CpuExpertRef> = Vec::new();
        let mut cpu_weights_vec: Vec<f32> = Vec::new();
        let mut pinned_vec: Vec<usize> = Vec::new();
        let mut ssd_misses: Vec<(usize, SyncMutPtr)> = Vec::new();
        let use_stack = topk <= 16;

        // Collect VRAM misses first so STRATA can apply:
        // 1) Opt-in `STRATA_ROUTE_TAIL_SKIP` (drop lowest-weight VRAM miss & renorm),
        // 2) `STRATA_PCIE_FRAC` + `STRATA_ADAPT_FETCH=2` (stream hottest misses over PCIe DMA to GPU
        //    so RTX 4060 executes them in parallel with Zen 3 physical cores!).
        let mut missed_entries: [(usize, usize, f32, f32, usize); 16] = [(0, 0, 0.0, 0.0, 0); 16];
        let mut missed_len = 0usize;
        let mut missed_vec: Vec<(usize, usize, f32, f32, usize)> = Vec::new();
        let mut sum_all_w = 0.0f32;
        let mut sum_dropped_w = 0.0f32;

        // Precompute descending weight ranks if STRATA route tail skip is enabled.
        let skip_rank = self.strata.route_tail_skip;
        let mut weight_ranks = [0usize; 16];
        if skip_rank > 0 && use_stack {
            for k in 0..topk {
                let mut rank = 0usize;
                for j in 0..topk {
                    if host_weights[j] > host_weights[k]
                        || (host_weights[j] == host_weights[k] && j < k)
                    {
                        rank += 1;
                    }
                }
                weight_ranks[k] = rank;
            }
        }

        {
            let mut c = self.cache.lock().unwrap();
            c.touch_tick += 1;
            let step = c.step_clock;
            let tick = c.touch_tick;

            for k in 0..topk {
                let eid = host_ids[k] as usize;
                let w = host_weights[k];
                sum_all_w += w;
                let global_eid = layer_idx * self.num_experts + eid;
                c.meta[global_eid].touch(step, tick, 1.0);

                let vslot = c.meta[global_eid].vram_slot;
                if vslot != INVALID_SLOT {
                    c.meta[global_eid].pin_count += 1;
                    c.vram_hits += 1;
                    c.win_vram_hits += 1;
                    if use_stack {
                        pinned_arr[pinned_len] = global_eid;
                        pinned_len += 1;
                        gpu_slots_arr[gpu_len] = vslot;
                        gpu_weights_arr[gpu_len] = w;
                        gpu_len += 1;
                    } else {
                        pinned_vec.push(global_eid);
                        gpu_slots_vec.push(vslot);
                        gpu_weights_vec.push(w);
                    }
                    continue;
                }

                // STRATA Route Tail Skip: drop lowest-weight VRAM miss (e.g. rank >= 7) & renorm.
                if skip_rank > 0 && use_stack && weight_ranks[k] >= skip_rank {
                    sum_dropped_w += w;
                    continue;
                }

                c.step_cpu_candidates.push(global_eid as u32);
                let crf = c.meta[global_eid].decayed_crf(step);
                if use_stack {
                    missed_entries[missed_len] = (eid, global_eid, w, crf, k);
                    missed_len += 1;
                } else {
                    missed_vec.push((eid, global_eid, w, crf, k));
                }
            }
        }

        // Renormalize weights if STRATA route tail skip dropped a tail VRAM miss.
        if sum_dropped_w > 0.0 && sum_all_w > sum_dropped_w {
            let scale = sum_all_w / (sum_all_w - sum_dropped_w);
            if use_stack {
                for w in &mut gpu_weights_arr[..gpu_len] {
                    *w *= scale;
                }
                for m in &mut missed_entries[..missed_len] {
                    m.2 *= scale;
                }
            }
        }

        // STRATA PCIe Miss-Split + `STRATA_ADAPT_FETCH=2`:
        // Stream `pcie_k` hottest missed experts over PCIe 4.0 DMA into VRAM (admitting directly
        // into permanent VRAM slots when hot, or STRATA scratch slots otherwise) so RTX 4060 and
        // our pinned Zen 3 physical cores execute the layer's misses SIMULTANEOUSLY!
        let total_misses = if use_stack { missed_len } else { missed_vec.len() };
        // On 1-token decode, 7 pinned Zen 3 physical cores finish 1-5 misses faster than a host-staged
        // PCIe copy (0.15 ms/exp vs 0.25 ms memcpy + 0.23 ms DMA); only split extreme >= 6-miss spikes!
        let pcie_k = if total_misses >= 6
            && bank.scratch_slots > 0
            && self.strata.pcie_frac > 0.0
        {
            ((total_misses as f32 * self.strata.pcie_frac).round() as usize)
                .clamp(1, (total_misses - 1).min(bank.scratch_slots))
        } else {
            0
        };

        if pcie_k > 0 {
            if use_stack {
                // Sort misses by decayed CRF descending so hottest experts stream to GPU & adapt-fetch.
                missed_entries[..missed_len].sort_unstable_by(|a, b| b.3.total_cmp(&a.3));
                for s in 0..pcie_k {
                    let (eid, global_eid, w, _, _) = missed_entries[s];
                    let (vslot, new_pin) = self.strata_stream_miss_to_vram(
                        bank,
                        layer_idx,
                        eid,
                        global_eid,
                        s,
                    )?;
                    if let Some(pin_eid) = new_pin {
                        pinned_arr[pinned_len] = pin_eid;
                        pinned_len += 1;
                    }
                    gpu_slots_arr[gpu_len] = vslot;
                    gpu_weights_arr[gpu_len] = w;
                    gpu_len += 1;
                }
            } else {
                missed_vec.sort_unstable_by(|a, b| b.3.total_cmp(&a.3));
                for s in 0..pcie_k {
                    let (eid, global_eid, w, _, _) = missed_vec[s];
                    let (vslot, new_pin) = self.strata_stream_miss_to_vram(
                        bank,
                        layer_idx,
                        eid,
                        global_eid,
                        s,
                    )?;
                    if let Some(pin_eid) = new_pin {
                        pinned_vec.push(pin_eid);
                    }
                    gpu_slots_vec.push(vslot);
                    gpu_weights_vec.push(w);
                }
            }
        }

        // Resolve remaining `total_misses - pcie_k` misses for CPU Tier-2 R4 / RawMmap execution
        // and record up to 4 predicted non-VRAM misses for STRATA L3 prefetch on the next token.
        let mut next_pred = [u32::MAX; 4];
        let mut next_pred_n = 0usize;
        if total_misses > pcie_k {
            let mut c = self.cache.lock().unwrap();
            let iter_len = total_misses;
            for idx in pcie_k..iter_len {
                let (eid, global_eid, w, _, _) = if use_stack {
                    missed_entries[idx]
                } else {
                    missed_vec[idx]
                };
                if next_pred_n < 4 {
                    next_pred[next_pred_n] = eid as u32;
                    next_pred_n += 1;
                }
                let rslot = c.meta[global_eid].ram_slot;
                let cref = if rslot != INVALID_SLOT {
                    c.meta[global_eid].pin_count += 1;
                    c.ram_hits += 1;
                    c.win_ram_hits += 1;
                    if use_stack {
                        pinned_arr[pinned_len] = global_eid;
                        pinned_len += 1;
                    } else {
                        pinned_vec.push(global_eid);
                    }
                    CpuExpertRef::R4(c.ram_slots[rslot as usize].slab.as_ptr())
                } else if let Some((gate, up, down)) =
                    layer_src.raw_mmap_ptrs(eid, self.gate_bytes, self.down_bytes)
                {
                    c.mmap_hits += 1;
                    c.win_mmap_hits += 1;
                    CpuExpertRef::RawMmap { gate, up, down }
                } else {
                    c.ssd_misses += 1;
                    c.win_ssd_misses += 1;
                    let (_, mut_ptr) =
                        c.acquire_ram_slot_for_miss(global_eid, self.total_r4_blocks)?;
                    if use_stack {
                        pinned_arr[pinned_len] = global_eid;
                        pinned_len += 1;
                    } else {
                        pinned_vec.push(global_eid);
                    }
                    ssd_misses.push((eid, SyncMutPtr(mut_ptr)));
                    CpuExpertRef::R4(mut_ptr as *const BlockQ6KR4)
                };

                if use_stack {
                    cpu_refs_arr[cpu_len] = cref;
                    cpu_weights_arr[cpu_len] = w;
                    cpu_len += 1;
                } else {
                    cpu_refs_vec.push(cref);
                    cpu_weights_vec.push(w);
                }
            }
        }
        if self.strata.l3_prefetch && next_pred_n > 0 {
            if let Ok(mut g) = self.last_layer_misses.try_lock() {
                g[layer_idx] = next_pred;
            }
        }
        let _pin_guard = if use_stack {
            PinGuard::new_inline(&self.cache, pinned_arr, pinned_len)
        } else {
            PinGuard::new(&self.cache, pinned_vec)
        };

        let gpu_slots: &[u32] = if use_stack { &gpu_slots_arr[..gpu_len] } else { &gpu_slots_vec };
        let gpu_weights: &[f32] = if use_stack { &gpu_weights_arr[..gpu_len] } else { &gpu_weights_vec };
        let cpu_refs: &[CpuExpertRef] = if use_stack { &cpu_refs_arr[..cpu_len] } else { &cpu_refs_vec };
        let cpu_weights: &[f32] = if use_stack { &cpu_weights_arr[..cpu_len] } else { &cpu_weights_vec };

        // Launch Tier-1 VRAM hits via pure device-only 8-bucket CUDA Graph RIGHT BEFORE CPU starts!
        let t_gpul = self.stats_log_enabled.then(std::time::Instant::now);
        let gpu_has_hits = !gpu_slots.is_empty();
        let cpu_has_hits = !cpu_refs.is_empty();
        if gpu_has_hits {
            let known_xs_ptr = use_packed_d2h.then_some(bank.d_d2h_pack_ptr);
            bank.launch_decode_subset(xs_contig, known_xs_ptr, gpu_slots, gpu_weights)?;
            if self.wddm_doorbell && cpu_has_hits {
                let _ = unsafe { sys::cuStreamQuery(cu_stream) };
            }
        }
        if let Some(t0) = t_gpul {
            self.prof_gpu_launch_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        // IN PARALLEL with RTX 4060, run Tier-2/2.5 CPU experts on spinning Zen 3 threads!
        if cpu_has_hits {
            if !ssd_misses.is_empty() {
                let t_ssd = self.stats_log_enabled.then(std::time::Instant::now);
                self.fill_ssd_misses_parallel(layer_idx, &ssd_misses)?;
                if let Some(t0) = t_ssd {
                    self.prof_ssd_us
                        .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
            let t_cpu = self.stats_log_enabled.then(std::time::Instant::now);
            let h_out = &mut bank.h_cpu_out_f32.as_mut_slice()[..self.hidden];
            self.compute_cpu_decode(host_x_f32, cpu_refs, cpu_weights, h_out);
            if let Some(t0) = t_cpu {
                self.prof_cpu_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            check_cu(
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        bank.d_cpu_out_ptr,
                        bank.h_cpu_out_f32.as_ptr().cast(),
                        self.hidden * 4,
                        cu_stream,
                    )
                },
                "decode_cpu_out_h2d",
            )?;
        }
        // STRATA L3 Software Prefetch: warm Zen 3 L3 cache for layer L+1's predicted misses!
        self.strata_prefetch_next_layer_l3(layer_idx + 1);
        Ok((shared_out, gpu_has_hits, cpu_has_hits))
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_overlapped_cuda_decode<T, F>(
        &self,
        dev: &CudaDevice,
        layer_idx: usize,
        xs_contig: &Tensor,
        ids_u32: &Tensor,
        weights_f32: &Tensor,
        topk: usize,
        out_dtype: DType,
        launch_gpu_overlap: F,
    ) -> Result<(Tensor, T)>
    where
        F: FnOnce() -> Result<T>,
    {
        let mut vguard = self.vram.lock().unwrap();
        let stream = dev.cuda_stream();
        let cu_stream = stream.cu_stream();
        if let Some(bank) = vguard.as_mut() {
            let (shared_out, gpu_has_hits, cpu_has_hits) = self.run_decode_with_bank(
                bank,
                layer_idx,
                xs_contig,
                ids_u32,
                weights_f32,
                topk,
                out_dtype,
                false,
                cu_stream,
                &stream,
                launch_gpu_overlap,
            )?;
            let routed_out = match (gpu_has_hits, cpu_has_hits) {
                (true, true) => {
                    let sum = (&bank.d_gpu_out_f32 + &bank.d_cpu_out_f32)?;
                    if out_dtype == DType::F32 {
                        sum
                    } else {
                        sum.to_dtype(out_dtype)?
                    }
                }
                (true, false) => {
                    if out_dtype == DType::F32 {
                        bank.d_gpu_out_f32.copy()?
                    } else {
                        bank.d_gpu_out_f32.to_dtype(out_dtype)?
                    }
                }
                (false, true) => {
                    if out_dtype == DType::F32 {
                        bank.d_cpu_out_f32.copy()?
                    } else {
                        bank.d_cpu_out_f32.to_dtype(out_dtype)?
                    }
                }
                (false, false) => {
                    Tensor::zeros((1, self.hidden), out_dtype, &Device::Cuda(dev.clone()))?
                }
            };
            return Ok((routed_out, shared_out));
        }
        drop(vguard);

        // No VRAM bank active: CPU-only fallback with overlapped shared_expert.
        let layer_src = &self.layers[layer_idx];
        let host_x_f32 = xs_contig.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let host_ids = ids_u32.flatten_all()?.to_vec1::<u32>()?;
        let host_weights = weights_f32.flatten_all()?.to_vec1::<f32>()?;
        let shared_out = launch_gpu_overlap()?;

        let mut cpu_refs = Vec::with_capacity(topk);
        let mut cpu_weights = Vec::with_capacity(topk);
        let mut ssd_misses: Vec<(usize, SyncMutPtr)> = Vec::new();
        let mut pinned = Vec::with_capacity(topk);
        {
            let mut c = self.cache.lock().unwrap();
            c.touch_tick += 1;
            let step = c.step_clock;
            let tick = c.touch_tick;
            for k in 0..topk {
                let eid = host_ids[k] as usize;
                let w = host_weights[k];
                let global_eid = layer_idx * self.num_experts + eid;
                c.meta[global_eid].touch(step, tick, 1.0);
                let rslot = c.meta[global_eid].ram_slot;
                if rslot != INVALID_SLOT {
                    c.meta[global_eid].pin_count += 1;
                    c.ram_hits += 1;
                    pinned.push(global_eid);
                    cpu_refs.push(CpuExpertRef::R4(c.ram_slots[rslot as usize].slab.as_ptr()));
                } else if let Some((gate, up, down)) =
                    layer_src.raw_mmap_ptrs(eid, self.gate_bytes, self.down_bytes)
                {
                    c.step_cpu_candidates.push(global_eid as u32);
                    c.mmap_hits += 1;
                    cpu_refs.push(CpuExpertRef::RawMmap { gate, up, down });
                } else {
                    c.ssd_misses += 1;
                    let (_, mut_ptr) =
                        c.acquire_ram_slot_for_miss(global_eid, self.total_r4_blocks)?;
                    pinned.push(global_eid);
                    ssd_misses.push((eid, SyncMutPtr(mut_ptr)));
                    cpu_refs.push(CpuExpertRef::R4(mut_ptr as *const BlockQ6KR4));
                }
                cpu_weights.push(w);
            }
        }
        let _pin_guard = PinGuard::new(&self.cache, pinned);
        let cpu_has_hits = !cpu_refs.is_empty();
        // No VRAM bank active: CPU-only fallback.
        let routed_out = if cpu_has_hits {
            if !ssd_misses.is_empty() {
                let t_ssd = self.stats_log_enabled.then(std::time::Instant::now);
                self.fill_ssd_misses_parallel(layer_idx, &ssd_misses)?;
                if let Some(t0) = t_ssd {
                    self.prof_ssd_us
                        .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
            let t_cpu = self.stats_log_enabled.then(std::time::Instant::now);
            let mut h_out = vec![0.0f32; self.hidden];
            self.compute_cpu_decode(&host_x_f32, &cpu_refs, &cpu_weights, &mut h_out);
            if let Some(t0) = t_cpu {
                self.prof_cpu_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            let t = Tensor::from_vec(h_out, (1, self.hidden), &Device::Cuda(dev.clone()))?;
            if out_dtype == DType::F32 {
                t
            } else {
                t.to_dtype(out_dtype)?
            }
        } else {
            Tensor::zeros((1, self.hidden), out_dtype, &Device::Cuda(dev.clone()))?
        };
        Ok((routed_out, shared_out))
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn run_verify_with_bank<T, F>(
        &self,
        bank: &mut VramHotBank,
        layer_idx: usize,
        xs_contig: &Tensor,
        ids_u32: &Tensor,
        weights_f32: &Tensor,
        batch: usize,
        topk: usize,
        cu_stream: sys::CUstream,
        stream: &Arc<candle_core::cuda::cudarc::driver::CudaStream>,
        packed_d2h: bool,
        launch_gpu_overlap: F,
    ) -> Result<(T, bool, bool)>
    where
        F: FnOnce() -> Result<T>,
    {
        let n_x = batch * self.hidden;
        let n_k = batch * topk;
        let x_bytes = n_x * 2;
        let ids_bytes = n_k * 4;
        let pack_bytes = x_bytes + ids_bytes * 2;
        let t_d2h_start = self.stats_log_enabled.then(std::time::Instant::now);

        if packed_d2h && pack_bytes <= bank.verify_d2h_pack_bytes && x_bytes % 4 == 0 {
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_verify_d2h_pack.as_mut_ptr().cast(),
                        bank.d_verify_d2h_pack_ptr,
                        pack_bytes,
                        cu_stream,
                    )
                },
                "verify_packed_d2h",
            )?;
        } else {
            let (xs_s, xs_l) = xs_contig.storage_and_layout();
            let Storage::Cuda(xs_c) = &*xs_s else {
                unreachable!()
            };
            let (xp, _xg) = crate::utils::slice_ptr_on_stream(
                xs_c.as_cuda_slice::<half::bf16>()?,
                xs_l.start_offset(),
                stream,
            );
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_verify_x_u16.as_mut_ptr().cast(),
                        xp,
                        n_x * 2,
                        cu_stream,
                    )
                },
                "verify_x_bf16_d2h",
            )?;

            let (id_s, id_l) = ids_u32.storage_and_layout();
            let Storage::Cuda(id_c) = &*id_s else {
                unreachable!()
            };
            let (idp, _idg) = crate::utils::slice_ptr_on_stream(
                id_c.as_cuda_slice::<u32>()?,
                id_l.start_offset(),
                stream,
            );
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_verify_ids.as_mut_ptr().cast(),
                        idp,
                        n_k * 4,
                        cu_stream,
                    )
                },
                "verify_ids_d2h",
            )?;

            let (w_s, w_l) = weights_f32.storage_and_layout();
            let Storage::Cuda(w_c) = &*w_s else {
                unreachable!()
            };
            let (wp, _wg) = crate::utils::slice_ptr_on_stream(
                w_c.as_cuda_slice::<f32>()?,
                w_l.start_offset(),
                stream,
            );
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_verify_weights.as_mut_ptr().cast(),
                        wp,
                        n_k * 4,
                        cu_stream,
                    )
                },
                "verify_weights_d2h",
            )?;
        }

        check_cu(
            unsafe { sys::cuEventRecord(bank.sync_event, cu_stream) },
            "verify_d2h_event_record",
        )?;
        if self.wddm_doorbell {
            let _ = unsafe { sys::cuStreamQuery(cu_stream) };
        }

        // Launch shared_expert on GPU IMMEDIATELY while pinned verify D2H completes!
        let shared_out = launch_gpu_overlap()?;
        wait_event_low_latency(bank.sync_event)?;
        if let Some(t0) = t_d2h_start {
            self.prof_d2h_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        // Unpack BF16 -> F32 via AVX2 into pre-allocated bank.verify_x_f32 (0 heap allocs!).
        let use_packed = packed_d2h && pack_bytes <= bank.verify_d2h_pack_bytes && x_bytes % 4 == 0;
        {
            let src_u16: &[u16] = if use_packed {
                unsafe { std::slice::from_raw_parts(bank.h_verify_d2h_pack.as_ptr().cast(), n_x) }
            } else {
                &bank.h_verify_x_u16.as_slice()[..n_x]
            };
            let dst_f32 = &mut bank.verify_x_f32[..n_x];
            bf16_u16_to_f32_fast(src_u16, dst_f32);
        }

        // Single-pass stack partition of `batch * topk` assignments into per-token GPU slots + CPU buckets!
        let (host_ids, host_weights): (&[u32], &[f32]) = if use_packed {
            unsafe {
                let base = bank.h_verify_d2h_pack.as_ptr();
                (
                    std::slice::from_raw_parts(base.add(x_bytes).cast(), n_k),
                    std::slice::from_raw_parts(base.add(x_bytes + ids_bytes).cast(), n_k),
                )
            }
        } else {
            (
                &bank.h_verify_ids.as_slice()[..n_k],
                &bank.h_verify_weights.as_slice()[..n_k],
            )
        };
        let mut gpu_tok_counts = [0usize; MAX_VERIFY_BATCH];
        let mut gpu_tok_slots = [0u32; MAX_VERIFY_BATCH * 16];
        let mut gpu_tok_weights = [0.0f32; MAX_VERIFY_BATCH * 16];
        let mut first_valid_slot = INVALID_SLOT;
        let mut max_k_gpu = 0usize;

        let mut missed_buckets: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(n_k);
        let mut cpu_buckets: Vec<(CpuExpertRef, Vec<(usize, f32)>)> = Vec::with_capacity(n_k);
        let mut ssd_misses: Vec<(usize, SyncMutPtr)> = Vec::new();
        let mut pinned: Vec<usize> = Vec::with_capacity(n_k);
        let layer_src = &self.layers[layer_idx];

        {
            let mut c = self.cache.lock().unwrap();
            c.touch_tick += 1;
            let step = c.step_clock;
            let tick = c.touch_tick;

            let mut eid_to_bucket_stack = [u16::MAX; 512];
            let mut eid_to_bucket_heap = if self.num_experts > 512 {
                vec![u16::MAX; self.num_experts]
            } else {
                Vec::new()
            };
            let eid_to_bucket: &mut [u16] = if self.num_experts <= 512 {
                &mut eid_to_bucket_stack[..self.num_experts]
            } else {
                &mut eid_to_bucket_heap
            };

            let mut touched_eid_stack = [0u8; 512];
            let mut touched_eid_heap = if self.num_experts > 512 {
                vec![0u8; self.num_experts]
            } else {
                Vec::new()
            };
            let touched_eid: &mut [u8] = if self.num_experts <= 512 {
                &mut touched_eid_stack[..self.num_experts]
            } else {
                &mut touched_eid_heap
            };

            for t in 0..batch {
                for k in 0..topk {
                    let flat = t * topk + k;
                    let eid = host_ids[flat] as usize;
                    let w = host_weights[flat];
                    let global_eid = layer_idx * self.num_experts + eid;
                    if touched_eid[eid] == 0 {
                        touched_eid[eid] = 1;
                        let crf_weight = if t == 0 { 1.0f32 } else { 0.35f32 };
                        c.meta[global_eid].touch(step, tick, crf_weight);
                    }

                    let vslot = c.meta[global_eid].vram_slot;
                    if vslot != INVALID_SLOT {
                        c.meta[global_eid].pin_count += 1;
                        c.vram_hits += 1;
                        c.win_vram_hits += 1;
                        pinned.push(global_eid);
                        let idx_t = gpu_tok_counts[t];
                        gpu_tok_slots[t * topk + idx_t] = vslot;
                        gpu_tok_weights[t * topk + idx_t] = w;
                        gpu_tok_counts[t] = idx_t + 1;
                        if idx_t + 1 > max_k_gpu {
                            max_k_gpu = idx_t + 1;
                        }
                        if first_valid_slot == INVALID_SLOT {
                            first_valid_slot = vslot;
                        }
                        continue;
                    }

                    c.step_cpu_candidates.push(global_eid as u32);
                    let b_idx = eid_to_bucket[eid];
                    if b_idx != u16::MAX {
                        missed_buckets[b_idx as usize].1.push((t, w));
                    } else {
                        let new_bi = missed_buckets.len();
                        eid_to_bucket[eid] = new_bi as u16;
                        let mut assigns = Vec::with_capacity(4);
                        assigns.push((t, w));
                        missed_buckets.push((eid, assigns));
                    }
                }
            }
        }

        let mut pcie_k = 0usize;
        if batch >= 3
            && missed_buckets.len() >= 2
            && bank.scratch_slots > 0
            && self.strata.pcie_frac > 0.0
        {
            missed_buckets.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()));
            let eligible = missed_buckets.iter().take_while(|b| b.1.len() >= 3).count();
            if eligible > 0 {
                let target_k = ((missed_buckets.len() as f32 * self.strata.pcie_frac).round() as usize)
                    .clamp(1, (missed_buckets.len() - 1).min(bank.scratch_slots));
                pcie_k = target_k.min(eligible);
            }
        }

        if pcie_k > 0 {
            for s in 0..pcie_k {
                let (eid, ref assigns) = missed_buckets[s];
                let global_eid = layer_idx * self.num_experts + eid;
                let (vslot, new_pin) = self.strata_stream_miss_to_vram(
                    bank,
                    layer_idx,
                    eid,
                    global_eid,
                    s,
                )?;
                if let Some(pin_eid) = new_pin {
                    pinned.push(pin_eid);
                }
                for &(t, w) in assigns {
                    let idx_t = gpu_tok_counts[t];
                    gpu_tok_slots[t * topk + idx_t] = vslot;
                    gpu_tok_weights[t * topk + idx_t] = w;
                    gpu_tok_counts[t] = idx_t + 1;
                    if idx_t + 1 > max_k_gpu {
                        max_k_gpu = idx_t + 1;
                    }
                    if first_valid_slot == INVALID_SLOT {
                        first_valid_slot = vslot;
                    }
                }
            }
        }

        let mut next_pred = [u32::MAX; 4];
        let mut next_pred_n = 0usize;
        if pcie_k < missed_buckets.len() {
            let mut c = self.cache.lock().unwrap();
            for (eid, assigns) in missed_buckets.into_iter().skip(pcie_k) {
                if next_pred_n < 4 {
                    next_pred[next_pred_n] = eid as u32;
                    next_pred_n += 1;
                }
                let global_eid = layer_idx * self.num_experts + eid;
                let n_assign = assigns.len() as u64;
                let rslot = c.meta[global_eid].ram_slot;
                let exp_ref = if rslot != INVALID_SLOT {
                    c.meta[global_eid].pin_count += 1;
                    c.ram_hits += n_assign;
                    c.win_ram_hits += n_assign;
                    pinned.push(global_eid);
                    CpuExpertRef::R4(c.ram_slots[rslot as usize].slab.as_ptr())
                } else if let Some((gate, up, down)) =
                    layer_src.raw_mmap_ptrs(eid, self.gate_bytes, self.down_bytes)
                {
                    c.mmap_hits += n_assign;
                    c.win_mmap_hits += n_assign;
                    CpuExpertRef::RawMmap { gate, up, down }
                } else {
                    c.ssd_misses += n_assign;
                    c.win_ssd_misses += n_assign;
                    let (_, mut_ptr) =
                        c.acquire_ram_slot_for_miss(global_eid, self.total_r4_blocks)?;
                    pinned.push(global_eid);
                    ssd_misses.push((eid, SyncMutPtr(mut_ptr)));
                    CpuExpertRef::R4(mut_ptr as *const BlockQ6KR4)
                };
                cpu_buckets.push((exp_ref, assigns));
            }
        }
        if self.strata.l3_prefetch && next_pred_n > 0 {
            if let Ok(mut g) = self.last_layer_misses.try_lock() {
                g[layer_idx] = next_pred;
            }
        }
        let _pin_guard = PinGuard::new(&self.cache, pinned);

        let gpu_has_hits = max_k_gpu > 0;
        if gpu_has_hits {
            let n_gpu = batch * max_k_gpu;
            let mut slots_padded = [first_valid_slot; MAX_VERIFY_BATCH * 16];
            let mut weights_padded = [0.0f32; MAX_VERIFY_BATCH * 16];
            for t in 0..batch {
                let cnt = gpu_tok_counts[t];
                for k in 0..cnt {
                    slots_padded[t * max_k_gpu + k] = gpu_tok_slots[t * topk + k];
                    weights_padded[t * max_k_gpu + k] = gpu_tok_weights[t * topk + k];
                }
            }
            let t_gpul = self.stats_log_enabled.then(std::time::Instant::now);
            let _ = bank.launch_verify_subset_bf16(
                xs_contig,
                batch,
                max_k_gpu,
                &slots_padded[..n_gpu],
                &weights_padded[..n_gpu],
            )?;
            if self.wddm_doorbell && !cpu_buckets.is_empty() {
                let _ = unsafe { sys::cuStreamQuery(cu_stream) };
            }
            if let Some(t0) = t_gpul {
                self.prof_gpu_launch_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }

        let cpu_has_hits = !cpu_buckets.is_empty();
        if cpu_has_hits {
            if !ssd_misses.is_empty() {
                let t_ssd = self.stats_log_enabled.then(std::time::Instant::now);
                self.fill_ssd_misses_parallel(layer_idx, &ssd_misses)?;
                if let Some(t0) = t_ssd {
                    self.prof_ssd_us
                        .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
            let t_cpu = self.stats_log_enabled.then(std::time::Instant::now);
            {
                let VramHotBank {
                    ref verify_x_f32,
                    ref mut h_verify_cpu_out,
                    ..
                } = *bank;
                self.compute_cpu_verify(
                    &verify_x_f32[..n_x],
                    batch,
                    &cpu_buckets,
                    &mut h_verify_cpu_out.as_mut_slice()[..n_x],
                );
            }
            if let Some(t0) = t_cpu {
                self.prof_cpu_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            check_cu(
                unsafe {
                    sys::cuMemcpyHtoDAsync_v2(
                        bank.d_verify_cpu_out_ptr,
                        bank.h_verify_cpu_out.as_ptr().cast(),
                        n_x * 4,
                        cu_stream,
                    )
                },
                "verify_cpu_out_h2d",
            )?;
        }

        Ok((shared_out, gpu_has_hits, cpu_has_hits))
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_overlapped_cuda_prefill<T, F>(
        &self,
        dev: &CudaDevice,
        layer_idx: usize,
        xs_contig: &Tensor,
        ids_u32: &Tensor,
        weights_f32: &Tensor,
        batch: usize,
        topk: usize,
        out_dtype: DType,
        launch_gpu_overlap: F,
    ) -> Result<(Tensor, T)>
    where
        F: FnOnce() -> Result<T>,
    {
        // Step 1 & 2: Fast zero-alloc pinned async verify path (`batch <= MAX_VERIFY_BATCH`, BF16),
        // eliminating ALL `cuMemAlloc`, blocking `memcpy_htod`, and `span=1558` empty-expert grids!
        let mut vguard = self.vram.lock().unwrap();
        let has_vram = vguard.is_some();
        let fast_verify = has_vram
            && batch <= MAX_VERIFY_BATCH
            && out_dtype == DType::BF16
            && topk <= 16
            && vguard.as_ref().is_some_and(|b| topk <= b.meta_max_k);

        if fast_verify {
            let bank = vguard.as_mut().unwrap();
            let stream = dev.cuda_stream();
            let cu_stream = stream.cu_stream();
            let (shared_out, gpu_has_hits, cpu_has_hits) = self.run_verify_with_bank(
                bank,
                layer_idx,
                xs_contig,
                ids_u32,
                weights_f32,
                batch,
                topk,
                cu_stream,
                &stream,
                false,
                launch_gpu_overlap,
            )?;
            let gpu_partial = if gpu_has_hits {
                Some(bank.d_verify_gpu_out_f32.narrow(0, 0, batch)?)
            } else {
                None
            };
            let cpu_partial = if cpu_has_hits {
                Some(bank.d_verify_cpu_out_f32.narrow(0, 0, batch)?)
            } else {
                None
            };
            drop(vguard);
            // STRATA L3 Software Prefetch: warm Zen 3 L3 cache for layer L+1's predicted misses!
            self.strata_prefetch_next_layer_l3(layer_idx + 1);

            if self.stats_log_enabled {
                self.prof_layers.fetch_add(1, Ordering::Relaxed);
            }

            let routed_f32 = match (gpu_partial, cpu_partial) {
                (Some(g), Some(c)) => (g + c)?,
                (Some(g), None) => g,
                (None, Some(c)) => c,
                (None, None) => {
                    Tensor::zeros((batch, self.hidden), DType::F32, &Device::Cuda(dev.clone()))?
                }
            };
            let routed_out = routed_f32.to_dtype(out_dtype)?;
            return Ok((routed_out, shared_out));
        }

        drop(vguard);
        // Large prefill path (`batch > MAX_VERIFY_BATCH` or non-BF16): grouped GEMM on GPU || CPU.
        let shared_out = launch_gpu_overlap()?;
        let host_x_f32 = xs_contig.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let host_ids = ids_u32.flatten_all()?.to_vec1::<u32>()?;
        let host_weights = weights_f32.flatten_all()?.to_vec1::<f32>()?;
        vguard = self.vram.lock().unwrap();

        // Step 3: Partition all `batch * topk` assignments into GPU VRAM hits vs CPU buckets.
        let mut by_expert: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); self.num_experts];
        for t in 0..batch {
            for k in 0..topk {
                let flat = t * topk + k;
                let eid = host_ids[flat] as usize;
                by_expert[eid].push((t, flat, host_weights[flat]));
            }
        }

        let mut gpu_hits: Vec<(u32, i32)> = Vec::new();
        let mut pcie_prefill: Vec<(usize, Vec<(usize, usize, f32)>)> = Vec::new();
        let mut cpu_buckets: Vec<(CpuExpertRef, Vec<(usize, f32)>)> = Vec::new();
        let mut ssd_misses: Vec<(usize, SyncMutPtr)> = Vec::new();
        let mut pinned = Vec::new();
        let layer_src = &self.layers[layer_idx];
        let scratch_cap = vguard.as_ref().map_or(0, |b| b.scratch_slots);
        let prefill_cpu_nt = self.strata.prefill_cpu_nt;

        {
            let mut c = self.cache.lock().unwrap();
            c.touch_tick += 1;

            for (eid, assigns) in by_expert.into_iter().enumerate() {
                if assigns.is_empty() {
                    continue;
                }
                let global_eid = layer_idx * self.num_experts + eid;
                // Do NOT touch CRF or push candidates during large prompt prefill (`batch > MAX_VERIFY_BATCH`):
                // OpenCode's 8K+ JSON tool schemas route to completely different experts than decode.

                let vslot = c.meta[global_eid].vram_slot;
                if has_vram && vslot != INVALID_SLOT {
                    c.meta[global_eid].pin_count += 1;
                    c.vram_hits += assigns.len() as u64;
                    pinned.push(global_eid);
                    for &(_, flat, _) in &assigns {
                        gpu_hits.push((vslot, flat as i32));
                    }
                    continue;
                }

                // STRATA GPU Prefill Streaming (`STRATA_PREFILL_CPU_SHARE`):
                // Heavy non-VRAM prefill experts (`assigns.len() > prefill_cpu_nt`) stream in 16-slot
                // waves over PCIe 4.0 DMA to RTX 4060 grouped GEMM (~20x faster than CPU), while
                // light tail experts (`<= prefill_cpu_nt`) run in parallel on our 7 Zen 3 physical cores!
                if has_vram
                    && scratch_cap > 0
                    && prefill_cpu_nt > 0
                    && assigns.len() > prefill_cpu_nt
                {
                    c.vram_hits += assigns.len() as u64;
                    pcie_prefill.push((eid, assigns));
                    continue;
                }

                // Skip pushing prefill-only misses to `step_cpu_candidates` so VRAM stays 100% decode-driven.

                let cpu_assigns: Vec<(usize, f32)> =
                    assigns.into_iter().map(|(t, _, w)| (t, w)).collect();
                let rslot = c.meta[global_eid].ram_slot;
                if rslot != INVALID_SLOT {
                    c.meta[global_eid].pin_count += 1;
                    c.ram_hits += cpu_assigns.len() as u64;
                    pinned.push(global_eid);
                    let ptr = c.ram_slots[rslot as usize].slab.as_ptr();
                    cpu_buckets.push((CpuExpertRef::R4(ptr), cpu_assigns));
                } else if let Some((gate, up, down)) =
                    layer_src.raw_mmap_ptrs(eid, self.gate_bytes, self.down_bytes)
                {
                    // Prefill/Verify Tier 2.5: stream directly via 4-row ASM Mmap AVX2 NY=4/2/1 GEMM
                    // (ZERO repack overhead, ZERO eviction thrashing -> 5x faster TTFT!).
                    c.mmap_hits += cpu_assigns.len() as u64;
                    cpu_buckets.push((CpuExpertRef::RawMmap { gate, up, down }, cpu_assigns));
                } else {
                    c.ssd_misses += cpu_assigns.len() as u64;
                    let (_, mut_ptr) =
                        c.acquire_ram_slot_for_miss(global_eid, self.total_r4_blocks)?;
                    pinned.push(global_eid);
                    ssd_misses.push((eid, SyncMutPtr(mut_ptr)));
                    cpu_buckets.push((
                        CpuExpertRef::R4(mut_ptr as *const BlockQ6KR4),
                        cpu_assigns,
                    ));
                }
            }
        }
        let _pin_guard = PinGuard::new(&self.cache, pinned);

        // Step 4: Launch GPU VRAM grouped GEMM + STRATA 16-slot PCIe streaming waves on RTX 4060.
        let gpu_partial = if let Some(bank) = vguard.as_mut() {
            let mut acc =
                bank.launch_prefill_subset(xs_contig, weights_f32, batch, topk, &gpu_hits)?;
            if !pcie_prefill.is_empty() && bank.scratch_slots > 0 {
                let mut wave_hits: Vec<(u32, i32)> = Vec::new();
                for wave in pcie_prefill.chunks(bank.scratch_slots) {
                    wave_hits.clear();
                    for (local_i, (eid, assigns)) in wave.iter().enumerate() {
                        let scratch_slot = bank.cache_slots + local_i;
                        bank.upload_expert_slot(scratch_slot, layer_src, *eid)?;
                        for &(_, flat, _) in assigns {
                            wave_hits.push((scratch_slot as u32, flat as i32));
                        }
                    }
                    if let Some(wave_out) =
                        bank.launch_prefill_subset(xs_contig, weights_f32, batch, topk, &wave_hits)?
                    {
                        acc = match acc {
                            Some(prev) => Some((prev + wave_out)?),
                            None => Some(wave_out),
                        };
                    }
                }
            }
            if self.wddm_doorbell && acc.is_some() && !cpu_buckets.is_empty() {
                let _ = unsafe { sys::cuStreamQuery(dev.cuda_stream().cu_stream()) };
            }
            acc
        } else {
            None
        };
        drop(vguard);

        // Step 5: Simultaneously execute all CPU buckets via NY=8/4/2/1 AVX2 GEMM on spinning threads!
        let cpu_partial = if !cpu_buckets.is_empty() {
            self.fill_ssd_misses_parallel(layer_idx, &ssd_misses)?;
            let mut cpu_out = vec![0.0f32; batch * self.hidden];
            self.compute_cpu_prefill(&host_x_f32, batch, &cpu_buckets, &mut cpu_out);
            Some(Tensor::from_vec(
                cpu_out,
                (batch, self.hidden),
                &Device::Cuda(dev.clone()),
            )?)
        } else {
            None
        };

        let routed_f32 = match (gpu_partial, cpu_partial) {
            (Some(g), Some(c)) => (g + c)?,
            (Some(g), None) => g,
            (None, Some(c)) => c,
            (None, None) => {
                Tensor::zeros((batch, self.hidden), DType::F32, &Device::Cuda(dev.clone()))?
            }
        };
        let routed_out = if out_dtype == DType::F32 {
            routed_f32
        } else {
            routed_f32.to_dtype(out_dtype)?
        };
        Ok((routed_out, shared_out))
    }
}

/// Zero-VRAM, 7-core Zen 3 AVX2 `Q8_0` MoE engine for the single Qwen4-Exp MTP sidecar layer
/// (`blk.40.ffn_{gate,up,down}_exps.weight`, 816 MiB mmap-backed -> 0 MiB VRAM!).
/// Reuses `MoeTieredEngine`'s existing physical-core-pinned `SpinPool` (zero extra threads,
/// zero Rayon contention, ~0.8 ms per MTP token vs ~20 ms on legacy CPU `MoEExperts`).
pub struct MtpQ8MoeEngine {
    archive: Arc<crate::GgufArchive>,
    shard_index: usize,
    gate_base: usize,
    up_base: usize,
    down_base: usize,
    gate_expert_bytes: usize,
    down_expert_bytes: usize,
    hidden: usize,
    inter: usize,
    num_experts: usize,
    main_engine: Arc<MoeTieredEngine>,
}

const Q8_0_BLOCK_BYTES: usize = 34; // f16 scale (2B) + 32 x i8 (32B)

#[inline]
fn quantize_row_q8_0(x: &[f32], out: &mut Vec<(f32, [i8; 32])>) {
    out.clear();
    for chunk in x.chunks_exact(32) {
        let mut amax = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 32];
        for i in 0..32 {
            qs[i] = (chunk[i] * inv_d).round().clamp(-127.0, 127.0) as i8;
        }
        out.push((d, qs));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn vec_dot_q8_0_row_avx2_fma(w_row: *const u8, x_q: &[(f32, [i8; 32])]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let n = x_q.len();
    let mut bi = 0usize;
    while bi + 1 < n {
        let bp0 = w_row.add(bi * Q8_0_BLOCK_BYTES);
        let bp1 = w_row.add((bi + 1) * Q8_0_BLOCK_BYTES);
        let (xd0, ref xqs0) = *x_q.get_unchecked(bi);
        let (xd1, ref xqs1) = *x_q.get_unchecked(bi + 1);
        let h0 = u16::from_le_bytes([*bp0, *bp0.add(1)]);
        let h1 = u16::from_le_bytes([*bp1, *bp1.add(1)]);
        let wd0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h0 as i32)));
        let wd1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h1 as i32)));

        let w0_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp0.add(2) as *const __m128i));
        let w0_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp0.add(18) as *const __m128i));
        let x0_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(xqs0.as_ptr() as *const __m128i));
        let x0_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(xqs0.as_ptr().add(16) as *const __m128i));
        let s0 = _mm256_add_epi32(_mm256_madd_epi16(w0_lo, x0_lo), _mm256_madd_epi16(w0_hi, x0_hi));
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(wd0 * xd0), acc0);

        let w1_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp1.add(2) as *const __m128i));
        let w1_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp1.add(18) as *const __m128i));
        let x1_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(xqs1.as_ptr() as *const __m128i));
        let x1_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(xqs1.as_ptr().add(16) as *const __m128i));
        let s1 = _mm256_add_epi32(_mm256_madd_epi16(w1_lo, x1_lo), _mm256_madd_epi16(w1_hi, x1_hi));
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(wd1 * xd1), acc1);
        bi += 2;
    }
    if bi < n {
        let bp = w_row.add(bi * Q8_0_BLOCK_BYTES);
        let (xd, ref xqs) = *x_q.get_unchecked(bi);
        let h = u16::from_le_bytes([*bp, *bp.add(1)]);
        let wd = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
        let w_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(2) as *const __m128i));
        let w_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(18) as *const __m128i));
        let x_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(xqs.as_ptr() as *const __m128i));
        let x_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(xqs.as_ptr().add(16) as *const __m128i));
        let s = _mm256_add_epi32(_mm256_madd_epi16(w_lo, x_lo), _mm256_madd_epi16(w_hi, x_hi));
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(wd * xd), acc0);
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s1 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s3)
}

/// Computes `m` (`1..=4`) tokens against ONE `Q8_0` weight row simultaneously so each weight block
/// is read from DRAM/L3 ONLY ONCE across all tokens sharing this MTP expert!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn vec_dot_q8_0_row_m_avx2_fma(
    w_row: *const u8,
    x_ptrs: &[*const (f32, [i8; 32])],
    n_blocks: usize,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let m = x_ptrs.len();
    if m == 1 {
        let x0 = std::slice::from_raw_parts(x_ptrs[0], n_blocks);
        out[0] = vec_dot_q8_0_row_avx2_fma(w_row, x0);
        return;
    }
    let mut accs = [_mm256_setzero_ps(); 8];
    let m_cap = m.min(8);
    for bi in 0..n_blocks {
        let bp = w_row.add(bi * Q8_0_BLOCK_BYTES);
        let h = u16::from_le_bytes([*bp, *bp.add(1)]);
        let wd = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)));
        let w_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(2) as *const __m128i));
        let w_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(18) as *const __m128i));
        for i in 0..m_cap {
            let (xd, ref xqs) = *x_ptrs[i].add(bi);
            let x_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(xqs.as_ptr() as *const __m128i));
            let x_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(xqs.as_ptr().add(16) as *const __m128i));
            let s = _mm256_add_epi32(_mm256_madd_epi16(w_lo, x_lo), _mm256_madd_epi16(w_hi, x_hi));
            accs[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(wd * xd), accs[i]);
        }
    }
    for i in 0..m_cap {
        let hi = _mm256_extractf128_ps(accs[i], 1);
        let lo = _mm256_castps256_ps128(accs[i]);
        let s1 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
        let s3 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        out[i] = _mm_cvtss_f32(s3);
    }
    for i in m_cap..m {
        let xi = std::slice::from_raw_parts(x_ptrs[i], n_blocks);
        out[i] = vec_dot_q8_0_row_avx2_fma(w_row, xi);
    }
}

#[inline]
unsafe fn vec_dot_q8_0_row_scalar(w_row: *const u8, x_q: &[(f32, [i8; 32])]) -> f32 {
    let mut sum = 0.0f32;
    for (bi, &(xd, ref xqs)) in x_q.iter().enumerate() {
        let bp = w_row.add(bi * Q8_0_BLOCK_BYTES);
        let wd = half::f16::from_le_bytes([*bp, *bp.add(1)]).to_f32();
        let wqs = bp.add(2) as *const i8;
        let mut isum = 0i32;
        for j in 0..32 {
            isum += (*wqs.add(j) as i32) * (xqs[j] as i32);
        }
        sum += (wd * xd) * (isum as f32);
    }
    sum
}

impl MtpQ8MoeEngine {
    pub fn try_new(
        archive: Arc<crate::GgufArchive>,
        mtp_prefix: &str,
        num_experts: usize,
        hidden: usize,
        inter: usize,
        main_engine: Arc<MoeTieredEngine>,
    ) -> Result<Option<Self>> {
        if hidden % 32 != 0 || inter % 32 != 0 {
            return Ok(None);
        }
        let g_name = format!("{mtp_prefix}.ffn_gate_exps.weight");
        let u_name = format!("{mtp_prefix}.ffn_up_exps.weight");
        let d_name = format!("{mtp_prefix}.ffn_down_exps.weight");
        let (Ok(gi), Ok(ui), Ok(di)) = (
            archive.tensor_info(&g_name),
            archive.tensor_info(&u_name),
            archive.tensor_info(&d_name),
        ) else {
            return Ok(None);
        };
        // GGML_TYPE_Q8_0 == 8
        if gi.dtype().raw() != 8 || ui.dtype().raw() != 8 || di.dtype().raw() != 8 {
            return Ok(None);
        }
        if gi.shard_index() != ui.shard_index() || gi.shard_index() != di.shard_index() {
            return Ok(None);
        }
        let (Some(gr), Some(ur), Some(dr)) = (gi.data_range(), ui.data_range(), di.data_range()) else {
            return Ok(None);
        };
        let gate_expert_bytes = inter * (hidden / 32) * Q8_0_BLOCK_BYTES;
        let down_expert_bytes = hidden * (inter / 32) * Q8_0_BLOCK_BYTES;
        if gr.len() < num_experts * gate_expert_bytes
            || ur.len() < num_experts * gate_expert_bytes
            || dr.len() < num_experts * down_expert_bytes
        {
            return Ok(None);
        }
        let shard_index = gi.shard_index();
        if archive.shard_bytes(shard_index).is_none() {
            return Ok(None);
        }
        Ok(Some(Self {
            archive,
            shard_index,
            gate_base: gr.start,
            up_base: ur.start,
            down_base: dr.start,
            gate_expert_bytes,
            down_expert_bytes,
            hidden,
            inter,
            num_experts,
            main_engine,
        }))
    }

    /// Zero-sync async pinned CUDA path for MTP Q8_0 routed experts (`batch <= MAX_VERIFY_BATCH`,
    /// BF16): reuses `main_engine`'s `VramHotBank` pinned verify staging buffers so `shared_expert`
    /// runs on RTX 4060 while D2H completes via `wait_event_low_latency` (eliminates 6 blocking
    /// `to_vec1()` syncs + 6 heap allocations per step!).
    #[cfg(feature = "cuda")]
    pub fn forward_cuda_overlapped<T, F>(
        &self,
        xs_flat: &Tensor,
        topk_ids: &Tensor,
        topk_weights: &Tensor,
        batch: usize,
        topk: usize,
        launch_gpu_overlap: F,
    ) -> Result<Option<(Tensor, T)>>
    where
        F: FnOnce() -> Result<T>,
    {
        if batch == 0
            || batch > MAX_VERIFY_BATCH
            || topk == 0
            || topk > 16
            || xs_flat.dtype() != DType::BF16
        {
            return Ok(None);
        }
        let Device::Cuda(dev) = xs_flat.device() else {
            return Ok(None);
        };
        let mut vguard = self.main_engine.vram.lock().unwrap();
        let Some(bank) = vguard.as_mut() else {
            return Ok(None);
        };
        if topk > bank.meta_max_k || self.hidden != bank.hidden {
            return Ok(None);
        }
        let xs_contig = xs_flat.contiguous()?;
        let ids_u32 = if topk_ids.dtype() == DType::U32 {
            topk_ids.contiguous()?
        } else {
            topk_ids.to_dtype(DType::U32)?.contiguous()?
        };
        let weights_f32 = if topk_weights.dtype() == DType::F32 {
            topk_weights.contiguous()?
        } else {
            topk_weights.to_dtype(DType::F32)?.contiguous()?
        };

        let stream = dev.cuda_stream();
        let cu_stream = stream.cu_stream();
        let n_x = batch * self.hidden;
        let n_k = batch * topk;

        {
            let (xs_s, xs_l) = xs_contig.storage_and_layout();
            let Storage::Cuda(xs_c) = &*xs_s else {
                unreachable!()
            };
            let (xp, _xg) = crate::utils::slice_ptr_on_stream(
                xs_c.as_cuda_slice::<half::bf16>()?,
                xs_l.start_offset(),
                &stream,
            );
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_verify_x_u16.as_mut_ptr().cast(),
                        xp,
                        n_x * 2,
                        cu_stream,
                    )
                },
                "mtp_q8_x_d2h",
            )?;

            let (id_s, id_l) = ids_u32.storage_and_layout();
            let Storage::Cuda(id_c) = &*id_s else {
                unreachable!()
            };
            let (idp, _idg) = crate::utils::slice_ptr_on_stream(
                id_c.as_cuda_slice::<u32>()?,
                id_l.start_offset(),
                &stream,
            );
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_verify_ids.as_mut_ptr().cast(),
                        idp,
                        n_k * 4,
                        cu_stream,
                    )
                },
                "mtp_q8_ids_d2h",
            )?;

            let (w_s, w_l) = weights_f32.storage_and_layout();
            let Storage::Cuda(w_c) = &*w_s else {
                unreachable!()
            };
            let (wp, _wg) = crate::utils::slice_ptr_on_stream(
                w_c.as_cuda_slice::<f32>()?,
                w_l.start_offset(),
                &stream,
            );
            check_cu(
                unsafe {
                    sys::cuMemcpyDtoHAsync_v2(
                        bank.h_verify_weights.as_mut_ptr().cast(),
                        wp,
                        n_k * 4,
                        cu_stream,
                    )
                },
                "mtp_q8_weights_d2h",
            )?;
        }

        check_cu(
            unsafe { sys::cuEventRecord(bank.sync_event, cu_stream) },
            "mtp_q8_event_record",
        )?;
        if self.main_engine.wddm_doorbell {
            let _ = unsafe { sys::cuStreamQuery(cu_stream) };
        }

        let shared_out = launch_gpu_overlap()?;
        wait_event_low_latency(bank.sync_event)?;

        {
            let VramHotBank {
                ref mut h_verify_x_u16,
                ref mut verify_x_f32,
                ref h_verify_ids,
                ref h_verify_weights,
                ref mut h_verify_cpu_out,
                ..
            } = *bank;
            bf16_u16_to_f32_fast(&h_verify_x_u16.as_slice()[..n_x], &mut verify_x_f32[..n_x]);
            self.forward_host(
                &verify_x_f32[..n_x],
                &h_verify_ids.as_slice()[..n_k],
                &h_verify_weights.as_slice()[..n_k],
                batch,
                topk,
                &mut h_verify_cpu_out.as_mut_slice()[..n_x],
            );
            // Convert F32 -> BF16 directly into pinned `h_verify_x_u16` (half the H2D bytes,
            // zero GPU cast kernel, zero CUDA tensor allocation!).
            let dst_bf16 = &mut h_verify_x_u16.as_mut_slice()[..n_x];
            let src_f32 = &h_verify_cpu_out.as_slice()[..n_x];
            for (d, &s) in dst_bf16.iter_mut().zip(src_f32.iter()) {
                *d = half::bf16::from_f32(s).to_bits();
            }
        }

        check_cu(
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    bank.d_verify_cpu_out_bf16_ptr,
                    bank.h_verify_x_u16.as_ptr().cast(),
                    n_x * 2,
                    cu_stream,
                )
            },
            "mtp_q8_out_bf16_h2d",
        )?;
        let out_bf16 = bank.d_verify_cpu_out_bf16.narrow(0, 0, batch)?;
        Ok(Some((out_bf16, shared_out)))
    }

    /// Runs `batch` tokens × `topk` active Q8_0 experts in parallel across `main_engine`'s 7
    /// physical-core-pinned Zen 3 AVX2+FMA+F16C workers (0 MiB VRAM):
    /// - Groups duplicate experts across `batch` (e.g. MTP refresh `rows=2..4`), reading each Q8_0
    ///   weight matrix from DRAM/L3 ONLY ONCE.
    /// - Phase 1 (Gate+Up+SiLU+Q8_0): 256-row halves (`2 * n_buckets` tasks -> balanced across 7 cores).
    /// - Phase 2 (Down+Accumulate): 7 exact disjoint output-row stripes writing directly into `out_f32`
    ///   (100% 7-core utilization, 0 locks, 0 temporary `partials` heap alloc!).
    pub fn forward_host(
        &self,
        xs_f32: &[f32],
        ids: &[u32],
        weights: &[f32],
        batch: usize,
        topk: usize,
        out_f32: &mut [f32],
    ) {
        let Some(shard_bytes) = self.archive.shard_bytes(self.shard_index) else {
            out_f32.fill(0.0);
            return;
        };
        if batch == 0 || topk == 0 {
            out_f32.fill(0.0);
            return;
        }
        let base_ptr = shard_bytes.as_ptr();
        let nb_h = self.hidden / 32;
        let nb_i = self.inter / 32;
        let gate_row_bytes = nb_h * Q8_0_BLOCK_BYTES;
        let down_row_bytes = nb_i * Q8_0_BLOCK_BYTES;

        // Reuse thread-local scratch slabs to eliminate per-call Vec heap allocations on the
        // 3x/step MTP hot path (`x_q_slab`, `tmp_q`, `inter_q_slab`, worker `mid_buf`/`q_tmp`).
        thread_local! {
            static MTP_HOST_SCRATCH: std::cell::RefCell<(
                Vec<(f32, [i8; 32])>,
                Vec<(f32, [i8; 32])>,
                Vec<(f32, [i8; 32])>,
            )> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            static MTP_WORKER_SCRATCH: std::cell::RefCell<(
                Vec<f32>,
                Vec<(f32, [i8; 32])>,
            )> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }

        // Group `(token, weight)` by `eid` so shared experts during MTP refresh read weights ONCE.
        let mut eid_map = [u16::MAX; 512];
        let mut buckets: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(batch * topk);
        for t in 0..batch {
            for k in 0..topk {
                let idx = t * topk + k;
                let eid = (ids[idx] as usize).min(self.num_experts - 1);
                let w = weights[idx];
                if eid < eid_map.len() && eid_map[eid] != u16::MAX {
                    buckets[eid_map[eid] as usize].1.push((t, w));
                } else {
                    let bi = buckets.len();
                    if eid < eid_map.len() {
                        eid_map[eid] = bi as u16;
                    }
                    let mut v = Vec::with_capacity(batch.min(4));
                    v.push((t, w));
                    buckets.push((eid, v));
                }
            }
        }
        let n_buckets = buckets.len();
        let mut b_assign_off = [0usize; 64];
        let mut total_assigns = 0usize;
        for (bi, (_, assigns)) in buckets.iter().enumerate() {
            if bi < b_assign_off.len() {
                b_assign_off[bi] = total_assigns;
            }
            total_assigns += assigns.len();
        }
        let b_assign_off_overflow: Vec<usize> = if n_buckets > b_assign_off.len() {
            let mut v = Vec::with_capacity(n_buckets);
            let mut acc = 0usize;
            for (_, assigns) in &buckets {
                v.push(acc);
                acc += assigns.len();
            }
            v
        } else {
            Vec::new()
        };
        let b_assign_off_ref: &[usize] = if b_assign_off_overflow.is_empty() {
            &b_assign_off[..n_buckets]
        } else {
            &b_assign_off_overflow
        };

        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2_fma = false;

        MTP_HOST_SCRATCH.with(|cell| {
            let mut guard = cell.borrow_mut();
            let (ref mut x_q_slab, ref mut tmp_q, ref mut inter_q_slab) = *guard;
            x_q_slab.clear();
            let need_xq = batch * nb_h;
            if x_q_slab.capacity() < need_xq {
                x_q_slab.reserve(need_xq - x_q_slab.len());
            }
            for t in 0..batch {
                quantize_row_q8_0(&xs_f32[t * self.hidden..(t + 1) * self.hidden], tmp_q);
                x_q_slab.extend_from_slice(tmp_q);
            }
            let need_iq = total_assigns * nb_i;
            if inter_q_slab.len() < need_iq {
                inter_q_slab.resize(need_iq, (0.0f32, [0i8; 32]));
            }

            let base_addr = base_ptr as usize;
            let x_q_addr = x_q_slab.as_ptr() as usize;
            let inter_q_mut_addr = inter_q_slab.as_mut_ptr() as usize;
            let out_base = SyncF32MutPtr(out_f32.as_mut_ptr());
            let hidden = self.hidden;
            let inter = self.inter;
            let gate_base = self.gate_base;
            let up_base = self.up_base;
            let down_base = self.down_base;
            let gate_exp_b = self.gate_expert_bytes;
            let down_exp_b = self.down_expert_bytes;
            let buckets_ref = &buckets;

            // Phase 1: Split `inter` (512) into 2 halves of 256 rows (= 8 Q8_0 blocks each) per bucket!
            let n_halves = if inter % 256 == 0 { inter / 256 } else { 1 };
            let half_rows = inter / n_halves;
            let half_q_blocks = half_rows / 32;
            let total_p1 = n_buckets * n_halves;
            let p1_cursor = AtomicUsize::new(0);

            self.main_engine.pool.execute(total_p1, |_tid, _n_act| {
                let mut g_vals = [0.0f32; 8];
                let mut u_vals = [0.0f32; 8];
                let mut x_ptrs = [std::ptr::null::<(f32, [i8; 32])>(); 8];
                let p_base = base_addr as *const u8;
                let x_base = x_q_addr as *const (f32, [i8; 32]);
                let iq_base = inter_q_mut_addr as *mut (f32, [i8; 32]);

                MTP_WORKER_SCRATCH.with(|wcell| {
                    let mut wguard = wcell.borrow_mut();
                    let (ref mut mid_buf, ref mut q_tmp) = *wguard;

                    loop {
                        let task_i = p1_cursor.fetch_add(1, Ordering::Relaxed);
                        if task_i >= total_p1 {
                            break;
                        }
                        let b_idx = task_i / n_halves;
                        let h = task_i % n_halves;
                        let (eid, ref assigns) = buckets_ref[b_idx];
                        let m = assigns.len();
                        let r0 = h * half_rows;
                        if m <= 8 {
                            for (i, &(tok, _)) in assigns.iter().enumerate() {
                                x_ptrs[i] = unsafe { x_base.add(tok * nb_h) };
                            }
                        }
                        let need = m * half_rows;
                        if mid_buf.len() < need {
                            mid_buf.resize(need, 0.0);
                        }
                        unsafe {
                            let g_exp = p_base.add(gate_base + eid * gate_exp_b + r0 * gate_row_bytes);
                            let u_exp = p_base.add(up_base + eid * gate_exp_b + r0 * gate_row_bytes);
                            for r in 0..half_rows {
                                let gp = g_exp.add(r * gate_row_bytes);
                                let up = u_exp.add(r * gate_row_bytes);
                                #[cfg(target_arch = "x86_64")]
                                if use_avx2_fma && m <= 8 {
                                    vec_dot_q8_0_row_m_avx2_fma(gp, &x_ptrs[..m], nb_h, &mut g_vals[..m]);
                                    vec_dot_q8_0_row_m_avx2_fma(up, &x_ptrs[..m], nb_h, &mut u_vals[..m]);
                                    for i in 0..m {
                                        let gv = g_vals[i];
                                        mid_buf[i * half_rows + r] = (gv / (1.0 + (-gv).exp())) * u_vals[i];
                                    }
                                    continue;
                                }
                                for (i, &(tok, _)) in assigns.iter().enumerate() {
                                    let xi = std::slice::from_raw_parts(x_base.add(tok * nb_h), nb_h);
                                    let gv = vec_dot_q8_0_row_scalar(gp, xi);
                                    let uv = vec_dot_q8_0_row_scalar(up, xi);
                                    mid_buf[i * half_rows + r] = (gv / (1.0 + (-gv).exp())) * uv;
                                }
                            }
                            let b_off = b_assign_off_ref[b_idx];
                            for i in 0..m {
                                quantize_row_q8_0(&mid_buf[i * half_rows..(i + 1) * half_rows], q_tmp);
                                let dst = std::slice::from_raw_parts_mut(
                                    iq_base.add((b_off + i) * nb_i + h * half_q_blocks),
                                    half_q_blocks,
                                );
                                dst.copy_from_slice(&q_tmp[..half_q_blocks]);
                            }
                        }
                    }
                });
            });

            // Phase 2: Exact disjoint row stripes of `hidden` across all 7 physical cores (0 locks!).
            let inter_q_const_addr = inter_q_slab.as_ptr() as usize;
            let n_workers = self.main_engine.pool.num_threads().min(hidden).max(1);
            self.main_engine.pool.execute(n_workers, |tid, n_act| {
                let r_start = (tid * hidden) / n_act;
                let r_end = ((tid + 1) * hidden) / n_act;
                if r_start >= r_end {
                    return;
                }
                let n_rows = r_end - r_start;
                for t in 0..batch {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            out_base.ptr().add(t * hidden + r_start),
                            n_rows,
                        )
                    };
                    dst.fill(0.0);
                }

                let mut d_vals = [0.0f32; 8];
                let mut iq_ptrs = [std::ptr::null::<(f32, [i8; 32])>(); 8];
                let p_base = base_addr as *const u8;
                let iq_base = inter_q_const_addr as *const (f32, [i8; 32]);

                for (b_idx, &(eid, ref assigns)) in buckets_ref.iter().enumerate() {
                    let m = assigns.len();
                    let b_off = b_assign_off_ref[b_idx];
                    if m <= 8 {
                        for i in 0..m {
                            iq_ptrs[i] = unsafe { iq_base.add((b_off + i) * nb_i) };
                        }
                    }
                    unsafe {
                        let d_exp = p_base.add(down_base + eid * down_exp_b + r_start * down_row_bytes);
                        for r in 0..n_rows {
                            let dp = d_exp.add(r * down_row_bytes);
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2_fma && m <= 8 {
                                vec_dot_q8_0_row_m_avx2_fma(dp, &iq_ptrs[..m], nb_i, &mut d_vals[..m]);
                                for (i, &(tok, w)) in assigns.iter().enumerate() {
                                    let p = out_base.ptr().add(tok * hidden + r_start + r);
                                    *p = d_vals[i].mul_add(w, *p);
                                }
                                continue;
                            }
                            for (i, &(tok, w)) in assigns.iter().enumerate() {
                                let iq = std::slice::from_raw_parts(iq_base.add((b_off + i) * nb_i), nb_i);
                                let dv = vec_dot_q8_0_row_scalar(dp, iq);
                                let p = out_base.ptr().add(tok * hidden + r_start + r);
                                *p = dv.mul_add(w, *p);
                            }
                        }
                    }
                }
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    use candle_core::backend::BackendDevice;
    use candle_core::quantized::k_quants::{BlockQ6K, GgmlType};

    fn make_synthetic_q6k_bytes(num_experts: usize, nrows: usize, k: usize, seed: u64) -> Vec<u8> {
        let nb = k / QK_K;
        let blocks_per_expert = nrows * nb;
        let mut out = vec![0u8; num_experts * blocks_per_expert * Q6K_BLOCK_BYTES];
        let mut s = seed;
        let mut next_f32 = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = ((s >> 40) as i32) - (1 << 23);
            (bits as f32) / ((1u32 << 23) as f32) * 0.25
        };

        let mut row_f32 = vec![0.0f32; QK_K];
        for b in 0..(num_experts * blocks_per_expert) {
            for v in &mut row_f32 {
                *v = next_f32();
            }
            let mut blk: BlockQ6K = unsafe { std::mem::zeroed() };
            BlockQ6K::from_float(&row_f32, std::slice::from_mut(&mut blk));
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    (&blk as *const BlockQ6K).cast::<u8>(),
                    Q6K_BLOCK_BYTES,
                )
            };
            out[b * Q6K_BLOCK_BYTES..(b + 1) * Q6K_BLOCK_BYTES].copy_from_slice(bytes);
        }
        out
    }

    fn dequant_expert(raw: &[u8], expert_idx: usize, nrows: usize, k: usize) -> Vec<f32> {
        let nb = k / QK_K;
        let exp_bytes = nrows * nb * Q6K_BLOCK_BYTES;
        let slice = &raw[expert_idx * exp_bytes..(expert_idx + 1) * exp_bytes];
        let mut out = vec![0.0f32; nrows * k];
        for r in 0..nrows {
            for b in 0..nb {
                let off = (r * nb + b) * Q6K_BLOCK_BYTES;
                let blk: BlockQ6K =
                    unsafe { std::ptr::read_unaligned(slice.as_ptr().add(off).cast::<BlockQ6K>()) };
                BlockQ6K::to_float(
                    std::slice::from_ref(&blk),
                    &mut out[r * k + b * QK_K..r * k + (b + 1) * QK_K],
                );
            }
        }
        out
    }

    fn reference_moe_f32(
        gate_raw: &[u8],
        up_raw: &[u8],
        down_raw: &[u8],
        x_f32: &[f32],
        topk_ids: &[u32],
        topk_weights: &[f32],
        batch: usize,
        topk: usize,
        hidden: usize,
        inter: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * hidden];
        for t in 0..batch {
            let x = &x_f32[t * hidden..(t + 1) * hidden];
            for k in 0..topk {
                let eid = topk_ids[t * topk + k] as usize;
                let w = topk_weights[t * topk + k];
                let gw = dequant_expert(gate_raw, eid, inter, hidden);
                let uw = dequant_expert(up_raw, eid, inter, hidden);
                let dw = dequant_expert(down_raw, eid, hidden, inter);

                let mut mid = vec![0.0f32; inter];
                for r in 0..inter {
                    let mut gs = 0.0f32;
                    let mut us = 0.0f32;
                    for c in 0..hidden {
                        gs += gw[r * hidden + c] * x[c];
                        us += uw[r * hidden + c] * x[c];
                    }
                    mid[r] = (gs / (1.0 + (-gs).exp())) * us;
                }
                for r in 0..hidden {
                    let mut ds = 0.0f32;
                    for c in 0..inter {
                        ds += dw[r * inter + c] * mid[c];
                    }
                    out[t * hidden + r] += w * ds;
                }
            }
        }
        out
    }

    fn dequant_q8k_vec(x: &[f32]) -> Vec<f32> {
        let nb = x.len() / QK_K;
        let mut q = vec![BlockQ8K::default(); nb];
        quantize_row_q8_k(x, &mut q);
        let mut out = vec![0.0f32; x.len()];
        for b in 0..nb {
            for i in 0..QK_K {
                out[b * QK_K + i] = f32::from(q[b].qs[i]) * q[b].d;
            }
        }
        out
    }

    fn reference_moe_q8k_exact(
        gate_raw: &[u8],
        up_raw: &[u8],
        down_raw: &[u8],
        x_f32: &[f32],
        topk_ids: &[u32],
        topk_weights: &[f32],
        batch: usize,
        topk: usize,
        hidden: usize,
        inter: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * hidden];
        for t in 0..batch {
            let xq = dequant_q8k_vec(&x_f32[t * hidden..(t + 1) * hidden]);
            for k in 0..topk {
                let eid = topk_ids[t * topk + k] as usize;
                let w = topk_weights[t * topk + k];
                let gw = dequant_expert(gate_raw, eid, inter, hidden);
                let uw = dequant_expert(up_raw, eid, inter, hidden);
                let dw = dequant_expert(down_raw, eid, hidden, inter);

                let mut mid = vec![0.0f32; inter];
                for r in 0..inter {
                    let mut gs = 0.0f32;
                    let mut us = 0.0f32;
                    for c in 0..hidden {
                        gs += gw[r * hidden + c] * xq[c];
                        us += uw[r * hidden + c] * xq[c];
                    }
                    mid[r] = (gs / (1.0 + (-gs).exp())) * us;
                }
                let mid_q = dequant_q8k_vec(&mid);
                for r in 0..hidden {
                    let mut ds = 0.0f32;
                    for c in 0..inter {
                        ds += dw[r * inter + c] * mid_q[c];
                    }
                    out[t * hidden + r] += w * ds;
                }
            }
        }
        out
    }

    fn error_metrics(got: &[f32], expected: &[f32]) -> (f32, f32, f32) {
        let mut max_abs = 0.0f32;
        let mut sq_err = 0.0f64;
        let mut sq_got = 0.0f64;
        let mut sq_ref = 0.0f64;
        let mut dot = 0.0f64;
        for (&a, &b) in got.iter().zip(expected.iter()) {
            let diff = a - b;
            max_abs = max_abs.max(diff.abs());
            sq_err += f64::from(diff) * f64::from(diff);
            sq_got += f64::from(a) * f64::from(a);
            sq_ref += f64::from(b) * f64::from(b);
            dot += f64::from(a) * f64::from(b);
        }
        let rms_rel = (sq_err / sq_ref.max(1e-12)).sqrt() as f32;
        let cosine = (dot / (sq_got.sqrt() * sq_ref.sqrt()).max(1e-12)) as f32;
        (max_abs, rms_rel, cosine)
    }

    #[test]
    fn cpu_tier_decode_and_prefill_match_candle_q6k_reference() -> Result<()> {
        let num_experts = 16;
        let hidden = 2048;
        let inter = 512;
        let topk = 8;

        let gate_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 101));
        let up_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 202));
        let down_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, hidden, inter, 303));

        let engine = MoeTieredEngine::new(
            MoeEngineConfig {
                num_layers: 1,
                num_experts,
                hidden_size: hidden,
                intermediate_size: inter,
                topk,
                ram_budget_bytes: Some(256 << 20),
                num_threads: Some(8),
            },
            vec![LayerExpertSource {
                gate: ExpertBacking::Memory {
                    data: Arc::clone(&gate_raw),
                    base_offset: 0,
                },
                up: ExpertBacking::Memory {
                    data: Arc::clone(&up_raw),
                    base_offset: 0,
                },
                down: ExpertBacking::Memory {
                    data: Arc::clone(&down_raw),
                    base_offset: 0,
                },
            }],
        )?;

        for &batch in &[1usize, 3, 9] {
            let mut x_f32 = vec![0.0f32; batch * hidden];
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = ((i as f32 * 0.137).sin()) * 0.6 + ((i as f32 * 0.031).cos()) * 0.3;
            }
            let mut ids = vec![0u32; batch * topk];
            let mut weights = vec![0.0f32; batch * topk];
            for t in 0..batch {
                let mut sum = 0.0f32;
                for k in 0..topk {
                    ids[t * topk + k] = ((t * 5 + k * 2) % num_experts) as u32;
                    let w = 0.05 + 0.03 * ((k + 1) as f32);
                    weights[t * topk + k] = w;
                    sum += w;
                }
                for k in 0..topk {
                    weights[t * topk + k] /= sum;
                }
            }

            let mut out = vec![0.0f32; batch * hidden];
            engine.forward_cpu_only(0, &x_f32, &ids, &weights, batch, topk, &mut out)?;
            let expected_q8k = reference_moe_q8k_exact(
                &gate_raw, &up_raw, &down_raw, &x_f32, &ids, &weights, batch, topk, hidden, inter,
            );
            let (exact_max_abs, exact_rms_rel, exact_cos) = error_metrics(&out, &expected_q8k);

            let expected_f32 = reference_moe_f32(
                &gate_raw, &up_raw, &down_raw, &x_f32, &ids, &weights, batch, topk, hidden, inter,
            );
            let (_, f32_rms_rel, f32_cos) = error_metrics(&out, &expected_f32);
            eprintln!(
                "[moe_engine cpu test] batch={batch} | vs Q8_K exact: max_abs={exact_max_abs:.2e} rms_rel={exact_rms_rel:.2e} cos={exact_cos:.7} | vs FP32: rms_rel={f32_rms_rel:.5} cos={f32_cos:.6}"
            );
            assert!(
                exact_rms_rel < 1e-4,
                "CPU MoE batch={batch} diverged from exact Q6_K x Q8_K reference: rms_rel={exact_rms_rel}"
            );
            assert!(
                f32_cos > 0.9995,
                "CPU MoE batch={batch} cosine vs FP32 too low: {f32_cos}"
            );
        }

        let st = engine.stats();
        assert!(st.ram_hits > 0 && st.ssd_misses > 0);
        Ok(())
    }

    #[test]
    fn class_lru_eviction_respects_budget_and_keeps_hot_experts() -> Result<()> {
        let num_experts = 16;
        let hidden = 512;
        let inter = 256;
        let topk = 2;

        let gate_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 11));
        let up_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 22));
        let down_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, hidden, inter, 33));
        let expert_bytes =
            ((inter / 4) * (hidden / QK_K) * 2 + (hidden / 4) * (inter / QK_K)) * 840;

        // Budget for exactly 4 RAM slots while 16 experts exist.
        let engine = MoeTieredEngine::new(
            MoeEngineConfig {
                num_layers: 1,
                num_experts,
                hidden_size: hidden,
                intermediate_size: inter,
                topk,
                ram_budget_bytes: Some(4 * expert_bytes),
                num_threads: Some(4),
            },
            vec![LayerExpertSource {
                gate: ExpertBacking::Memory {
                    data: Arc::clone(&gate_raw),
                    base_offset: 0,
                },
                up: ExpertBacking::Memory {
                    data: Arc::clone(&up_raw),
                    base_offset: 0,
                },
                down: ExpertBacking::Memory {
                    data: Arc::clone(&down_raw),
                    base_offset: 0,
                },
            }],
        )?;

        let x = vec![0.1f32; hidden];
        let mut out = vec![0.0f32; hidden];
        let w = [0.6f32, 0.4];

        // Make experts 0 and 1 very hot.
        for _ in 0..20 {
            engine.forward_cpu_only(0, &x, &[0, 1], &w, 1, topk, &mut out)?;
            engine.end_step(false);
        }
        // Stream cold experts 2..15 through the 4-slot pool.
        for e in (2..16).step_by(2) {
            engine.forward_cpu_only(0, &x, &[e as u32, (e + 1) as u32], &w, 1, topk, &mut out)?;
            engine.end_step(false);
        }

        let st = engine.stats();
        assert_eq!(st.resident_ram_slots, 4);
        assert!(st.ram_evictions >= 10);

        // Hot experts 0 and 1 must STILL be resident in RAM (protected by ClassLRU CRF!).
        let misses_before = engine.stats().ssd_misses;
        engine.forward_cpu_only(0, &x, &[0, 1], &w, 1, topk, &mut out)?;
        let misses_after = engine.stats().ssd_misses;
        assert_eq!(
            misses_before, misses_after,
            "Hot experts 0 & 1 should survive ClassLRU eviction!"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_vram_plus_cpu_hybrid_overlap_matches_q6k_reference() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let cuda_device = Device::Cuda(dev.clone());

        let num_experts = 16;
        let hidden = 2048;
        let inter = 512;
        let topk = 8;

        let gate_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 777));
        let up_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 888));
        let down_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, hidden, inter, 999));

        let engine = MoeTieredEngine::new(
            MoeEngineConfig {
                num_layers: 1,
                num_experts,
                hidden_size: hidden,
                intermediate_size: inter,
                topk,
                ram_budget_bytes: Some(256 << 20),
                num_threads: Some(12),
            },
            vec![LayerExpertSource {
                gate: ExpertBacking::Memory {
                    data: Arc::clone(&gate_raw),
                    base_offset: 0,
                },
                up: ExpertBacking::Memory {
                    data: Arc::clone(&up_raw),
                    base_offset: 0,
                },
                down: ExpertBacking::Memory {
                    data: Arc::clone(&down_raw),
                    base_offset: 0,
                },
            }],
        )?;

        // Allocate VRAM bank for 6 slots (~15 MB + 32 MB reserve = 64 MiB).
        let vram_slots = engine.init_vram_bank(&dev, 64 << 20)?;
        assert!(vram_slots >= 4, "expected >= 4 VRAM slots, got {vram_slots}");

        // Promote 4 of the 8 active experts (0, 2, 4, 6) to RTX 4060 VRAM; leave 1, 3, 5, 7 on CPU!
        for &eid in &[0usize, 2, 4, 6] {
            let slot = engine.promote_expert_to_vram(0, eid)?;
            assert!(slot.is_some());
        }

        // Test BOTH decode (batch=1) and prefill (batch=9) in BF16 with overlapped GPU shared_out!
        for &batch in &[1usize, 9] {
            let mut x_f32 = vec![0.0f32; batch * hidden];
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = ((i as f32 * 0.173).sin()) * 0.5 + ((i as f32 * 0.059).cos()) * 0.25;
            }
            let x_bf16_host: Vec<half::bf16> = x_f32.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let x_q_f32: Vec<f32> = x_bf16_host.iter().map(|v| v.to_f32()).collect();

            let mut ids = vec![0u32; batch * topk];
            let mut weights = vec![0.0f32; batch * topk];
            for t in 0..batch {
                let mut sum = 0.0f32;
                for k in 0..topk {
                    ids[t * topk + k] = ((t + k) % 12) as u32;
                    let w = 0.08 + 0.02 * (k as f32);
                    weights[t * topk + k] = w;
                    sum += w;
                }
                for k in 0..topk {
                    weights[t * topk + k] /= sum;
                }
            }

            let xs_gpu = Tensor::from_vec(x_bf16_host, (batch, hidden), &cuda_device)?;
            let ids_gpu = Tensor::from_vec(ids.clone(), (batch, topk), &cuda_device)?;
            let w_gpu = Tensor::from_vec(weights.clone(), (batch, topk), &cuda_device)?;

            let (routed_gpu, shared_gpu) = engine.forward_overlapped_cuda(
                0,
                &xs_gpu,
                &ids_gpu,
                &w_gpu,
                || xs_gpu.affine(0.5, 0.0),
            )?;
            let got = routed_gpu.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let shared_got = shared_gpu.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;

            // Verify overlapped GPU closure executed accurately.
            for i in 0..shared_got.len() {
                assert!((shared_got[i] - x_q_f32[i] * 0.5).abs() < 1e-2);
            }

            let expected = reference_moe_f32(
                &gate_raw, &up_raw, &down_raw, &x_q_f32, &ids, &weights, batch, topk, hidden, inter,
            );
            let (max_abs, rms_rel, cos) = error_metrics(&got, &expected);
            let st = engine.stats();
            eprintln!(
                "[moe_engine CUDA+CPU hybrid] batch={batch} | rms_rel={rms_rel:.5} cos={cos:.6} max_abs={max_abs:.4} | vram_hits={} ram_hits={} ssd_misses={}",
                st.vram_hits, st.ram_hits, st.ssd_misses
            );
            assert!(
                rms_rel < 0.02 && cos > 0.9995,
                "Hybrid CUDA+CPU MoE batch={batch} diverged: rms_rel={rms_rel} cos={cos}"
            );
            assert!(st.vram_hits > 0, "expected Tier-1 VRAM hits");
            assert!(
                st.ram_hits + st.ssd_misses > 0,
                "expected Tier-2/3 CPU executions alongside VRAM"
            );
        }

        // Verify periodic promotion works cleanly in end_step without error.
        engine.end_step(false);
        let st_after = engine.stats();
        assert!(
            st_after.resident_vram_slots > 4,
            "expected periodic end_step promotion to fill free VRAM slots (got {})",
            st_after.resident_vram_slots
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_vram_bank_graph_decode_multi_step_exactness() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let cuda_device = Device::Cuda(dev.clone());

        let num_experts = 16;
        let hidden = 2048;
        let inter = 512;
        let topk = 8;

        let gate_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 1337));
        let up_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 2448));
        let down_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, hidden, inter, 3559));

        let engine = MoeTieredEngine::new(
            MoeEngineConfig {
                num_layers: 1,
                num_experts,
                hidden_size: hidden,
                intermediate_size: inter,
                topk,
                ram_budget_bytes: Some(256 << 20),
                num_threads: Some(12),
            },
            vec![LayerExpertSource {
                gate: ExpertBacking::Memory {
                    data: Arc::clone(&gate_raw),
                    base_offset: 0,
                },
                up: ExpertBacking::Memory {
                    data: Arc::clone(&up_raw),
                    base_offset: 0,
                },
                down: ExpertBacking::Memory {
                    data: Arc::clone(&down_raw),
                    base_offset: 0,
                },
            }],
        )?;

        let vram_slots = engine.init_vram_bank(&dev, 96 << 20)?;
        assert!(vram_slots >= 8, "expected >= 8 VRAM slots, got {vram_slots}");
        for eid in 0..8 {
            assert!(engine.promote_expert_to_vram(0, eid)?.is_some());
        }
        let (d_gpu, d_cpu) = engine
            .vram_decode_partial_tensors()
            .expect("vram decode partials present");

        // Run 24 decode steps exercising k_gpu = 0..=8 (including repeated CUDA Graph replays!).
        for step in 0..24usize {
            let k_gpu_target = step % 9; // 0, 1, 2, ..., 8 (each hit 2-3 times -> capture + replay!)
            let mut x_f32 = vec![0.0f32; hidden];
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = (((i + step * 17) as f32 * 0.131).sin()) * 0.45
                    + (((i + step * 7) as f32 * 0.043).cos()) * 0.25;
            }
            let x_bf16_host: Vec<half::bf16> =
                x_f32.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let x_q_f32: Vec<f32> = x_bf16_host.iter().map(|v| v.to_f32()).collect();

            let mut ids = vec![0u32; topk];
            let mut weights = vec![0.0f32; topk];
            let mut sum = 0.0f32;
            for k in 0..topk {
                ids[k] = if k < k_gpu_target {
                    ((step + k) % 8) as u32
                } else {
                    (8 + ((step + k) % 8)) as u32
                };
                let w = 0.07 + 0.03 * ((k + step) % 5) as f32;
                weights[k] = w;
                sum += w;
            }
            for w in &mut weights {
                *w /= sum;
            }

            let xs_gpu = Tensor::from_vec(x_bf16_host, (1, hidden), &cuda_device)?;
            let ids_gpu = Tensor::from_vec(ids.clone(), (1, topk), &cuda_device)?;
            let w_gpu = Tensor::from_vec(weights.clone(), (1, topk), &cuda_device)?;

            let shared = engine
                .forward_overlapped_cuda_decode_partials(0, &xs_gpu, &ids_gpu, &w_gpu, topk, || {
                    xs_gpu.affine(0.25, 0.0)
                })?
                .expect("vram partials mode active");
            let combined = (&d_gpu + &d_cpu)?.to_dtype(DType::BF16)?;
            let got = combined.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let shared_got = shared.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for i in 0..hidden {
                assert!((shared_got[i] - x_q_f32[i] * 0.25).abs() < 1e-2);
            }

            let expected = reference_moe_f32(
                &gate_raw, &up_raw, &down_raw, &x_q_f32, &ids, &weights, 1, topk, hidden, inter,
            );
            let (max_abs, rms_rel, cos) = error_metrics(&got, &expected);
            assert!(
                rms_rel < 0.02 && cos > 0.9995,
                "step={step} k_gpu={k_gpu_target} diverged: rms_rel={rms_rel:.5} cos={cos:.6} max_abs={max_abs:.4}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_fast_verify_ragged_batches_match_q6k_reference() -> Result<()> {
        let dev = CudaDevice::new(0)?;
        let cuda_device = Device::Cuda(dev.clone());

        let num_experts = 16;
        let hidden = 2048;
        let inter = 512;
        let topk = 8;

        let gate_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 4041));
        let up_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 5052));
        let down_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 6063));

        let engine = MoeTieredEngine::new(
            MoeEngineConfig {
                num_layers: 1,
                num_experts,
                hidden_size: hidden,
                intermediate_size: inter,
                topk,
                ram_budget_bytes: Some(256 << 20),
                num_threads: Some(12),
            },
            vec![LayerExpertSource {
                gate: ExpertBacking::Memory {
                    data: Arc::clone(&gate_raw),
                    base_offset: 0,
                },
                up: ExpertBacking::Memory {
                    data: Arc::clone(&up_raw),
                    base_offset: 0,
                },
                down: ExpertBacking::Memory {
                    data: Arc::clone(&down_raw),
                    base_offset: 0,
                },
            }],
        )?;

        let vram_slots = engine.init_vram_bank(&dev, 96 << 20)?;
        assert!(vram_slots >= 8, "expected >= 8 VRAM slots, got {vram_slots}");
        // Experts 0..8 reside in VRAM; experts 8..16 reside on CPU -> exercises ragged splits!
        for eid in 0..8 {
            assert!(engine.promote_expert_to_vram(0, eid)?.is_some());
        }

        for &batch in &[2usize, 5, 9, 13] {
            let mut x_f32 = vec![0.0f32; batch * hidden];
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = ((i as f32 * 0.149).sin()) * 0.55 + ((i as f32 * 0.037).cos()) * 0.25;
            }
            let x_bf16_host: Vec<half::bf16> =
                x_f32.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let x_q_f32: Vec<f32> = x_bf16_host.iter().map(|v| v.to_f32()).collect();

            let mut ids = vec![0u32; batch * topk];
            let mut weights = vec![0.0f32; batch * topk];
            for t in 0..batch {
                // Deliberately test 0 GPU hits (t==0), all GPU hits (t==1), and ragged mixes!
                let gpu_cnt = match t {
                    0 => 0,
                    1 => topk,
                    _ => (t * 3) % (topk + 1),
                };
                let mut sum = 0.0f32;
                for k in 0..topk {
                    ids[t * topk + k] = if k < gpu_cnt {
                        ((t + k) % 8) as u32
                    } else {
                        (8 + ((t + k) % 8)) as u32
                    };
                    let w = 0.06 + 0.025 * ((k + 1) as f32);
                    weights[t * topk + k] = w;
                    sum += w;
                }
                for k in 0..topk {
                    weights[t * topk + k] /= sum;
                }
            }

            let xs_gpu = Tensor::from_vec(x_bf16_host, (batch, hidden), &cuda_device)?;
            let ids_gpu = Tensor::from_vec(ids.clone(), (batch, topk), &cuda_device)?;
            let w_gpu = Tensor::from_vec(weights.clone(), (batch, topk), &cuda_device)?;

            let (routed_gpu, shared_gpu) = engine.forward_overlapped_cuda(
                0,
                &xs_gpu,
                &ids_gpu,
                &w_gpu,
                || xs_gpu.affine(0.75, 0.0),
            )?;
            let got = routed_gpu.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let shared_got = shared_gpu.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            for i in 0..shared_got.len() {
                assert!((shared_got[i] - x_q_f32[i] * 0.75).abs() < 2e-2);
            }

            let expected = reference_moe_f32(
                &gate_raw, &up_raw, &down_raw, &x_q_f32, &ids, &weights, batch, topk, hidden, inter,
            );
            let (max_abs, rms_rel, cos) = error_metrics(&got, &expected);
            eprintln!(
                "[moe_engine fast_verify zero-alloc] batch={batch} | rms_rel={rms_rel:.5} cos={cos:.6} max_abs={max_abs:.4}"
            );
            assert!(
                rms_rel < 0.02 && cos > 0.9995,
                "Fast verify batch={batch} diverged: rms_rel={rms_rel} cos={cos}"
            );
        }
        Ok(())
    }

    #[test]
    fn direct_nvme_tier_matches_memory_exact() -> Result<()> {
        let num_experts = 8;
        let hidden = 512;
        let inter = 256;
        let topk = 4;

        let gate_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 7101));
        let up_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, inter, hidden, 7202));
        let down_raw = Arc::new(make_synthetic_q6k_bytes(num_experts, hidden, inter, 7303));

        // Write a real temp file with unaligned offsets (like real GGUF tensors!) to test DirectNvmeReader.
        let mut tmp_path = std::env::temp_dir();
        tmp_path.push(format!(
            "mistralrs_direct_nvme_moe_test_{}.bin",
            std::process::id()
        ));
        let off_g = 313usize; // intentionally unaligned!
        let off_u = off_g + gate_raw.len() + 77;
        let off_d = off_u + up_raw.len() + 123;
        let total_len = off_d + down_raw.len() + 512;
        let mut file_bytes = vec![0u8; total_len];
        file_bytes[off_g..off_g + gate_raw.len()].copy_from_slice(&gate_raw);
        file_bytes[off_u..off_u + up_raw.len()].copy_from_slice(&up_raw);
        file_bytes[off_d..off_d + down_raw.len()].copy_from_slice(&down_raw);
        std::fs::write(&tmp_path, &file_bytes).map_err(candle_core::Error::wrap)?;

        let reader = Arc::new(DirectNvmeReader::open(&tmp_path).map_err(candle_core::Error::wrap)?);
        let engine_nvme = MoeTieredEngine::new(
            MoeEngineConfig {
                num_layers: 1,
                num_experts,
                hidden_size: hidden,
                intermediate_size: inter,
                topk,
                ram_budget_bytes: Some(64 << 20),
                num_threads: Some(4),
            },
            vec![LayerExpertSource {
                gate: ExpertBacking::DirectNvme {
                    reader: Arc::clone(&reader),
                    base_offset: off_g as u64,
                },
                up: ExpertBacking::DirectNvme {
                    reader: Arc::clone(&reader),
                    base_offset: off_u as u64,
                },
                down: ExpertBacking::DirectNvme {
                    reader: Arc::clone(&reader),
                    base_offset: off_d as u64,
                },
            }],
        )?;
        let engine_mem = MoeTieredEngine::new(
            MoeEngineConfig {
                num_layers: 1,
                num_experts,
                hidden_size: hidden,
                intermediate_size: inter,
                topk,
                ram_budget_bytes: Some(64 << 20),
                num_threads: Some(4),
            },
            vec![LayerExpertSource {
                gate: ExpertBacking::Memory {
                    data: Arc::clone(&gate_raw),
                    base_offset: 0,
                },
                up: ExpertBacking::Memory {
                    data: Arc::clone(&up_raw),
                    base_offset: 0,
                },
                down: ExpertBacking::Memory {
                    data: Arc::clone(&down_raw),
                    base_offset: 0,
                },
            }],
        )?;

        for &batch in &[1usize, 5] {
            let mut x_f32 = vec![0.0f32; batch * hidden];
            for (i, v) in x_f32.iter_mut().enumerate() {
                *v = ((i as f32 * 0.19).sin()) * 0.5;
            }
            let mut ids = vec![0u32; batch * topk];
            let mut weights = vec![0.0f32; batch * topk];
            for t in 0..batch {
                for k in 0..topk {
                    ids[t * topk + k] = ((t + k * 2) % num_experts) as u32;
                    weights[t * topk + k] = 0.25;
                }
            }
            let mut out_nvme = vec![0.0f32; batch * hidden];
            let mut out_mem = vec![0.0f32; batch * hidden];
            engine_nvme.forward_cpu_only(0, &x_f32, &ids, &weights, batch, topk, &mut out_nvme)?;
            engine_mem.forward_cpu_only(0, &x_f32, &ids, &weights, batch, topk, &mut out_mem)?;
            let (max_abs, rms_rel, cos) = error_metrics(&out_nvme, &out_mem);
            eprintln!(
                "[moe_engine DirectNvme vs Memory] batch={batch} | max_abs={max_abs:.2e} rms_rel={rms_rel:.2e} cos={cos:.7}"
            );
            assert!(
                max_abs < 1e-6,
                "DirectNvme differed from Memory for batch={batch}: max_abs={max_abs}"
            );
        }

        drop(engine_nvme);
        drop(reader);
        let _ = std::fs::remove_file(&tmp_path);
        Ok(())
    }

    #[test]
    fn vram_promo_policy_recovers_on_domain_shift_and_locks_hot_core() {
        // Cold warmup (step <= 120): bounded STRATA Exchange-Rotation regardless of EMA.
        assert_eq!(vram_promo_policy(100, 100, 0.75), (2, 6, 1.8, 1.25));
        // New turn after prefill (steps_since_prefill <= 48 && ema < 0.72): rapid domain adaptation!
        assert_eq!(vram_promo_policy(500, 20, 0.68), (2, 6, 1.8, 1.25));
        // Post-warmup domain shift (ema < 0.65): immediately re-enters fast recovery.
        assert_eq!(vram_promo_policy(500, 120, 0.60), (2, 6, 1.8, 1.25));
        // Climb band (0.65 <= ema < 0.80): gentle refinement up to >= 80% VRAM hits.
        assert_eq!(vram_promo_policy(500, 120, 0.74), (4, 3, 2.6, 1.40));
        // Locked hot core (ema >= 0.80): zero-thrash steady state.
        assert_eq!(vram_promo_policy(500, 120, 0.84), (10, 2, 4.2, 1.70));
    }
}
