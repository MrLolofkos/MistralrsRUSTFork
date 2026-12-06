//! Direct-SSD quantized tensor storage.
//!
//! `DirectQuantized` keeps GGUF tensor bytes in the file and streams them through
//! small reusable buffers at matmul time instead of copying the whole tensor
//! into RAM. Reads use positioned I/O (`read_at`/`seek_read`), so no mmap and
//! no page-fault driven loading is involved.

use std::{
    any::{Any, TypeId},
    collections::{BTreeMap, HashMap},
    fs::File,
    sync::{Arc, Condvar, Mutex, MutexGuard},
};

use candle_core::{
    quantized::{
        k_quants::{self, GgmlType},
        GgmlDType, QuantizedType,
    },
    CpuStorage, DType, Device, Error, Result, Tensor,
};
use half::{bf16, f16};
use rayon::prelude::*;

/// One GGUF tensor's byte range inside a shard file.
#[derive(Clone, Debug)]
pub struct DirectTensor {
    pub file: Arc<File>,
    pub offset: u64,
    pub len: u64,
    pub dtype: GgmlDType,
    /// Logical dims, innermost last (`[n_experts, n_out, k]` for expert stacks).
    pub shape: Vec<usize>,
    pub(crate) cache: Arc<ExpertCache>,
}

#[cfg(windows)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let position = offset.checked_add(done as u64).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "GGUF read offset overflow",
            )
        })?;
        let n = match file.seek_read(&mut buf[done..], position) {
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short read on GGUF tensor",
            ));
        }
        done += n;
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

fn checked_product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::Msg("direct tensor size overflow".into()))
}

fn validate_block_type<T: GgmlType + 'static>() -> Result<()> {
    use k_quants::*;
    // GgmlType is not Pod: restrict byte writes to Candle's padding-free, all-bit-valid block types.
    let valid = match T::DTYPE {
        GgmlDType::F32 => TypeId::of::<T>() == TypeId::of::<f32>(),
        GgmlDType::F16 => TypeId::of::<T>() == TypeId::of::<f16>(),
        GgmlDType::BF16 => TypeId::of::<T>() == TypeId::of::<bf16>(),
        GgmlDType::Q4_0 => TypeId::of::<T>() == TypeId::of::<BlockQ4_0>(),
        GgmlDType::Q4_1 => TypeId::of::<T>() == TypeId::of::<BlockQ4_1>(),
        GgmlDType::Q5_0 => TypeId::of::<T>() == TypeId::of::<BlockQ5_0>(),
        GgmlDType::Q5_1 => TypeId::of::<T>() == TypeId::of::<BlockQ5_1>(),
        GgmlDType::Q8_0 => TypeId::of::<T>() == TypeId::of::<BlockQ8_0>(),
        GgmlDType::Q8_1 => TypeId::of::<T>() == TypeId::of::<BlockQ8_1>(),
        GgmlDType::Q2K => TypeId::of::<T>() == TypeId::of::<BlockQ2K>(),
        GgmlDType::Q3K => TypeId::of::<T>() == TypeId::of::<BlockQ3K>(),
        GgmlDType::Q4K => TypeId::of::<T>() == TypeId::of::<BlockQ4K>(),
        GgmlDType::Q5K => TypeId::of::<T>() == TypeId::of::<BlockQ5K>(),
        GgmlDType::Q6K => TypeId::of::<T>() == TypeId::of::<BlockQ6K>(),
        GgmlDType::Q8K => TypeId::of::<T>() == TypeId::of::<BlockQ8K>(),
    };
    if !valid {
        candle_core::bail!("unsupported direct block type for {:?}", T::DTYPE);
    }
    Ok(())
}

fn block_vec<T: GgmlType + 'static>(count: usize) -> Result<Vec<T>> {
    validate_block_type::<T>()?;
    checked_product(count, std::mem::size_of::<T>())?;
    let mut blocks = Vec::new();
    blocks.try_reserve_exact(count).map_err(Error::wrap)?;
    blocks.resize_with(count, T::zeros);
    Ok(blocks)
}

fn block_bytes_mut<T: GgmlType + 'static>(blocks: &mut [T]) -> Result<&mut [u8]> {
    validate_block_type::<T>()?;
    let len = checked_product(blocks.len(), std::mem::size_of::<T>())?;
    // SAFETY: validated types have no padding or invalid bit patterns; the typed slice owns all len bytes.
    Ok(unsafe { std::slice::from_raw_parts_mut(blocks.as_mut_ptr().cast::<u8>(), len) })
}

fn block_range<T: GgmlType + 'static>(
    src: &DirectTensor,
    block_start: usize,
    count: usize,
) -> Result<(u64, usize)> {
    validate_block_type::<T>()?;
    if src.dtype != T::DTYPE {
        candle_core::bail!(
            "direct tensor dtype {:?} does not match {:?}",
            src.dtype,
            T::DTYPE
        );
    }
    let start = checked_product(block_start, std::mem::size_of::<T>())?;
    let len = checked_product(count, std::mem::size_of::<T>())?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| Error::Msg("direct block range overflow".into()))?;
    if end as u64 > src.len {
        candle_core::bail!(
            "direct block range {start}..{end} exceeds {} bytes",
            src.len
        );
    }
    let offset = src
        .offset
        .checked_add(start as u64)
        .ok_or_else(|| Error::Msg("direct tensor offset overflow".into()))?;
    offset
        .checked_add(len as u64)
        .ok_or_else(|| Error::Msg("direct tensor end overflow".into()))?;
    Ok((offset, len))
}

fn read_blocks<T: GgmlType + 'static>(
    src: &DirectTensor,
    block_start: usize,
    buf: &mut [T],
) -> Result<()> {
    let (offset, _) = block_range::<T>(src, block_start, buf.len())?;
    read_exact_at(&src.file, block_bytes_mut(buf)?, offset).map_err(Error::wrap)
}

fn validate_tensor<T: GgmlType + 'static>(src: &DirectTensor) -> Result<usize> {
    validate_block_type::<T>()?;
    if src.dtype != T::DTYPE {
        candle_core::bail!(
            "direct tensor dtype {:?} does not match {:?}",
            src.dtype,
            T::DTYPE
        );
    }
    let k = src.shape.last().copied().unwrap_or(0);
    if src.shape.contains(&0) || k == 0 || k % T::BLCK_SIZE != 0 {
        candle_core::bail!(
            "invalid direct tensor shape {:?} for {:?}",
            src.shape,
            T::DTYPE
        );
    }
    let elements = src
        .shape
        .iter()
        .try_fold(1usize, |n, &d| checked_product(n, d))?;
    let blocks = elements / T::BLCK_SIZE;
    let len = checked_product(blocks, std::mem::size_of::<T>())?;
    if len as u64 != src.len {
        candle_core::bail!(
            "direct tensor byte len {} does not match shape {:?} {:?}",
            src.len,
            src.shape,
            T::DTYPE
        );
    }
    src.offset
        .checked_add(src.len)
        .ok_or_else(|| Error::Msg("direct tensor end overflow".into()))?;
    Ok(blocks)
}

// Hot expert blocks are kept in RAM; cold ones stream from the GGUF file.
const EXPERT_CACHE_BUDGET_BYTES: usize = 10 << 30;

type ExpertKey = (usize, u64, usize, TypeId);

struct ExpertCacheEntry {
    // Retaining identity prevents a reused Arc allocation address from hitting another file's data.
    _file: Arc<File>,
    data: Option<Arc<dyn Any + Send + Sync>>,
    byte_len: usize,
    tick_ref: u64,
}

#[derive(Default)]
struct ExpertCacheState {
    map: HashMap<ExpertKey, ExpertCacheEntry>,
    lru: BTreeMap<u64, ExpertKey>,
    tick: u64,
    // Includes reserved fills and pinned entries; pinned allocations cannot be evicted.
    bytes: usize,
}

impl ExpertCacheState {
    fn touch(&mut self, key: ExpertKey) {
        if self.tick == u64::MAX {
            let previous = std::mem::take(&mut self.lru);
            for (i, (_, key)) in previous.into_iter().enumerate() {
                let tick = i as u64 + 1;
                self.map.get_mut(&key).expect("LRU entry").tick_ref = tick;
                self.lru.insert(tick, key);
            }
            self.tick = self.map.len() as u64;
        }
        self.tick += 1;
        let entry = self.map.get_mut(&key).expect("cache entry");
        self.lru.remove(&entry.tick_ref);
        entry.tick_ref = self.tick;
        self.lru.insert(self.tick, key);
    }

    fn evict_one(&mut self) -> bool {
        let victim = self.lru.iter().find_map(|(&tick, &key)| {
            let entry = &self.map[&key];
            entry
                .data
                .as_ref()
                .filter(|data| Arc::strong_count(data) == 1)
                .map(|_| (tick, key))
        });
        if let Some((tick, key)) = victim {
            self.lru.remove(&tick);
            let entry = self.map.remove(&key).expect("LRU entry");
            self.bytes -= entry.byte_len;
            true
        } else {
            false
        }
    }
}

pub(crate) struct ExpertCache {
    state: Mutex<ExpertCacheState>,
    changed: Condvar,
    budget: usize,
}

impl std::fmt::Debug for ExpertCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertCache")
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}

impl ExpertCache {
    pub(crate) fn new() -> Self {
        Self::with_budget(EXPERT_CACHE_BUDGET_BYTES)
    }

    fn with_budget(budget: usize) -> Self {
        Self {
            state: Mutex::new(ExpertCacheState::default()),
            changed: Condvar::new(),
            budget,
        }
    }

    fn lock(&self) -> Result<MutexGuard<'_, ExpertCacheState>> {
        self.state
            .lock()
            .map_err(|_| Error::Msg("expert cache poisoned".into()))
    }

    fn blocks<T: GgmlType + 'static>(
        &self,
        src: &DirectTensor,
        block_start: usize,
        count: usize,
    ) -> Result<Arc<Vec<T>>> {
        let (offset, byte_len) = block_range::<T>(src, block_start, count)?;
        if byte_len == 0 || byte_len > self.budget {
            let mut data = block_vec::<T>(count)?;
            read_blocks(src, block_start, &mut data)?;
            return Ok(Arc::new(data));
        }
        let key = (
            Arc::as_ptr(&src.file) as usize,
            offset,
            byte_len,
            TypeId::of::<T>(),
        );
        let mut state = self.lock()?;
        loop {
            if let Some(entry) = state.map.get(&key) {
                if let Some(data) = &entry.data {
                    let data = Arc::clone(data)
                        .downcast::<Vec<T>>()
                        .map_err(|_| Error::Msg("expert cache block type mismatch".into()))?;
                    state.touch(key);
                    return Ok(data);
                }
            } else {
                while byte_len > self.budget - state.bytes && state.evict_one() {}
                if byte_len <= self.budget - state.bytes {
                    state.bytes += byte_len;
                    state.map.insert(
                        key,
                        ExpertCacheEntry {
                            _file: Arc::clone(&src.file),
                            data: None,
                            byte_len,
                            tick_ref: 0,
                        },
                    );
                    // Zero is not an active tick; touch must not remove another entry's LRU record.
                    state.touch(key);
                    break;
                }
            }
            state = self
                .changed
                .wait(state)
                .map_err(|_| Error::Msg("expert cache poisoned".into()))?;
        }
        drop(state);
        let mut fill = CacheFill {
            cache: self,
            key,
            active: true,
        };
        let mut data = block_vec::<T>(count)?;
        read_blocks(src, block_start, &mut data)?;
        let data = Arc::new(data);
        let mut state = self.lock()?;
        state.map.get_mut(&key).expect("reserved cache fill").data = Some(data.clone());
        state.touch(key);
        fill.active = false;
        drop(state);
        self.changed.notify_all();
        Ok(data)
    }
}

struct CacheFill<'a> {
    cache: &'a ExpertCache,
    key: ExpertKey,
    active: bool,
}

impl Drop for CacheFill<'_> {
    fn drop(&mut self) {
        if self.active {
            let mut state = self
                .cache
                .state
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if let Some(entry) = state.map.remove(&self.key) {
                state.bytes -= entry.byte_len;
                state.lru.remove(&entry.tick_ref);
            }
            drop(state);
            self.cache.changed.notify_all();
        }
    }
}

struct CacheNotify<'a>(&'a ExpertCache);

impl Drop for CacheNotify<'_> {
    fn drop(&mut self) {
        // Synchronize with waiters so releasing the last pin cannot lose a budget-available wakeup.
        let guard = self.0.state.lock().unwrap_or_else(|err| err.into_inner());
        self.0.changed.notify_all();
        drop(guard);
    }
}

/// Runs `f` on `count` consecutive `T` blocks starting at `block_start`, serving
/// them from the RAM cache when present and reading them from the file otherwise.
fn with_expert_blocks<T: GgmlType + 'static, R>(
    src: &DirectTensor,
    block_start: usize,
    count: usize,
    f: impl FnOnce(&[T]) -> R,
) -> Result<R> {
    // Drop data before notifying, including during unwinding, to release the cache pin.
    let _notify = CacheNotify(&src.cache);
    let data = src.cache.blocks::<T>(src, block_start, count)?;
    Ok(f(data.as_slice()))
}

fn quantize_lhs<T: GgmlType + 'static>(
    rows: usize,
    k: usize,
    lhs: &[f32],
) -> Result<Vec<T::VecDotType>>
where
    T::VecDotType: 'static,
{
    if k == 0 || k % T::BLCK_SIZE != 0 || T::BLCK_SIZE != T::VecDotType::BLCK_SIZE {
        candle_core::bail!("invalid direct matmul k {k} for {:?}", T::DTYPE);
    }
    if checked_product(rows, k)? != lhs.len() {
        candle_core::bail!("unexpected lhs length {} for {rows}x{k}", lhs.len());
    }
    let row_blocks = k / T::BLCK_SIZE;
    let mut blocks = block_vec::<T::VecDotType>(checked_product(rows, row_blocks)?)?;
    if T::DIRECT_COPY {
        T::VecDotType::direct_copy(lhs, &mut blocks);
    } else {
        blocks
            .par_chunks_mut(row_blocks)
            .zip(lhs.par_chunks(k))
            .for_each(|(dst, row)| T::VecDotType::from_float(row, dst));
    }
    Ok(blocks)
}

fn dot_row<T: GgmlType>(k: usize, rhs: &[T], lhs: &[T::VecDotType], dst: &mut [f32]) {
    let row_blocks = k / T::BLCK_SIZE;
    let n = dst.len();
    let n_quad = n & !3;
    for col in (0..n_quad).step_by(4) {
        let (d0, d1, d2, d3) = T::vec_dot_4(
            k,
            &rhs[col * row_blocks..(col + 1) * row_blocks],
            &rhs[(col + 1) * row_blocks..(col + 2) * row_blocks],
            &rhs[(col + 2) * row_blocks..(col + 3) * row_blocks],
            &rhs[(col + 3) * row_blocks..(col + 4) * row_blocks],
            lhs,
        );
        dst[col..col + 4].copy_from_slice(&[d0, d1, d2, d3]);
    }
    let n_tail = n - n_quad;
    if n_tail >= 2 {
        let (d0, d1) = T::vec_dot_2(
            k,
            &rhs[n_quad * row_blocks..(n_quad + 1) * row_blocks],
            &rhs[(n_quad + 1) * row_blocks..(n_quad + 2) * row_blocks],
            lhs,
        );
        dst[n_quad] = d0;
        dst[n_quad + 1] = d1;
    }
    if n_tail & 1 == 1 {
        dst[n - 1] = T::vec_dot(k, &rhs[(n - 1) * row_blocks..n * row_blocks], lhs);
    }
}

fn validate_matmul<T: GgmlType + 'static>(
    src: &DirectTensor,
    (m, k, n): (usize, usize, usize),
    lhs_len: usize,
    dst_len: usize,
) -> Result<()> {
    let total_blocks = validate_tensor::<T>(src)?;
    if k == 0 || k % T::BLCK_SIZE != 0 || src.shape.last() != Some(&k) || n == 0 {
        candle_core::bail!("invalid direct matmul shape ({m}, {k}, {n})");
    }
    if total_blocks != checked_product(n, k / T::BLCK_SIZE)? {
        candle_core::bail!(
            "direct tensor byte len {} does not match matmul shape ({m}, {k}, {n})",
            src.len
        );
    }
    if checked_product(m, k)? != lhs_len {
        candle_core::bail!("unexpected lhs length {lhs_len} for {m}x{k}");
    }
    let out_len = checked_product(m, n)?;
    if dst_len < out_len {
        candle_core::bail!("dst too small: {dst_len} < {out_len}");
    }
    Ok(())
}

/// Streaming counterpart of `k_quants::matmul` for file-backed rhs.
/// rhs layout matches candle: `n` rows of `k_in_blocks` consecutive `T` blocks.
fn stream_matmul<T: GgmlType + 'static>(
    src: &DirectTensor,
    mkn: (usize, usize, usize),
    lhs: &[f32],
    dst: &mut [f32],
) -> Result<()>
where
    T::VecDotType: 'static,
{
    let (m, k, n) = mkn;
    validate_matmul::<T>(src, mkn, lhs.len(), dst.len())?;
    let row_blocks = k / T::BLCK_SIZE;
    let lhs_b = quantize_lhs::<T>(m, k, lhs)?;
    if m == 0 {
        return Ok(());
    }
    let mut buf = block_vec::<T>(checked_product(n.min(4), row_blocks)?)?;
    for col in (0..n).step_by(4) {
        let cols = (n - col).min(4);
        let buf = &mut buf[..cols * row_blocks];
        read_blocks(src, col * row_blocks, buf)?;
        for row in 0..m {
            dot_row::<T>(
                k,
                buf,
                &lhs_b[row * row_blocks..(row + 1) * row_blocks],
                &mut dst[row * n + col..row * n + col + cols],
            );
        }
    }
    Ok(())
}

/// Quantized storage that reads blocks from the GGUF file on demand.
pub struct DirectQuantized<T: GgmlType> {
    src: DirectTensor,
    total_blocks: usize,
    materialized: Mutex<Option<Arc<Vec<T>>>>,
}

impl<T: GgmlType + 'static> DirectQuantized<T> {
    pub fn new(src: DirectTensor) -> Result<Self> {
        let total_blocks = validate_tensor::<T>(&src)?;
        Ok(Self {
            src,
            total_blocks,
            materialized: Mutex::new(None),
        })
    }

    fn materialize(&self) -> Result<*const u8> {
        let guard = self
            .materialized
            .lock()
            .map_err(|_| Error::Msg("direct tensor lock poisoned".into()))?;
        if let Some(data) = guard.as_ref() {
            return Ok(data.as_ptr().cast::<u8>());
        }
        drop(guard);
        let mut data = block_vec::<T>(self.total_blocks)?;
        read_blocks(&self.src, 0, &mut data)?;
        let mut guard = self
            .materialized
            .lock()
            .map_err(|_| Error::Msg("direct tensor lock poisoned".into()))?;
        let data = guard.get_or_insert_with(|| Arc::new(data));
        Ok(data.as_ptr().cast::<u8>())
    }
}

impl<T: GgmlType + 'static> QuantizedType for DirectQuantized<T>
where
    T::VecDotType: 'static,
{
    fn dtype(&self) -> GgmlDType {
        T::DTYPE
    }

    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        stream_matmul::<T>(&self.src, mkn, lhs, dst)
    }

    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        validate_matmul::<T>(&self.src, mkn, lhs.len(), dst.len())?;
        let out_len = checked_product(mkn.0, mkn.2)?;
        let lhs_f32: Vec<f32> = lhs.iter().map(|v| v.to_f32()).collect();
        let mut dst_f32 = vec![0f32; out_len];
        stream_matmul::<T>(&self.src, mkn, &lhs_f32, &mut dst_f32)?;
        for (d, s) in dst[..out_len].iter_mut().zip(dst_f32) {
            *d = f16::from_f32(s);
        }
        Ok(())
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        if hidden == 0 || hidden % T::BLCK_SIZE != 0 || self.src.shape.last() != Some(&hidden) {
            candle_core::bail!("invalid direct embedding hidden size {hidden}");
        }
        let row_blocks = hidden / T::BLCK_SIZE;
        if self.total_blocks != checked_product(rows, row_blocks)? {
            candle_core::bail!(
                "direct tensor has {} blocks, expected {rows}x{row_blocks}",
                self.total_blocks
            );
        }
        if let Some(&id) = ids.iter().find(|&&id| id as usize >= rows) {
            candle_core::bail!("embedding id {id} out of range for {rows} rows");
        }
        let mut out = vec![0f32; checked_product(ids.len(), hidden)?];
        let mut buf = block_vec::<T>(row_blocks)?;
        for (out_row, &row_id) in ids.iter().enumerate() {
            read_blocks(&self.src, row_id as usize * row_blocks, &mut buf)?;
            T::to_float(&buf, &mut out[out_row * hidden..(out_row + 1) * hidden]);
        }
        Ok(CpuStorage::F32(out))
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        if elem_count % T::BLCK_SIZE != 0 || elem_count / T::BLCK_SIZE != self.total_blocks {
            candle_core::bail!(
                "dequantize elem_count {elem_count} does not match tensor blocks {}",
                self.total_blocks
            );
        }
        let mut out = vec![0f32; elem_count];
        const CHUNK_BLOCKS: usize = 8192;
        let mut buf = block_vec::<T>(CHUNK_BLOCKS.min(self.total_blocks))?;
        for start in (0..self.total_blocks).step_by(CHUNK_BLOCKS) {
            let count = CHUNK_BLOCKS.min(self.total_blocks - start);
            read_blocks(&self.src, start, &mut buf[..count])?;
            T::to_float(
                &buf[..count],
                &mut out[start * T::BLCK_SIZE..(start + count) * T::BLCK_SIZE],
            );
        }
        Ok(CpuStorage::F32(out))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.src.len as usize
    }
    fn as_ptr(&self) -> *const u8 {
        self.materialize()
            .expect("failed to materialize direct tensor")
    }
    fn block_size(&self) -> usize {
        T::BLCK_SIZE
    }
    fn from_float(&mut self, _xs: &[f32]) {
        panic!("from_float is not supported for direct tensors")
    }
    fn from_float_imatrix(&mut self, _xs: &[f32], _w: &[f32], _n: usize) {
        panic!("from_float_imatrix is not supported for direct tensors")
    }
    fn size(&self) -> usize {
        self.src.len as usize
    }
}

fn box_direct<T: GgmlType + 'static>(src: DirectTensor) -> Result<Box<dyn QuantizedType>>
where
    T::VecDotType: 'static,
{
    Ok(Box::new(DirectQuantized::<T>::new(src)?))
}

/// Build file-backed quantized storage for supported ggml dtypes.
pub fn direct_quantized(dtype: GgmlDType, src: DirectTensor) -> Result<Box<dyn QuantizedType>> {
    use k_quants::*;
    Ok(match dtype {
        GgmlDType::F32 => box_direct::<f32>(src)?,
        GgmlDType::F16 => box_direct::<f16>(src)?,
        GgmlDType::BF16 => box_direct::<bf16>(src)?,
        GgmlDType::Q4_0 => box_direct::<BlockQ4_0>(src)?,
        GgmlDType::Q4_1 => box_direct::<BlockQ4_1>(src)?,
        GgmlDType::Q5_0 => box_direct::<BlockQ5_0>(src)?,
        GgmlDType::Q5_1 => box_direct::<BlockQ5_1>(src)?,
        GgmlDType::Q8_0 => box_direct::<BlockQ8_0>(src)?,
        GgmlDType::Q8_1 => box_direct::<BlockQ8_1>(src)?,
        GgmlDType::Q2K => box_direct::<BlockQ2K>(src)?,
        GgmlDType::Q3K => box_direct::<BlockQ3K>(src)?,
        GgmlDType::Q4K => box_direct::<BlockQ4K>(src)?,
        GgmlDType::Q5K => box_direct::<BlockQ5K>(src)?,
        GgmlDType::Q6K => box_direct::<BlockQ6K>(src)?,
        GgmlDType::Q8K => box_direct::<BlockQ8K>(src)?,
    })
}

/// dtype check helper mirroring `direct_quantized` coverage.
pub fn direct_supported(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::F32
            | GgmlDType::F16
            | GgmlDType::BF16
            | GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0
            | GgmlDType::Q8_1
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
            | GgmlDType::Q8K
    )
}

struct MoeInput<'a> {
    n_experts: usize,
    n_out: usize,
    k: usize,
    lhs: &'a [f32],
    lhs_rows: usize,
    ids: &'a [u32],
    batch: usize,
    topk: usize,
    per_route: bool,
}

fn indexed_moe_typed<T: GgmlType + 'static>(
    src: &DirectTensor,
    input: &MoeInput<'_>,
) -> Result<Vec<f32>>
where
    T::VecDotType: 'static,
{
    let &MoeInput {
        n_experts,
        n_out,
        k,
        lhs,
        lhs_rows,
        ids,
        batch,
        topk,
        per_route,
    } = input;
    let total_blocks = validate_tensor::<T>(src)?;
    if src.shape != [n_experts, n_out, k] || topk == 0 || n_out == 0 {
        candle_core::bail!("invalid direct MoE shape or zero topk");
    }
    let pairs = checked_product(batch, topk)?;
    if ids.len() != pairs || lhs_rows != if per_route { pairs } else { batch } {
        candle_core::bail!("direct MoE routing dimensions do not match input rows");
    }
    if let Some(&id) = ids.iter().find(|&&id| id as usize >= n_experts) {
        candle_core::bail!("expert index {id} out of range for {n_experts} experts");
    }
    let row_blocks = k / T::BLCK_SIZE;
    let expert_blocks = checked_product(n_out, row_blocks)?;
    if total_blocks != checked_product(n_experts, expert_blocks)? {
        candle_core::bail!("direct MoE block count mismatch");
    }
    let lhs_b = quantize_lhs::<T>(lhs_rows, k, lhs)?;
    let mut dst = vec![0f32; checked_product(pairs, n_out)?];
    dst.par_chunks_mut(n_out)
        .zip(ids.par_iter())
        .enumerate()
        .try_for_each(|(pair, (dst, &id))| {
            let row = if per_route { pair } else { pair / topk };
            with_expert_blocks::<T, ()>(src, id as usize * expert_blocks, expert_blocks, |rhs| {
                dot_row::<T>(
                    k,
                    rhs,
                    &lhs_b[row * row_blocks..(row + 1) * row_blocks],
                    dst,
                );
            })
        })?;
    Ok(dst)
}

/// Indexed MoE forward over a file-backed `[n_experts, n_out, k]` weight stack.
/// Only the routed experts' bytes are read from disk.
pub fn indexed_moe_forward(src: &DirectTensor, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
    let [n_experts, n_out, k] = match src.shape.as_slice() {
        [e, n, kk] if *e > 0 && *n > 0 && *kk > 0 => [*e, *n, *kk],
        shape => candle_core::bail!("direct MoE weight must be nonempty rank-3, got {shape:?}"),
    };
    let (batch, topk) = ids.dims2()?;
    if topk == 0 {
        candle_core::bail!("direct MoE topk must be nonzero");
    }
    if ids.dtype() != DType::U32 {
        candle_core::bail!("direct MoE expert ids must have dtype U32");
    }
    let (lhs_rows, per_route) = match x.dims() {
        [b, kk] if *b == batch && *kk == k => (batch, false),
        [b, 1, kk] if *b == batch && *kk == k => (batch, false),
        [b, t, kk] if *b == batch && *t == topk && *kk == k => {
            (checked_product(batch, topk)?, true)
        }
        shape => candle_core::bail!(
            "direct MoE input {shape:?} must be [{batch}, {k}], [{batch}, 1, {k}] or [{batch}, {topk}, {k}]"
        ),
    };
    let x = x.to_dtype(DType::F32)?.contiguous()?;
    let lhs: Vec<f32> = x.flatten_all()?.to_vec1()?;
    let ids_u32 = ids.contiguous()?.flatten_all()?.to_vec1::<u32>()?;
    let input = MoeInput {
        n_experts,
        n_out,
        k,
        lhs: &lhs,
        lhs_rows,
        ids: &ids_u32,
        batch,
        topk,
        per_route,
    };
    macro_rules! run {
        ($t:ty) => {
            indexed_moe_typed::<$t>(src, &input)?
        };
    }
    let dst = match src.dtype {
        GgmlDType::F32 => run!(f32),
        GgmlDType::F16 => run!(f16),
        GgmlDType::BF16 => run!(bf16),
        GgmlDType::Q4_0 => run!(k_quants::BlockQ4_0),
        GgmlDType::Q4_1 => run!(k_quants::BlockQ4_1),
        GgmlDType::Q5_0 => run!(k_quants::BlockQ5_0),
        GgmlDType::Q5_1 => run!(k_quants::BlockQ5_1),
        GgmlDType::Q8_0 => run!(k_quants::BlockQ8_0),
        GgmlDType::Q8_1 => run!(k_quants::BlockQ8_1),
        GgmlDType::Q2K => run!(k_quants::BlockQ2K),
        GgmlDType::Q3K => run!(k_quants::BlockQ3K),
        GgmlDType::Q4K => run!(k_quants::BlockQ4K),
        GgmlDType::Q5K => run!(k_quants::BlockQ5K),
        GgmlDType::Q6K => run!(k_quants::BlockQ6K),
        GgmlDType::Q8K => run!(k_quants::BlockQ8K),
    };
    Tensor::from_vec(dst, (batch, topk, n_out), &Device::Cpu)
}

// ============================================================================
// Pure-Rust Win32 Direct NVMe I/O (FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING + IOCP)
// ============================================================================

pub use nvme_io::{DirectIoBuffer, DirectIoRequest, DirectNvmeReader, DIRECT_IO_ALIGN};

mod nvme_io {
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use std::fmt;
    use std::io;
    use std::path::Path;
    use std::ptr::NonNull;

    /// Default 4 KiB page/sector alignment used for Direct NVMe I/O buffers.
    pub const DIRECT_IO_ALIGN: usize = 4096;

    /// Per-channel scratch buffer capacity retained across calls (zero per-call heap
    /// allocations for single reads and batches whose aligned footprint is `<= 4 MiB`).
    #[cfg(target_os = "windows")]
    const SCRATCH_RETAIN_BYTES: usize = 4 * 1024 * 1024;

    /// Maximum single overlapped `ReadFile` transfer size (32 MiB, strictly below `u32::MAX`).
    #[cfg(target_os = "windows")]
    const MAX_SINGLE_IO_BYTES: usize = 32 * 1024 * 1024;

    /// Maximum concurrent in-flight overlapped `ReadFile` commands submitted per IOCP wave.
    #[cfg(target_os = "windows")]
    const MAX_BATCH_QD: usize = 64;

    /// Soft cap on packed bounce-buffer bytes per IOCP wave when batching many large unaligned ops.
    #[cfg(target_os = "windows")]
    const MAX_BATCH_SCRATCH_BYTES: usize = 16 * 1024 * 1024;

    /// Maximum number of idle per-thread `(File, IOCP, DirectIoBuffer)` channels retained per reader.
    #[cfg(target_os = "windows")]
    const MAX_POOLED_CHANNELS: usize = 64;

    #[inline]
    fn align_up_usize(val: usize, align: usize) -> io::Result<usize> {
        debug_assert!(align.is_power_of_two());
        let mask = align - 1;
        val.checked_add(mask).map(|v| v & !mask).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "direct I/O buffer size alignment overflow",
            )
        })
    }

    #[inline]
    fn align_up_u64(val: u64, align: usize) -> io::Result<u64> {
        debug_assert!(align.is_power_of_two());
        let mask = (align as u64) - 1;
        val.checked_add(mask).map(|v| v & !mask).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "direct I/O file offset alignment overflow",
            )
        })
    }

    /// One positioned read request within a concurrent [`DirectNvmeReader::read_batch_async`] batch.
    pub struct DirectIoRequest<'a> {
        pub offset: u64,
        pub dst: &'a mut [u8],
    }

    impl fmt::Debug for DirectIoRequest<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("DirectIoRequest")
                .field("offset", &self.offset)
                .field("len", &self.dst.len())
                .finish()
        }
    }

    /// 4 KiB page-aligned reusable scratch buffer backed by `std::alloc::alloc_zeroed` / `dealloc`.
    ///
    /// Both `as_ptr()` and `capacity()` are exact multiples of `alignment()` (default 4096 bytes),
    /// enabling direct zero-copy NVMe DMA via [`DirectNvmeReader::read_aligned_into`].
    pub struct DirectIoBuffer {
        ptr: NonNull<u8>,
        cap: usize,
        align: usize,
    }

    // SAFETY: `DirectIoBuffer` uniquely owns its heap allocation, identical to `Vec<u8>`.
    unsafe impl Send for DirectIoBuffer {}
    unsafe impl Sync for DirectIoBuffer {}

    impl fmt::Debug for DirectIoBuffer {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("DirectIoBuffer")
                .field("ptr", &self.ptr)
                .field("capacity", &self.cap)
                .field("alignment", &self.align)
                .finish()
        }
    }

    impl DirectIoBuffer {
        /// Allocates a 4 KiB page-aligned buffer with at least `capacity` bytes (rounded up to 4 KiB).
        pub fn new(capacity: usize) -> io::Result<Self> {
            Self::with_capacity_and_align(capacity, DIRECT_IO_ALIGN)
        }

        /// Alias for [`Self::new`]: allocates a 4 KiB page-aligned buffer with at least `capacity` bytes.
        pub fn with_capacity(capacity: usize) -> io::Result<Self> {
            Self::with_capacity_and_align(capacity, DIRECT_IO_ALIGN)
        }

        /// Allocates a buffer aligned to `align` bytes (must be a power of two `>= 512`).
        /// Capacity is rounded up to a multiple of `align` (or stays 0 when `capacity == 0`).
        pub fn with_capacity_and_align(capacity: usize, align: usize) -> io::Result<Self> {
            if !align.is_power_of_two() || align < 512 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("DirectIoBuffer alignment {align} must be a power of two >= 512"),
                ));
            }
            if capacity == 0 {
                // Non-null aligned dangling pointer; never dereferenced for len == 0 or deallocated.
                let ptr = NonNull::new(std::ptr::without_provenance_mut::<u8>(align))
                    .expect("nonzero power-of-two alignment");
                return Ok(Self { ptr, cap: 0, align });
            }
            let rounded_cap = align_up_usize(capacity, align)?;
            let layout = Layout::from_size_align(rounded_cap, align).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid DirectIoBuffer layout: size={rounded_cap}, align={align}"),
                )
            })?;
            // SAFETY: `rounded_cap > 0` and `layout` is valid. Zeroing avoids uninitialized-byte UB
            // when exposing `&[u8]` / `&mut [u8]` slices and pre-faults pages for DMA.
            let raw = unsafe { alloc_zeroed(layout) };
            let ptr = NonNull::new(raw).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!("failed to allocate {rounded_cap}-byte aligned DirectIoBuffer"),
                )
            })?;
            Ok(Self {
                ptr,
                cap: rounded_cap,
                align,
            })
        }

        /// Ensures the buffer can hold at least `min_capacity` bytes, preserving existing bytes
        /// in `0..old_capacity` and zero-initializing any newly grown tail.
        pub fn ensure_capacity(&mut self, min_capacity: usize) -> io::Result<()> {
            if min_capacity <= self.cap {
                return Ok(());
            }
            let next = Self::with_capacity_and_align(min_capacity, self.align)?;
            if self.cap > 0 {
                // SAFETY: Both allocations are disjoint and valid for `self.cap` bytes (`self.cap < next.cap`).
                unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), next.ptr.as_ptr(), self.cap);
                }
            }
            *self = next;
            Ok(())
        }

        #[inline]
        pub fn capacity(&self) -> usize {
            self.cap
        }

        #[inline]
        pub fn alignment(&self) -> usize {
            self.align
        }

        #[inline]
        pub fn as_ptr(&self) -> *const u8 {
            self.ptr.as_ptr()
        }

        #[inline]
        pub fn as_mut_ptr(&mut self) -> *mut u8 {
            self.ptr.as_ptr()
        }

        /// Returns a shared slice over the first `len` bytes (`len <= self.capacity()`).
        #[inline]
        pub fn as_slice(&self, len: usize) -> &[u8] {
            assert!(
                len <= self.cap,
                "DirectIoBuffer slice length {len} exceeds capacity {}",
                self.cap
            );
            // SAFETY: `self.ptr` is non-null, aligned, and initialized for `self.cap` bytes.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
        }

        /// Returns a mutable slice over the first `len` bytes (`len <= self.capacity()`).
        #[inline]
        pub fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
            assert!(
                len <= self.cap,
                "DirectIoBuffer slice length {len} exceeds capacity {}",
                self.cap
            );
            // SAFETY: `self.ptr` is non-null, aligned, uniquely borrowed, and initialized for `self.cap` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
        }

        #[inline]
        pub fn as_full_slice(&self) -> &[u8] {
            self.as_slice(self.cap)
        }

        #[inline]
        pub fn as_full_mut_slice(&mut self) -> &mut [u8] {
            self.as_mut_slice(self.cap)
        }
    }

    impl Drop for DirectIoBuffer {
        fn drop(&mut self) {
            if self.cap > 0 {
                // SAFETY: `self.ptr` was allocated with `Layout::from_size_align(self.cap, self.align)`.
                let layout = unsafe { Layout::from_size_align_unchecked(self.cap, self.align) };
                unsafe { dealloc(self.ptr.as_ptr(), layout) };
            }
        }
    }

    fn validate_aligned_args(
        file_len: u64,
        align: usize,
        aligned_offset: u64,
        aligned_dst: &[u8],
    ) -> io::Result<usize> {
        let align_u64 = align as u64;
        if aligned_offset % align_u64 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("aligned_offset {aligned_offset} is not a multiple of sector size {align}"),
            ));
        }
        if aligned_dst.len() % align != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "aligned_dst length {} is not a multiple of sector size {align}",
                    aligned_dst.len()
                ),
            ));
        }
        if (aligned_dst.as_ptr() as usize) % align != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "aligned_dst pointer {:p} is not aligned to sector size {align}",
                    aligned_dst.as_ptr()
                ),
            ));
        }
        if aligned_dst.is_empty() {
            if aligned_offset > file_len {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("offset {aligned_offset} exceeds file length {file_len}"),
                ));
            }
            return Ok(0);
        }
        let end = aligned_offset
            .checked_add(aligned_dst.len() as u64)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "aligned direct read range overflow",
                )
            })?;
        let padded_file_end = align_up_u64(file_len, align)?;
        if aligned_offset >= file_len || end > padded_file_end {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "aligned direct read [{aligned_offset}..{end}) exceeds file length {file_len}"
                ),
            ));
        }
        let valid_bytes = (file_len - aligned_offset).min(aligned_dst.len() as u64) as usize;
        Ok(valid_bytes)
    }

    // ========================================================================
    // Windows implementation: FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING + IOCP
    // ========================================================================
    #[cfg(target_os = "windows")]
    mod platform {
        use super::*;
        use std::ffi::c_void;
        use std::os::windows::ffi::OsStrExt;
        use std::sync::Mutex;

        type Handle = *mut c_void;
        type Bool = i32;
        type Dword = u32;
        type UlongPtr = usize;

        const INVALID_HANDLE_VALUE: Handle = (-1isize) as Handle;
        const GENERIC_READ: Dword = 0x8000_0000;
        const FILE_SHARE_READ: Dword = 0x0000_0001;
        const FILE_SHARE_WRITE: Dword = 0x0000_0002;
        const FILE_SHARE_DELETE: Dword = 0x0000_0004;
        const OPEN_EXISTING: Dword = 3;
        const FILE_FLAG_OVERLAPPED: Dword = 0x4000_0000;
        const FILE_FLAG_NO_BUFFERING: Dword = 0x2000_0000;
        const FILE_FLAG_RANDOM_ACCESS: Dword = 0x1000_0000;
        const ERROR_HANDLE_EOF: Dword = 38;
        const ERROR_IO_PENDING: Dword = 997;
        const INFINITE: Dword = 0xFFFF_FFFF;

        #[repr(C)]
        #[allow(dead_code)]
        struct Overlapped {
            internal: UlongPtr,
            internal_high: UlongPtr,
            offset: Dword,
            offset_high: Dword,
            h_event: Handle,
        }

        /// `OVERLAPPED` placed at offset 0 so the pointer returned by `GetQueuedCompletionStatus`
        /// converts directly back to `&OverlappedEntry` (`CONTAINING_RECORD` idiom).
        #[repr(C)]
        struct OverlappedEntry {
            overlapped: Overlapped,
            op_index: usize,
        }

        // SAFETY: `OverlappedEntry` only moves between threads inside an idle `IoChannel` when
        // zero I/Os are in flight and `h_event` is null.
        unsafe impl Send for OverlappedEntry {}

        impl OverlappedEntry {
            const fn zeroed() -> Self {
                Self {
                    overlapped: Overlapped {
                        internal: 0,
                        internal_high: 0,
                        offset: 0,
                        offset_high: 0,
                        h_event: std::ptr::null_mut(),
                    },
                    op_index: 0,
                }
            }
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateFileW(
                lp_file_name: *const u16,
                dw_desired_access: Dword,
                dw_share_mode: Dword,
                lp_security_attributes: *mut c_void,
                dw_creation_disposition: Dword,
                dw_flags_and_attributes: Dword,
                h_template_file: Handle,
            ) -> Handle;

            fn CloseHandle(h_object: Handle) -> Bool;

            fn GetFileSizeEx(h_file: Handle, lp_file_size: *mut i64) -> Bool;

            fn GetVolumePathNameW(
                lpsz_file_name: *const u16,
                lpsz_volume_path_name: *mut u16,
                cch_buffer_length: Dword,
            ) -> Bool;

            fn GetDiskFreeSpaceW(
                lp_root_path_name: *const u16,
                lp_sectors_per_cluster: *mut Dword,
                lp_bytes_per_sector: *mut Dword,
                lp_number_of_free_clusters: *mut Dword,
                lp_total_number_of_clusters: *mut Dword,
            ) -> Bool;

            fn CreateIoCompletionPort(
                file_handle: Handle,
                existing_completion_port: Handle,
                completion_key: UlongPtr,
                number_of_concurrent_threads: Dword,
            ) -> Handle;

            fn ReadFile(
                h_file: Handle,
                lp_buffer: *mut c_void,
                n_number_of_bytes_to_read: Dword,
                lp_number_of_bytes_read: *mut Dword,
                lp_overlapped: *mut Overlapped,
            ) -> Bool;

            fn GetQueuedCompletionStatus(
                completion_port: Handle,
                lp_number_of_bytes_transferred: *mut Dword,
                lp_completion_key: *mut UlongPtr,
                lp_overlapped: *mut *mut Overlapped,
                dw_milliseconds: Dword,
            ) -> Bool;

            fn CancelIoEx(h_file: Handle, lp_overlapped: *mut Overlapped) -> Bool;

            fn GetLastError() -> Dword;
        }

        struct HandleGuard(Handle);

        // SAFETY: Win32 file and IOCP kernel handles can be moved across threads and closed
        // from any thread once no overlapped I/O is in flight.
        unsafe impl Send for HandleGuard {}

        impl HandleGuard {
            #[inline]
            fn raw(&self) -> Handle {
                self.0
            }
        }

        impl Drop for HandleGuard {
            fn drop(&mut self) {
                if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                    // SAFETY: Handle is exclusively owned and all in-flight I/Os have completed.
                    unsafe {
                        CloseHandle(self.0);
                    }
                }
            }
        }

        fn to_wide_null(path: &Path) -> io::Result<Vec<u16>> {
            let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
            if wide.contains(&0) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "direct I/O path contains an interior NUL code unit",
                ));
            }
            wide.push(0);
            Ok(wide)
        }

        fn detect_sector_size(path_wide: &[u16]) -> usize {
            let mut vol_buf = vec![0u16; path_wide.len().max(260) + 16];
            // SAFETY: `path_wide` is NUL-terminated and `vol_buf` is valid for `vol_buf.len()` UTF-16 units.
            let got_vol = unsafe {
                GetVolumePathNameW(
                    path_wide.as_ptr(),
                    vol_buf.as_mut_ptr(),
                    vol_buf.len() as Dword,
                )
            };
            let root_ptr = if got_vol != 0 {
                vol_buf.as_ptr()
            } else {
                std::ptr::null()
            };

            let mut sectors_per_cluster: Dword = 0;
            let mut bytes_per_sector: Dword = 0;
            let mut free_clusters: Dword = 0;
            let mut total_clusters: Dword = 0;
            // SAFETY: Output pointers are valid stack locals; `root_ptr` is NUL-terminated or NULL.
            let ok = unsafe {
                GetDiskFreeSpaceW(
                    root_ptr,
                    &mut sectors_per_cluster,
                    &mut bytes_per_sector,
                    &mut free_clusters,
                    &mut total_clusters,
                )
            };
            if ok != 0 {
                let bps = bytes_per_sector as usize;
                if bps.is_power_of_two() && (512..=65536).contains(&bps) {
                    // Floor at 4 KiB page alignment: valid integer multiple of 512e logical sectors
                    // and optimal for NVMe physical pages + Windows memory alignment.
                    return bps.max(DIRECT_IO_ALIGN);
                }
            }
            DIRECT_IO_ALIGN
        }

        /// One exclusive `(File HANDLE, IOCP HANDLE, reusable aligned scratch, OVERLAPPED slots)`
        /// channel checked out by a single caller thread for the duration of a read or batch.
        ///
        /// Because every concurrent thread holds its own dedicated `(File, IOCP)` pair,
        /// cross-thread IOCP completion packet stealing is impossible and `CancelIoEx` on error
        /// never interferes with sibling threads. All channels live inside [`DirectNvmeReader`]
        /// so `Drop` deterministically closes every Win32 handle with zero leaks.
        struct IoChannel {
            // Drop IOCP before file handle (declaration order).
            iocp: HandleGuard,
            file: HandleGuard,
            scratch: DirectIoBuffer,
            overlapped: Vec<OverlappedEntry>,
        }

        impl IoChannel {
            fn open(path_wide: &[u16], sector_size: usize) -> io::Result<Self> {
                let share_mode = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
                let flags = FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS;
                // SAFETY: `path_wide` is NUL-terminated UTF-16.
                let raw_file = unsafe {
                    CreateFileW(
                        path_wide.as_ptr(),
                        GENERIC_READ,
                        share_mode,
                        std::ptr::null_mut(),
                        OPEN_EXISTING,
                        flags,
                        std::ptr::null_mut(),
                    )
                };
                if raw_file == INVALID_HANDLE_VALUE {
                    return Err(io::Error::last_os_error());
                }
                let file = HandleGuard(raw_file);

                // SAFETY: `file.raw()` is a valid overlapped file handle; passing NULL for
                // `ExistingCompletionPort` creates a dedicated IOCP bound exclusively to `file`.
                let raw_iocp =
                    unsafe { CreateIoCompletionPort(file.raw(), std::ptr::null_mut(), 0, 1) };
                if raw_iocp.is_null() {
                    return Err(io::Error::last_os_error());
                }
                let iocp = HandleGuard(raw_iocp);

                let scratch = DirectIoBuffer::with_capacity_and_align(0, sector_size)?;
                Ok(Self {
                    iocp,
                    file,
                    scratch,
                    overlapped: Vec::with_capacity(MAX_BATCH_QD),
                })
            }
        }

        struct ChannelLease<'a> {
            pool: &'a Mutex<Vec<IoChannel>>,
            channel: Option<IoChannel>,
            poisoned: bool,
        }

        impl Drop for ChannelLease<'_> {
            fn drop(&mut self) {
                let Some(mut ch) = self.channel.take() else {
                    return;
                };
                if self.poisoned {
                    // Defensive DMA safety: if an impossible IOCP failure left kernel I/Os
                    // unaccounted for, leak the channel rather than freeing memory under DMA.
                    std::mem::forget(ch);
                    return;
                }
                if ch.scratch.capacity() > SCRATCH_RETAIN_BYTES {
                    if let Ok(empty) =
                        DirectIoBuffer::with_capacity_and_align(0, ch.scratch.alignment())
                    {
                        ch.scratch = empty;
                    }
                }
                let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                if guard.len() < MAX_POOLED_CHANNELS {
                    guard.push(ch);
                }
            }
        }

        struct PreparedOp {
            aligned_off: u64,
            aligned_len: Dword,
            head_pad: usize,
            dst_ptr: *mut u8,
            dst_len: usize,
            expected_min: usize,
            zero_copy: bool,
            zero_fill_tail: bool,
            scratch_offset: usize,
        }

        pub struct DirectNvmeReader {
            path_wide: Vec<u16>,
            file_len: u64,
            sector_size: usize,
            pool: Mutex<Vec<IoChannel>>,
        }

        impl fmt::Debug for DirectNvmeReader {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct("DirectNvmeReader")
                    .field("file_len", &self.file_len)
                    .field("sector_size", &self.sector_size)
                    .finish()
            }
        }

        impl DirectNvmeReader {
            /// Opens `path` for unbuffered overlapped Direct NVMe I/O (`FILE_FLAG_OVERLAPPED |
            /// FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS`), bypassing Windows `mmap` and
            /// the OS page cache completely.
            pub fn open(path: &Path) -> io::Result<Self> {
                let path_wide = to_wide_null(path)?;
                let sector_size = detect_sector_size(&path_wide);
                let initial = IoChannel::open(&path_wide, sector_size)?;

                let mut raw_len: i64 = 0;
                // SAFETY: `initial.file` is valid and `raw_len` is an aligned `i64` (`LARGE_INTEGER`).
                let ok = unsafe { GetFileSizeEx(initial.file.raw(), &mut raw_len) };
                if ok == 0 {
                    return Err(io::Error::last_os_error());
                }
                if raw_len < 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("negative file length reported by GetFileSizeEx: {raw_len}"),
                    ));
                }

                let mut pool = Vec::with_capacity(4);
                pool.push(initial);
                Ok(Self {
                    path_wide,
                    file_len: raw_len as u64,
                    sector_size,
                    pool: Mutex::new(pool),
                })
            }

            #[inline]
            pub fn file_len(&self) -> u64 {
                self.file_len
            }

            #[inline]
            pub fn sector_size(&self) -> usize {
                self.sector_size
            }

            fn checkout_channel(&self) -> io::Result<ChannelLease<'_>> {
                let existing = {
                    let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pop()
                };
                let channel = match existing {
                    Some(ch) => ch,
                    None => IoChannel::open(&self.path_wide, self.sector_size)?,
                };
                Ok(ChannelLease {
                    pool: &self.pool,
                    channel: Some(channel),
                    poisoned: false,
                })
            }

            /// Reads exactly `dst.len()` bytes starting at arbitrary unaligned `offset`.
            ///
            /// Automatically aligns the underlying NVMe transfer to `sector_size()` boundaries,
            /// handles partial final sectors at EOF cleanly, and uses zero per-call heap
            /// allocations when the aligned span is `<= 4 MiB` (and QD=4 pipelined 1 MiB chunks
            /// for larger unaligned reads).
            pub fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
                let align = self.sector_size;
                let align_mask = (align as u64) - 1;

                if dst.is_empty() {
                    if offset > self.file_len {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!("offset {offset} exceeds file length {}", self.file_len),
                        ));
                    }
                    return Ok(());
                }

                let end = offset.checked_add(dst.len() as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "direct read offset overflow")
                })?;
                if end > self.file_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "direct read [{offset}..{end}) exceeds file length {}",
                            self.file_len
                        ),
                    ));
                }

                // True zero-copy fast path when caller's offset, length, and buffer are aligned.
                if (offset & align_mask) == 0
                    && dst.len() % align == 0
                    && (dst.as_ptr() as usize) % align == 0
                {
                    return self.read_aligned_into(offset, dst);
                }

                let aligned_off = offset & !align_mask;
                let head_pad = (offset - aligned_off) as usize;
                let raw_span = head_pad.checked_add(dst.len()).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "direct read span overflow")
                })?;
                let aligned_len = align_up_usize(raw_span, align)?;

                if aligned_len <= SCRATCH_RETAIN_BYTES {
                    let mut req = [DirectIoRequest { offset, dst }];
                    return self.read_batch_async(&mut req);
                }

                // Large unaligned read (> 4 MiB): split on exact sector boundaries into 4 x 1 MiB
                // concurrent chunks per wave, keeping scratch <= 4 MiB (zero heap allocs!) while
                // driving NVMe at QD=4 with zero redundant sector reads.
                let chunk_span = (SCRATCH_RETAIN_BYTES / 4).max(align) & !(align - 1);
                let mut cur_off = offset;
                let mut rest = dst;
                while !rest.is_empty() {
                    let mut e0 = [0u8; 0];
                    let mut e1 = [0u8; 0];
                    let mut e2 = [0u8; 0];
                    let mut e3 = [0u8; 0];
                    let mut wave = [
                        DirectIoRequest {
                            offset: 0,
                            dst: &mut e0,
                        },
                        DirectIoRequest {
                            offset: 0,
                            dst: &mut e1,
                        },
                        DirectIoRequest {
                            offset: 0,
                            dst: &mut e2,
                        },
                        DirectIoRequest {
                            offset: 0,
                            dst: &mut e3,
                        },
                    ];
                    let mut count = 0usize;
                    while count < 4 && !rest.is_empty() {
                        let aoff = cur_off & !align_mask;
                        let pad = (cur_off - aoff) as usize;
                        let take = rest.len().min(chunk_span - pad);
                        let (head, tail) = std::mem::take(&mut rest).split_at_mut(take);
                        rest = tail;
                        wave[count] = DirectIoRequest {
                            offset: cur_off,
                            dst: head,
                        };
                        cur_off += take as u64;
                        count += 1;
                    }
                    self.read_batch_async(&mut wave[..count])?;
                }
                Ok(())
            }

            /// Submits up to `reqs.len()` concurrent overlapped `ReadFile` calls simultaneously
            /// into a dedicated IOCP (true multi-request NVMe Queue Depth), waits via
            /// `GetQueuedCompletionStatus`, and populates every unaligned `req.dst`.
            pub fn read_batch_async(&self, reqs: &mut [DirectIoRequest<'_>]) -> io::Result<()> {
                if reqs.is_empty() {
                    return Ok(());
                }

                // Validate all request ranges before issuing any I/O.
                for req in reqs.iter() {
                    let end = req.offset.checked_add(req.dst.len() as u64).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "direct batch read offset overflow",
                        )
                    })?;
                    if end > self.file_len {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!(
                                "direct batch read [{}..{end}) exceeds file length {}",
                                req.offset, self.file_len
                            ),
                        ));
                    }
                }

                let align = self.sector_size;
                let align_mask = (align as u64) - 1;
                let max_io = MAX_SINGLE_IO_BYTES.max(align) & !(align - 1);

                let mut all_ops = Vec::with_capacity(reqs.len());
                for req in reqs.iter_mut() {
                    let mut cur_off = req.offset;
                    let mut rem = req.dst.len();
                    let mut cur_ptr = req.dst.as_mut_ptr();
                    while rem > 0 {
                        let aligned_off = cur_off & !align_mask;
                        let head_pad = (cur_off - aligned_off) as usize;
                        let take = rem.min(max_io - head_pad);
                        let raw_span = head_pad + take;
                        let aligned_len = align_up_usize(raw_span, align)?;
                        let can_zero_copy = head_pad == 0
                            && take == aligned_len
                            && (cur_ptr as usize) % align == 0
                            && aligned_off
                                .checked_add(aligned_len as u64)
                                .is_some_and(|e| e <= self.file_len);
                        all_ops.push(PreparedOp {
                            aligned_off,
                            aligned_len: aligned_len as Dword,
                            head_pad,
                            dst_ptr: cur_ptr,
                            dst_len: take,
                            expected_min: raw_span,
                            zero_copy: can_zero_copy,
                            zero_fill_tail: false,
                            scratch_offset: 0,
                        });
                        cur_off += take as u64;
                        // SAFETY: `take <= rem`, so `cur_ptr.add(take)` stays within `req.dst`.
                        cur_ptr = unsafe { cur_ptr.add(take) };
                        rem -= take;
                    }
                }

                if all_ops.is_empty() {
                    return Ok(());
                }

                self.execute_all_ops(&mut all_ops)
            }

            /// True zero-copy Direct NVMe DMA straight into caller's sector-aligned buffer.
            ///
            /// Requires `aligned_offset % sector_size() == 0`,
            /// `aligned_dst.len() % sector_size() == 0`, and
            /// `(aligned_dst.as_ptr() as usize) % sector_size() == 0`.
            ///
            /// Reading the final padded sector of a non-sector-aligned file is supported: valid
            /// trailing bytes are transferred via DMA and any remaining pad bytes are zeroed.
            pub fn read_aligned_into(
                &self,
                aligned_offset: u64,
                aligned_dst: &mut [u8],
            ) -> io::Result<()> {
                let align = self.sector_size;
                let total_valid =
                    validate_aligned_args(self.file_len, align, aligned_offset, aligned_dst)?;
                if aligned_dst.is_empty() {
                    return Ok(());
                }

                let max_io = MAX_SINGLE_IO_BYTES.max(align) & !(align - 1);
                let mut all_ops = Vec::with_capacity(aligned_dst.len().div_ceil(max_io));
                let mut cur_off = aligned_offset;
                let mut rem = aligned_dst.len();
                let mut valid_rem = total_valid;
                let mut cur_ptr = aligned_dst.as_mut_ptr();

                while rem > 0 {
                    let take = rem.min(max_io);
                    let expected = valid_rem.min(take);
                    all_ops.push(PreparedOp {
                        aligned_off: cur_off,
                        aligned_len: take as Dword,
                        head_pad: 0,
                        dst_ptr: cur_ptr,
                        dst_len: take,
                        expected_min: expected,
                        zero_copy: true,
                        zero_fill_tail: expected < take,
                        scratch_offset: 0,
                    });
                    cur_off += take as u64;
                    // SAFETY: `take <= rem`, staying within `aligned_dst`.
                    cur_ptr = unsafe { cur_ptr.add(take) };
                    rem -= take;
                    valid_rem -= expected;
                }

                self.execute_all_ops(&mut all_ops)
            }

            fn execute_all_ops(&self, all_ops: &mut [PreparedOp]) -> io::Result<()> {
                let mut lease = self.checkout_channel()?;
                let mut start = 0usize;
                while start < all_ops.len() {
                    let mut end = start;
                    let mut scratch_bytes = 0usize;
                    while end < all_ops.len() && (end - start) < MAX_BATCH_QD {
                        let op_scratch = if all_ops[end].zero_copy {
                            0
                        } else {
                            all_ops[end].aligned_len as usize
                        };
                        if end > start
                            && scratch_bytes.saturating_add(op_scratch) > MAX_BATCH_SCRATCH_BYTES
                        {
                            break;
                        }
                        all_ops[end].scratch_offset = scratch_bytes;
                        scratch_bytes += op_scratch;
                        end += 1;
                    }
                    self.execute_window(&mut lease, &all_ops[start..end], scratch_bytes)?;
                    start = end;
                }
                Ok(())
            }

            fn execute_window(
                &self,
                lease: &mut ChannelLease<'_>,
                ops: &[PreparedOp],
                scratch_bytes: usize,
            ) -> io::Result<()> {
                let ch = lease
                    .channel
                    .as_mut()
                    .expect("ChannelLease always holds an active IoChannel");

                // Pre-size OVERLAPPED storage BEFORE submission so addresses stay pinned while in-flight.
                if ch.overlapped.len() < ops.len() {
                    ch.overlapped.resize_with(ops.len(), OverlappedEntry::zeroed);
                }

                let mut temp_scratch: Option<DirectIoBuffer> = None;
                let scratch_base: *mut u8 = if scratch_bytes == 0 {
                    std::ptr::null_mut()
                } else if scratch_bytes <= SCRATCH_RETAIN_BYTES {
                    ch.scratch.ensure_capacity(scratch_bytes)?;
                    ch.scratch.as_mut_ptr()
                } else {
                    let buf =
                        DirectIoBuffer::with_capacity_and_align(scratch_bytes, self.sector_size)?;
                    temp_scratch = Some(buf);
                    temp_scratch.as_mut().unwrap().as_mut_ptr()
                };

                let file_handle = ch.file.raw();
                let iocp_handle = ch.iocp.raw();
                let entries_ptr = ch.overlapped.as_mut_ptr();

                let mut in_flight: usize = 0;
                let mut first_error: Option<io::Error> = None;

                // 1. Submit all overlapped ReadFile requests simultaneously to build NVMe Queue Depth.
                for (op_idx, op) in ops.iter().enumerate() {
                    let dma_ptr = if op.zero_copy {
                        op.dst_ptr
                    } else {
                        // SAFETY: `op.scratch_offset + op.aligned_len <= scratch_bytes`.
                        unsafe { scratch_base.add(op.scratch_offset) }
                    };

                    // SAFETY: `op_idx < ops.len() <= ch.overlapped.len()`, and `ch.overlapped` is
                    // never resized or moved until all `in_flight` completions are drained.
                    let entry_ptr = unsafe { entries_ptr.add(op_idx) };
                    unsafe {
                        *entry_ptr = OverlappedEntry {
                            overlapped: Overlapped {
                                internal: 0,
                                internal_high: 0,
                                offset: op.aligned_off as Dword,
                                offset_high: (op.aligned_off >> 32) as Dword,
                                h_event: std::ptr::null_mut(),
                            },
                            op_index: op_idx,
                        };
                    }

                    // SAFETY: `dma_ptr` is sector-aligned and valid for `op.aligned_len` bytes,
                    // `entry_ptr` stays pinned until drained from `iocp_handle`, and passing NULL
                    // for `lpNumberOfBytesRead` is Microsoft's recommended overlapped pattern.
                    let ok = unsafe {
                        ReadFile(
                            file_handle,
                            dma_ptr.cast::<c_void>(),
                            op.aligned_len,
                            std::ptr::null_mut(),
                            std::ptr::addr_of_mut!((*entry_ptr).overlapped),
                        )
                    };

                    if ok != 0 {
                        // Without FILE_SKIP_COMPLETION_PORT_ON_SUCCESS, synchronous ReadFile
                        // returning TRUE STILL queues a completion packet to the IOCP!
                        in_flight += 1;
                    } else {
                        // SAFETY: Reads thread-local Win32 error set by the failed ReadFile call.
                        let os_err = unsafe { GetLastError() };
                        if os_err == ERROR_IO_PENDING {
                            in_flight += 1;
                        } else {
                            // Failed immediately: NO packet was queued to IOCP for this op.
                            first_error = Some(if os_err == ERROR_HANDLE_EOF {
                                io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    format!(
                                        "unexpected EOF submitting direct NVMe read at offset {}",
                                        op.aligned_off
                                    ),
                                )
                            } else {
                                io::Error::from_raw_os_error(os_err as i32)
                            });
                            if in_flight > 0 {
                                // Cancel earlier ops on this private handle and drain them below.
                                unsafe {
                                    CancelIoEx(file_handle, std::ptr::null_mut());
                                }
                            }
                            break;
                        }
                    }
                }

                // 2. Drain EVERY queued IOCP completion packet before releasing/reusing buffers.
                let mut fatal_iocp_failure = false;
                while in_flight > 0 {
                    let mut bytes_transferred: Dword = 0;
                    let mut completion_key: UlongPtr = 0;
                    let mut ov_ptr: *mut Overlapped = std::ptr::null_mut();

                    // SAFETY: `iocp_handle` is exclusively owned by this channel lease.
                    let ok = unsafe {
                        GetQueuedCompletionStatus(
                            iocp_handle,
                            &mut bytes_transferred,
                            &mut completion_key,
                            &mut ov_ptr,
                            INFINITE,
                        )
                    };

                    if ov_ptr.is_null() {
                        if first_error.is_none() {
                            first_error = Some(io::Error::last_os_error());
                        }
                        fatal_iocp_failure = true;
                        break;
                    }

                    // A completion packet for one of our submitted OVERLAPPED slots was retired.
                    in_flight -= 1;

                    if ok == 0 {
                        let os_err = unsafe { GetLastError() };
                        if first_error.is_none() {
                            first_error = Some(if os_err == ERROR_HANDLE_EOF {
                                io::Error::new(
                                    io::ErrorKind::UnexpectedEof,
                                    "unexpected EOF completing direct NVMe read",
                                )
                            } else {
                                io::Error::from_raw_os_error(os_err as i32)
                            });
                            if in_flight > 0 {
                                unsafe {
                                    CancelIoEx(file_handle, std::ptr::null_mut());
                                }
                            }
                        }
                        continue;
                    }

                    if first_error.is_none() {
                        // SAFETY: `ov_ptr` points to field 0 (`overlapped`) of a `#[repr(C)]`
                        // `OverlappedEntry` inside `ch.overlapped`, now retired by the OS.
                        let op_idx = unsafe { (*ov_ptr.cast::<OverlappedEntry>()).op_index };
                        let op = &ops[op_idx];
                        if (bytes_transferred as usize) < op.expected_min {
                            first_error = Some(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                format!(
                                    "short direct NVMe read at offset {}: got {} bytes, expected at least {}",
                                    op.aligned_off, bytes_transferred, op.expected_min
                                ),
                            ));
                            if in_flight > 0 {
                                unsafe {
                                    CancelIoEx(file_handle, std::ptr::null_mut());
                                }
                            }
                            continue;
                        }
                        if !op.zero_copy {
                            // SAFETY: `scratch_base` holds `op.aligned_len >= op.head_pad + op.dst_len`
                            // bytes at `op.scratch_offset`, disjoint from `op.dst_ptr`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    scratch_base.add(op.scratch_offset + op.head_pad),
                                    op.dst_ptr,
                                    op.dst_len,
                                );
                            }
                        } else if op.zero_fill_tail {
                            // SAFETY: `op.expected_min < op.dst_len`, zeroing only the padding tail
                            // past `file_len` inside the caller's aligned final-sector buffer.
                            unsafe {
                                std::ptr::write_bytes(
                                    op.dst_ptr.add(op.expected_min),
                                    0,
                                    op.dst_len - op.expected_min,
                                );
                            }
                        }
                    }
                }

                if fatal_iocp_failure {
                    lease.poisoned = true;
                    if let Some(buf) = temp_scratch.take() {
                        std::mem::forget(buf);
                    }
                }

                match first_error {
                    Some(err) => Err(err),
                    None => Ok(()),
                }
            }
        }
    }

    // ========================================================================
    // Non-Windows fallback (Linux/macOS `pread` via FileExt + rayon batching)
    // ========================================================================
    #[cfg(not(target_os = "windows"))]
    mod platform {
        use super::*;
        use rayon::prelude::*;
        use std::fs::File;
        #[cfg(not(unix))]
        use std::io::{Read, Seek, SeekFrom};
        #[cfg(not(unix))]
        use std::sync::Mutex;

        pub struct DirectNvmeReader {
            #[cfg(unix)]
            file: File,
            #[cfg(not(unix))]
            file: Mutex<File>,
            file_len: u64,
            sector_size: usize,
        }

        impl fmt::Debug for DirectNvmeReader {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct("DirectNvmeReader")
                    .field("file_len", &self.file_len)
                    .field("sector_size", &self.sector_size)
                    .finish()
            }
        }

        impl DirectNvmeReader {
            pub fn open(path: &Path) -> io::Result<Self> {
                let file = File::open(path)?;
                let file_len = file.metadata()?.len();
                Ok(Self {
                    #[cfg(unix)]
                    file,
                    #[cfg(not(unix))]
                    file: Mutex::new(file),
                    file_len,
                    sector_size: DIRECT_IO_ALIGN,
                })
            }

            #[inline]
            pub fn file_len(&self) -> u64 {
                self.file_len
            }

            #[inline]
            pub fn sector_size(&self) -> usize {
                self.sector_size
            }

            pub fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
                let end = offset.checked_add(dst.len() as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "direct read offset overflow")
                })?;
                if end > self.file_len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "direct read [{offset}..{end}) exceeds file length {}",
                            self.file_len
                        ),
                    ));
                }
                if dst.is_empty() {
                    return Ok(());
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    self.file.read_exact_at(dst, offset)
                }
                #[cfg(not(unix))]
                {
                    let mut guard = self.file.lock().unwrap_or_else(|e| e.into_inner());
                    guard.seek(SeekFrom::Start(offset))?;
                    guard.read_exact(dst)
                }
            }

            pub fn read_batch_async(&self, reqs: &mut [DirectIoRequest<'_>]) -> io::Result<()> {
                for req in reqs.iter() {
                    let end = req.offset.checked_add(req.dst.len() as u64).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "direct batch read offset overflow",
                        )
                    })?;
                    if end > self.file_len {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!(
                                "direct batch read [{}..{end}) exceeds file length {}",
                                req.offset, self.file_len
                            ),
                        ));
                    }
                }
                if reqs.len() <= 1 {
                    for req in reqs.iter_mut() {
                        self.read_exact_at(req.offset, req.dst)?;
                    }
                    return Ok(());
                }
                reqs.par_iter_mut()
                    .try_for_each(|req| self.read_exact_at(req.offset, req.dst))
            }

            pub fn read_aligned_into(
                &self,
                aligned_offset: u64,
                aligned_dst: &mut [u8],
            ) -> io::Result<()> {
                let valid_bytes = validate_aligned_args(
                    self.file_len,
                    self.sector_size,
                    aligned_offset,
                    aligned_dst,
                )?;
                if aligned_dst.is_empty() {
                    return Ok(());
                }
                self.read_exact_at(aligned_offset, &mut aligned_dst[..valid_bytes])?;
                if valid_bytes < aligned_dst.len() {
                    aligned_dst[valid_bytes..].fill(0);
                }
                Ok(())
            }
        }
    }

    pub use platform::DirectNvmeReader;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Seek, SeekFrom, Write},
        sync::Barrier,
    };
    use tempfile::NamedTempFile;

    const PREFIX_BYTES: usize = 13;

    struct Fixture {
        src: DirectTensor,
        file: NamedTempFile,
    }

    fn values(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 37 + seed * 11) % 251) as f32 - 125.0) / 61.0)
            .collect()
    }

    fn fixture<T: GgmlType + 'static>(
        shape: Vec<usize>,
        budget: usize,
    ) -> Result<(Fixture, Vec<T>)> {
        let elements: usize = shape.iter().product();
        let mut blocks = block_vec::<T>(elements / T::BLCK_SIZE)?;
        T::from_float(&values(elements, 3), &mut blocks);
        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        file.write_all(&[0u8; PREFIX_BYTES]).map_err(Error::wrap)?;
        file.write_all(block_bytes_mut(&mut blocks)?)
            .map_err(Error::wrap)?;
        file.flush().map_err(Error::wrap)?;
        let src = DirectTensor {
            file: Arc::new(file.as_file().try_clone().map_err(Error::wrap)?),
            offset: PREFIX_BYTES as u64,
            len: (blocks.len() * std::mem::size_of::<T>()) as u64,
            dtype: T::DTYPE,
            shape,
            cache: Arc::new(ExpertCache::with_budget(budget)),
        };
        Ok((Fixture { src, file }, blocks))
    }

    fn assert_exact(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "output {i}: {actual} != {expected}"
            );
        }
    }

    fn reference<T: GgmlType>(
        weights: &[T],
        k: usize,
        n: usize,
        lhs: &[f32],
        ids: &[u32],
        topk: usize,
        per_route: bool,
    ) -> Result<Vec<f32>> {
        let expert_blocks = n * (k / T::BLCK_SIZE);
        let mut expected = vec![0.0; ids.len() * n];
        for (pair, &id) in ids.iter().enumerate() {
            let row = if per_route { pair } else { pair / topk };
            k_quants::matmul::<T>(
                (1, k, n),
                &lhs[row * k..(row + 1) * k],
                &weights[id as usize * expert_blocks..(id as usize + 1) * expert_blocks],
                &mut expected[pair * n..(pair + 1) * n],
            )?;
        }
        Ok(expected)
    }

    #[test]
    fn cache_hit_evict_length_and_identity() -> Result<()> {
        let (mut fixture, _) = fixture::<f32>(vec![4, 4], 32)?;
        let src = &fixture.src;
        let first = with_expert_blocks::<f32, _>(src, 0, 4, |v| v.as_ptr() as usize)?;
        let second = with_expert_blocks::<f32, _>(src, 0, 4, |v| v.as_ptr() as usize)?;
        assert_eq!(first, second);
        with_expert_blocks::<f32, _>(src, 4, 4, |_| ())?;
        with_expert_blocks::<f32, _>(src, 0, 4, |_| ())?;
        with_expert_blocks::<f32, _>(src, 8, 4, |_| ())?;
        {
            let state = src.cache.lock()?;
            assert_eq!(state.bytes, 32);
            assert_eq!(state.map.len(), 2);
            assert!(state.map.keys().any(|key| key.1 == src.offset));
            assert!(!state.map.keys().any(|key| key.1 == src.offset + 16));
        }
        // A same-offset request of a different size must never reinterpret the cached allocation.
        with_expert_blocks::<f32, _>(src, 0, 8, |v| assert_eq!(v.len(), 8))?;
        assert_eq!(src.cache.lock()?.bytes, 32);
        let cache = src.cache.clone();
        let file_identity = Arc::downgrade(&src.file);
        fixture
            .file
            .seek(SeekFrom::Start(PREFIX_BYTES as u64))
            .map_err(Error::wrap)?;
        fixture.file.write_all(&[0u8; 32]).map_err(Error::wrap)?;
        let cached = with_expert_blocks::<f32, _>(src, 0, 8, |v| v.to_vec())?;
        assert!(cached.iter().any(|&v| v != 0.0));
        drop(fixture);
        assert!(file_identity.upgrade().is_some());
        drop(cache);
        assert!(file_identity.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn cache_concurrent_different_blocks_and_same_block() -> Result<()> {
        let (fixture, _) = fixture::<f32>(vec![4], 8)?;
        for starts in [[0, 1], [2, 2]] {
            let barrier = Barrier::new(2);
            std::thread::scope(|scope| -> Result<()> {
                let threads: Vec<_> = starts
                    .into_iter()
                    .map(|start| {
                        let src = &fixture.src;
                        let barrier = &barrier;
                        scope.spawn(move || {
                            with_expert_blocks::<f32, _>(src, start, 1, |v| {
                                assert!(src.cache.lock().unwrap().bytes <= 8);
                                barrier.wait();
                                v.as_ptr() as usize
                            })
                        })
                    })
                    .collect();
                let addresses: Vec<_> = threads
                    .into_iter()
                    .map(|t| t.join().unwrap())
                    .collect::<Result<_>>()?;
                if starts[0] == starts[1] {
                    assert_eq!(addresses[0], addresses[1]);
                } else {
                    assert_ne!(addresses[0], addresses[1]);
                }
                Ok(())
            })?;
            let state = fixture.src.cache.lock()?;
            assert!(state.bytes <= 8);
            assert!(state.map.values().all(|entry| entry.data.is_some()));
        }
        Ok(())
    }

    #[test]
    fn cache_reserves_fills_and_waits_for_pins() -> Result<()> {
        let (fixture, _) = fixture::<f32>(vec![4], 4)?;
        let src = &fixture.src;
        let key = (
            Arc::as_ptr(&src.file) as usize,
            src.offset,
            4,
            TypeId::of::<f32>(),
        );
        {
            let mut state = src.cache.lock()?;
            state.bytes = 4;
            state.map.insert(
                key,
                ExpertCacheEntry {
                    _file: src.file.clone(),
                    data: None,
                    byte_len: 4,
                    tick_ref: 0,
                },
            );
            state.touch(key);
        }
        let reservation = CacheFill {
            cache: &src.cache,
            key,
            active: true,
        };
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| -> Result<()> {
            let worker = scope.spawn(|| {
                started_tx.send(()).unwrap();
                with_expert_blocks::<f32, _>(src, 1, 1, |v| v[0])
            });
            started_rx.recv().unwrap();
            assert_eq!(src.cache.lock()?.bytes, 4);
            drop(reservation);
            worker.join().unwrap()?;
            Ok(())
        })?;
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (pinned_tx, pinned_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| -> Result<()> {
            let pinned = scope.spawn(move || {
                with_expert_blocks::<f32, _>(src, 1, 1, |_| {
                    pinned_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                })
            });
            pinned_rx.recv().unwrap();
            let waiter = scope.spawn(|| with_expert_blocks::<f32, _>(src, 2, 1, |_| ()));
            assert_eq!(src.cache.lock()?.bytes, 4);
            release_tx.send(()).unwrap();
            pinned.join().unwrap()?;
            waiter.join().unwrap()?;
            Ok(())
        })?;
        assert_eq!(src.cache.lock()?.bytes, 4);
        Ok(())
    }

    #[test]
    fn cache_oversized_entry_is_not_retained_and_archives_are_isolated() -> Result<()> {
        let (mut fixture, _) = fixture::<f32>(vec![4], 4)?;
        with_expert_blocks::<f32, _>(&fixture.src, 0, 4, |v| assert_eq!(v.len(), 4))?;
        assert_eq!(fixture.src.cache.lock()?.bytes, 0);
        assert!(fixture.src.cache.lock()?.map.is_empty());
        fixture.src.cache = Arc::new(ExpertCache::new());
        with_expert_blocks::<f32, _>(&fixture.src, 0, 1, |_| ())?;
        let mut other = fixture.src.clone();
        other.cache = Arc::new(ExpertCache::new());
        fixture
            .file
            .seek(SeekFrom::Start(PREFIX_BYTES as u64))
            .map_err(Error::wrap)?;
        fixture
            .file
            .write_all(&0.0f32.to_le_bytes())
            .map_err(Error::wrap)?;
        assert_ne!(
            with_expert_blocks::<f32, _>(&fixture.src, 0, 1, |v| v[0])?,
            0.0
        );
        assert_eq!(with_expert_blocks::<f32, _>(&other, 0, 1, |v| v[0])?, 0.0);
        Ok(())
    }

    #[test]
    fn q6k_routed_batch_topk_repeated_ids_and_all_output_tails() -> Result<()> {
        let ids_vec = vec![2u32, 0, 2, 1, 1, 0];
        let ids = Tensor::from_vec(ids_vec.clone(), (2, 3), &Device::Cpu)?;
        for k in [256, 512, 768] {
            for n in 1..=8 {
                let (fixture, weights) = fixture::<k_quants::BlockQ6K>(vec![3, n, k], 1 << 20)?;
                for per_route in [false, true] {
                    let rows = if per_route { 6 } else { 2 };
                    let lhs = values(rows * k, 7);
                    let x = if per_route {
                        Tensor::from_vec(lhs.clone(), (2, 3, k), &Device::Cpu)?
                    } else {
                        Tensor::from_vec(lhs.clone(), (2, k), &Device::Cpu)?
                    };
                    let expected = reference(&weights, k, n, &lhs, &ids_vec, 3, per_route)?;
                    let actual = indexed_moe_forward(&fixture.src, &x, &ids)?;
                    assert_eq!(actual.dims(), &[2, 3, n]);
                    assert_exact(&actual.flatten_all()?.to_vec1::<f32>()?, &expected);
                    if !per_route {
                        assert_exact(
                            &indexed_moe_forward(&fixture.src, &x.unsqueeze(1)?, &ids)?
                                .flatten_all()?
                                .to_vec1::<f32>()?,
                            &expected,
                        );
                    }
                    assert_exact(
                        &indexed_moe_forward(&fixture.src, &x, &ids)?
                            .flatten_all()?
                            .to_vec1::<f32>()?,
                        &expected,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn q6k_up_down_routing_matches_candle() -> Result<()> {
        let ids_vec = vec![2u32, 0, 2, 1, 1, 0];
        let ids = Tensor::from_vec(ids_vec.clone(), (2, 3), &Device::Cpu)?;
        let lhs = values(2 * 256, 9);
        let x = Tensor::from_vec(lhs.clone(), (2, 256), &Device::Cpu)?;
        let (up, up_weights) = fixture::<k_quants::BlockQ6K>(vec![3, 512, 256], 1 << 20)?;
        let (down, down_weights) = fixture::<k_quants::BlockQ6K>(vec![3, 7, 512], 1 << 20)?;
        let up_expected = reference(&up_weights, 256, 512, &lhs, &ids_vec, 3, false)?;
        let up_actual = indexed_moe_forward(&up.src, &x, &ids)?;
        assert_exact(&up_actual.flatten_all()?.to_vec1::<f32>()?, &up_expected);
        let down_expected = reference(&down_weights, 512, 7, &up_expected, &ids_vec, 3, true)?;
        let down_actual = indexed_moe_forward(&down.src, &up_actual, &ids)?;
        assert_exact(
            &down_actual.flatten_all()?.to_vec1::<f32>()?,
            &down_expected,
        );
        Ok(())
    }

    #[test]
    fn q6k_streaming_embedding_dequantization_and_f16_bounds() -> Result<()> {
        for n in 1..=8 {
            let (fixture, weights) = fixture::<k_quants::BlockQ6K>(vec![n, 512], 4096)?;
            let storage = DirectQuantized::<k_quants::BlockQ6K>::new(fixture.src.clone())?;
            let lhs = values(3 * 512, 5);
            let mut expected = vec![0.0; 3 * n];
            k_quants::matmul((3, 512, n), &lhs, &weights, &mut expected)?;
            let mut actual = vec![123.0; 3 * n + 1];
            storage.matmul_t((3, 512, n), &lhs, &mut actual)?;
            assert_exact(&actual[..3 * n], &expected);
            assert_eq!(actual[3 * n], 123.0);
            let lhs_f16: Vec<_> = lhs.iter().copied().map(f16::from_f32).collect();
            let lhs_rounded: Vec<_> = lhs_f16.iter().map(|v| v.to_f32()).collect();
            k_quants::matmul((3, 512, n), &lhs_rounded, &weights, &mut expected)?;
            let mut half_out = vec![f16::from_f32(123.0); 3 * n + 1];
            assert!(storage
                .matmul_t_f16((3, 512, n), &lhs_f16, &mut half_out[..3 * n - 1])
                .is_err());
            storage.matmul_t_f16((3, 512, n), &lhs_f16, &mut half_out)?;
            for (actual, expected) in half_out[..3 * n].iter().zip(expected) {
                assert_eq!(actual.to_bits(), f16::from_f32(expected).to_bits());
            }
            assert_eq!(half_out[3 * n], f16::from_f32(123.0));
            let mut floats = vec![0.0; n * 512];
            k_quants::BlockQ6K::to_float(&weights, &mut floats);
            match storage.dequantize(n * 512)? {
                CpuStorage::F32(actual) => assert_exact(&actual, &floats),
                _ => panic!("expected F32"),
            }
            match storage.embedding(&[(n - 1) as u32, 0], n, 512)? {
                CpuStorage::F32(actual) => {
                    assert_exact(&actual[..512], &floats[(n - 1) * 512..n * 512]);
                    assert_exact(&actual[512..], &floats[..512]);
                }
                _ => panic!("expected F32"),
            }
            assert_eq!(
                storage.as_ptr() as usize % std::mem::align_of::<k_quants::BlockQ6K>(),
                0
            );
        }
        Ok(())
    }

    fn direct_copy_parity<T: GgmlType + 'static>() -> Result<()>
    where
        T::VecDotType: 'static,
    {
        let (fixture, weights) = fixture::<T>(vec![3, 5, 7], 1024)?;
        let ids_vec = vec![2u32, 2, 0, 1];
        let ids = Tensor::from_vec(ids_vec.clone(), (2, 2), &Device::Cpu)?;
        let lhs = values(14, 4);
        let x = Tensor::from_vec(lhs.clone(), (2, 7), &Device::Cpu)?;
        let expected = reference(&weights, 7, 5, &lhs, &ids_vec, 2, false)?;
        assert_exact(
            &indexed_moe_forward(&fixture.src, &x, &ids)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &expected,
        );
        Ok(())
    }

    #[test]
    fn direct_copy_float_types_match_candle() -> Result<()> {
        direct_copy_parity::<f32>()?;
        direct_copy_parity::<f16>()?;
        direct_copy_parity::<bf16>()
    }

    #[test]
    fn invalid_routing_and_tensor_boundaries_return_errors() -> Result<()> {
        let (fixture, _) = fixture::<k_quants::BlockQ6K>(vec![3, 5, 256], 4096)?;
        let src = &fixture.src;
        let x = Tensor::from_vec(values(512, 1), (2, 256), &Device::Cpu)?;
        let ids = Tensor::from_vec(vec![0u32, 2, 1, 0], (2, 2), &Device::Cpu)?;
        let invalid_ids = Tensor::from_vec(vec![0u32, u32::MAX, 1, 0], (2, 2), &Device::Cpu)?;
        assert!(indexed_moe_forward(src, &x, &invalid_ids).is_err());
        let float_ids = ids.to_dtype(DType::F32)?;
        assert!(indexed_moe_forward(src, &x, &float_ids).is_err());
        let zero_topk = Tensor::from_vec(Vec::<u32>::new(), (2, 0), &Device::Cpu)?;
        assert!(indexed_moe_forward(src, &x, &zero_topk).is_err());
        for dims in [
            vec![1, 512],
            vec![4, 128],
            vec![1, 2, 256],
            vec![2, 3, 256],
            vec![512],
        ] {
            let wrong_x = Tensor::from_vec(values(dims.iter().product(), 2), dims, &Device::Cpu)?;
            assert!(indexed_moe_forward(src, &wrong_x, &ids).is_err());
        }
        assert!(indexed_moe_forward(src, &Tensor::new(1.0f32, &Device::Cpu)?, &ids).is_err());
        assert!(indexed_moe_forward(src, &x, &ids.flatten_all()?).is_err());
        let mut bad = src.clone();
        bad.shape[2] = 255;
        assert!(DirectQuantized::<k_quants::BlockQ6K>::new(bad.clone()).is_err());
        assert!(indexed_moe_forward(&bad, &x, &ids).is_err());
        bad = src.clone();
        bad.len -= 1;
        assert!(DirectQuantized::<k_quants::BlockQ6K>::new(bad).is_err());
        bad = src.clone();
        bad.offset = u64::MAX;
        assert!(DirectQuantized::<k_quants::BlockQ6K>::new(bad).is_err());
        bad = src.clone();
        bad.shape = vec![usize::MAX, 2, 256];
        assert!(DirectQuantized::<k_quants::BlockQ6K>::new(bad).is_err());
        assert!(DirectQuantized::<f32>::new(src.clone()).is_err());
        assert!(direct_quantized(GgmlDType::F32, src.clone()).is_err());
        assert!(with_expert_blocks::<k_quants::BlockQ6K, _>(src, usize::MAX, 1, |_| ()).is_err());
        let storage = DirectQuantized::<k_quants::BlockQ6K>::new(src.clone())?;
        assert!(storage.dequantize(3 * 5 * 256 + 1).is_err());
        assert!(storage.embedding(&[15], 15, 256).is_err());
        assert!(storage.embedding(&[0], 15, 255).is_err());
        assert!(storage
            .matmul_t((1, 255, 15), &values(255, 1), &mut [0.0; 15])
            .is_err());
        assert!(storage
            .matmul_t((1, 256, 15), &values(256, 1), &mut [0.0; 14])
            .is_err());
        assert!(storage
            .matmul_t((1, 256, 15), &values(255, 1), &mut [0.0; 15])
            .is_err());
        assert!(storage
            .matmul_t_f16((usize::MAX, 256, 15), &[], &mut [])
            .is_err());
        Ok(())
    }

    #[test]
    fn eof_releases_cache_reservation_and_read_bounds_are_checked() -> Result<()> {
        let (fixture, _) = fixture::<k_quants::BlockQ6K>(vec![1, 5, 256], 4096)?;
        let src = &fixture.src;
        fixture
            .file
            .as_file()
            .set_len(src.offset + src.len - 1)
            .map_err(Error::wrap)?;
        assert!(with_expert_blocks::<k_quants::BlockQ6K, _>(src, 0, 5, |_| ()).is_err());
        let state = src.cache.lock()?;
        assert_eq!(state.bytes, 0);
        assert!(state.map.is_empty());
        drop(state);
        let storage = DirectQuantized::<k_quants::BlockQ6K>::new(src.clone())?;
        assert!(storage.dequantize(5 * 256).is_err());
        let x = Tensor::from_vec(values(256, 1), (1, 256), &Device::Cpu)?;
        let ids = Tensor::from_vec(vec![0u32], (1, 1), &Device::Cpu)?;
        assert!(indexed_moe_forward(src, &x, &ids).is_err());
        let mut block = block_vec::<k_quants::BlockQ6K>(1)?;
        assert!(read_blocks(src, 5, &mut block).is_err());
        assert!(read_blocks(src, usize::MAX, &mut block).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod direct_nvme_tests {
    use super::{DirectIoBuffer, DirectIoRequest, DirectNvmeReader, DIRECT_IO_ALIGN};
    use std::fs::File;
    use std::io::{self, Write};
    use std::path::PathBuf;
    use std::sync::{Arc, Barrier};
    use std::time::Instant;
    use tempfile::TempDir;

    fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut state = seed | 1;
        let mut chunks = out.chunks_exact_mut(8);
        for chunk in chunks.by_ref() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            chunk.copy_from_slice(&state.to_le_bytes());
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            rem.copy_from_slice(&state.to_le_bytes()[..rem.len()]);
        }
        out
    }

    fn write_test_file(len: usize, seed: u64) -> io::Result<(TempDir, PathBuf, Vec<u8>)> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("direct_nvme_fixture.bin");
        let data = deterministic_bytes(len, seed);
        {
            let mut f = File::create(&path)?;
            f.write_all(&data)?;
            f.flush()?;
            f.sync_all()?;
        }
        Ok((dir, path, data))
    }

    #[test]
    fn direct_nvme_send_sync_and_buffer_alignment() -> io::Result<()> {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<DirectNvmeReader>();
        assert_send_sync::<DirectIoBuffer>();

        let empty = DirectIoBuffer::with_capacity(0)?;
        assert_eq!(empty.capacity(), 0);
        assert_eq!(empty.alignment(), DIRECT_IO_ALIGN);
        assert_eq!(empty.as_ptr() as usize % DIRECT_IO_ALIGN, 0);
        assert!(empty.as_slice(0).is_empty());

        let mut buf = DirectIoBuffer::with_capacity(1)?;
        assert_eq!(buf.capacity(), DIRECT_IO_ALIGN);
        assert_eq!(buf.as_ptr() as usize % DIRECT_IO_ALIGN, 0);
        assert!(buf.as_full_slice().iter().all(|&b| b == 0));

        buf.as_mut_slice(16).copy_from_slice(&[0x5Au8; 16]);
        buf.ensure_capacity(5000)?;
        assert_eq!(buf.capacity(), DIRECT_IO_ALIGN * 2);
        assert_eq!(buf.as_ptr() as usize % DIRECT_IO_ALIGN, 0);
        assert_eq!(buf.as_slice(16), &[0x5Au8; 16][..]);
        assert!(buf.as_slice(DIRECT_IO_ALIGN * 2)[16..].iter().all(|&b| b == 0));

        assert!(DirectIoBuffer::with_capacity_and_align(4096, 3000).is_err());
        assert!(DirectIoBuffer::with_capacity_and_align(4096, 128).is_err());
        Ok(())
    }

    #[test]
    fn direct_nvme_unaligned_single_reads_and_eof() -> io::Result<()> {
        const FILE_LEN: usize = 100_003; // Intentionally non-4KB-multiple.
        let (dir, path, _written) = write_test_file(FILE_LEN, 0xA11CE)?;
        let reference = std::fs::read(&path)?;
        let reader = DirectNvmeReader::open(&path)?;
        assert_eq!(reader.file_len(), FILE_LEN as u64);
        assert!(reader.sector_size().is_power_of_two() && reader.sector_size() >= DIRECT_IO_ALIGN);

        let cases: &[(usize, usize)] = &[
            (0, 0),
            (0, 1),
            (0, 4096),
            (0, 4097),
            (13, 17),
            (13, 5000),              // Crosses 4 KiB boundary.
            (4090, 20),              // Straddles 4 KiB boundary tightly.
            (8191, 8194),            // Crosses multiple 4 KiB boundaries.
            (FILE_LEN - 1, 1),       // Exact last byte at EOF.
            (FILE_LEN - 137, 137),   // Tail inside final partial sector.
            (FILE_LEN - 4200, 4200), // Crosses final 4 KiB boundary into EOF.
            (0, FILE_LEN),           // Full unaligned file read.
        ];

        for &(off, len) in cases {
            let mut actual = vec![0xCCu8; len];
            reader.read_exact_at(off as u64, &mut actual)?;
            assert_eq!(
                actual,
                reference[off..off + len],
                "mismatch for unaligned read ({off}, {len})"
            );
        }

        // Out-of-bounds checks must fail cleanly.
        assert_eq!(
            reader
                .read_exact_at(FILE_LEN as u64, &mut [0u8; 1])
                .unwrap_err()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert_eq!(
            reader
                .read_exact_at((FILE_LEN - 5) as u64, &mut [0u8; 6])
                .unwrap_err()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert!(reader.read_exact_at(u64::MAX, &mut [0u8; 1]).is_err());

        drop(reader);
        dir.close()?;

        // Tiny sub-sector file (13 bytes) and empty file (0 bytes).
        let (tiny_dir, tiny_path, tiny_ref) = write_test_file(13, 0xBEEF)?;
        let tiny_reader = DirectNvmeReader::open(&tiny_path)?;
        let mut tiny_out = vec![0u8; 13];
        tiny_reader.read_exact_at(0, &mut tiny_out)?;
        assert_eq!(tiny_out, tiny_ref);
        let mut tiny_tail = vec![0u8; 8];
        tiny_reader.read_exact_at(5, &mut tiny_tail)?;
        assert_eq!(tiny_tail, tiny_ref[5..13]);
        assert!(tiny_reader.read_exact_at(5, &mut [0u8; 9]).is_err());
        drop(tiny_reader);
        tiny_dir.close()?;

        let (empty_dir, empty_path, _) = write_test_file(0, 0x1234)?;
        let empty_reader = DirectNvmeReader::open(&empty_path)?;
        assert_eq!(empty_reader.file_len(), 0);
        empty_reader.read_exact_at(0, &mut [])?;
        assert!(empty_reader.read_exact_at(0, &mut [0u8; 1]).is_err());
        drop(empty_reader);
        empty_dir.close()?;
        Ok(())
    }

    #[test]
    fn direct_nvme_batch_async_qd16_and_error_recovery() -> io::Result<()> {
        const FILE_LEN: usize = 512 * 1024 + 777;
        let (dir, path, _) = write_test_file(FILE_LEN, 0xC0FFEE)?;
        let reference = std::fs::read(&path)?;
        let reader = DirectNvmeReader::open(&path)?;

        // 15 varied unaligned/overlapping/EOF requests + 1 exact 4KB-aligned zero-copy request = QD=16.
        let specs: &[(usize, usize)] = &[
            (0, 19),
            (13, 4120),
            (4095, 2),
            (13, 4120),              // Duplicate offset in the same concurrent batch.
            (3000, 6000),            // Overlapping range.
            (32_777, 16_384),
            (65_536, 0),             // Empty request in batch.
            (100_000, 32_768),
            (150_111, 777),
            (200_000, 65_536),
            (270_333, 12_345),
            (333_333, 4096),
            (400_007, 25_000),
            (FILE_LEN - 4200, 4200), // Crosses final 4 KiB boundary into EOF.
            (FILE_LEN - 99, 99),     // Tail inside final sector.
        ];

        let mut bufs: Vec<Vec<u8>> = specs.iter().map(|&(_, len)| vec![0xAAu8; len]).collect();
        let align = reader.sector_size();
        let zero_copy_off = align * 4;
        let zero_copy_len = align * 2;
        let mut aligned_buf = DirectIoBuffer::with_capacity_and_align(zero_copy_len, align)?;

        let mut reqs: Vec<DirectIoRequest<'_>> = bufs
            .iter_mut()
            .zip(specs.iter())
            .map(|(buf, &(off, _))| DirectIoRequest {
                offset: off as u64,
                dst: buf.as_mut_slice(),
            })
            .collect();
        reqs.push(DirectIoRequest {
            offset: zero_copy_off as u64,
            dst: aligned_buf.as_mut_slice(zero_copy_len),
        });
        assert_eq!(reqs.len(), 16);

        reader.read_batch_async(&mut reqs)?;
        drop(reqs);

        for (idx, (&(off, len), buf)) in specs.iter().zip(bufs.iter()).enumerate() {
            assert_eq!(
                buf.as_slice(),
                &reference[off..off + len],
                "QD=16 batch slot {idx} mismatch at ({off}, {len})"
            );
        }
        assert_eq!(
            aligned_buf.as_slice(zero_copy_len),
            &reference[zero_copy_off..zero_copy_off + zero_copy_len],
            "QD=16 zero-copy aligned slot mismatch"
        );

        // Also verify a larger QD=40 batch and verify failed batch leaves reader healthy.
        let mut qd40_bufs: Vec<Vec<u8>> = (0..40).map(|i| vec![0u8; 513 + i * 71]).collect();
        let qd40_offs: Vec<usize> = (0..40).map(|i| (i * 11_777) % (FILE_LEN - 4096)).collect();
        let mut qd40_reqs: Vec<DirectIoRequest<'_>> = qd40_bufs
            .iter_mut()
            .zip(qd40_offs.iter())
            .map(|(buf, &off)| DirectIoRequest {
                offset: off as u64,
                dst: buf.as_mut_slice(),
            })
            .collect();
        reader.read_batch_async(&mut qd40_reqs)?;
        drop(qd40_reqs);
        for (i, (buf, &off)) in qd40_bufs.iter().zip(qd40_offs.iter()).enumerate() {
            assert_eq!(
                buf.as_slice(),
                &reference[off..off + buf.len()],
                "QD=40 slot {i} mismatch"
            );
        }

        let mut ok_tail = vec![0u8; 64];
        let mut oob_tail = vec![0u8; 64];
        let mut bad_batch = [
            DirectIoRequest {
                offset: 0,
                dst: &mut ok_tail,
            },
            DirectIoRequest {
                offset: (FILE_LEN - 32) as u64,
                dst: &mut oob_tail,
            },
        ];
        assert!(reader.read_batch_async(&mut bad_batch).is_err());

        // Subsequent valid call on the same reader must still work seamlessly.
        let mut verify = vec![0u8; 256];
        reader.read_exact_at(77, &mut verify)?;
        assert_eq!(verify, reference[77..77 + 256]);

        drop(reader);
        dir.close()?;
        Ok(())
    }

    #[test]
    fn direct_nvme_zero_copy_aligned_read() -> io::Result<()> {
        const FILE_LEN: usize = 512 * 1024 + 1234;
        let (dir, path, _) = write_test_file(FILE_LEN, 0xFACE_B00C)?;
        let reference = std::fs::read(&path)?;
        let reader = DirectNvmeReader::open(&path)?;
        let align = reader.sector_size();

        let mut buf = DirectIoBuffer::with_capacity_and_align(align * 4, align)?;

        // Single aligned sector at offset 0.
        reader.read_aligned_into(0, buf.as_mut_slice(align))?;
        assert_eq!(buf.as_slice(align), &reference[..align]);

        // Multi-sector aligned read.
        let off = align * 2;
        let len = align * 4;
        reader.read_aligned_into(off as u64, buf.as_mut_slice(len))?;
        assert_eq!(buf.as_slice(len), &reference[off..off + len]);

        // Final padded sector of a non-sector-aligned file: real tail copied, pad bytes zeroed.
        let last_sector = (FILE_LEN / align) * align;
        let tail_len = FILE_LEN - last_sector;
        assert!(tail_len > 0 && tail_len < align);
        buf.as_mut_slice(align).fill(0xEE);
        reader.read_aligned_into(last_sector as u64, buf.as_mut_slice(align))?;
        assert_eq!(&buf.as_slice(align)[..tail_len], &reference[last_sector..]);
        assert!(buf.as_slice(align)[tail_len..].iter().all(|&b| b == 0));

        // Alignment precondition failures must return InvalidInput.
        assert_eq!(
            reader
                .read_aligned_into(13, buf.as_mut_slice(align))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            reader
                .read_aligned_into(0, buf.as_mut_slice(align - 1))
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            reader
                .read_aligned_into(0, &mut buf.as_mut_slice(align * 2)[1..align + 1])
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput
        );

        // Reading strictly past EOF must return UnexpectedEof.
        assert_eq!(
            reader
                .read_aligned_into((last_sector + align) as u64, buf.as_mut_slice(align))
                .unwrap_err()
                .kind(),
            io::ErrorKind::UnexpectedEof
        );

        drop(reader);
        dir.close()?;
        Ok(())
    }

    #[test]
    fn direct_nvme_concurrent_multithread_reads() -> io::Result<()> {
        const FILE_LEN: usize = 2 * 1024 * 1024 + 333;
        const NUM_THREADS: usize = 8;
        const ITERS_PER_THREAD: usize = 64;

        let (dir, path, _) = write_test_file(FILE_LEN, 0x5150_7777)?;
        let reference = Arc::new(std::fs::read(&path)?);
        let reader = Arc::new(DirectNvmeReader::open(&path)?);
        let barrier = Arc::new(Barrier::new(NUM_THREADS));

        let mut handles = Vec::with_capacity(NUM_THREADS);
        for tid in 0..NUM_THREADS {
            let reader = Arc::clone(&reader);
            let reference = Arc::clone(&reference);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || -> io::Result<()> {
                let align = reader.sector_size();
                let mut aligned_buf = DirectIoBuffer::with_capacity_and_align(align * 2, align)?;
                let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ ((tid as u64 + 1) * 0xBF58_476D);
                let mut next_rand = || {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state as usize
                };

                barrier.wait();

                for iter in 0..ITERS_PER_THREAD {
                    match iter % 3 {
                        0 => {
                            // Unaligned single read.
                            let len = 1 + (next_rand() % 20_000);
                            let off = next_rand() % (FILE_LEN - len + 1);
                            let mut dst = vec![0u8; len];
                            reader.read_exact_at(off as u64, &mut dst)?;
                            assert_eq!(dst.as_slice(), &reference[off..off + len]);
                        }
                        1 => {
                            // Concurrent QD=8 async batch read.
                            let mut specs = Vec::with_capacity(8);
                            let mut bufs = Vec::with_capacity(8);
                            for _ in 0..8 {
                                let len = 1 + (next_rand() % 12_000);
                                let off = next_rand() % (FILE_LEN - len + 1);
                                specs.push((off, len));
                                bufs.push(vec![0u8; len]);
                            }
                            let mut reqs: Vec<DirectIoRequest<'_>> = bufs
                                .iter_mut()
                                .zip(specs.iter())
                                .map(|(b, &(off, _))| DirectIoRequest {
                                    offset: off as u64,
                                    dst: b.as_mut_slice(),
                                })
                                .collect();
                            reader.read_batch_async(&mut reqs)?;
                            drop(reqs);
                            for (&(off, len), b) in specs.iter().zip(bufs.iter()) {
                                assert_eq!(b.as_slice(), &reference[off..off + len]);
                            }
                        }
                        _ => {
                            // Zero-copy aligned read.
                            let max_sectors = (FILE_LEN / align).saturating_sub(2);
                            let sec = next_rand() % max_sectors.max(1);
                            let off = sec * align;
                            let len = align * 2;
                            reader.read_aligned_into(off as u64, aligned_buf.as_mut_slice(len))?;
                            assert_eq!(aligned_buf.as_slice(len), &reference[off..off + len]);
                        }
                    }
                }
                Ok(())
            }));
        }

        for h in handles {
            h.join().expect("worker thread panicked")?;
        }

        // Dropping the reader must close every pooled Win32 handle so tempdir removal succeeds.
        drop(reader);
        dir.close()?;
        Ok(())
    }

    #[test]
    fn direct_nvme_throughput_16mb_microbench() -> io::Result<()> {
        const TOTAL_BYTES: usize = 16 * 1024 * 1024;
        let (dir, path, reference) = write_test_file(TOTAL_BYTES, 0xD1EC_7100)?;
        let reader = DirectNvmeReader::open(&path)?;
        let align = reader.sector_size();

        // 1. 16 MiB zero-copy aligned DMA read.
        let mut aligned = DirectIoBuffer::with_capacity_and_align(TOTAL_BYTES, align)?;
        let t0 = Instant::now();
        reader.read_aligned_into(0, aligned.as_mut_slice(TOTAL_BYTES))?;
        let dt_aligned = t0.elapsed();
        assert_eq!(aligned.as_slice(TOTAL_BYTES), reference.as_slice());

        // 2. 16 MiB - 13 byte unaligned read (> 4 MiB, exercises QD=4 sector-aligned chunking).
        let unaligned_len = TOTAL_BYTES - 13;
        let mut unaligned = vec![0u8; unaligned_len];
        let t1 = Instant::now();
        reader.read_exact_at(13, &mut unaligned)?;
        let dt_unaligned = t1.elapsed();
        assert_eq!(unaligned.as_slice(), &reference[13..]);

        // 3. 16 MiB QD=16 async batch (16 x 1 MiB concurrent reads).
        let chunk = TOTAL_BYTES / 16;
        let mut batch_bufs: Vec<Vec<u8>> = (0..16).map(|_| vec![0u8; chunk]).collect();
        let t2 = Instant::now();
        {
            let mut reqs: Vec<DirectIoRequest<'_>> = batch_bufs
                .iter_mut()
                .enumerate()
                .map(|(i, b)| DirectIoRequest {
                    offset: (i * chunk) as u64,
                    dst: b.as_mut_slice(),
                })
                .collect();
            reader.read_batch_async(&mut reqs)?;
        }
        let dt_qd16 = t2.elapsed();
        for (i, b) in batch_bufs.iter().enumerate() {
            assert_eq!(b.as_slice(), &reference[i * chunk..(i + 1) * chunk]);
        }

        let mib = TOTAL_BYTES as f64 / (1024.0 * 1024.0);
        let mbps_aligned = mib / dt_aligned.as_secs_f64().max(1e-9);
        let mbps_unaligned =
            (unaligned_len as f64 / (1024.0 * 1024.0)) / dt_unaligned.as_secs_f64().max(1e-9);
        let mbps_qd16 = mib / dt_qd16.as_secs_f64().max(1e-9);
        eprintln!(
            "[DirectNvmeReader 16 MiB microbench] aligned={mbps_aligned:.1} MiB/s ({dt_aligned:?}), \
             unaligned_qd4={mbps_unaligned:.1} MiB/s ({dt_unaligned:?}), \
             batch_qd16={mbps_qd16:.1} MiB/s ({dt_qd16:?})"
        );

        drop(reader);
        dir.close()?;
        Ok(())
    }
}
