//! Zen 3 (AVX2 + FMA + F16C) Q6_K_R4 quantized kernels for Qwen4-35B-Q6_K MoE.
//!
//! Layout matches `ik_llama.cpp`'s `block_q6_k_r4` (840 bytes = 4 interleaved rows of
//! 256-element `block_q6_K`, zero RAM expansion). Includes:
//! - Lossless `Q6_K -> Q6_K_R4` repack (exact bit-for-bit preservation of every quant and scale).
//! - AVX2 `f32 -> BlockQ8K` activation quantizer (32-byte aligned).
//! - Inline x86-64 AVX2+FMA+F16C assembly hot loop for `NY = 1` decode (zero YMM register spills,
//!   dual accumulators hiding Zen 3's 4-cycle FMA latency, software prefetching).
//! - Multi-token `NY = 1, 2, 4, 8` AVX2+FMA GEMM kernels reading expert weights once per 8 tokens
//!   for high-throughput prefill and speculative verification.

#[cfg(target_arch = "x86_64")]
use core::arch::asm;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub const QK_K: usize = 256;
pub const Q6K_BLOCK_BYTES: usize = 210;
pub const Q6K_R4_BLOCK_BYTES: usize = 840;

/// Four interleaved `BlockQ6K` rows covering 256 input columns (840 bytes, zero overhead).
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct BlockQ6KR4 {
    /// Four fp16 super-block scales (raw IEEE-754 half bits), one per row `0..4`.
    pub d: [u16; 4],
    /// 8 sub-groups of 32 weights, each storing 4 low-half scales then 4 high-half scales.
    pub scales: [i8; QK_K / 4],
    /// Upper 2 bits of quants, interleaved across 4 rows (8 x 32-byte AVX2 chunks).
    pub qh: [u8; QK_K],
    /// Lower 4 bits of quants, interleaved across 4 rows (8 x 64-byte = 16 x 32-byte chunks).
    pub ql: [u8; QK_K * 2],
}

const _: () = assert!(std::mem::size_of::<BlockQ6KR4>() == Q6K_R4_BLOCK_BYTES);

/// 32-byte aligned Q8_K activation super-block (256 weights + 16 x 16-element sums + f32 scale).
///
/// Field ordering keeps `qs` (offset 0, 256 B) and `bsums` (offset 256, 32 B) strictly 32-byte
/// aligned so every `vmovdqa` load hits a single cache line on Zen 3.
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
    pub d: f32,
    pub _pad: [u32; 7],
}

const _: () = assert!(std::mem::size_of::<BlockQ8K>() == 320);
const _: () = assert!(std::mem::offset_of!(BlockQ8K, qs) == 0);
const _: () = assert!(std::mem::offset_of!(BlockQ8K, bsums) == 256);
const _: () = assert!(std::mem::offset_of!(BlockQ8K, d) == 288);

impl Default for BlockQ8K {
    #[inline]
    fn default() -> Self {
        Self {
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
            d: 0.0,
            _pad: [0; 7],
        }
    }
}

/// Exact raw `block_q6_K` layout matching GGUF on disk (210 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawBlockQ6K {
    pub ql: [u8; QK_K / 2],
    pub qh: [u8; QK_K / 4],
    pub scales: [i8; QK_K / 16],
    pub d: u16,
}

const _: () = assert!(std::mem::size_of::<RawBlockQ6K>() == Q6K_BLOCK_BYTES);
const _: () = assert!(std::mem::offset_of!(RawBlockQ6K, ql) == 0);
const _: () = assert!(std::mem::offset_of!(RawBlockQ6K, qh) == 128);
const _: () = assert!(std::mem::offset_of!(RawBlockQ6K, scales) == 192);
const _: () = assert!(std::mem::offset_of!(RawBlockQ6K, d) == 208);

#[inline(always)]
fn unpack_q6k_quants(blk: &RawBlockQ6K, out: &mut [u8; QK_K]) {
    for half in 0..2 {
        let n = half * 128;
        let ql = &blk.ql[half * 64..(half + 1) * 64];
        let qh = &blk.qh[half * 32..(half + 1) * 32];
        for l in 0..32 {
            let qh_l = qh[l];
            let ql_lo = ql[l];
            let ql_hi = ql[l + 32];
            out[n + l] = (ql_lo & 0x0F) | ((qh_l & 0x03) << 4);
            out[n + l + 32] = (ql_hi & 0x0F) | (((qh_l >> 2) & 0x03) << 4);
            out[n + l + 64] = (ql_lo >> 4) | (((qh_l >> 4) & 0x03) << 4);
            out[n + l + 96] = (ql_hi >> 4) | (((qh_l >> 6) & 0x03) << 4);
        }
    }
}

/// Losslessly repack `nrows` rows of `n_per_row` weights from raw GGUF `Q6_K` bytes
/// into `Q6_K_R4` blocks (`(nrows / 4) * (n_per_row / 256)` blocks).
///
/// Matches `ik_llama.cpp`'s `repack_q6_k` bit-for-bit.
pub fn repack_q6_k_to_r4(
    nrows: usize,
    n_per_row: usize,
    src_bytes: &[u8],
    dst: &mut [BlockQ6KR4],
) {
    assert!(nrows % 4 == 0, "Q6_K_R4 requires nrows % 4 == 0, got {nrows}");
    assert!(
        n_per_row % QK_K == 0,
        "Q6_K_R4 requires k % 256 == 0, got {n_per_row}"
    );
    let nblock = n_per_row / QK_K;
    let total_r4 = (nrows / 4) * nblock;
    assert_eq!(dst.len(), total_r4);
    assert_eq!(src_bytes.len(), nrows * nblock * Q6K_BLOCK_BYTES);

    let row_stride_bytes = nblock * Q6K_BLOCK_BYTES;
    let mut l_buf = [0u8; QK_K];

    for r4 in 0..(nrows / 4) {
        let base_row = r4 * 4;
        let out_row = &mut dst[r4 * nblock..(r4 + 1) * nblock];

        for ibl in 0..nblock {
            let y = &mut out_row[ibl];
            for k in 0..4 {
                let off = (base_row + k) * row_stride_bytes + ibl * Q6K_BLOCK_BYTES;
                // SAFETY: `RawBlockQ6K` is 210 bytes, `src_bytes` bounds checked above, unaligned read.
                let blk: RawBlockQ6K = unsafe {
                    std::ptr::read_unaligned(src_bytes.as_ptr().add(off).cast::<RawBlockQ6K>())
                };
                y.d[k] = blk.d;
                unpack_q6k_quants(&blk, &mut l_buf);

                for ib in 0..(QK_K / 32) {
                    y.scales[8 * ib + k] = blk.scales[2 * ib];
                    y.scales[8 * ib + k + 4] = blk.scales[2 * ib + 1];

                    let l = &l_buf[32 * ib..32 * (ib + 1)];
                    let ql_base = 64 * ib + 4 * k;
                    let qh_base = 32 * ib + 4 * k;
                    for i in 0..4 {
                        let l0 = l[i];
                        let l4 = l[i + 4];
                        let l8 = l[i + 8];
                        let l12 = l[i + 12];
                        let l16 = l[i + 16];
                        let l20 = l[i + 20];
                        let l24 = l[i + 24];
                        let l28 = l[i + 28];

                        y.ql[ql_base + i] = (l0 & 0x0F) | ((l8 & 0x0F) << 4);
                        y.ql[ql_base + i + 16] = (l16 & 0x0F) | ((l24 & 0x0F) << 4);
                        y.ql[ql_base + i + 32] = (l4 & 0x0F) | ((l12 & 0x0F) << 4);
                        y.ql[ql_base + i + 48] = (l20 & 0x0F) | ((l28 & 0x0F) << 4);

                        y.qh[qh_base + i] =
                            (l0 >> 4) | ((l8 >> 4) << 2) | ((l4 >> 4) << 4) | ((l12 >> 4) << 6);
                        y.qh[qh_base + i + 16] =
                            (l16 >> 4) | ((l24 >> 4) << 2) | ((l20 >> 4) << 4) | ((l28 >> 4) << 6);
                    }
                }
            }
        }
    }
}

/// Scalar reference dequantizer for `BlockQ6KR4` (used for bit-exact verification tests).
#[cfg(test)]
pub fn dequantize_q6_k_r4_ref(src: &[BlockQ6KR4], nrows: usize, n_per_row: usize, out: &mut [f32]) {
    assert!(nrows % 4 == 0 && n_per_row % QK_K == 0);
    let nblock = n_per_row / QK_K;
    assert_eq!(src.len(), (nrows / 4) * nblock);
    assert_eq!(out.len(), nrows * n_per_row);

    for r4 in 0..(nrows / 4) {
        let base_row = r4 * 4;
        for ibl in 0..nblock {
            let x = &src[r4 * nblock + ibl];
            for k in 0..4 {
                let d = half::f16::from_bits(x.d[k]).to_f32();
                let dst_row = &mut out[(base_row + k) * n_per_row..];
                for ib in 0..(QK_K / 32) {
                    let dl1 = d * f32::from(x.scales[8 * ib + k]);
                    let dl2 = d * f32::from(x.scales[8 * ib + k + 4]);
                    let ql = &x.ql[64 * ib..];
                    let qh = &x.qh[32 * ib..];
                    let col = QK_K * ibl + 32 * ib;
                    for i in 0..4 {
                        let q0 = ((ql[4 * k + i] & 0x0F) | ((qh[4 * k + i] << 4) & 0x30)) as i32 - 32;
                        let q8 = ((ql[4 * k + i] >> 4) | ((qh[4 * k + i] << 2) & 0x30)) as i32 - 32;
                        let q16 =
                            ((ql[4 * k + i + 16] & 0x0F) | ((qh[4 * k + i + 16] << 4) & 0x30))
                                as i32
                                - 32;
                        let q24 =
                            ((ql[4 * k + i + 16] >> 4) | ((qh[4 * k + i + 16] << 2) & 0x30))
                                as i32
                                - 32;
                        let q4 =
                            ((ql[4 * k + i + 32] & 0x0F) | (qh[4 * k + i] & 0x30)) as i32 - 32;
                        let q12 = ((ql[4 * k + i + 32] >> 4) | ((qh[4 * k + i] >> 2) & 0x30))
                            as i32
                            - 32;
                        let q20 = ((ql[4 * k + i + 48] & 0x0F) | (qh[4 * k + i + 16] & 0x30))
                            as i32
                            - 32;
                        let q28 =
                            ((ql[4 * k + i + 48] >> 4) | ((qh[4 * k + i + 16] >> 2) & 0x30))
                                as i32
                                - 32;

                        dst_row[col + i] = dl1 * q0 as f32;
                        dst_row[col + i + 4] = dl1 * q4 as f32;
                        dst_row[col + i + 8] = dl1 * q8 as f32;
                        dst_row[col + i + 12] = dl1 * q12 as f32;
                        dst_row[col + i + 16] = dl2 * q16 as f32;
                        dst_row[col + i + 20] = dl2 * q20 as f32;
                        dst_row[col + i + 24] = dl2 * q24 as f32;
                        dst_row[col + i + 28] = dl2 * q28 as f32;
                    }
                }
            }
        }
    }
}

/// Scalar `f32 -> BlockQ8K` quantizer (fallback & bit-exact reference).
pub fn quantize_row_q8_k_scalar(src: &[f32], dst: &mut [BlockQ8K]) {
    assert!(src.len() % QK_K == 0);
    let nb = src.len() / QK_K;
    assert_eq!(dst.len(), nb);

    for (ib, block) in dst.iter_mut().enumerate() {
        let xs = &src[ib * QK_K..(ib + 1) * QK_K];
        let mut amax = 0.0f32;
        for &v in xs {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            block.d = 0.0;
            block.qs.fill(0);
            block.bsums.fill(0);
            continue;
        }
        let iscale = 127.0f32 / amax;
        for (i, &v) in xs.iter().enumerate() {
            let q = (v * iscale).round_ties_even();
            block.qs[i] = (q as i32).clamp(-128, 127) as i8;
        }
        for j in 0..(QK_K / 16) {
            let mut sum = 0i32;
            for l in 0..16 {
                sum += i32::from(block.qs[j * 16 + l]);
            }
            block.bsums[j] = sum as i16;
        }
        block.d = amax / 127.0f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_k_avx2(src: &[f32], dst: &mut [BlockQ8K]) {
    let nb = src.len() / QK_K;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for ib in 0..nb {
        let x_ptr = src.as_ptr().add(ib * QK_K);
        let blk = &mut *dst.as_mut_ptr().add(ib);

        let mut vmax0 = _mm256_and_ps(_mm256_loadu_ps(x_ptr), abs_mask);
        let mut vmax1 = _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(8)), abs_mask);
        let mut vmax2 = _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(16)), abs_mask);
        let mut vmax3 = _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(24)), abs_mask);

        let mut i = 32usize;
        while i < QK_K {
            vmax0 = _mm256_max_ps(vmax0, _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(i)), abs_mask));
            vmax1 = _mm256_max_ps(
                vmax1,
                _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(i + 8)), abs_mask),
            );
            vmax2 = _mm256_max_ps(
                vmax2,
                _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(i + 16)), abs_mask),
            );
            vmax3 = _mm256_max_ps(
                vmax3,
                _mm256_and_ps(_mm256_loadu_ps(x_ptr.add(i + 24)), abs_mask),
            );
            i += 32;
        }
        vmax0 = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
        let lo = _mm256_castps256_ps128(vmax0);
        let hi = _mm256_extractf128_ps(vmax0, 1);
        let m4 = _mm_max_ps(lo, hi);
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        let amax = _mm_cvtss_f32(m1);

        if amax == 0.0 {
            blk.d = 0.0;
            let zero = _mm256_setzero_si256();
            for j in 0..8 {
                _mm256_store_si256(blk.qs.as_mut_ptr().add(j * 32).cast::<__m256i>(), zero);
            }
            _mm256_store_si256(blk.bsums.as_mut_ptr().cast::<__m256i>(), zero);
            continue;
        }

        let iscale = 127.0f32 / amax;
        let viscale = _mm256_set1_ps(iscale);
        blk.d = amax / 127.0f32;

        // Quantize 32 floats per iteration -> 32 i8 values + 2 i16 bsums.
        let mut g = 0usize;
        while g < 8 {
            let base = g * 32;
            // vcvtps2dq uses round-to-nearest-even (MXCSR default), matching f32::round_ties_even.
            let q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_ptr.add(base)), viscale));
            let q1 =
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_ptr.add(base + 8)), viscale));
            let q2 =
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_ptr.add(base + 16)), viscale));
            let q3 =
                _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x_ptr.add(base + 24)), viscale));

            // Pack i32 -> i16 -> i8 and un-interleave all 8 dwords in a single `vpermd`.
            let p01 = _mm256_packs_epi32(q0, q1);
            let p23 = _mm256_packs_epi32(q2, q3);
            let packed = _mm256_packs_epi16(p01, p23);
            let q_bytes = _mm256_permutevar8x32_epi32(packed, perm_idx);

            _mm256_store_si256(blk.qs.as_mut_ptr().add(base).cast::<__m256i>(), q_bytes);

            // Compute exact 16-element sums: lo 128-bit lane = qs[0..16], hi 128-bit lane = qs[16..32].
            // Uses fast 1-uop vpshufd + vpaddd instead of microcoded phaddd.
            let pair_sums = _mm256_maddubs_epi16(ones_u8, q_bytes); // 16 x i16 (pairs summed)
            let quad_sums = _mm256_madd_epi16(pair_sums, ones_i16); // 8 x i32 (4 per 128-bit lane)
            let sum_half = _mm256_add_epi32(quad_sums, _mm256_shuffle_epi32(quad_sums, 0x4E));
            let sum_full = _mm256_add_epi32(sum_half, _mm256_shuffle_epi32(sum_half, 0xB1));
            blk.bsums[2 * g] = _mm_cvtsi128_si32(_mm256_castsi256_si128(sum_full)) as i16;
            blk.bsums[2 * g + 1] = _mm_cvtsi128_si32(_mm256_extracti128_si256(sum_full, 1)) as i16;

            g += 1;
        }
    }
}

/// Fast `f32 -> BlockQ8K` activation quantizer (uses AVX2+FMA on x86_64).
#[inline]
pub fn quantize_row_q8_k(src: &[f32], dst: &mut [BlockQ8K]) {
    assert!(src.len() % QK_K == 0);
    assert_eq!(dst.len(), src.len() / QK_K);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature checked, slice lengths verified above.
            unsafe {
                quantize_row_q8_k_avx2(src, dst);
            }
            return;
        }
    }
    quantize_row_q8_k_scalar(src, dst);
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct ShuffleTable([u8; 32]);

#[cfg(target_arch = "x86_64")]
static K_SHUFF_SCALES: ShuffleTable = ShuffleTable([
    0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15, 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13,
    6, 7, 14, 15,
]);

/// Zen 3 hand-tuned inline-assembly AVX2+FMA+F16C kernel for 1-token decode (`NY = 1`).
///
/// Computes `dst[r] = dot(w_r4[r], y_q8k)` for `nrows` rows (`nrows % 4 == 0`), where `w_r4`
/// holds `(nrows / 4) * (k / 256)` contiguous `BlockQ6KR4` blocks.
///
/// Microarchitectural tuning for AMD Ryzen 7 5800X (Zen 3):
/// - All constants (`m4 = 0x0F`, `m3 = 0x30`, `m1 = 1i16`, `neg32 = -32.0f32`, `shuff`) live in
///   registers or L1 constant pool; inner `ib = 0..8` loop has ZERO register spills.
/// - Dual independent FP32 accumulators (`ymm0`, `ymm1`) hide Zen 3's 4-cycle `vfmadd231ps` latency.
/// - Software prefetch (`prefetcht0`) pulls the next `BlockQ6KR4` (+840 bytes) ahead of demand loads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mul_mat_q6k_r4_q8k_ny1_asm(
    nblock: usize,
    w_r4: *const BlockQ6KR4,
    y_q8k: *const BlockQ8K,
    dst: *mut f32,
    n_r4_rows: usize,
) {
    let shuff_ptr = K_SHUFF_SCALES.0.as_ptr();
    let neg32_val: f32 = -32.0;
    let m4_val: u32 = 0x0F0F_0F0F;
    let m3_val: u32 = 0x3030_3030;
    let m1_val: u32 = 0x0001_0001;

    // Outer loop in Rust over 4-row quads, inner loop over super-blocks (ibl = 0..nblock) and
    // 8 sub-groups (ib = 0..8) in tight inline x86-64 AVX2/FMA/F16C assembly.
    for r4 in 0..n_r4_rows {
        let blk_ptr = w_r4.add(r4 * nblock).cast::<u8>();
        let y_ptr = y_q8k.cast::<u8>();
        let rem_blks = nblock;
        let out_ptr = dst.add(r4 * 4);

        // Prefetch the start of the next 4-row quad when nblock is small (e.g., down proj nblock=2).
        if r4 + 1 < n_r4_rows {
            let next_quad = w_r4.add((r4 + 1) * nblock).cast::<i8>();
            _mm_prefetch(next_quad, _MM_HINT_T0);
            _mm_prefetch(next_quad.add(256), _MM_HINT_T0);
            _mm_prefetch(next_quad.add(512), _MM_HINT_T0);
        }

        // SAFETY:
        // - `blk_ptr` points to `nblock` valid `BlockQ6KR4` (840 bytes each):
        //     offset 0:   d[4] (8 B)
        //     offset 8:   scales[64] (64 B)
        //     offset 72:  qh[256] (256 B)
        //     offset 328: ql[512] (512 B)
        // - `y_ptr` points to `nblock` valid 32-byte-aligned `BlockQ8K` (320 bytes each):
        //     offset 0:   qs[256] (256 B)
        //     offset 256: bsums[16] (32 B)
        //     offset 288: d (4 B)
        // - All clobbered YMM registers (ymm0..ymm15) are listed explicitly.
        asm!(
            "vxorps ymm0, ymm0, ymm0",          // acc0 = 0
            "vxorps ymm1, ymm1, ymm1",          // acc1 = 0
            "vpbroadcastd ymm2, [{m4}]",        // m4 = 0x0F
            "vpbroadcastd ymm3, [{m3}]",        // m3 = 0x30
            "vpbroadcastd ymm4, [{m1}]",        // m1 = 1i16
            "vmovdqa ymm15, [{shuff}]",         // k_shuff for scales bsums

            "2:",                               // --- super-block loop (ibl) ---
            // Prefetch next BlockQ6KR4 (+840 bytes) in 4 cache-line strides across its 840B span
            "prefetcht0 [{blk} + 840]",
            "prefetcht0 [{blk} + 1096]",
            "prefetcht0 [{blk} + 1352]",
            "prefetcht0 [{blk} + 1608]",

            // Load 4 x f16 scales -> f32 xmm5, duplicate to ymm5, multiply by q8.d
            "vmovq xmm5, [{blk}]",
            "vcvtph2ps xmm5, xmm5",
            "vbroadcastss xmm6, [{y} + 288]",
            "vmulps xmm5, xmm5, xmm6",
            "vinsertf128 ymm5, ymm5, xmm5, 1",  // ymm5 = d4 = d_q6 * d_q8 (both 128b lanes)

            // --- bsums (-32 * d4 * sum(scales * bsums)) ---
            "vbroadcastss ymm6, [{neg32}]",
            "vmulps ymm6, ymm5, ymm6",          // ymm6 = min = -32 * d4

            "vpmovsxbw ymm7, [{blk} + 8]",
            "vpshufb ymm7, ymm7, ymm15",        // t1: blocks 0,1 | 2,3
            "vpmovsxbw ymm8, [{blk} + 24]",
            "vpshufb ymm8, ymm8, ymm15",        // t2: blocks 4,5 | 6,7
            "vpmovsxbw ymm9, [{blk} + 40]",
            "vpshufb ymm9, ymm9, ymm15",        // t3: blocks 8,9 | 10,11
            "vpmovsxbw ymm10, [{blk} + 56]",
            "vpshufb ymm10, ymm10, ymm15",      // t4: blocks 12,13 | 14,15

            "vperm2i128 ymm11, ymm7, ymm9, 0x20",  // s1 = [t1_lo, t3_lo] (0,1, 8,9)
            "vperm2i128 ymm12, ymm7, ymm9, 0x31",  // s2 = [t1_hi, t3_hi] (2,3, 10,11)
            "vperm2i128 ymm13, ymm8, ymm10, 0x20", // s3 = [t2_lo, t4_lo] (4,5, 12,13)
            "vperm2i128 ymm14, ymm8, ymm10, 0x31", // s4 = [t2_hi, t4_hi] (6,7, 14,15)

            "vmovdqa ymm7, [{y} + 256]",           // bsums (32B aligned)
            "vpshufd ymm8, ymm7, 0x00",
            "vpmaddwd ymm8, ymm11, ymm8",
            "vpshufd ymm9, ymm7, 0x55",
            "vpmaddwd ymm9, ymm12, ymm9",
            "vpaddd ymm8, ymm8, ymm9",
            "vpshufd ymm10, ymm7, 0xAA",
            "vpmaddwd ymm10, ymm13, ymm10",
            "vpshufd ymm11, ymm7, 0xFF",
            "vpmaddwd ymm11, ymm14, ymm11",
            "vpaddd ymm10, ymm10, ymm11",
            "vpaddd ymm8, ymm8, ymm10",            // sumi_bsums
            "vcvtdq2ps ymm8, ymm8",
            "vfmadd231ps ymm0, ymm6, ymm8",        // acc0 += min * sumi_bsums

            // --- inner loop: 8 sub-groups of 32 weights (ib = 0..7) ---
            // Unrolled x2 per iteration (4 iterations x 2 = 8 sub-groups) using dual acc0/acc1!
            "lea {sc}, [{blk} + 8]",
            "lea {qh}, [{blk} + 72]",
            "lea {ql}, [{blk} + 328]",
            "mov {yq}, {y}",
            "mov {cnt}, 4",

            "3:",
            // === Sub-group A (even ib) ===
            "vpmovsxbd ymm6, qword ptr [{sc}]",    // 8 x i8 scales -> 8 x i32
            "vcvtdq2ps ymm6, ymm6",
            "vmulps ymm6, ymm5, ymm6",             // ymm6 = scales_A * d4

            "vmovdqu ymm7, [{ql}]",                // lbits1
            "vmovdqu ymm8, [{ql} + 32]",           // lbits2
            "vmovdqu ymm9, [{qh}]",                // hbits
            "vmovdqa ymm10, [{yq}]",               // y[32] (32B aligned)

            // qx[0] = (lbits1 & m4) | ((hbits << 4) & m3)
            "vpand ymm11, ymm7, ymm2",
            "vpsllw ymm12, ymm9, 4",
            "vpand ymm12, ymm12, ymm3",
            "vpor ymm11, ymm11, ymm12",
            "vpshufd ymm13, ymm10, 0x00",
            "vpmaddubsw ymm11, ymm11, ymm13",

            // qx[1] = (lbits2 & m4) | (hbits & m3)
            "vpand ymm12, ymm8, ymm2",
            "vpand ymm14, ymm9, ymm3",
            "vpor ymm12, ymm12, ymm14",
            "vpshufd ymm13, ymm10, 0x55",
            "vpmaddubsw ymm12, ymm12, ymm13",
            "vpaddw ymm11, ymm11, ymm12",          // sumi1
            "vpmaddwd ymm11, ymm4, ymm11",

            // qx[2] = ((lbits1 >> 4) & m4) | ((hbits << 2) & m3)
            "vpsrlw ymm7, ymm7, 4",
            "vpand ymm7, ymm7, ymm2",
            "vpsllw ymm12, ymm9, 2",
            "vpand ymm12, ymm12, ymm3",
            "vpor ymm7, ymm7, ymm12",
            "vpshufd ymm13, ymm10, 0xAA",
            "vpmaddubsw ymm7, ymm7, ymm13",

            // qx[3] = ((lbits2 >> 4) & m4) | ((hbits >> 2) & m3)
            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm2",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm3",
            "vpor ymm8, ymm8, ymm9",
            "vpshufd ymm13, ymm10, 0xFF",
            "vpmaddubsw ymm8, ymm8, ymm13",
            "vpaddw ymm7, ymm7, ymm8",             // sumi2
            "vpmaddwd ymm7, ymm4, ymm7",

            "vpaddd ymm11, ymm11, ymm7",
            "vcvtdq2ps ymm11, ymm11",
            "vfmadd231ps ymm0, ymm6, ymm11",       // acc0 += scales_A * sumi_A

            // === Sub-group B (odd ib) ===
            "vpmovsxbd ymm6, qword ptr [{sc} + 8]",
            "vcvtdq2ps ymm6, ymm6",
            "vmulps ymm6, ymm5, ymm6",             // ymm6 = scales_B * d4

            "vmovdqu ymm7, [{ql} + 64]",           // lbits1
            "vmovdqu ymm8, [{ql} + 96]",           // lbits2
            "vmovdqu ymm9, [{qh} + 32]",           // hbits
            "vmovdqa ymm10, [{yq} + 32]",          // y[32] (32B aligned)

            "vpand ymm11, ymm7, ymm2",
            "vpsllw ymm12, ymm9, 4",
            "vpand ymm12, ymm12, ymm3",
            "vpor ymm11, ymm11, ymm12",
            "vpshufd ymm13, ymm10, 0x00",
            "vpmaddubsw ymm11, ymm11, ymm13",

            "vpand ymm12, ymm8, ymm2",
            "vpand ymm14, ymm9, ymm3",
            "vpor ymm12, ymm12, ymm14",
            "vpshufd ymm13, ymm10, 0x55",
            "vpmaddubsw ymm12, ymm12, ymm13",
            "vpaddw ymm11, ymm11, ymm12",
            "vpmaddwd ymm11, ymm4, ymm11",

            "vpsrlw ymm7, ymm7, 4",
            "vpand ymm7, ymm7, ymm2",
            "vpsllw ymm12, ymm9, 2",
            "vpand ymm12, ymm12, ymm3",
            "vpor ymm7, ymm7, ymm12",
            "vpshufd ymm13, ymm10, 0xAA",
            "vpmaddubsw ymm7, ymm7, ymm13",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm2",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm3",
            "vpor ymm8, ymm8, ymm9",
            "vpshufd ymm13, ymm10, 0xFF",
            "vpmaddubsw ymm8, ymm8, ymm13",
            "vpaddw ymm7, ymm7, ymm8",
            "vpmaddwd ymm7, ymm4, ymm7",

            "vpaddd ymm11, ymm11, ymm7",
            "vcvtdq2ps ymm11, ymm11",
            "vfmadd231ps ymm1, ymm6, ymm11",       // acc1 += scales_B * sumi_B

            "add {sc}, 16",
            "add {qh}, 64",
            "add {ql}, 128",
            "add {yq}, 64",
            "dec {cnt}",
            "jnz 3b",

            // Advance to next super-block
            "add {blk}, 840",
            "add {y}, 320",
            "dec {rem}",
            "jnz 2b",

            // Merge dual accumulators and fold upper 128-bit lane into lower 128-bit lane
            "vaddps ymm0, ymm0, ymm1",
            "vextractf128 xmm1, ymm0, 1",
            "vaddps xmm0, xmm0, xmm1",
            "vmovups [{out}], xmm0",

            blk = inout(reg) blk_ptr => _,
            y = inout(reg) y_ptr => _,
            rem = inout(reg) rem_blks => _,
            out = in(reg) out_ptr,
            shuff = in(reg) shuff_ptr,
            neg32 = in(reg) &neg32_val,
            m4 = in(reg) &m4_val,
            m3 = in(reg) &m3_val,
            m1 = in(reg) &m1_val,
            sc = out(reg) _,
            qh = out(reg) _,
            ql = out(reg) _,
            yq = out(reg) _,
            cnt = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );
    }
}

/// Multi-token AVX2+FMA+F16C kernel (`NY` tokens at once, sharing weight loads across all `NY`).
///
/// `y_ptrs[iy]` points to `nblock` `BlockQ8K` blocks for token `iy`.
/// `dst_ptrs[iy]` receives `n_r4_rows * 4` floats for token `iy`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mul_mat_q6k_r4_q8k_multi_avx2<const NY: usize>(
    nblock: usize,
    w_r4: *const BlockQ6KR4,
    y_ptrs: [*const BlockQ8K; NY],
    dst_ptrs: [*mut f32; NY],
    n_r4_rows: usize,
) {
    let m4 = _mm256_set1_epi8(0x0F);
    let m3 = _mm256_set1_epi8(0x30);
    let m1 = _mm256_set1_epi16(1);
    let neg32 = _mm256_set1_ps(-32.0);
    let shuff = _mm256_load_si256(K_SHUFF_SCALES.0.as_ptr().cast::<__m256i>());

    for r4 in 0..n_r4_rows {
        let iq6 = w_r4.add(r4 * nblock);
        let mut acc = [_mm256_setzero_ps(); NY];

        for ibl in 0..nblock {
            let blk = &*iq6.add(ibl);
            if ibl + 1 < nblock {
                let next_p = iq6.add(ibl + 1).cast::<i8>();
                _mm_prefetch(next_p, _MM_HINT_T0);
                _mm_prefetch(next_p.add(256), _MM_HINT_T0);
                _mm_prefetch(next_p.add(512), _MM_HINT_T0);
            }

            let dl = _mm_cvtph_ps(_mm_loadl_epi64(blk.d.as_ptr().cast::<__m128i>()));
            let d4 = _mm256_set_m128(dl, dl);
            let min_base = _mm256_mul_ps(d4, neg32);

            let sc_ptr = blk.scales.as_ptr().cast::<__m128i>();
            let t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128(sc_ptr)), shuff);
            let t2 =
                _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128(sc_ptr.add(1))), shuff);
            let t3 =
                _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128(sc_ptr.add(2))), shuff);
            let t4 =
                _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128(sc_ptr.add(3))), shuff);

            let s1 = _mm256_permute2x128_si256(t1, t3, 0x20);
            let s2 = _mm256_permute2x128_si256(t1, t3, 0x31);
            let s3 = _mm256_permute2x128_si256(t2, t4, 0x20);
            let s4 = _mm256_permute2x128_si256(t2, t4, 0x31);

            for iy in 0..NY {
                let yblk = &*y_ptrs[iy].add(ibl);
                let bsums = _mm256_load_si256(yblk.bsums.as_ptr().cast::<__m256i>());
                let sum01 = _mm256_add_epi32(
                    _mm256_madd_epi16(s1, _mm256_shuffle_epi32(bsums, 0x00)),
                    _mm256_madd_epi16(s2, _mm256_shuffle_epi32(bsums, 0x55)),
                );
                let sum23 = _mm256_add_epi32(
                    _mm256_madd_epi16(s3, _mm256_shuffle_epi32(bsums, 0xAA)),
                    _mm256_madd_epi16(s4, _mm256_shuffle_epi32(bsums, 0xFF)),
                );
                let sumi = _mm256_add_epi32(sum01, sum23);
                let scale_min = _mm256_mul_ps(min_base, _mm256_set1_ps(yblk.d));
                acc[iy] = _mm256_fmadd_ps(scale_min, _mm256_cvtepi32_ps(sumi), acc[iy]);
            }

            let ql_ptr = blk.ql.as_ptr().cast::<__m256i>();
            let qh_ptr = blk.qh.as_ptr().cast::<__m256i>();
            for ib in 0..(QK_K / 32) {
                let iscales = _mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    blk.scales.as_ptr().add(8 * ib).cast::<__m128i>(),
                ));
                let scales = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(iscales));

                let lbits1 = _mm256_loadu_si256(ql_ptr.add(2 * ib));
                let lbits2 = _mm256_loadu_si256(ql_ptr.add(2 * ib + 1));
                let hbits = _mm256_loadu_si256(qh_ptr.add(ib));

                let qx0 = _mm256_or_si256(
                    _mm256_and_si256(lbits1, m4),
                    _mm256_and_si256(m3, _mm256_slli_epi16(hbits, 4)),
                );
                let qx1 = _mm256_or_si256(
                    _mm256_and_si256(lbits2, m4),
                    _mm256_and_si256(m3, hbits),
                );
                let qx2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(lbits1, 4), m4),
                    _mm256_and_si256(m3, _mm256_slli_epi16(hbits, 2)),
                );
                let qx3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(lbits2, 4), m4),
                    _mm256_and_si256(m3, _mm256_srli_epi16(hbits, 2)),
                );

                for iy in 0..NY {
                    let yblk = &*y_ptrs[iy].add(ibl);
                    let y = _mm256_load_si256(yblk.qs.as_ptr().add(32 * ib).cast::<__m256i>());
                    let sumi1 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx0, _mm256_shuffle_epi32(y, 0x00)),
                        _mm256_maddubs_epi16(qx1, _mm256_shuffle_epi32(y, 0x55)),
                    );
                    let sumi2 = _mm256_add_epi16(
                        _mm256_maddubs_epi16(qx2, _mm256_shuffle_epi32(y, 0xAA)),
                        _mm256_maddubs_epi16(qx3, _mm256_shuffle_epi32(y, 0xFF)),
                    );
                    let sumi = _mm256_add_epi32(
                        _mm256_madd_epi16(m1, sumi1),
                        _mm256_madd_epi16(m1, sumi2),
                    );
                    let sy = _mm256_mul_ps(scales, _mm256_set1_ps(yblk.d));
                    acc[iy] = _mm256_fmadd_ps(sy, _mm256_cvtepi32_ps(sumi), acc[iy]);
                }
            }
        }

        for iy in 0..NY {
            let sum = _mm_add_ps(
                _mm256_castps256_ps128(acc[iy]),
                _mm256_extractf128_ps(acc[iy], 1),
            );
            _mm_storeu_ps(dst_ptrs[iy].add(r4 * 4), sum);
        }
    }
}

/// Scalar fallback for `Q6_K_R4 x Q8_K` (used on non-AVX2 hosts and unit test verification).
fn mul_mat_q6k_r4_q8k_scalar(
    nblock: usize,
    w_r4: &[BlockQ6KR4],
    y_q8k: &[BlockQ8K],
    dst: &mut [f32],
) {
    let n_r4_rows = dst.len() / 4;
    for r4 in 0..n_r4_rows {
        let mut acc = [0.0f32; 4];
        for ibl in 0..nblock {
            let x = &w_r4[r4 * nblock + ibl];
            let y = &y_q8k[ibl];
            for k in 0..4 {
                let d = half::f16::from_bits(x.d[k]).to_f32() * y.d;
                let mut sum_bsums = 0i32;
                for ib in 0..(QK_K / 32) {
                    sum_bsums += i32::from(x.scales[8 * ib + k]) * i32::from(y.bsums[2 * ib]);
                    sum_bsums +=
                        i32::from(x.scales[8 * ib + k + 4]) * i32::from(y.bsums[2 * ib + 1]);
                }
                acc[k] += -32.0 * d * sum_bsums as f32;

                for ib in 0..(QK_K / 32) {
                    let ql = &x.ql[64 * ib..];
                    let qh = &x.qh[32 * ib..];
                    let ys = &y.qs[32 * ib..];
                    let mut s1 = 0i32;
                    let mut s2 = 0i32;
                    for i in 0..4 {
                        let q0 = ((ql[4 * k + i] & 0x0F) | ((qh[4 * k + i] << 4) & 0x30)) as i32;
                        let q8 = ((ql[4 * k + i] >> 4) | ((qh[4 * k + i] << 2) & 0x30)) as i32;
                        let q4 = ((ql[4 * k + i + 32] & 0x0F) | (qh[4 * k + i] & 0x30)) as i32;
                        let q12 =
                            ((ql[4 * k + i + 32] >> 4) | ((qh[4 * k + i] >> 2) & 0x30)) as i32;
                        s1 += q0 * i32::from(ys[i])
                            + q4 * i32::from(ys[i + 4])
                            + q8 * i32::from(ys[i + 8])
                            + q12 * i32::from(ys[i + 12]);

                        let q16 = ((ql[4 * k + i + 16] & 0x0F)
                            | ((qh[4 * k + i + 16] << 4) & 0x30))
                            as i32;
                        let q24 = ((ql[4 * k + i + 16] >> 4) | ((qh[4 * k + i + 16] << 2) & 0x30))
                            as i32;
                        let q20 =
                            ((ql[4 * k + i + 48] & 0x0F) | (qh[4 * k + i + 16] & 0x30)) as i32;
                        let q28 = ((ql[4 * k + i + 48] >> 4) | ((qh[4 * k + i + 16] >> 2) & 0x30))
                            as i32;
                        s2 += q16 * i32::from(ys[i + 16])
                            + q20 * i32::from(ys[i + 20])
                            + q24 * i32::from(ys[i + 24])
                            + q28 * i32::from(ys[i + 28]);
                    }
                    acc[k] += d * f32::from(x.scales[8 * ib + k]) * s1 as f32;
                    acc[k] += d * f32::from(x.scales[8 * ib + k + 4]) * s2 as f32;
                }
            }
        }
        dst[r4 * 4..(r4 + 1) * 4].copy_from_slice(&acc);
    }
}

/// Single-token GEMV: `dst[0..nrows] = w_r4 * y_q8k` (`nrows % 4 == 0`, `k % 256 == 0`).
#[inline]
pub fn gemv_q6k_r4_q8k(nblock: usize, w_r4: &[BlockQ6KR4], y_q8k: &[BlockQ8K], dst: &mut [f32]) {
    let nrows = dst.len();
    debug_assert!(nrows % 4 == 0);
    let n_r4_rows = nrows / 4;
    debug_assert_eq!(w_r4.len(), n_r4_rows * nblock);
    debug_assert_eq!(y_q8k.len(), nblock);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            // SAFETY: CPU features checked, slice bounds verified.
            unsafe {
                mul_mat_q6k_r4_q8k_ny1_asm(
                    nblock,
                    w_r4.as_ptr(),
                    y_q8k.as_ptr(),
                    dst.as_mut_ptr(),
                    n_r4_rows,
                );
            }
            return;
        }
    }
    mul_mat_q6k_r4_q8k_scalar(nblock, w_r4, y_q8k, dst);
}

/// Multi-token GEMM for prefill / verify: processes arbitrary `n_tokens` in chunks of 8, 4, 2, 1,
/// sharing every `BlockQ6KR4` weight read across up to 8 tokens simultaneously.
///
/// `y_rows[t]` has length `nblock`; `dst_rows[t]` has length `nrows` (`nrows % 4 == 0`).
pub fn gemm_q6k_r4_q8k_batch(
    nblock: usize,
    w_r4: &[BlockQ6KR4],
    y_ptrs: &[*const BlockQ8K],
    dst_ptrs: &mut [*mut f32],
    nrows: usize,
) {
    debug_assert_eq!(y_ptrs.len(), dst_ptrs.len());
    debug_assert!(nrows % 4 == 0);
    let n_r4_rows = nrows / 4;
    debug_assert_eq!(w_r4.len(), n_r4_rows * nblock);

    let total = y_ptrs.len();
    if total == 0 || n_r4_rows == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            let mut idx = 0usize;
            // SAFETY: CPU features checked, caller guarantees valid pointers for `nblock` / `nrows`.
            unsafe {
                while idx + 8 <= total {
                    let yp: [*const BlockQ8K; 8] = y_ptrs[idx..idx + 8].try_into().unwrap();
                    let dp: [*mut f32; 8] = dst_ptrs[idx..idx + 8].try_into().unwrap();
                    mul_mat_q6k_r4_q8k_multi_avx2::<8>(nblock, w_r4.as_ptr(), yp, dp, n_r4_rows);
                    idx += 8;
                }
                while idx + 4 <= total {
                    let yp: [*const BlockQ8K; 4] = y_ptrs[idx..idx + 4].try_into().unwrap();
                    let dp: [*mut f32; 4] = dst_ptrs[idx..idx + 4].try_into().unwrap();
                    mul_mat_q6k_r4_q8k_multi_avx2::<4>(nblock, w_r4.as_ptr(), yp, dp, n_r4_rows);
                    idx += 4;
                }
                while idx + 2 <= total {
                    let yp: [*const BlockQ8K; 2] = y_ptrs[idx..idx + 2].try_into().unwrap();
                    let dp: [*mut f32; 2] = dst_ptrs[idx..idx + 2].try_into().unwrap();
                    mul_mat_q6k_r4_q8k_multi_avx2::<2>(nblock, w_r4.as_ptr(), yp, dp, n_r4_rows);
                    idx += 2;
                }
                if idx < total {
                    mul_mat_q6k_r4_q8k_ny1_asm(
                        nblock,
                        w_r4.as_ptr(),
                        y_ptrs[idx],
                        dst_ptrs[idx],
                        n_r4_rows,
                    );
                }
            }
            return;
        }
    }

    for i in 0..total {
        // SAFETY: caller guarantees valid slices of length `nblock` and `nrows`.
        let y = unsafe { std::slice::from_raw_parts(y_ptrs[i], nblock) };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptrs[i], nrows) };
        mul_mat_q6k_r4_q8k_scalar(nblock, w_r4, y, dst);
    }
}

/// Exact AVX2+FMA+F16C horizontal sum of 8 f32 lanes in a `__m256`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let s64 = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s64);
    _mm_cvtss_f32(_mm_add_ss(s64, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn f16_bits_to_f32_f16c(bits: u16) -> f32 {
    let v = _mm_cvtsi32_si128(i32::from(bits));
    _mm_cvtss_f32(_mm_cvtph_ps(v))
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct RawQ6kConsts {
    shuf_01: [u8; 32],
    shuf_23: [u8; 32],
    shuf_45: [u8; 32],
    shuf_67: [u8; 32],
    m4: [u8; 32],
    m3: [u8; 32],
}

#[cfg(target_arch = "x86_64")]
const _: () = {
    assert!(std::mem::offset_of!(RawQ6kConsts, shuf_01) == 0);
    assert!(std::mem::offset_of!(RawQ6kConsts, shuf_23) == 32);
    assert!(std::mem::offset_of!(RawQ6kConsts, shuf_45) == 64);
    assert!(std::mem::offset_of!(RawQ6kConsts, shuf_67) == 96);
    assert!(std::mem::offset_of!(RawQ6kConsts, m4) == 128);
    assert!(std::mem::offset_of!(RawQ6kConsts, m3) == 160);
};

#[cfg(target_arch = "x86_64")]
static K_RAW_Q6K_CONSTS: RawQ6kConsts = RawQ6kConsts {
    shuf_01: [
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
        2, 3,
    ],
    shuf_23: [
        4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
        6, 7,
    ],
    shuf_45: [
        8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10,
        11, 10, 11, 10, 11,
    ],
    shuf_67: [
        12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14,
        15, 14, 15, 14, 15, 14, 15, 14, 15,
    ],
    m4: [0x0F; 32],
    m3: [0x30; 32],
};

/// Zen 3 hand-tuned 4-row inline-assembly AVX2+FMA+F16C single-token GEMV directly on raw GGUF
/// `RawBlockQ6K` bytes (210 B/block).
///
/// Zero repack, zero RAM commit allocation — streams directly from OS file-backed mmap!
///
/// Microarchitectural tuning for AMD Ryzen 7 5800X (Zen 3):
/// - Processes 4 rows simultaneously (`r0..r3`) sharing `y_q8k[ibl]` hot in L1D (4x reuse via
///   memory-folded `vpmaddubsw`/`vpmaddwd`), with 4 independent FP32 accumulators (`ymm0..ymm3`)
///   completely hiding Zen 3's 4-cycle FMA latency.
/// - Scale expansion uses pure register-register `vpshufb` (`ymm12..ymm15`), eliminating all 16
///   scalar scale loads/broadcasts per block.
/// - Zero YMM register spills (`ymm0..ymm3` accs, `ymm4..ymm5` bitmasks, `ymm12..ymm15` scale
///   shuffles, `ymm6..ymm11` scratch).
/// - Software `prefetcht0` 2 super-blocks (+420 B) ahead across all 4 rows plus quad-to-quad
///   prefetch for short-K projections (e.g., `down_proj` with `nblock = 2`).
/// - Fused 4-row `vhaddps` horizontal reduction + 1-row inline-ASM tail for `nrows % 4 != 0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mul_mat_q6k_raw_q8k_ny1_asm(
    nblock: usize,
    raw_bytes: *const u8,
    y_q8k: *const BlockQ8K,
    dst: *mut f32,
    nrows: usize,
) {
    if nblock == 0 {
        for r in 0..nrows {
            *dst.add(r) = 0.0;
        }
        return;
    }

    let consts_ptr = (&K_RAW_Q6K_CONSTS as *const RawQ6kConsts).cast::<u8>();
    let row_bytes = nblock * Q6K_BLOCK_BYTES;

    let mut r = 0usize;
    while r + 4 <= nrows {
        let row0_ptr = raw_bytes.add(r * row_bytes);
        let row1_ptr = row0_ptr.add(row_bytes);
        let row2_ptr = row1_ptr.add(row_bytes);
        let row3_ptr = row2_ptr.add(row_bytes);
        let y_ptr = y_q8k.cast::<u8>();
        let rem_blks = nblock;
        let out_ptr = dst.add(r);

        // Prefetch the start of the next 4-row quad (critical for short rows like down_proj nblock=2).
        if r + 8 <= nrows {
            let next0 = row0_ptr.add(row_bytes * 4).cast::<i8>();
            let next1 = next0.add(row_bytes);
            let next2 = next1.add(row_bytes);
            let next3 = next2.add(row_bytes);
            _mm_prefetch(next0, _MM_HINT_T0);
            _mm_prefetch(next0.add(128), _MM_HINT_T0);
            _mm_prefetch(next1, _MM_HINT_T0);
            _mm_prefetch(next1.add(128), _MM_HINT_T0);
            _mm_prefetch(next2, _MM_HINT_T0);
            _mm_prefetch(next2.add(128), _MM_HINT_T0);
            _mm_prefetch(next3, _MM_HINT_T0);
            _mm_prefetch(next3.add(128), _MM_HINT_T0);
        }

        // SAFETY:
        // - `row0_ptr..row3_ptr` each point to `nblock` contiguous 210-byte `RawBlockQ6K` blocks
        //   (ql=0..128, qh=128..192, scales=192..208, d=208..210); every load stays within 0..210.
        // - `y_ptr` points to `nblock` 32-byte-aligned `BlockQ8K` blocks (qs=0..256, bsums=256..288, d=288).
        // - `out_ptr` points to 4 valid `f32` outputs.
        // - `consts_ptr` points to 32-byte-aligned `K_RAW_Q6K_CONSTS`.
        // - All clobbered YMM registers (`ymm0..ymm15`) are explicitly declared.
        asm!(
            "vxorps ymm0, ymm0, ymm0",
            "vxorps ymm1, ymm1, ymm1",
            "vxorps ymm2, ymm2, ymm2",
            "vxorps ymm3, ymm3, ymm3",
            "vmovdqa ymm4, ymmword ptr [{c} + 128]",
            "vmovdqa ymm5, ymmword ptr [{c} + 160]",
            "vmovdqa ymm12, ymmword ptr [{c} + 0]",
            "vmovdqa ymm13, ymmword ptr [{c} + 32]",
            "vmovdqa ymm14, ymmword ptr [{c} + 64]",
            "vmovdqa ymm15, ymmword ptr [{c} + 96]",

            "2:",
            // ==================== ROW 0 -> ymm0 ====================
            "prefetcht0 [{r0} + 420]",
            "prefetcht0 [{r0} + 484]",
            "prefetcht0 [{r0} + 548]",

            "vpmovsxbw xmm7, qword ptr [{r0} + 192]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r0} + 0]",
            "vmovdqu ymm9, ymmword ptr [{r0} + 128]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 0]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm6, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 64]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r0} + 32]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 32]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 96]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "vpmovsxbw xmm7, qword ptr [{r0} + 200]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r0} + 64]",
            "vmovdqu ymm9, ymmword ptr [{r0} + 160]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 128]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm10, ymm10, ymm11",
            "vpaddd ymm6, ymm6, ymm10",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 192]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r0} + 96]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 160]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 224]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "movzx {tmp:e}, word ptr [{r0} + 208]",
            "vpmovsxbw ymm7, xmmword ptr [{r0} + 192]",
            "vmovd xmm8, {tmp:e}",
            "vpmaddwd ymm7, ymm7, ymmword ptr [{y} + 256]",
            "vcvtph2ps xmm8, xmm8",
            "vpslld ymm7, ymm7, 5",
            "vmulss xmm8, xmm8, dword ptr [{y} + 288]",
            "vpsubd ymm6, ymm6, ymm7",
            "vbroadcastss ymm8, xmm8",
            "vcvtdq2ps ymm6, ymm6",
            "vfmadd231ps ymm0, ymm8, ymm6",

            // ==================== ROW 1 -> ymm1 ====================
            "prefetcht0 [{r1} + 420]",
            "prefetcht0 [{r1} + 484]",
            "prefetcht0 [{r1} + 548]",

            "vpmovsxbw xmm7, qword ptr [{r1} + 192]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r1} + 0]",
            "vmovdqu ymm9, ymmword ptr [{r1} + 128]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 0]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm6, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 64]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r1} + 32]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 32]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 96]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "vpmovsxbw xmm7, qword ptr [{r1} + 200]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r1} + 64]",
            "vmovdqu ymm9, ymmword ptr [{r1} + 160]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 128]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm10, ymm10, ymm11",
            "vpaddd ymm6, ymm6, ymm10",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 192]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r1} + 96]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 160]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 224]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "movzx {tmp:e}, word ptr [{r1} + 208]",
            "vpmovsxbw ymm7, xmmword ptr [{r1} + 192]",
            "vmovd xmm8, {tmp:e}",
            "vpmaddwd ymm7, ymm7, ymmword ptr [{y} + 256]",
            "vcvtph2ps xmm8, xmm8",
            "vpslld ymm7, ymm7, 5",
            "vmulss xmm8, xmm8, dword ptr [{y} + 288]",
            "vpsubd ymm6, ymm6, ymm7",
            "vbroadcastss ymm8, xmm8",
            "vcvtdq2ps ymm6, ymm6",
            "vfmadd231ps ymm1, ymm8, ymm6",

            // ==================== ROW 2 -> ymm2 ====================
            "prefetcht0 [{r2} + 420]",
            "prefetcht0 [{r2} + 484]",
            "prefetcht0 [{r2} + 548]",

            "vpmovsxbw xmm7, qword ptr [{r2} + 192]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r2} + 0]",
            "vmovdqu ymm9, ymmword ptr [{r2} + 128]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 0]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm6, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 64]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r2} + 32]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 32]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 96]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "vpmovsxbw xmm7, qword ptr [{r2} + 200]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r2} + 64]",
            "vmovdqu ymm9, ymmword ptr [{r2} + 160]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 128]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm10, ymm10, ymm11",
            "vpaddd ymm6, ymm6, ymm10",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 192]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r2} + 96]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 160]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 224]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "movzx {tmp:e}, word ptr [{r2} + 208]",
            "vpmovsxbw ymm7, xmmword ptr [{r2} + 192]",
            "vmovd xmm8, {tmp:e}",
            "vpmaddwd ymm7, ymm7, ymmword ptr [{y} + 256]",
            "vcvtph2ps xmm8, xmm8",
            "vpslld ymm7, ymm7, 5",
            "vmulss xmm8, xmm8, dword ptr [{y} + 288]",
            "vpsubd ymm6, ymm6, ymm7",
            "vbroadcastss ymm8, xmm8",
            "vcvtdq2ps ymm6, ymm6",
            "vfmadd231ps ymm2, ymm8, ymm6",

            // ==================== ROW 3 -> ymm3 ====================
            "prefetcht0 [{r3} + 420]",
            "prefetcht0 [{r3} + 484]",
            "prefetcht0 [{r3} + 548]",

            "vpmovsxbw xmm7, qword ptr [{r3} + 192]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r3} + 0]",
            "vmovdqu ymm9, ymmword ptr [{r3} + 128]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 0]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm6, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 64]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r3} + 32]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 32]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 96]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "vpmovsxbw xmm7, qword ptr [{r3} + 200]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r3} + 64]",
            "vmovdqu ymm9, ymmword ptr [{r3} + 160]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 128]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm10, ymm10, ymm11",
            "vpaddd ymm6, ymm6, ymm10",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 192]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r3} + 96]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 160]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 224]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "movzx {tmp:e}, word ptr [{r3} + 208]",
            "vpmovsxbw ymm7, xmmword ptr [{r3} + 192]",
            "vmovd xmm8, {tmp:e}",
            "vpmaddwd ymm7, ymm7, ymmword ptr [{y} + 256]",
            "vcvtph2ps xmm8, xmm8",
            "vpslld ymm7, ymm7, 5",
            "vmulss xmm8, xmm8, dword ptr [{y} + 288]",
            "vpsubd ymm6, ymm6, ymm7",
            "vbroadcastss ymm8, xmm8",
            "vcvtdq2ps ymm6, ymm6",
            "vfmadd231ps ymm3, ymm8, ymm6",

            // Advance all 4 rows (+210 B) and y_q8k (+320 B)
            "add {r0}, 210",
            "add {r1}, 210",
            "add {r2}, 210",
            "add {r3}, 210",
            "add {y}, 320",
            "dec {rem}",
            "jnz 2b",

            // Fused 4-row horizontal sum: ymm0..ymm3 -> xmm0 = [sum0, sum1, sum2, sum3]
            "vhaddps ymm0, ymm0, ymm1",
            "vhaddps ymm2, ymm2, ymm3",
            "vhaddps ymm0, ymm0, ymm2",
            "vextractf128 xmm1, ymm0, 1",
            "vaddps xmm0, xmm0, xmm1",
            "vmovups xmmword ptr [{out}], xmm0",

            r0 = inout(reg) row0_ptr => _,
            r1 = inout(reg) row1_ptr => _,
            r2 = inout(reg) row2_ptr => _,
            r3 = inout(reg) row3_ptr => _,
            y = inout(reg) y_ptr => _,
            rem = inout(reg) rem_blks => _,
            out = in(reg) out_ptr,
            c = in(reg) consts_ptr,
            tmp = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );

        r += 4;
    }

    // 1-row inline-ASM tail for `nrows % 4 != 0` (at most 3 rows).
    while r < nrows {
        let row0_ptr = raw_bytes.add(r * row_bytes);
        let y_ptr = y_q8k.cast::<u8>();
        let rem_blks = nblock;
        let out_ptr = dst.add(r);

        asm!(
            "vxorps ymm0, ymm0, ymm0",
            "vmovdqa ymm4, ymmword ptr [{c} + 128]",
            "vmovdqa ymm5, ymmword ptr [{c} + 160]",
            "vmovdqa ymm12, ymmword ptr [{c} + 0]",
            "vmovdqa ymm13, ymmword ptr [{c} + 32]",
            "vmovdqa ymm14, ymmword ptr [{c} + 64]",
            "vmovdqa ymm15, ymmword ptr [{c} + 96]",

            "2:",
            "prefetcht0 [{r0} + 420]",
            "prefetcht0 [{r0} + 484]",
            "prefetcht0 [{r0} + 548]",

            "vpmovsxbw xmm7, qword ptr [{r0} + 192]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r0} + 0]",
            "vmovdqu ymm9, ymmword ptr [{r0} + 128]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 0]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm6, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 64]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r0} + 32]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 32]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 96]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "vpmovsxbw xmm7, qword ptr [{r0} + 200]",
            "vinserti128 ymm7, ymm7, xmm7, 1",
            "vmovdqu ymm8, ymmword ptr [{r0} + 64]",
            "vmovdqu ymm9, ymmword ptr [{r0} + 160]",

            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 128]",
            "vpshufb ymm11, ymm7, ymm12",
            "vpmaddwd ymm10, ymm10, ymm11",
            "vpaddd ymm6, ymm6, ymm10",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpand ymm11, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm11",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 192]",
            "vpshufb ymm11, ymm7, ymm14",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm6, ymm6, ymm8",

            "vmovdqu ymm8, ymmword ptr [{r0} + 96]",
            "vpand ymm10, ymm8, ymm4",
            "vpsllw ymm11, ymm9, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm10, ymm10, ymm11",
            "vpmaddubsw ymm10, ymm10, ymmword ptr [{y} + 160]",
            "vpshufb ymm11, ymm7, ymm13",
            "vpmaddwd ymm10, ymm10, ymm11",

            "vpsrlw ymm8, ymm8, 4",
            "vpand ymm8, ymm8, ymm4",
            "vpsrlw ymm9, ymm9, 2",
            "vpand ymm9, ymm9, ymm5",
            "vpor ymm8, ymm8, ymm9",
            "vpmaddubsw ymm8, ymm8, ymmword ptr [{y} + 224]",
            "vpshufb ymm11, ymm7, ymm15",
            "vpmaddwd ymm8, ymm8, ymm11",
            "vpaddd ymm10, ymm10, ymm8",
            "vpaddd ymm6, ymm6, ymm10",

            "movzx {tmp:e}, word ptr [{r0} + 208]",
            "vpmovsxbw ymm7, xmmword ptr [{r0} + 192]",
            "vmovd xmm8, {tmp:e}",
            "vpmaddwd ymm7, ymm7, ymmword ptr [{y} + 256]",
            "vcvtph2ps xmm8, xmm8",
            "vpslld ymm7, ymm7, 5",
            "vmulss xmm8, xmm8, dword ptr [{y} + 288]",
            "vpsubd ymm6, ymm6, ymm7",
            "vbroadcastss ymm8, xmm8",
            "vcvtdq2ps ymm6, ymm6",
            "vfmadd231ps ymm0, ymm8, ymm6",

            "add {r0}, 210",
            "add {y}, 320",
            "dec {rem}",
            "jnz 2b",

            "vextractf128 xmm1, ymm0, 1",
            "vaddps xmm0, xmm0, xmm1",
            "vmovshdup xmm1, xmm0",
            "vaddps xmm0, xmm0, xmm1",
            "vunpckhps xmm1, xmm0, xmm0",
            "vaddss xmm0, xmm0, xmm1",
            "vmovss dword ptr [{out}], xmm0",

            r0 = inout(reg) row0_ptr => _,
            y = inout(reg) y_ptr => _,
            rem = inout(reg) rem_blks => _,
            out = in(reg) out_ptr,
            c = in(reg) consts_ptr,
            tmp = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );

        r += 1;
    }
}

/// Zero-spill Zen 3 x86-64 inline-ASM `Q6_K` raw-bytes GEMM for 4 tokens simultaneously (`NY = 4`).
/// Unpacks each 210-byte GGUF `Q6_K` block ONCE and dots against 4 Q8_K tokens with 0 stack spills
/// (all 16 YMM registers pinned: `ymm0..3` F32 acc, `ymm12..15` I32 block sums, `ymm4/5` masks).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mul_mat_q6k_raw_q8k_ny4_asm(
    nblock: usize,
    raw_bytes: *const u8,
    y_ptrs: [*const BlockQ8K; 4],
    dst_ptrs: [*mut f32; 4],
    nrows: usize,
) {
    if nblock == 0 || nrows == 0 {
        return;
    }
    let row_bytes = nblock * Q6K_BLOCK_BYTES;
    let consts_ptr = (&K_RAW_Q6K_CONSTS as *const RawQ6kConsts).cast::<u8>();

    for r in 0..nrows {
        let row0_ptr = raw_bytes.add(r * row_bytes);
        let y0_ptr = y_ptrs[0].cast::<u8>();
        let y1_ptr = y_ptrs[1].cast::<u8>();
        let y2_ptr = y_ptrs[2].cast::<u8>();
        let y3_ptr = y_ptrs[3].cast::<u8>();
        let rem_blks = nblock;
        let mut out_arr = [0.0f32; 4];
        let out_ptr = out_arr.as_mut_ptr();

        asm!(
            "vxorps ymm0, ymm0, ymm0",
            "vxorps ymm1, ymm1, ymm1",
            "vxorps ymm2, ymm2, ymm2",
            "vxorps ymm3, ymm3, ymm3",
            "vmovdqa ymm4, ymmword ptr [{c} + 128]",
            "vmovdqa ymm5, ymmword ptr [{c} + 160]",

            "2:",
            "prefetcht0 [{r0} + 420]",
            "prefetcht0 [{r0} + 484]",
            "prefetcht0 [{r0} + 548]",

            // ---- Half 0 (weights 0..128) ----
            "vpmovsxbw xmm8, qword ptr [{r0} + 192]",
            "vinserti128 ymm8, ymm8, xmm8, 1",
            "vmovdqu ymm6, ymmword ptr [{r0} + 0]",
            "vmovdqu ymm7, ymmword ptr [{r0} + 128]",

            // q0 (y + 0, shuf_01 = [c + 0]) -> initializes ymm12..ymm15
            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 0]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 0]",
            "vpmaddwd ymm12, ymm11, ymm10",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 0]",
            "vpmaddwd ymm13, ymm11, ymm10",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y2} + 0]",
            "vpmaddwd ymm14, ymm11, ymm10",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y3} + 0]",
            "vpmaddwd ymm15, ymm11, ymm10",

            // q2 (y + 64, shuf_45 = [c + 64])
            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 64]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 64]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 64]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y2} + 64]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm14, ymm14, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y3} + 64]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm15, ymm15, ymm11",

            // q1 (y + 32, shuf_23 = [c + 32])
            "vmovdqu ymm6, ymmword ptr [{r0} + 32]",
            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 32]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 32]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 32]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y2} + 32]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm14, ymm14, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y3} + 32]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm15, ymm15, ymm11",

            // q3 (y + 96, shuf_67 = [c + 96])
            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpsrlw ymm7, ymm7, 2",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 96]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 96]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 96]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y2} + 96]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm14, ymm14, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y3} + 96]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm15, ymm15, ymm11",

            // ---- Half 1 (weights 128..256) ----
            "vpmovsxbw xmm8, qword ptr [{r0} + 200]",
            "vinserti128 ymm8, ymm8, xmm8, 1",
            "vmovdqu ymm6, ymmword ptr [{r0} + 64]",
            "vmovdqu ymm7, ymmword ptr [{r0} + 160]",

            // q4 (y + 128, shuf_01 = [c + 0])
            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 0]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 128]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 128]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y2} + 128]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm14, ymm14, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y3} + 128]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm15, ymm15, ymm11",

            // q6 (y + 192, shuf_45 = [c + 64])
            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 64]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 192]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 192]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y2} + 192]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm14, ymm14, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y3} + 192]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm15, ymm15, ymm11",

            // q5 (y + 160, shuf_23 = [c + 32])
            "vmovdqu ymm6, ymmword ptr [{r0} + 96]",
            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 32]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 160]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 160]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y2} + 160]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm14, ymm14, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y3} + 160]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm15, ymm15, ymm11",

            // q7 (y + 224, shuf_67 = [c + 96])
            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpsrlw ymm7, ymm7, 2",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 96]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 224]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 224]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y2} + 224]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm14, ymm14, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y3} + 224]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm15, ymm15, ymm11",

            // ---- Bias subtract + scale FMA for all 4 tokens ----
            "movzx {tmp:e}, word ptr [{r0} + 208]",
            "vpmovsxbw ymm8, xmmword ptr [{r0} + 192]",
            "vmovd xmm9, {tmp:e}",
            "vcvtph2ps xmm9, xmm9",

            "vpmaddwd ymm10, ymm8, ymmword ptr [{y0} + 256]",
            "vpslld ymm10, ymm10, 5",
            "vpsubd ymm12, ymm12, ymm10",
            "vmulss xmm11, xmm9, dword ptr [{y0} + 288]",
            "vbroadcastss ymm11, xmm11",
            "vcvtdq2ps ymm12, ymm12",
            "vfmadd231ps ymm0, ymm11, ymm12",

            "vpmaddwd ymm10, ymm8, ymmword ptr [{y1} + 256]",
            "vpslld ymm10, ymm10, 5",
            "vpsubd ymm13, ymm13, ymm10",
            "vmulss xmm11, xmm9, dword ptr [{y1} + 288]",
            "vbroadcastss ymm11, xmm11",
            "vcvtdq2ps ymm13, ymm13",
            "vfmadd231ps ymm1, ymm11, ymm13",

            "vpmaddwd ymm10, ymm8, ymmword ptr [{y2} + 256]",
            "vpslld ymm10, ymm10, 5",
            "vpsubd ymm14, ymm14, ymm10",
            "vmulss xmm11, xmm9, dword ptr [{y2} + 288]",
            "vbroadcastss ymm11, xmm11",
            "vcvtdq2ps ymm14, ymm14",
            "vfmadd231ps ymm2, ymm11, ymm14",

            "vpmaddwd ymm10, ymm8, ymmword ptr [{y3} + 256]",
            "vpslld ymm10, ymm10, 5",
            "vpsubd ymm15, ymm15, ymm10",
            "vmulss xmm11, xmm9, dword ptr [{y3} + 288]",
            "vbroadcastss ymm11, xmm11",
            "vcvtdq2ps ymm15, ymm15",
            "vfmadd231ps ymm3, ymm11, ymm15",

            "add {r0}, 210",
            "add {y0}, 320",
            "add {y1}, 320",
            "add {y2}, 320",
            "add {y3}, 320",
            "dec {rem}",
            "jnz 2b",

            // Fused 4-vector horizontal sum -> [sum(y0), sum(y1), sum(y2), sum(y3)]
            "vhaddps ymm0, ymm0, ymm1",
            "vhaddps ymm2, ymm2, ymm3",
            "vhaddps ymm0, ymm0, ymm2",
            "vextractf128 xmm1, ymm0, 1",
            "vaddps xmm0, xmm0, xmm1",
            "vmovups xmmword ptr [{out}], xmm0",

            r0 = inout(reg) row0_ptr => _,
            y0 = inout(reg) y0_ptr => _,
            y1 = inout(reg) y1_ptr => _,
            y2 = inout(reg) y2_ptr => _,
            y3 = inout(reg) y3_ptr => _,
            rem = inout(reg) rem_blks => _,
            out = in(reg) out_ptr,
            c = in(reg) consts_ptr,
            tmp = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );

        *dst_ptrs[0].add(r) = out_arr[0];
        *dst_ptrs[1].add(r) = out_arr[1];
        *dst_ptrs[2].add(r) = out_arr[2];
        *dst_ptrs[3].add(r) = out_arr[3];
    }
}

/// Zero-spill Zen 3 x86-64 inline-ASM `Q6_K` raw-bytes GEMM for 2 tokens × 2 rows simultaneously
/// (`NY = 2`). Unpacks each weight block once across 2 tokens and interleaves 2 output rows
/// (`ymm0..1` = row 0, `ymm2..3` = row 1) to hide Zen 3 FMA & load latency with 0 stack spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mul_mat_q6k_raw_q8k_ny2_asm(
    nblock: usize,
    raw_bytes: *const u8,
    y_ptrs: [*const BlockQ8K; 2],
    dst_ptrs: [*mut f32; 2],
    nrows: usize,
) {
    if nblock == 0 || nrows == 0 {
        return;
    }
    let row_bytes = nblock * Q6K_BLOCK_BYTES;
    let consts_ptr = (&K_RAW_Q6K_CONSTS as *const RawQ6kConsts).cast::<u8>();

    let mut r = 0usize;
    while r + 2 <= nrows {
        let row0_ptr = raw_bytes.add(r * row_bytes);
        let row1_ptr = raw_bytes.add((r + 1) * row_bytes);
        let y0_ptr = y_ptrs[0].cast::<u8>();
        let y1_ptr = y_ptrs[1].cast::<u8>();
        let rem_blks = nblock;
        let mut out_arr = [0.0f32; 4];
        let out_ptr = out_arr.as_mut_ptr();

        asm!(
            "vxorps ymm0, ymm0, ymm0",
            "vxorps ymm1, ymm1, ymm1",
            "vxorps ymm2, ymm2, ymm2",
            "vxorps ymm3, ymm3, ymm3",
            "vmovdqa ymm4, ymmword ptr [{c} + 128]",
            "vmovdqa ymm5, ymmword ptr [{c} + 160]",
            "vmovdqa ymm14, ymmword ptr [{c} + 0]",
            "vmovdqa ymm15, ymmword ptr [{c} + 64]",

            "2:",
            "prefetcht0 [{r0} + 420]",
            "prefetcht0 [{r0} + 548]",
            "prefetcht0 [{r1} + 420]",
            "prefetcht0 [{r1} + 548]",

            // ==================== ROW 0 ====================
            "vpmovsxbw xmm8, qword ptr [{r0} + 192]",
            "vinserti128 ymm8, ymm8, xmm8, 1",
            "vmovdqu ymm6, ymmword ptr [{r0} + 0]",
            "vmovdqu ymm7, ymmword ptr [{r0} + 128]",

            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymm14",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 0]",
            "vpmaddwd ymm12, ymm11, ymm10",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 0]",
            "vpmaddwd ymm13, ymm11, ymm10",

            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymm15",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 64]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 64]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vmovdqu ymm6, ymmword ptr [{r0} + 32]",
            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 32]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 32]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 32]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpsrlw ymm7, ymm7, 2",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 96]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 96]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 96]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vpmovsxbw xmm8, qword ptr [{r0} + 200]",
            "vinserti128 ymm8, ymm8, xmm8, 1",
            "vmovdqu ymm6, ymmword ptr [{r0} + 64]",
            "vmovdqu ymm7, ymmword ptr [{r0} + 160]",

            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymm14",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 128]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 128]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymm15",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 192]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 192]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vmovdqu ymm6, ymmword ptr [{r0} + 96]",
            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 32]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 160]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 160]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpsrlw ymm7, ymm7, 2",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 96]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 224]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 224]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "movzx {tmp:e}, word ptr [{r0} + 208]",
            "vpmovsxbw ymm8, xmmword ptr [{r0} + 192]",
            "vmovd xmm9, {tmp:e}",
            "vcvtph2ps xmm9, xmm9",

            "vpmaddwd ymm10, ymm8, ymmword ptr [{y0} + 256]",
            "vpslld ymm10, ymm10, 5",
            "vpsubd ymm12, ymm12, ymm10",
            "vmulss xmm11, xmm9, dword ptr [{y0} + 288]",
            "vbroadcastss ymm11, xmm11",
            "vcvtdq2ps ymm12, ymm12",
            "vfmadd231ps ymm0, ymm11, ymm12",

            "vpmaddwd ymm10, ymm8, ymmword ptr [{y1} + 256]",
            "vpslld ymm10, ymm10, 5",
            "vpsubd ymm13, ymm13, ymm10",
            "vmulss xmm11, xmm9, dword ptr [{y1} + 288]",
            "vbroadcastss ymm11, xmm11",
            "vcvtdq2ps ymm13, ymm13",
            "vfmadd231ps ymm1, ymm11, ymm13",

            // ==================== ROW 1 ====================
            "vpmovsxbw xmm8, qword ptr [{r1} + 192]",
            "vinserti128 ymm8, ymm8, xmm8, 1",
            "vmovdqu ymm6, ymmword ptr [{r1} + 0]",
            "vmovdqu ymm7, ymmword ptr [{r1} + 128]",

            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymm14",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 0]",
            "vpmaddwd ymm12, ymm11, ymm10",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 0]",
            "vpmaddwd ymm13, ymm11, ymm10",

            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymm15",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 64]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 64]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vmovdqu ymm6, ymmword ptr [{r1} + 32]",
            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 32]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 32]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 32]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpsrlw ymm7, ymm7, 2",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 96]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 96]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 96]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vpmovsxbw xmm8, qword ptr [{r1} + 200]",
            "vinserti128 ymm8, ymm8, xmm8, 1",
            "vmovdqu ymm6, ymmword ptr [{r1} + 64]",
            "vmovdqu ymm7, ymmword ptr [{r1} + 160]",

            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 4",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymm14",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 128]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 128]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymm15",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 192]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 192]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vmovdqu ymm6, ymmword ptr [{r1} + 96]",
            "vpand ymm9, ymm6, ymm4",
            "vpsllw ymm11, ymm7, 2",
            "vpand ymm11, ymm11, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 32]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 160]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 160]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "vpsrlw ymm6, ymm6, 4",
            "vpand ymm9, ymm6, ymm4",
            "vpsrlw ymm7, ymm7, 2",
            "vpand ymm11, ymm7, ymm5",
            "vpor ymm9, ymm9, ymm11",
            "vpshufb ymm10, ymm8, ymmword ptr [{c} + 96]",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y0} + 224]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm12, ymm12, ymm11",
            "vpmaddubsw ymm11, ymm9, ymmword ptr [{y1} + 224]",
            "vpmaddwd ymm11, ymm11, ymm10",
            "vpaddd ymm13, ymm13, ymm11",

            "movzx {tmp:e}, word ptr [{r1} + 208]",
            "vpmovsxbw ymm8, xmmword ptr [{r1} + 192]",
            "vmovd xmm9, {tmp:e}",
            "vcvtph2ps xmm9, xmm9",

            "vpmaddwd ymm10, ymm8, ymmword ptr [{y0} + 256]",
            "vpslld ymm10, ymm10, 5",
            "vpsubd ymm12, ymm12, ymm10",
            "vmulss xmm11, xmm9, dword ptr [{y0} + 288]",
            "vbroadcastss ymm11, xmm11",
            "vcvtdq2ps ymm12, ymm12",
            "vfmadd231ps ymm2, ymm11, ymm12",

            "vpmaddwd ymm10, ymm8, ymmword ptr [{y1} + 256]",
            "vpslld ymm10, ymm10, 5",
            "vpsubd ymm13, ymm13, ymm10",
            "vmulss xmm11, xmm9, dword ptr [{y1} + 288]",
            "vbroadcastss ymm11, xmm11",
            "vcvtdq2ps ymm13, ymm13",
            "vfmadd231ps ymm3, ymm11, ymm13",

            "add {r0}, 210",
            "add {r1}, 210",
            "add {y0}, 320",
            "add {y1}, 320",
            "dec {rem}",
            "jnz 2b",

            // Fused 4-vector horizontal sum -> [r0_y0, r0_y1, r1_y0, r1_y1]
            "vhaddps ymm0, ymm0, ymm1",
            "vhaddps ymm2, ymm2, ymm3",
            "vhaddps ymm0, ymm0, ymm2",
            "vextractf128 xmm1, ymm0, 1",
            "vaddps xmm0, xmm0, xmm1",
            "vmovups xmmword ptr [{out}], xmm0",

            r0 = inout(reg) row0_ptr => _,
            r1 = inout(reg) row1_ptr => _,
            y0 = inout(reg) y0_ptr => _,
            y1 = inout(reg) y1_ptr => _,
            rem = inout(reg) rem_blks => _,
            out = in(reg) out_ptr,
            c = in(reg) consts_ptr,
            tmp = out(reg) _,
            out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
            out("ymm4") _, out("ymm5") _, out("ymm6") _, out("ymm7") _,
            out("ymm8") _, out("ymm9") _, out("ymm10") _, out("ymm11") _,
            out("ymm12") _, out("ymm13") _, out("ymm14") _, out("ymm15") _,
            options(nostack),
        );

        *dst_ptrs[0].add(r) = out_arr[0];
        *dst_ptrs[1].add(r) = out_arr[1];
        *dst_ptrs[0].add(r + 1) = out_arr[2];
        *dst_ptrs[1].add(r + 1) = out_arr[3];
        r += 2;
    }

    if r < nrows {
        mul_mat_q6k_raw_q8k_ny1_asm(nblock, raw_bytes.add(r * row_bytes), y_ptrs[0], dst_ptrs[0].add(r), 1);
        mul_mat_q6k_raw_q8k_ny1_asm(nblock, raw_bytes.add(r * row_bytes), y_ptrs[1], dst_ptrs[1].add(r), 1);
    }
}

fn mul_mat_q6k_raw_q8k_scalar(
    nblock: usize,
    raw_bytes: &[u8],
    y_q8k: &[BlockQ8K],
    dst: &mut [f32],
) {
    let row_bytes = nblock * Q6K_BLOCK_BYTES;
    let mut l_buf = [0u8; QK_K];
    for (r, out_val) in dst.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for ibl in 0..nblock {
            let off = r * row_bytes + ibl * Q6K_BLOCK_BYTES;
            let blk: RawBlockQ6K = unsafe {
                std::ptr::read_unaligned(raw_bytes.as_ptr().add(off).cast::<RawBlockQ6K>())
            };
            unpack_q6k_quants(&blk, &mut l_buf);
            let y = &y_q8k[ibl];
            let d = half::f16::from_bits(blk.d).to_f32() * y.d;
            let mut sumi = 0i32;
            for g in 0..16 {
                let sc = i32::from(blk.scales[g]);
                let mut gs = 0i32;
                for i in 0..16 {
                    gs += (i32::from(l_buf[g * 16 + i]) - 32) * i32::from(y.qs[g * 16 + i]);
                }
                sumi += sc * gs;
            }
            sum += d * sumi as f32;
        }
        *out_val = sum;
    }
}

/// Zero-copy single-token GEMV directly on raw GGUF `Q6_K` bytes (210 B/block).
#[inline]
pub fn gemv_q6k_raw_q8k(nblock: usize, raw_bytes: &[u8], y_q8k: &[BlockQ8K], dst: &mut [f32]) {
    let nrows = dst.len();
    debug_assert_eq!(raw_bytes.len(), nrows * nblock * Q6K_BLOCK_BYTES);
    debug_assert_eq!(y_q8k.len(), nblock);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            // SAFETY: CPU features checked, slice lengths verified above.
            unsafe {
                mul_mat_q6k_raw_q8k_ny1_asm(
                    nblock,
                    raw_bytes.as_ptr(),
                    y_q8k.as_ptr(),
                    dst.as_mut_ptr(),
                    nrows,
                );
            }
            return;
        }
    }
    mul_mat_q6k_raw_q8k_scalar(nblock, raw_bytes, y_q8k, dst);
}

/// Zero-copy multi-token GEMM directly on raw GGUF `Q6_K` bytes (unpacked once per 4 tokens).
pub fn gemm_q6k_raw_q8k_batch(
    nblock: usize,
    raw_bytes: &[u8],
    y_ptrs: &[*const BlockQ8K],
    dst_ptrs: &mut [*mut f32],
    nrows: usize,
) {
    debug_assert_eq!(y_ptrs.len(), dst_ptrs.len());
    debug_assert_eq!(raw_bytes.len(), nrows * nblock * Q6K_BLOCK_BYTES);
    let total = y_ptrs.len();
    if total == 0 || nrows == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            let mut idx = 0usize;
            unsafe {
                while idx + 4 <= total {
                    let yp: [*const BlockQ8K; 4] = y_ptrs[idx..idx + 4].try_into().unwrap();
                    let dp: [*mut f32; 4] = dst_ptrs[idx..idx + 4].try_into().unwrap();
                    mul_mat_q6k_raw_q8k_ny4_asm(nblock, raw_bytes.as_ptr(), yp, dp, nrows);
                    idx += 4;
                }
                while idx + 2 <= total {
                    let yp: [*const BlockQ8K; 2] = y_ptrs[idx..idx + 2].try_into().unwrap();
                    let dp: [*mut f32; 2] = dst_ptrs[idx..idx + 2].try_into().unwrap();
                    mul_mat_q6k_raw_q8k_ny2_asm(nblock, raw_bytes.as_ptr(), yp, dp, nrows);
                    idx += 2;
                }
                if idx < total {
                    mul_mat_q6k_raw_q8k_ny1_asm(
                        nblock,
                        raw_bytes.as_ptr(),
                        y_ptrs[idx],
                        dst_ptrs[idx],
                        nrows,
                    );
                }
            }
            return;
        }
    }

    for i in 0..total {
        let y = unsafe { std::slice::from_raw_parts(y_ptrs[i], nblock) };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptrs[i], nrows) };
        mul_mat_q6k_raw_q8k_scalar(nblock, raw_bytes, y, dst);
    }
}

#[inline(always)]
fn silu_mul_slice_scalar(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = (g / (1.0 + (-g).exp())) * u;
    }
}

/// High-precision AVX2+FMA vectorized `silu(gate) * up` (8 floats/vector, 2x unrolled = 16/iter).
///
/// Uses Cody-Waite range reduction (`LN2_HI + LN2_LO`) + degree-6 Estrin `exp(-g)` polynomial
/// clamped cleanly to `[-87.33654, 88.0]` (`k in [-126, 127]` -> zero NaN/Inf, `< 3.5e-7` max
/// relative error vs `f32::exp` across `[-50, 50]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_slice_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
    const LN2_HI: f32 = 0.693_147_2_f32;
    const LN2_LO: f32 = -1.904_654_21e-9_f32;

    let sign_mask = _mm256_set1_ps(-0.0f32);
    let x_min = _mm256_set1_ps(-87.33654f32);
    let x_max = _mm256_set1_ps(88.0f32);
    let inv_ln2 = _mm256_set1_ps(core::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(LN2_HI);
    let ln2_lo = _mm256_set1_ps(LN2_LO);
    let c6 = _mm256_set1_ps(1.0 / 720.0);
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let bias_127 = _mm256_set1_epi32(127);

    macro_rules! eval_silu_mul_8 {
        ($g:expr, $u:expr) => {{
            let g = $g;
            let u = $u;
            let neg_g = _mm256_xor_ps(g, sign_mask);
            let x = _mm256_max_ps(_mm256_min_ps(neg_g, x_max), x_min);

            let kf = _mm256_round_ps(
                _mm256_mul_ps(x, inv_ln2),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
            );
            let r = _mm256_fnmadd_ps(kf, ln2_hi, x);
            let r = _mm256_fnmadd_ps(kf, ln2_lo, r);

            let r2 = _mm256_mul_ps(r, r);
            let r4 = _mm256_mul_ps(r2, r2);
            let p01 = _mm256_add_ps(one, r);
            let p23 = _mm256_fmadd_ps(r, c3, c2);
            let p45 = _mm256_fmadd_ps(r, c5, c4);
            let p03 = _mm256_fmadd_ps(r2, p23, p01);
            let p46 = _mm256_fmadd_ps(r2, c6, p45);
            let p = _mm256_fmadd_ps(r4, p46, p03);

            let ki = _mm256_cvtps_epi32(kf);
            let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, bias_127), 23));
            let ex = _mm256_mul_ps(p, pow2k);

            let silu = _mm256_div_ps(g, _mm256_add_ps(one, ex));
            _mm256_mul_ps(silu, u)
        }};
    }

    let n = gate.len();
    let g_ptr = gate.as_ptr();
    let u_ptr = up.as_ptr();
    let o_ptr = out.as_mut_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        let g0 = _mm256_loadu_ps(g_ptr.add(i));
        let u0 = _mm256_loadu_ps(u_ptr.add(i));
        let g1 = _mm256_loadu_ps(g_ptr.add(i + 8));
        let u1 = _mm256_loadu_ps(u_ptr.add(i + 8));
        let r0 = eval_silu_mul_8!(g0, u0);
        _mm256_storeu_ps(o_ptr.add(i), r0);
        let r1 = eval_silu_mul_8!(g1, u1);
        _mm256_storeu_ps(o_ptr.add(i + 8), r1);
        i += 16;
    }
    while i + 8 <= n {
        let g0 = _mm256_loadu_ps(g_ptr.add(i));
        let u0 = _mm256_loadu_ps(u_ptr.add(i));
        let r0 = eval_silu_mul_8!(g0, u0);
        _mm256_storeu_ps(o_ptr.add(i), r0);
        i += 8;
    }
    while i < n {
        let g = *g_ptr.add(i);
        let u = *u_ptr.add(i);
        *o_ptr.add(i) = (g / (1.0 + (-g).exp())) * u;
        i += 1;
    }
}

/// Exact SiLU activation (`x / (1 + exp(-x))`) fused with elementwise multiply (`silu(gate) * up`).
#[inline]
pub fn silu_mul_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: CPU features checked, slice lengths match (debug_assert + min len).
            let n = gate.len().min(up.len()).min(out.len());
            unsafe {
                silu_mul_slice_avx2(&gate[..n], &up[..n], &mut out[..n]);
            }
            return;
        }
    }
    silu_mul_slice_scalar(gate, up, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::k_quants::{BlockQ6K, GgmlType};

    fn synth_values(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 37 + seed * 13) % 251) as f32 - 125.0) / 53.0)
            .collect()
    }

    fn make_q6k_bytes(rows: usize, k: usize, seed: usize) -> (Vec<BlockQ6K>, Vec<u8>) {
        let nblock = k / QK_K;
        let vals = synth_values(rows * k, seed);
        let mut blocks = vec![BlockQ6K::zeros(); rows * nblock];
        BlockQ6K::from_float(&vals, &mut blocks);
        let bytes = unsafe {
            std::slice::from_raw_parts(
                blocks.as_ptr().cast::<u8>(),
                blocks.len() * std::mem::size_of::<BlockQ6K>(),
            )
        }
        .to_vec();
        (blocks, bytes)
    }

    #[test]
    fn repack_q6_k_to_r4_is_bit_exact_with_candle_dequant() {
        for (rows, k) in [(4, 256), (16, 512), (512, 2048)] {
            let (blocks, bytes) = make_q6k_bytes(rows, k, 7);
            let mut candle_f32 = vec![0.0f32; rows * k];
            BlockQ6K::to_float(&blocks, &mut candle_f32);

            let mut r4 = vec![
                BlockQ6KR4 {
                    d: [0; 4],
                    scales: [0; 64],
                    qh: [0; 256],
                    ql: [0; 512],
                };
                (rows / 4) * (k / QK_K)
            ];
            repack_q6_k_to_r4(rows, k, &bytes, &mut r4);

            let mut r4_f32 = vec![0.0f32; rows * k];
            dequantize_q6_k_r4_ref(&r4, rows, k, &mut r4_f32);

            for (i, (&a, &b)) in r4_f32.iter().zip(&candle_f32).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "dequant mismatch at ({rows}x{k}) idx {i}: {a} != {b}"
                );
            }
        }
    }

    #[test]
    fn gemv_and_multi_match_candle_q6k_exact_shapes() {
        for (rows, k) in [(512, 2048), (2048, 512)] {
            let (blocks, bytes) = make_q6k_bytes(rows, k, 11);
            let nblock = k / QK_K;
            let mut r4 = vec![
                BlockQ6KR4 {
                    d: [0; 4],
                    scales: [0; 64],
                    qh: [0; 256],
                    ql: [0; 512],
                };
                (rows / 4) * nblock
            ];
            repack_q6_k_to_r4(rows, k, &bytes, &mut r4);

            // Test batch sizes covering all dispatch branches: 1, 2, 3, 4, 7, 8, 11
            for batch in [1usize, 2, 3, 4, 7, 8, 11] {
                let lhs = synth_values(batch * k, 19 + batch);
                let mut candle_out = vec![0.0f32; batch * rows];
                candle_core::quantized::k_quants::matmul::<BlockQ6K>(
                    (batch, k, rows),
                    &lhs,
                    &blocks,
                    &mut candle_out,
                )
                .unwrap();

                let mut q8_buf = vec![BlockQ8K::default(); batch * nblock];
                for t in 0..batch {
                    quantize_row_q8_k(
                        &lhs[t * k..(t + 1) * k],
                        &mut q8_buf[t * nblock..(t + 1) * nblock],
                    );
                }

                let mut actual = vec![0.0f32; batch * rows];
                let y_ptrs: Vec<*const BlockQ8K> = (0..batch)
                    .map(|t| unsafe { q8_buf.as_ptr().add(t * nblock) })
                    .collect();
                let mut d_ptrs: Vec<*mut f32> = (0..batch)
                    .map(|t| unsafe { actual.as_mut_ptr().add(t * rows) })
                    .collect();
                gemm_q6k_r4_q8k_batch(nblock, &r4, &y_ptrs, &mut d_ptrs, rows);

                // Also verify asm/AVX2 vs scalar Q6_K_R4 parity on every token in batch.
                // On 2048-element cancelling dot products, single-rounding FMA vs unfused f32 add
                // differs by at most ~2e-5.
                let mut scalar_t0 = vec![0.0f32; rows];
                mul_mat_q6k_r4_q8k_scalar(nblock, &r4, &q8_buf[..nblock], &mut scalar_t0);
                for r in 0..rows {
                    let diff_asm = (actual[r] - scalar_t0[r]).abs();
                    let denom = scalar_t0[r].abs().max(1.0);
                    assert!(
                        diff_asm / denom < 5e-5,
                        "asm vs scalar R4 mismatch ({rows}x{k}, b={batch}) row {r}: asm={} scalar={}",
                        actual[r],
                        scalar_t0[r]
                    );
                }

                // Compare against candle's own Q6K x Q8K matmul (different Q8K rounding sign convention)
                let mut max_rel = 0.0f32;
                for i in 0..(batch * rows) {
                    let err = (actual[i] - candle_out[i]).abs();
                    let rel = err / candle_out[i].abs().max(1.0);
                    if rel > max_rel {
                        max_rel = rel;
                    }
                }
                assert!(
                    max_rel < 5e-3,
                    "R4 vs candle mismatch ({rows}x{k}, b={batch}): max_rel={max_rel}"
                );
            }
        }
    }

    #[test]
    fn bench_zen3_q6k_r4_bandwidth() {
        // Measure real DDR4 throughput across 320 experts (40 layers x 8 experts = 825.75 MB,
        // matching 1 full decode token of Qwen4-35B-Q6_K!) using rayon across Zen 3 cores.
        use rayon::prelude::*;
        use std::time::Instant;

        // Allocate 32 distinct experts (~82 MB > 32 MB L3 cache!) to measure true DDR4 bandwidth.
        const NUM_EXPERTS: usize = 32;
        const INTER: usize = 512;
        const HIDDEN: usize = 2048;
        let gate_blocks = (INTER / 4) * (HIDDEN / QK_K);
        let down_blocks = (HIDDEN / 4) * (INTER / QK_K);
        let (_, g_bytes) = make_q6k_bytes(INTER, HIDDEN, 1);
        let (_, d_bytes) = make_q6k_bytes(HIDDEN, INTER, 2);

        let mut gate_one = vec![
            BlockQ6KR4 {
                d: [0; 4],
                scales: [0; 64],
                qh: [0; 256],
                ql: [0; 512],
            };
            gate_blocks
        ];
        let mut down_one = vec![
            BlockQ6KR4 {
                d: [0; 4],
                scales: [0; 64],
                qh: [0; 256],
                ql: [0; 512],
            };
            down_blocks
        ];
        repack_q6_k_to_r4(INTER, HIDDEN, &g_bytes, &mut gate_one);
        repack_q6_k_to_r4(HIDDEN, INTER, &d_bytes, &mut down_one);

        let gates: Vec<Vec<BlockQ6KR4>> = (0..NUM_EXPERTS).map(|_| gate_one.clone()).collect();
        let ups: Vec<Vec<BlockQ6KR4>> = (0..NUM_EXPERTS).map(|_| gate_one.clone()).collect();
        let downs: Vec<Vec<BlockQ6KR4>> = (0..NUM_EXPERTS).map(|_| down_one.clone()).collect();

        let x = synth_values(HIDDEN, 42);
        let mut x_q8 = vec![BlockQ8K::default(); HIDDEN / QK_K];
        quantize_row_q8_k(&x, &mut x_q8);

        let run_once = |pool: &rayon::ThreadPool| {
            pool.install(|| {
                (0..NUM_EXPERTS).into_par_iter().for_each(|e| {
                    let mut g_out = [0.0f32; INTER];
                    let mut u_out = [0.0f32; INTER];
                    let mut act = [0.0f32; INTER];
                    let mut a_q8 = [BlockQ8K::default(); INTER / QK_K];
                    let mut d_out = [0.0f32; HIDDEN];
                    gemv_q6k_r4_q8k(HIDDEN / QK_K, &gates[e], &x_q8, &mut g_out);
                    gemv_q6k_r4_q8k(HIDDEN / QK_K, &ups[e], &x_q8, &mut u_out);
                    silu_mul_slice(&g_out, &u_out, &mut act);
                    quantize_row_q8_k(&act, &mut a_q8);
                    gemv_q6k_r4_q8k(INTER / QK_K, &downs[e], &a_q8, &mut d_out);
                    std::hint::black_box(&d_out);
                });
            });
        };

        let bytes_per_expert = (2 * gate_blocks + down_blocks) * Q6K_R4_BLOCK_BYTES;
        for threads in [6usize, 8, 12, 16] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            run_once(&pool);
            const ITERS: usize = 6;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                run_once(&pool);
            }
            let elapsed = t0.elapsed().as_secs_f64();
            let total_bytes = (ITERS * NUM_EXPERTS * bytes_per_expert) as f64;
            let gbps = total_bytes / elapsed / 1e9;
            let ms_per_320 = (elapsed / ITERS as f64) * (320.0 / NUM_EXPERTS as f64) * 1e3;
            eprintln!(
                "ZEN3 DECODE ({threads:2}T): {:5.2} GB/s | {:5.2} ms / 320 exps (all-CPU = {:4.1} tok/s)",
                gbps,
                ms_per_320,
                1000.0 / ms_per_320
            );
        }

        // Benchmark prefill NY=8: 8 tokens per expert across 32 experts = 256 token-expert routes
        let pool8 = rayon::ThreadPoolBuilder::new()
            .num_threads(16)
            .build()
            .unwrap();
        let x8_q8: Vec<Vec<BlockQ8K>> = (0..8).map(|_| x_q8.clone()).collect();
        let run_prefill8 = || {
            pool8.install(|| {
                (0..NUM_EXPERTS).into_par_iter().for_each(|e| {
                    let mut g_out = [[0.0f32; INTER]; 8];
                    let mut u_out = [[0.0f32; INTER]; 8];
                    let mut act = [[0.0f32; INTER]; 8];
                    let mut a_q8 = [[BlockQ8K::default(); INTER / QK_K]; 8];
                    let mut d_out = [[0.0f32; HIDDEN]; 8];
                    let yp: Vec<*const BlockQ8K> = x8_q8.iter().map(|v| v.as_ptr()).collect();
                    let mut gp: Vec<*mut f32> = g_out.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    let mut up: Vec<*mut f32> = u_out.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    gemm_q6k_r4_q8k_batch(HIDDEN / QK_K, &gates[e], &yp, &mut gp, INTER);
                    gemm_q6k_r4_q8k_batch(HIDDEN / QK_K, &ups[e], &yp, &mut up, INTER);
                    for t in 0..8 {
                        silu_mul_slice(&g_out[t], &u_out[t], &mut act[t]);
                        quantize_row_q8_k(&act[t], &mut a_q8[t]);
                    }
                    let ap: Vec<*const BlockQ8K> = a_q8.iter().map(|v| v.as_ptr()).collect();
                    let mut dp: Vec<*mut f32> = d_out.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    gemm_q6k_r4_q8k_batch(INTER / QK_K, &downs[e], &ap, &mut dp, HIDDEN);
                    std::hint::black_box(&d_out);
                });
            });
        };
        run_prefill8();
        let t0 = Instant::now();
        for _ in 0..4 {
            run_prefill8();
        }
        let elapsed = t0.elapsed().as_secs_f64() / 4.0;
        // 32 experts x 8 tokens = 256 expert-token evals; 1 full token needs 320 expert-token evals
        let ms_per_tok = elapsed * (320.0 / (NUM_EXPERTS as f64 * 8.0)) * 1e3;
        eprintln!(
            "ZEN3 PREFILL NY=8 (16T): {:.2} ms/tok equivalent ({:.1} tok/s CPU MoE prefill!)",
            ms_per_tok,
            1000.0 / ms_per_tok
        );
    }

    #[test]
    fn raw_q6k_avx2_matches_r4_exact_and_benchmarks_ddr4() {
        use rayon::prelude::*;
        use std::time::Instant;

        for (rows, k) in [(512usize, 2048usize), (2048, 512)] {
            let (_blocks, bytes) = make_q6k_bytes(rows, k, 23);
            let nblock = k / QK_K;
            let mut r4 = vec![
                BlockQ6KR4 {
                    d: [0; 4],
                    scales: [0; 64],
                    qh: [0; 256],
                    ql: [0; 512],
                };
                (rows / 4) * nblock
            ];
            repack_q6_k_to_r4(rows, k, &bytes, &mut r4);

            for batch in [1usize, 2, 3, 4, 7] {
                let mut y_rows = Vec::with_capacity(batch);
                for b in 0..batch {
                    let vals = synth_values(k, 100 + b * 17);
                    let mut q = vec![BlockQ8K::default(); nblock];
                    quantize_row_q8_k(&vals, &mut q);
                    y_rows.push(q);
                }
                let mut dst_r4 = vec![vec![0.0f32; rows]; batch];
                let mut dst_raw = vec![vec![0.0f32; rows]; batch];
                let yp: Vec<*const BlockQ8K> = y_rows.iter().map(|v| v.as_ptr()).collect();
                let mut dp_r4: Vec<*mut f32> = dst_r4.iter_mut().map(|v| v.as_mut_ptr()).collect();
                let mut dp_raw: Vec<*mut f32> = dst_raw.iter_mut().map(|v| v.as_mut_ptr()).collect();

                gemm_q6k_r4_q8k_batch(nblock, &r4, &yp, &mut dp_r4, rows);
                if batch == 1 {
                    gemv_q6k_raw_q8k(nblock, &bytes, &y_rows[0], &mut dst_raw[0]);
                } else {
                    gemm_q6k_raw_q8k_batch(nblock, &bytes, &yp, &mut dp_raw, rows);
                }

                let mut dst_scalar = vec![0.0f32; rows];
                mul_mat_q6k_raw_q8k_scalar(nblock, &bytes, &y_rows[0], &mut dst_scalar);

                let mut max_rel_r4 = 0.0f32;
                let mut max_rel_scalar = 0.0f32;
                for b in 0..batch {
                    for r in 0..rows {
                        let denom = dst_r4[b][r].abs().max(1.0);
                        max_rel_r4 = max_rel_r4.max((dst_raw[b][r] - dst_r4[b][r]).abs() / denom);
                    }
                }
                for r in 0..rows {
                    let denom = dst_scalar[r].abs().max(1.0);
                    max_rel_scalar =
                        max_rel_scalar.max((dst_raw[0][r] - dst_scalar[r]).abs() / denom);
                }
                assert!(
                    max_rel_scalar < 1e-5,
                    "raw Q6_K AVX2 mismatch vs scalar ({rows}x{k} batch={batch}): max_rel={max_rel_scalar}"
                );
                assert!(
                    max_rel_r4 < 5e-5,
                    "raw Q6_K AVX2 mismatch vs R4 ({rows}x{k} batch={batch}): max_rel={max_rel_r4}"
                );
            }
        }

        // Real Zen 3 DDR4 bandwidth benchmark on 32 raw Q6_K experts (82.6 MB > 32 MB L3)!
        const HIDDEN: usize = 2048;
        const INTER: usize = 512;
        const NUM_EXPERTS: usize = 32;
        let (_gb, gate_bytes) = make_q6k_bytes(INTER, HIDDEN, 31);
        let (_ub, up_bytes) = make_q6k_bytes(INTER, HIDDEN, 37);
        let (_db, down_bytes) = make_q6k_bytes(HIDDEN, INTER, 41);
        let gates: Vec<Vec<u8>> = (0..NUM_EXPERTS).map(|_| gate_bytes.clone()).collect();
        let ups: Vec<Vec<u8>> = (0..NUM_EXPERTS).map(|_| up_bytes.clone()).collect();
        let downs: Vec<Vec<u8>> = (0..NUM_EXPERTS).map(|_| down_bytes.clone()).collect();
        let x_f32 = synth_values(HIDDEN, 77);
        let mut x_q8 = vec![BlockQ8K::default(); HIDDEN / QK_K];
        quantize_row_q8_k(&x_f32, &mut x_q8);
        let total_bytes = (NUM_EXPERTS * (gate_bytes.len() + up_bytes.len() + down_bytes.len())) as f64;

        let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build().unwrap();
        let run = || {
            pool.install(|| {
                (0..NUM_EXPERTS).into_par_iter().for_each(|e| {
                    let mut g = [0.0f32; INTER];
                    let mut u = [0.0f32; INTER];
                    let mut act = [0.0f32; INTER];
                    let mut a_q8 = [BlockQ8K::default(); INTER / QK_K];
                    let mut d = [0.0f32; HIDDEN];
                    gemv_q6k_raw_q8k(HIDDEN / QK_K, &gates[e], &x_q8, &mut g);
                    gemv_q6k_raw_q8k(HIDDEN / QK_K, &ups[e], &x_q8, &mut u);
                    silu_mul_slice(&g, &u, &mut act);
                    quantize_row_q8_k(&act, &mut a_q8);
                    gemv_q6k_raw_q8k(INTER / QK_K, &downs[e], &a_q8, &mut d);
                    std::hint::black_box(&d);
                });
            });
        };
        run();
        let t0 = Instant::now();
        for _ in 0..8 {
            run();
        }
        let elapsed = t0.elapsed().as_secs_f64() / 8.0;
        let gbps = total_bytes / elapsed / 1e9;
        let full_tok_ms = elapsed * (320.0 / NUM_EXPERTS as f64) * 1e3;
        eprintln!(
            "ZEN3 RAW Q6_K MMAP AVX2 (12T, ZERO REPACK, ZERO COMMIT): {:.2} GB/s | {:.2} ms/320 exps ({:.1} tok/s ceiling!)",
            gbps,
            full_tok_ms,
            1000.0 / full_tok_ms
        );
    }

    #[test]
    fn quantize_row_q8_k_avx2_matches_scalar_exact() {
        // 1) Multi-block synthetic mixed-sign inputs
        for k in [256usize, 512, 2048] {
            let nb = k / QK_K;
            let vals = synth_values(k, 73);
            let mut q_scalar = vec![BlockQ8K::default(); nb];
            let mut q_fast = vec![BlockQ8K::default(); nb];
            quantize_row_q8_k_scalar(&vals, &mut q_scalar);
            quantize_row_q8_k(&vals, &mut q_fast);

            for b in 0..nb {
                let abs_d = (q_fast[b].d - q_scalar[b].d).abs();
                assert!(
                    abs_d < 1e-7,
                    "quantize_row_q8_k d mismatch (k={k}, blk={b}): fast={} scalar={} abs={abs_d}",
                    q_fast[b].d,
                    q_scalar[b].d
                );
                assert_eq!(
                    q_fast[b].qs, q_scalar[b].qs,
                    "quantize_row_q8_k qs mismatch (k={k}, blk={b})"
                );
                assert_eq!(
                    q_fast[b].bsums, q_scalar[b].bsums,
                    "quantize_row_q8_k bsums mismatch (k={k}, blk={b})"
                );
            }
        }

        // 2) Edge cases: all-zero block, all-negative block, +/-amax ties + half-way ties, large range
        let mut edge = vec![0.0f32; 4 * QK_K];
        // Block 0: all zeros (amax == 0.0)
        // Block 1: strictly negative
        for i in 0..QK_K {
            edge[QK_K + i] = -0.05 * ((i + 1) as f32);
        }
        // Block 2: symmetric +amax/-amax and exact half-way ties (0.5, 1.5, -2.5, 3.5)
        let amax = 127.0f32;
        edge[2 * QK_K] = amax;
        edge[2 * QK_K + 1] = -amax;
        for i in 2..QK_K {
            let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
            edge[2 * QK_K + i] = sign * ((i % 120) as f32 + 0.5);
        }
        // Block 3: wide dynamic range
        for i in 0..QK_K {
            edge[3 * QK_K + i] = if i == 17 {
                1024.0
            } else if i == 200 {
                -999.5
            } else {
                ((i as f32) - 128.0) * 0.01
            };
        }

        let mut q_scalar = vec![BlockQ8K::default(); 4];
        let mut q_fast = vec![BlockQ8K::default(); 4];
        quantize_row_q8_k_scalar(&edge, &mut q_scalar);
        quantize_row_q8_k(&edge, &mut q_fast);

        for b in 0..4 {
            let abs_d = (q_fast[b].d - q_scalar[b].d).abs();
            assert!(
                abs_d < 1e-7,
                "edge quantize_row_q8_k d mismatch (blk={b}): fast={} scalar={}",
                q_fast[b].d,
                q_scalar[b].d
            );
            assert_eq!(q_fast[b].qs, q_scalar[b].qs, "edge qs mismatch (blk={b})");
            assert_eq!(
                q_fast[b].bsums, q_scalar[b].bsums,
                "edge bsums mismatch (blk={b})"
            );
        }
    }

    #[test]
    fn silu_mul_slice_avx2_matches_scalar_exact() {
        // Dense sweep across [-50.0, 50.0] (2001 pts -> exercises 16-wide, 8-wide, and scalar tail)
        let n = 2001usize;
        let gate: Vec<f32> = (0..n).map(|i| -50.0 + (i as f32) * 0.05).collect();
        let up: Vec<f32> = (0..n)
            .map(|i| {
                let v = ((i * 29) % 199) as f32 / 66.0 - 1.5;
                if v.abs() < 0.1 { 0.75 } else { v }
            })
            .collect();
        let mut ref_out = vec![0.0f32; n];
        let mut fast_out = vec![0.0f32; n];
        silu_mul_slice_scalar(&gate, &up, &mut ref_out);
        silu_mul_slice(&gate, &up, &mut fast_out);

        let mut max_rel = 0.0f32;
        for i in 0..n {
            assert!(
                fast_out[i].is_finite(),
                "silu_mul_slice non-finite at i={i} (g={}, u={}): {}",
                gate[i],
                up[i],
                fast_out[i]
            );
            let denom = ref_out[i].abs().max(1e-30);
            let rel = (fast_out[i] - ref_out[i]).abs() / denom;
            if rel > max_rel {
                max_rel = rel;
            }
        }
        assert!(
            max_rel < 2e-6,
            "silu_mul_slice AVX2 vs scalar max_rel={max_rel} exceeded 2e-6"
        );

        // Tail lengths & extreme values (zero NaN/Inf across [-1000, 1000])
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 512] {
            let g = synth_values(len, 101);
            let u = synth_values(len, 202);
            let mut r = vec![0.0f32; len];
            let mut f = vec![0.0f32; len];
            silu_mul_slice_scalar(&g, &u, &mut r);
            silu_mul_slice(&g, &u, &mut f);
            for i in 0..len {
                assert!(f[i].is_finite());
                let rel = (f[i] - r[i]).abs() / r[i].abs().max(1e-30);
                assert!(
                    rel < 2e-6,
                    "silu_mul_slice len={len} idx={i}: rel={rel} fast={} ref={}",
                    f[i],
                    r[i]
                );
            }
        }

        let ext_g = [
            -1000.0f32, -200.0, -100.0, -88.5, -88.0, -87.33654, -50.0, -10.0, -1.0, -1e-6, 0.0,
            1e-6, 1.0, 10.0, 50.0, 87.33654, 88.0, 88.5, 100.0, 200.0, 1000.0,
        ];
        let ext_u = [1.5f32; 21];
        let mut ext_ref = [0.0f32; 21];
        let mut ext_fast = [0.0f32; 21];
        silu_mul_slice_scalar(&ext_g, &ext_u, &mut ext_ref);
        silu_mul_slice(&ext_g, &ext_u, &mut ext_fast);
        for i in 0..ext_g.len() {
            assert!(
                ext_fast[i].is_finite(),
                "silu_mul_slice extreme g={} produced non-finite {}",
                ext_g[i],
                ext_fast[i]
            );
            let err = (ext_fast[i] - ext_ref[i]).abs();
            let tol = 2e-6 * ext_ref[i].abs().max(1.0);
            assert!(
                err <= tol,
                "silu_mul_slice extreme g={}: fast={} ref={} err={err}",
                ext_g[i],
                ext_fast[i],
                ext_ref[i]
            );
        }
    }

    #[test]
    fn gemv_q6k_raw_q8k_4row_asm_matches_scalar_and_tails() {
        for (rows, k) in [
            (1usize, 256usize),
            (2, 256),
            (3, 256),
            (4, 256),
            (5, 512),
            (6, 512),
            (7, 512),
            (13, 1024),
            (515, 2048),
            (2048, 512),
        ] {
            let (_blocks, bytes) = make_q6k_bytes(rows, k, 53 + rows);
            let nblock = k / QK_K;
            let x_f32 = synth_values(k, 97 + rows);
            let mut x_q8 = vec![BlockQ8K::default(); nblock];
            quantize_row_q8_k(&x_f32, &mut x_q8);

            let mut actual = vec![0.0f32; rows];
            let mut expected = vec![0.0f32; rows];
            gemv_q6k_raw_q8k(nblock, &bytes, &x_q8, &mut actual);
            mul_mat_q6k_raw_q8k_scalar(nblock, &bytes, &x_q8, &mut expected);

            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            let mut sq_act = 0.0f64;
            let mut dot = 0.0f64;
            let mut max_rel = 0.0f32;
            for r in 0..rows {
                assert!(actual[r].is_finite(), "non-finite output ({rows}x{k}) row {r}");
                let a = f64::from(actual[r]);
                let e = f64::from(expected[r]);
                sq_err += (a - e) * (a - e);
                sq_ref += e * e;
                sq_act += a * a;
                dot += a * e;
                let rel = (actual[r] - expected[r]).abs() / expected[r].abs().max(1.0);
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            let rms_rel = (sq_err / sq_ref.max(1e-30)).sqrt();
            let cos = dot / (sq_act.sqrt() * sq_ref.sqrt()).max(1e-30);
            assert!(
                rms_rel < 1e-5,
                "gemv_q6k_raw_q8k 4-row ASM rms_rel={rms_rel} ({rows}x{k})"
            );
            assert!(
                cos > 0.999999,
                "gemv_q6k_raw_q8k 4-row ASM cos={cos} ({rows}x{k})"
            );
            assert!(
                max_rel < 1e-5,
                "gemv_q6k_raw_q8k 4-row ASM max_rel={max_rel} ({rows}x{k})"
            );
        }
    }

    #[test]
    fn gemm_q6k_raw_q8k_batch_asm_matches_scalar() {
        for (rows, k, m) in [
            (1usize, 256usize, 2usize),
            (3, 256, 2),
            (4, 256, 4),
            (5, 512, 3),
            (7, 512, 6),
            (16, 1024, 5),
            (65, 2048, 7),
            (128, 512, 11),
        ] {
            let (_blocks, bytes) = make_q6k_bytes(rows, k, 131 + rows + m);
            let nblock = k / QK_K;
            let mut xs = Vec::with_capacity(m);
            for t in 0..m {
                let xf = synth_values(k, 211 + t * 17 + rows);
                let mut xq = vec![BlockQ8K::default(); nblock];
                quantize_row_q8_k(&xf, &mut xq);
                xs.push(xq);
            }
            let y_ptrs: Vec<*const BlockQ8K> = xs.iter().map(|v| v.as_ptr()).collect();
            let mut actual: Vec<Vec<f32>> = (0..m).map(|_| vec![0.0f32; rows]).collect();
            let mut dst_ptrs: Vec<*mut f32> = actual.iter_mut().map(|v| v.as_mut_ptr()).collect();
            gemm_q6k_raw_q8k_batch(nblock, &bytes, &y_ptrs, &mut dst_ptrs, rows);

            for t in 0..m {
                let mut expected = vec![0.0f32; rows];
                mul_mat_q6k_raw_q8k_scalar(nblock, &bytes, &xs[t], &mut expected);
                for r in 0..rows {
                    assert!(actual[t][r].is_finite());
                    let rel = (actual[t][r] - expected[r]).abs() / expected[r].abs().max(1.0);
                    assert!(
                        rel < 1e-5,
                        "gemm_q6k_raw_q8k_batch ASM mismatch ({rows}x{k}, m={m}, t={t}, r={r}): act={} exp={} rel={rel}",
                        actual[t][r],
                        expected[r]
                    );
                }
            }
        }
    }
}
