#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use mistralrs_quant::{
    ColumnParallelLayer, QuantMethod, ReplicatedLayer, RowParallelLayer, ShardedVarBuilder,
};

use super::config::{QsaConfig, TextConfig};
use crate::{
    attention::{AttentionMask, SdpaParams},
    layers::{rms_norm_partial_rotary_neox, GemmaRmsNorm, Qwen3VLRotaryEmbedding, Sdpa},
    paged_attention::{load_fp8_attention_scales, PagedAttention},
    pipeline::{
        text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata},
        KvCache,
    },
};

/// Per-token aux cache row: `[indexer key | cos | sin]`.
pub(super) fn aux_dim(qsa: &QsaConfig, half_rot: usize) -> usize {
    qsa.head_dim + 2 * half_rot
}

/// How a forward runs its QSA layers, decided once per step on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QsaMode {
    /// Every query sees at most budget + ratio - 1 tokens: the selection keeps them all.
    Dense,
    /// Block-sparse attention; `max_blocks` bounds the complete blocks of any query.
    Sparse { max_blocks: usize },
}

impl QsaMode {
    pub(super) fn for_max_kv_len(qsa: &QsaConfig, max_kv_len: usize) -> Self {
        if max_kv_len <= qsa.max_selected_tokens() {
            Self::Dense
        } else {
            Self::Sparse {
                max_blocks: max_kv_len / qsa.compress_ratio,
            }
        }
    }

    #[cfg(any(feature = "cuda", test))]
    fn with_table_capacity(self, qsa: &QsaConfig, capacity: usize) -> Self {
        match self {
            Self::Dense => Self::Dense,
            Self::Sparse { max_blocks } => {
                let max_blocks = max_blocks.min(capacity / qsa.compress_ratio);
                if max_blocks <= qsa.block_topk() {
                    Self::Dense
                } else {
                    Self::Sparse { max_blocks }
                }
            }
        }
    }
}

/// Per-forward state shared by every QSA layer.
pub(super) struct QsaStep<'a> {
    pub mode: QsaMode,
    /// Absolute kv position of every flattened token, host side (non-paged path only).
    pub positions: &'a [Option<usize>],
    #[cfg(feature = "cuda")]
    pub layout: Option<&'a crate::cuda::qwen4_exp::TokenLayout>,
    /// Shared 1-element device slot mapping for single-sequence unpaged decode (eliminates 9 H2D stalls/tok).
    #[cfg(feature = "cuda")]
    pub slot_mapping_1d: Option<&'a Tensor>,
    /// Pre-cast `[n_tokens, half_rot]` model-dtype `(cos, sin)` shared across all QSA layers (eliminates 18 cast kernels/tok).
    #[cfg(feature = "cuda")]
    pub cos_sin_aux: Option<(&'a Tensor, &'a Tensor)>,
    /// Optional pre-allocated `[1, 1, num_heads * head_dim]` output buffer for zero-alloc decode attention.
    #[cfg(feature = "cuda")]
    pub out_scratch: Option<&'a Tensor>,
    /// When true on multi-token unpaged speculative verify, stash `block_keys` and `aux_tail`
    /// so `commit_or_rollback_unpaged_verify` can roll back rejected draft tokens cleanly.
    #[cfg(feature = "cuda")]
    pub save_verify_stash: bool,
}

#[cfg(feature = "cuda")]
fn try_append_1tok_cuda_d2d(
    sc: &mut crate::kv_cache::SingleCache,
    src: &Tensor,
    n_kv_heads: usize,
    head_dim: usize,
) -> Result<bool> {
    use candle_core::{
        cuda::cudarc::driver::{sys, DevicePtr},
        Storage,
    };
    if sc.dim != 2
        || sc.current_seq_len >= sc.capacity_seq_len
        || n_kv_heads == 0
        || !src.is_contiguous()
    {
        return Ok(false);
    }
    let Some(dst) = sc.all_data.as_ref() else {
        return Ok(false);
    };
    if !dst.is_contiguous()
        || dst.dtype() != src.dtype()
        || !matches!(dst.dtype(), DType::BF16 | DType::F16)
        || !dst.device().same_device(src.device())
    {
        return Ok(false);
    }
    let cap = sc.capacity_seq_len;
    let pos = sc.current_seq_len;
    let elem_bytes = dst.dtype().size_in_bytes();
    let row_bytes = head_dim * elem_bytes;
    let dev = dst.device().as_cuda_device()?;
    let stream = dev.cuda_stream();
    let cu_stream = stream.cu_stream();

    let (src_st, src_l) = src.storage_and_layout();
    let (dst_st, dst_l) = dst.storage_and_layout();
    let (Storage::Cuda(src_c), Storage::Cuda(dst_c)) = (&*src_st, &*dst_st) else {
        return Ok(false);
    };
    let (src_base, dst_base) = match dst.dtype() {
        DType::BF16 => {
            let (sp, _sg) = src_c.as_cuda_slice::<half::bf16>()?.device_ptr(&stream);
            let (dp, _dg) = dst_c.as_cuda_slice::<half::bf16>()?.device_ptr(&stream);
            (
                sp + (src_l.start_offset() * elem_bytes) as u64,
                dp + (dst_l.start_offset() * elem_bytes) as u64,
            )
        }
        DType::F16 => {
            let (sp, _sg) = src_c.as_cuda_slice::<half::f16>()?.device_ptr(&stream);
            let (dp, _dg) = dst_c.as_cuda_slice::<half::f16>()?.device_ptr(&stream);
            (
                sp + (src_l.start_offset() * elem_bytes) as u64,
                dp + (dst_l.start_offset() * elem_bytes) as u64,
            )
        }
        _ => return Ok(false),
    };
    if n_kv_heads == 1 {
        let d_ptr = dst_base + (pos * row_bytes) as u64;
        let res = unsafe { sys::cuMemcpyDtoDAsync_v2(d_ptr, src_base, row_bytes, cu_stream) };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            candle_core::bail!("qsa 1-tok KV D2D copy failed: {res:?}");
        }
    } else {
        let copy = sys::CUDA_MEMCPY2D {
            srcXInBytes: 0,
            srcY: 0,
            srcMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
            srcHost: std::ptr::null(),
            srcDevice: src_base,
            srcArray: std::ptr::null_mut(),
            srcPitch: row_bytes,
            dstXInBytes: 0,
            dstY: 0,
            dstMemoryType: sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
            dstHost: std::ptr::null_mut(),
            dstDevice: dst_base + (pos * row_bytes) as u64,
            dstArray: std::ptr::null_mut(),
            dstPitch: cap * row_bytes,
            WidthInBytes: row_bytes,
            Height: n_kv_heads,
        };
        let res = unsafe { sys::cuMemcpy2DAsync_v2(&copy, cu_stream) };
        if res != sys::cudaError_enum::CUDA_SUCCESS {
            candle_core::bail!("qsa 1-tok KV 2D D2D copy failed: {res:?}");
        }
    }
    sc.current_seq_len += 1;
    Ok(true)
}

#[derive(Clone)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct QsaAuxCache {
    raw: Tensor,
    block_keys: Tensor,
}

/// CPU-offloaded snapshot of one QSA layer's unpaged indexer state (`block_keys` + partial tail),
/// stored alongside `PrefixCacheManagerV2` entries so branching or switching between clients
/// (e.g. OpenCode <-> LocalMind) never zeroes or corrupts QSA `block_keys` (Bug #1 fix).
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub(super) struct QsaLayerUnpagedSnapshot {
    pub valid_len: usize,
    pub block_keys: Tensor,
    pub tail_aux: Option<Tensor>,
}

/// Zero-D2H GPU-resident rollback mark for contiguous MTP draft chaining:
/// avoids copying `block_keys` to CPU on every speculative step.
#[cfg(feature = "cuda")]
#[derive(Clone)]
pub(super) struct QsaDraftRollbackMark {
    pub valid_len: usize,
    pub saved_aux_tail: Option<Tensor>,
}

#[cfg(feature = "cuda")]
struct QsaVerifyRollbackStash {
    prev_len: usize,
    b_sz: usize,
    blocks_per_seq: usize,
    was_host: bool,
    saved_aux_tail: Option<Tensor>,
    saved_block_start: usize,
    saved_block_count: usize,
    saved_block_keys: Option<Tensor>,
    step_aux: Option<Tensor>,
}

#[cfg(feature = "cuda")]
struct UnpagedQsaState {
    b_sz: usize,
    cap: usize,
    valid_len: usize,
    aux_raw: Option<Tensor>,
    aux_tail: Option<Tensor>,
    block_keys: Tensor,
    block_tables: Tensor,
    kv_on_host: bool,
    verify_stash: Option<QsaVerifyRollbackStash>,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct UnpagedQsaSlot {
    state: Option<UnpagedQsaState>,
    pending_restore: Option<QsaLayerUnpagedSnapshot>,
}

#[cfg(feature = "cuda")]
fn qsa_gpu_kv_token_limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("MISTRALRS_QSA_GPU_KV_LIMIT")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(16_384)
    })
}

pub(super) struct QsaAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    pub(super) q_norm: GemmaRmsNorm,
    pub(super) k_norm: GemmaRmsNorm,
    index_qk_proj: Arc<dyn QuantMethod>,
    pub(super) index_q_norm: GemmaRmsNorm,
    pub(super) index_k_norm: GemmaRmsNorm,
    // (1 + w) in f32 for the fused block finalize
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    index_k_norm_f32: Tensor,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    half_rot: usize,
    qsa: QsaConfig,
    pub(super) rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    paged_attn: Option<PagedAttention>,
    sdpa_params: SdpaParams,
    eps: f64,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    aux_cache: Mutex<Option<QsaAuxCache>>,
    #[cfg(feature = "cuda")]
    unpaged_state: Mutex<UnpagedQsaSlot>,
}

/// Pre-KV projected QSA tensors (100% static shapes on decode; CUDA-Graph-capturable).
pub(super) struct QsaProjected {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub gate: Tensor,
    pub index_q: Tensor,
    pub raw_key: Tensor,
    /// True when `index_q` already passed through `index_query` (RMSNorm + partial RoPE) inside
    /// the static `qsa_pre` CUDA graph, avoiding per-layer eager allocs & launches on decode.
    pub index_q_rotated: bool,
}

impl QsaAttention {
    /// `vb_sa` and `vb_norms` are the `self_attn` builders already placed on the layer device, the
    /// former with ISQ applied.
    pub(super) fn load(
        vb_sa: ShardedVarBuilder,
        vb_norms: ShardedVarBuilder,
        cfg: &TextConfig,
        qsa: QsaConfig,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        use_paged_attention: bool,
        comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<Self> {
        if comm.world_size() != 1 {
            candle_core::bail!("Qwen4-Exp QSA attention does not support tensor parallelism yet");
        }
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let q_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            num_heads * head_dim * 2,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("q_proj"),
        )?;
        let k_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("k_proj"),
        )?;
        let v_proj = ColumnParallelLayer::new(
            cfg.hidden_size,
            num_kv_heads * head_dim,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("v_proj"),
        )?;
        let o_proj = RowParallelLayer::new(
            num_heads * head_dim,
            cfg.hidden_size,
            &cfg.quantization_config,
            false,
            comm,
            vb_sa.pp("o_proj"),
        )?;
        let index_qk_proj = ReplicatedLayer::new(
            cfg.hidden_size,
            (qsa.n_heads + 1) * qsa.head_dim,
            &cfg.quantization_config,
            false,
            vb_sa.pp("indexer").pp("index_qk_proj"),
        )?;
        #[cfg(feature = "cutile")]
        if use_paged_attention {
            mistralrs_quant::cutile::register_qsa_shape(mistralrs_quant::cutile::QsaWarmShape {
                ratio: qsa.compress_ratio,
                topk: qsa.block_topk(),
                n_q_heads: num_heads,
                n_kv_heads: num_kv_heads,
                block_size: crate::paged_attention::DEFAULT_PAGED_ATTENTION_BLOCK_SIZE,
            });
        }
        let paged_attn = if use_paged_attention {
            Some(PagedAttention::new_with_fp8_attention_scales(
                head_dim,
                vb_norms.device(),
                None,
                load_fp8_attention_scales(&vb_norms)?,
            )?)
        } else {
            None
        };
        let index_k_norm = GemmaRmsNorm::new(
            qsa.head_dim,
            cfg.rms_norm_eps,
            vb_norms.pp("indexer").pp("k_layernorm"),
        )?;
        let index_k_norm_f32 = (index_k_norm.original_weight().to_dtype(DType::F32)? + 1.0)?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm: GemmaRmsNorm::new(head_dim, cfg.rms_norm_eps, vb_norms.pp("q_norm"))?,
            k_norm: GemmaRmsNorm::new(head_dim, cfg.rms_norm_eps, vb_norms.pp("k_norm"))?,
            index_qk_proj,
            index_q_norm: GemmaRmsNorm::new(
                qsa.head_dim,
                cfg.rms_norm_eps,
                vb_norms.pp("indexer").pp("q_layernorm"),
            )?,
            index_k_norm,
            index_k_norm_f32,
            num_heads,
            num_kv_heads,
            head_dim,
            half_rot: cfg.rot_dim() / 2,
            qsa,
            rotary_emb,
            paged_attn,
            sdpa_params: SdpaParams {
                n_kv_groups: num_heads / num_kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
            },
            eps: cfg.rms_norm_eps,
            aux_cache: Mutex::new(None),
            #[cfg(feature = "cuda")]
            unpaged_state: Mutex::new(UnpagedQsaSlot::default()),
        })
    }

    #[cfg(feature = "cuda")]
    fn compute_block_keys_from_aux(
        &self,
        complete: &Tensor,
        b_sz: usize,
        n_complete: usize,
        aux_width: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let ratio = self.qsa.compress_ratio;
        let d = self.qsa.head_dim;
        let half_rot = self.rotary_emb_half_dim();
        let pooled = complete
            .narrow(D::Minus1, 0, d)?
            .contiguous()?
            .reshape((b_sz, n_complete, ratio, d))?
            .to_dtype(DType::F32)?
            .mean(2)?
            .to_dtype(dtype)?;
        let starts = complete
            .reshape((b_sz, n_complete, ratio, aux_width))?
            .i((.., .., 0, ..))?;
        let cos_b = starts.narrow(D::Minus1, d, half_rot)?.contiguous()?;
        let sin_b = starts
            .narrow(D::Minus1, d + half_rot, half_rot)?
            .contiguous()?;
        rms_norm_partial_rotary_neox(
            &pooled.unsqueeze(2)?,
            self.index_k_norm.weight(),
            &cos_b,
            &sin_b,
            self.eps as f32,
        )?
        .squeeze(2)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn snapshot_unpaged_state(&self) -> Result<Option<QsaLayerUnpagedSnapshot>> {
        let ratio = self.qsa.compress_ratio;
        let slot = self
            .unpaged_state
            .lock()
            .expect("QSA unpaged state poisoned");
        if let Some(pending) = &slot.pending_restore {
            return Ok(Some(pending.clone()));
        }
        let Some(st) = slot.state.as_ref() else {
            return Ok(None);
        };
        if st.b_sz != 1 || st.valid_len == 0 {
            return Ok(None);
        }
        let valid_blocks = st.valid_len / ratio;
        let block_keys = if valid_blocks > 0 {
            st.block_keys
                .narrow(0, 0, valid_blocks)?
                .to_device(&Device::Cpu)?
                .contiguous()?
        } else {
            Tensor::zeros((0, self.qsa.head_dim), st.block_keys.dtype(), &Device::Cpu)?
        };
        let tail_len = st.valid_len % ratio;
        let tail_aux = if tail_len > 0 {
            if st.kv_on_host {
                st.aux_tail
                    .as_ref()
                    .map(|t| t.to_device(&Device::Cpu)?.contiguous())
                    .transpose()?
            } else {
                st.aux_raw
                    .as_ref()
                    .map(|r| {
                        r.narrow(0, valid_blocks * ratio, tail_len)?
                            .unsqueeze(0)?
                            .to_device(&Device::Cpu)?
                            .contiguous()
                    })
                    .transpose()?
            }
        } else {
            None
        };
        Ok(Some(QsaLayerUnpagedSnapshot {
            valid_len: st.valid_len,
            block_keys,
            tail_aux,
        }))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn restore_unpaged_state(&self, snap: &QsaLayerUnpagedSnapshot) {
        let mut slot = self
            .unpaged_state
            .lock()
            .expect("QSA unpaged state poisoned");
        if let Some(st) = slot.state.as_mut() {
            st.verify_stash = None;
        }
        slot.pending_restore = Some(snap.clone());
    }

    #[cfg(feature = "cuda")]
    pub(super) fn snapshot_unpaged_draft_mark(&self) -> Result<Option<QsaDraftRollbackMark>> {
        let slot = self
            .unpaged_state
            .lock()
            .expect("QSA unpaged state poisoned");
        let Some(st) = slot.state.as_ref() else {
            return Ok(None);
        };
        let saved_aux_tail = if st.kv_on_host {
            st.aux_tail
                .as_ref()
                .map(|t| t.contiguous())
                .transpose()?
        } else {
            None
        };
        Ok(Some(QsaDraftRollbackMark {
            valid_len: st.valid_len,
            saved_aux_tail,
        }))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn restore_unpaged_draft_mark(&self, mark: &QsaDraftRollbackMark) {
        let mut slot = self
            .unpaged_state
            .lock()
            .expect("QSA unpaged state poisoned");
        if let Some(st) = slot.state.as_mut() {
            st.valid_len = st.valid_len.min(mark.valid_len);
            if st.kv_on_host {
                st.aux_tail = mark.saved_aux_tail.clone();
            }
            st.verify_stash = None;
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn commit_or_rollback_unpaged_verify(
        &self,
        keep_rows: usize,
        accepted_all: bool,
    ) -> Result<()> {
        let mut slot = self
            .unpaged_state
            .lock()
            .expect("QSA unpaged state poisoned");
        let Some(st) = slot.state.as_mut() else {
            return Ok(());
        };
        let Some(stash) = st.verify_stash.take() else {
            return Ok(());
        };
        if accepted_all {
            return Ok(());
        }
        let ratio = self.qsa.compress_ratio;
        let half_rot = self.rotary_emb_half_dim();
        let aux_width = aux_dim(&self.qsa, half_rot);
        let dtype = st.block_keys.dtype();

        // 1. Restore all block_keys overwritten during the verify forward.
        if let Some(saved_bk) = &stash.saved_block_keys {
            if stash.saved_block_count > 0 {
                for b in 0..stash.b_sz {
                    let row = saved_bk.i(b)?.contiguous()?;
                    st.block_keys.slice_set(
                        &row,
                        0,
                        b * stash.blocks_per_seq + stash.saved_block_start,
                    )?;
                }
            }
        }
        st.aux_tail = stash.saved_aux_tail;

        let keep_len = stash.prev_len + keep_rows;
        if stash.was_host {
            // 2a. Host-KV rollback: replay ONLY the accepted `keep_rows` through the exact
            // rolling tail & block-key formula so block boundaries never shift.
            if keep_rows > 0 {
                if let Some(step_aux) = &stash.step_aux {
                    let kept_aux = step_aux.narrow(1, 0, keep_rows)?.contiguous()?;
                    let prev_tail_len = stash.prev_len % ratio;
                    let combined = match st.aux_tail.as_ref() {
                        Some(tail) if prev_tail_len > 0 => {
                            Tensor::cat(&[tail, &kept_aux], 1)?.contiguous()?
                        }
                        _ => kept_aux,
                    };
                    let comb_len = combined.dim(1)?;
                    let n_complete = comb_len / ratio;
                    let start_block = stash.prev_len / ratio;
                    if n_complete > 0 {
                        let complete = combined.narrow(1, 0, n_complete * ratio)?;
                        let new_bk = self.compute_block_keys_from_aux(
                            &complete,
                            stash.b_sz,
                            n_complete,
                            aux_width,
                            dtype,
                        )?;
                        for b in 0..stash.b_sz {
                            let row = new_bk.i(b)?.contiguous()?;
                            st.block_keys.slice_set(
                                &row,
                                0,
                                b * stash.blocks_per_seq + start_block,
                            )?;
                        }
                    }
                    let new_tail_len = comb_len % ratio;
                    st.aux_tail = if new_tail_len > 0 {
                        Some(
                            combined
                                .narrow(1, n_complete * ratio, new_tail_len)?
                                .contiguous()?,
                        )
                    } else {
                        None
                    };
                }
            }
        } else {
            // 2b. GPU-KV rollback: `aux_raw[prev_len..keep_len]` already holds the exact
            // accepted rows; recompute only the blocks completed within `keep_len`.
            let start_block = stash.prev_len / ratio;
            let kept_end_block = keep_len / ratio;
            let n_complete = kept_end_block.saturating_sub(start_block);
            if n_complete > 0 {
                if let Some(aux_raw) = st.aux_raw.as_ref() {
                    let mut rows_per_b = Vec::with_capacity(stash.b_sz);
                    for b in 0..stash.b_sz {
                        let tok_start = b * st.cap + start_block * ratio;
                        rows_per_b.push(
                            aux_raw
                                .narrow(0, tok_start, n_complete * ratio)?
                                .unsqueeze(0)?,
                        );
                    }
                    let complete = Tensor::cat(&rows_per_b, 0)?.contiguous()?;
                    let new_bk = self.compute_block_keys_from_aux(
                        &complete,
                        stash.b_sz,
                        n_complete,
                        aux_width,
                        dtype,
                    )?;
                    for b in 0..stash.b_sz {
                        let row = new_bk.i(b)?.contiguous()?;
                        st.block_keys.slice_set(
                            &row,
                            0,
                            b * stash.blocks_per_seq + start_block,
                        )?;
                    }
                }
            }
        }
        st.valid_len = keep_len;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn num_heads(&self) -> usize {
        self.num_heads
    }

    #[cfg(feature = "cuda")]
    pub(super) fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    #[cfg(feature = "cuda")]
    pub(super) fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[cfg(feature = "cuda")]
    pub(super) fn qsa_cfg(&self) -> QsaConfig {
        self.qsa
    }

    /// Static pre-KV projections (`qkv_projections` + QK-norm/RoPE + `index_qk_proj`).
    pub(super) fn project_qkv_and_index(
        &self,
        x: &Tensor,
        cos_sin: &(Tensor, Tensor),
    ) -> Result<QsaProjected> {
        self.project_qkv_and_index_impl(x, cos_sin, false)
    }

    /// Same as `project_qkv_and_index`, also folding `index_query` (RMSNorm + partial RoPE) into
    /// the static pre-KV CUDA graph so decode incurs zero per-layer `index_query` allocations.
    #[cfg(feature = "cuda")]
    pub(super) fn project_qkv_and_index_with_rotated_q(
        &self,
        x: &Tensor,
        cos_sin: &(Tensor, Tensor),
    ) -> Result<QsaProjected> {
        self.project_qkv_and_index_impl(x, cos_sin, true)
    }

    fn project_qkv_and_index_impl(
        &self,
        x: &Tensor,
        cos_sin: &(Tensor, Tensor),
        rotate_index_q: bool,
    ) -> Result<QsaProjected> {
        let (b_sz, seq_len, _) = x.dims3()?;
        let (q_gate, k, v) =
            crate::ops::qkv_projections(x, &*self.q_proj, &*self.k_proj, &*self.v_proj)?;
        let q_gate = q_gate.reshape((b_sz, seq_len, self.num_heads, self.head_dim * 2))?;
        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
        let gate = q_gate
            .narrow(D::Minus1, self.head_dim, self.head_dim)?
            .reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;
        let k = k.reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?;
        let v = v.reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?;
        let cos_sin = (
            cos_sin.0.to_device(x.device())?,
            cos_sin.1.to_device(x.device())?,
        );
        let (q, k) = self.rotary_emb.forward_qk_norm(
            &cos_sin,
            &q.transpose(1, 2)?,
            &k.transpose(1, 2)?,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
        )?;

        let index_qk = self.index_qk_proj.forward(x)?;
        let index_q_dim = self.qsa.n_heads * self.qsa.head_dim;
        let index_q = index_qk.narrow(D::Minus1, 0, index_q_dim)?.reshape((
            b_sz,
            seq_len,
            self.qsa.n_heads,
            self.qsa.head_dim,
        ))?;
        let index_q = if rotate_index_q {
            self.index_query(&index_q, &cos_sin)?
        } else {
            index_q
        };
        let raw_key = index_qk.narrow(D::Minus1, index_q_dim, self.qsa.head_dim)?;
        Ok(QsaProjected {
            q,
            k,
            v,
            gate,
            index_q,
            raw_key,
            index_q_rotated: rotate_index_q,
        })
    }

    /// Dynamic KV attention step (paged or unpaged Sparse QSA with 128K-256K Host-Spill KV).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_projected(
        &self,
        proj: &QsaProjected,
        cos_sin: &(Tensor, Tensor),
        attention_mask: &AttentionMask,
        kv_cache: Option<&mut KvCache>,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        step: &QsaStep<'_>,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _, _) = proj.v.dims4()?;
        let cos_sin = (
            cos_sin.0.to_device(proj.q.device())?,
            cos_sin.1.to_device(proj.q.device())?,
        );
        match (&self.paged_attn, metadata) {
            (Some(paged_attn), Some(((key_cache, value_cache), input_metadata))) => {
                self.forward_paged(PagedQsaInputs {
                    paged_attn,
                    q: &proj.q,
                    k: &proj.k,
                    v: &proj.v,
                    index_q: &proj.index_q,
                    index_q_rotated: proj.index_q_rotated,
                    raw_key: &proj.raw_key,
                    cos_sin: &cos_sin,
                    attention_mask,
                    key_cache,
                    value_cache,
                    metadata: input_metadata,
                    flash_params,
                    step,
                })
            }
            (Some(paged_attn), None) => {
                let input_metadata = PagedAttentionInputMetadata::dummy(proj.q.device())?;
                let y = paged_attn.forward(
                    &proj.q,
                    &proj.k,
                    &proj.v.transpose(1, 2)?.contiguous()?,
                    attention_mask,
                    None,
                    None,
                    &input_metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?;
                y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))
            }
            (None, _) => self.forward_unpaged(UnpagedQsaInputs {
                q: &proj.q,
                k: &proj.k,
                v: &proj.v,
                index_q: &proj.index_q,
                index_q_rotated: proj.index_q_rotated,
                raw_key: &proj.raw_key,
                cos_sin: &cos_sin,
                attention_mask,
                kv_cache: kv_cache.ok_or_else(|| {
                    candle_core::Error::msg("unpaged Qwen4-Exp QSA requires a KV cache")
                })?,
                flash_params,
                step,
            }),
        }
    }

    /// Static post-KV output gating and `o_proj` (CUDA-Graph-capturable).
    pub(super) fn finish_gated_o_proj(&self, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let gate = candle_nn::ops::sigmoid(&gate.to_dtype(y.dtype())?)?;
        self.o_proj.forward(&y.broadcast_mul(&gate)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        x: &Tensor,
        attention_mask: &AttentionMask,
        cos_sin: &(Tensor, Tensor),
        kv_cache: Option<&mut KvCache>,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
        flash_params: &FlashParams,
        step: &QsaStep<'_>,
    ) -> Result<Tensor> {
        let proj = self.project_qkv_and_index(x, cos_sin)?;
        let y = self.attend_projected(
            &proj,
            cos_sin,
            attention_mask,
            kv_cache,
            metadata,
            flash_params,
            step,
        )?;
        self.finish_gated_o_proj(&y, &proj.gate)
    }

    /// Normalized, rotated indexer queries `[b, s, heads, head_dim]`.
    fn index_query(&self, index_q: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<Tensor> {
        rms_norm_partial_rotary_neox(
            index_q,
            self.index_q_norm.weight(),
            cos,
            sin,
            self.eps as f32,
        )
    }

    #[cfg(feature = "cuda")]
    fn aux_cache(
        &self,
        key_cache: &Tensor,
        block_size: usize,
        dtype: DType,
    ) -> Result<QsaAuxCache> {
        if !block_size.is_multiple_of(self.qsa.compress_ratio) {
            candle_core::bail!(
                "Qwen4-Exp QSA paged block size {block_size} must be divisible by compression ratio {}",
                self.qsa.compress_ratio
            );
        }
        let mut aux = self.aux_cache.lock().expect("QSA aux cache poisoned");
        let num_blocks = key_cache.dim(0)?;
        if let Some(existing) = aux.as_ref() {
            if existing.raw.dim(0)? == num_blocks * block_size
                && existing.raw.device().same_device(key_cache.device())
            {
                return Ok(existing.clone());
            }
        }
        let half_rot = self.rotary_emb_half_dim();
        let cache = QsaAuxCache {
            raw: Tensor::zeros(
                (num_blocks * block_size, aux_dim(&self.qsa, half_rot)),
                dtype,
                key_cache.device(),
            )?,
            block_keys: Tensor::zeros(
                (
                    num_blocks * block_size / self.qsa.compress_ratio,
                    self.qsa.head_dim,
                ),
                dtype,
                key_cache.device(),
            )?,
        };
        *aux = Some(cache.clone());
        Ok(cache)
    }

    fn rotary_emb_half_dim(&self) -> usize {
        self.half_rot
    }

    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn forward_paged(&self, inputs: PagedQsaInputs<'_>) -> Result<Tensor> {
        let PagedQsaInputs {
            paged_attn,
            q,
            k,
            v,
            index_q,
            index_q_rotated,
            raw_key,
            cos_sin,
            attention_mask,
            key_cache,
            value_cache,
            metadata,
            flash_params,
            step,
        } = inputs;
        let (b_sz, _, seq_len, _) = q.dims4()?;
        #[cfg(feature = "cuda")]
        if q.device().is_cuda() {
            use crate::cuda::qwen4_exp as kernels;
            let block_size = metadata
                .block_size
                .ok_or_else(|| candle_core::Error::msg("QSA requires a paged block size"))?;
            let location = q.device().location();
            let block_tables = metadata
                .block_tables
                .as_ref()
                .and_then(|tables| tables.get(&location))
                .ok_or_else(|| candle_core::Error::msg("QSA requires paged block tables"))?;
            let layout = step
                .layout
                .ok_or_else(|| candle_core::Error::msg("QSA requires a token layout"))?;
            // Multi-token decode metadata carries one block table per query row; QSA wants one per sequence
            let block_tables = &per_sequence_block_tables(block_tables, layout.n_seqs)?;
            // Prompt metadata carries per-token positions in `context_lens`; only decode has lengths
            // Decode-row lengths are per query row; the last row of each sequence holds its kv length
            let kv_lens = &match &layout.kv_lens {
                Some(kv_lens) => kv_lens.clone(),
                None => last_row_per_sequence(
                    metadata
                        .context_lens
                        .as_ref()
                        .and_then(|lens| lens.get(&location))
                        .ok_or_else(|| {
                            candle_core::Error::msg("QSA requires paged context lengths")
                        })?,
                    layout.n_seqs,
                )?,
            };
            let slot_mapping = metadata
                .slot_mappings
                .get(&location)
                .ok_or_else(|| candle_core::Error::msg("QSA requires paged slot mappings"))?;
            if key_cache.dtype() != q.dtype() {
                candle_core::bail!(
                    "Qwen4-Exp QSA needs a {:?} KV cache, got {:?} (FP8 KV cache is unsupported)",
                    q.dtype(),
                    key_cache.dtype()
                );
            }
            if !matches!(block_tables.dtype(), DType::U32 | DType::I32)
                || !matches!(kv_lens.dtype(), DType::U32 | DType::I32)
            {
                candle_core::bail!("QSA expects 32-bit paged block tables and context lengths");
            }
            let paged = kernels::PagedView {
                block_tables,
                kv_lens,
                block_size,
            };
            let shape = kernels::QsaShape {
                ratio: self.qsa.compress_ratio,
                topk: self.qsa.block_topk(),
                half_rot: self.rotary_emb_half_dim(),
                n_index_heads: self.qsa.n_heads,
            };
            let n_tokens = b_sz * seq_len;
            let aux = self.aux_cache(&key_cache, block_size, q.dtype())?;
            kernels::qsa_aux_write(
                &raw_key.reshape((n_tokens, self.qsa.head_dim))?,
                &cos_sin.0.reshape((n_tokens, shape.half_rot))?,
                &cos_sin.1.reshape((n_tokens, shape.half_rot))?,
                slot_mapping,
                &aux.raw,
            )?;
            kernels::qsa_finalize(kernels::QsaFinalizeArgs {
                aux: &aux.raw,
                block_keys: &aux.block_keys,
                layout,
                paged: &paged,
                norm_weight: &self.index_k_norm_f32,
                shape: &shape,
                eps: self.eps,
            })?;
            // Table capacity is part of the graph key; live context lengths can change during replay.
            let mode = step
                .mode
                .with_table_capacity(&self.qsa, block_tables.dim(1)? * block_size);
            if matches!(mode, QsaMode::Dense) && layout.kv_lens.is_some() {
                let y = paged_attn.forward(
                    q,
                    k,
                    &v.transpose(1, 2)?.contiguous()?,
                    attention_mask,
                    Some(key_cache.clone()),
                    Some(value_cache.clone()),
                    metadata,
                    &self.sdpa_params,
                    Some(flash_params),
                )?;
                return y.transpose(1, 2)?.reshape((b_sz, seq_len, ()));
            }
            let mut key_cache = key_cache.clone();
            let mut value_cache = value_cache.clone();
            let k_for_cache = if seq_len == 1 && k.is_contiguous() {
                k.reshape((b_sz, 1, self.num_kv_heads, self.head_dim))?
            } else {
                k.transpose(1, 2)?.contiguous()?
            };
            paged_attn.write_cache(
                &k_for_cache,
                &v.contiguous()?,
                &mut key_cache,
                &mut value_cache,
                metadata,
            )?;
            let selection = if let QsaMode::Sparse { max_blocks } = mode {
                let index_q = if index_q_rotated {
                    index_q.reshape((n_tokens, self.qsa.n_heads, self.qsa.head_dim))?
                } else {
                    self.index_query(index_q, cos_sin)?.reshape((
                        n_tokens,
                        self.qsa.n_heads,
                        self.qsa.head_dim,
                    ))?
                };
                Some(
                    match kernels::qsa_select_cutile(
                        &index_q,
                        &aux.block_keys,
                        layout,
                        &paged,
                        &shape,
                        max_blocks,
                    )? {
                        Some(selection) => selection,
                        None => kernels::qsa_select(
                            &index_q,
                            &aux.block_keys,
                            layout,
                            &paged,
                            &shape,
                            max_blocks,
                        )?,
                    },
                )
            } else {
                None
            };
            let q_tokens = if seq_len == 1 && q.is_contiguous() {
                q.reshape((n_tokens, self.num_heads, self.head_dim))?
            } else {
                q.transpose(1, 2)?.contiguous()?.reshape((
                    n_tokens,
                    self.num_heads,
                    self.head_dim,
                ))?
            };
            let attn_args = kernels::QsaAttentionArgs {
                q: &q_tokens,
                key_cache: &key_cache,
                value_cache: &value_cache,
                layout,
                paged: &paged,
                selection: selection
                    .as_ref()
                    .map(|(selected, counts)| (selected, counts)),
                shape: &shape,
                n_kv_heads: self.num_kv_heads,
                scale: self.sdpa_params.softmax_scale,
                out_buf: step.out_scratch,
            };
            let y = match kernels::qsa_attention_cutile(&attn_args)? {
                Some(y) => y,
                None => kernels::qsa_attention(attn_args)?,
            };
            return y.reshape((b_sz, seq_len, ()));
        }
        candle_core::bail!(
            "Qwen4-Exp paged attention requires CUDA; run with paged attention disabled on this device"
        )
    }

    fn forward_unpaged(&self, inputs: UnpagedQsaInputs<'_>) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if inputs.q.device().is_cuda()
            && matches!(inputs.q.dtype(), DType::BF16 | DType::F16)
            && inputs.step.layout.and_then(|l| l.kv_lens.as_ref()).is_some()
            && matches!(inputs.kv_cache, KvCache::Normal { .. })
        {
            return self.forward_unpaged_cuda(inputs);
        }

        let UnpagedQsaInputs {
            q,
            k,
            v,
            index_q,
            index_q_rotated,
            raw_key,
            cos_sin,
            attention_mask,
            kv_cache,
            flash_params,
            step,
        } = inputs;
        let (b_sz, _, seq_len, _) = q.dims4()?;
        let half_rot = self.rotary_emb_half_dim();
        let aux_width = aux_dim(&self.qsa, half_rot);
        // The indexer state rides along as an extra key head so it batches and truncates with the cache
        let aux = Tensor::cat(
            &[
                raw_key.contiguous()?,
                cos_sin.0.to_dtype(k.dtype())?,
                cos_sin.1.to_dtype(k.dtype())?,
            ],
            D::Minus1,
        )?
        .pad_with_zeros(D::Minus1, 0, self.head_dim - aux_width)?
        .unsqueeze(1)?;
        let k_all = Tensor::cat(&[k.clone(), aux], 1)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let (cache_k, cache_v) = kv_cache.append(&k_all, &v)?;
        let keys = cache_k.narrow(1, 0, self.num_kv_heads)?.contiguous()?;
        let aux = cache_k
            .i((.., self.num_kv_heads, .., ..aux_width))?
            .contiguous()?;

        let y = match step.mode {
            QsaMode::Dense => Sdpa.run_attention(
                q,
                &keys,
                &cache_v,
                attention_mask,
                Some(flash_params),
                &self.sdpa_params,
            )?,
            QsaMode::Sparse { .. } => {
                let index_q = if index_q_rotated {
                    index_q.clone()
                } else {
                    self.index_query(index_q, cos_sin)?
                };
                let mask = self.selection_mask(&index_q, &aux, step, b_sz, seq_len, q.dtype())?;
                Sdpa.run_attention_noflash(
                    q,
                    &keys,
                    &cache_v,
                    Some(&mask),
                    &self.sdpa_params,
                    false,
                )?
            }
        };
        y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))
    }

    /// Native GPU QSA for Windows/unpaged CUDA using the compiled `qwen4_exp.cu` kernels directly
    /// over `SingleCache`'s `[b_sz, n_kv_heads, cap, head_dim]` buffer (zero 3rd fake KV head,
    /// zero per-token KV copies, O(top_k=2048) sparse attention), with automatic seamless host-RAM
    /// KV spill beyond `MISTRALRS_QSA_GPU_KV_LIMIT` (default 48K) to unlock 128K-256K on 8 GB GPUs.
    #[cfg(feature = "cuda")]
    fn forward_unpaged_cuda(&self, inputs: UnpagedQsaInputs<'_>) -> Result<Tensor> {
        use crate::cuda::qwen4_exp as kernels;

        let UnpagedQsaInputs {
            q,
            k,
            v,
            index_q,
            index_q_rotated,
            raw_key,
            cos_sin,
            attention_mask,
            kv_cache,
            flash_params,
            step,
        } = inputs;

        let (b_sz, _, seq_len, _) = q.dims4()?;
        let n_tokens = b_sz * seq_len;
        let device = q.device();
        let dtype = q.dtype();
        let ratio = self.qsa.compress_ratio;
        let half_rot = self.rotary_emb_half_dim();
        let aux_width = aux_dim(&self.qsa, half_rot);
        let layout = step
            .layout
            .ok_or_else(|| candle_core::Error::msg("QSA CUDA unpaged requires TokenLayout"))?;
        let kv_lens_dev = layout
            .kv_lens
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("QSA CUDA unpaged requires kv_lens"))?;

        let KvCache::Normal { k: k_sc, v: v_sc } = kv_cache else {
            unreachable!("checked by caller");
        };

        let prev_len = k_sc.current_seq_len();
        let new_kv_len = prev_len + seq_len;
        let gpu_limit = qsa_gpu_kv_token_limit();

        let mut slot_guard = self
            .unpaged_state
            .lock()
            .expect("QSA unpaged state poisoned");

        // Determine actual KV residency from `k_sc.all_data.device()` (not a stale singleton flag!)
        // so switching from a host-spilled request to a GPU-cached Prefix Cache hit never causes
        // a CPU/CUDA device-mismatch crash (Bug #1 fix).
        let kv_currently_on_host = k_sc
            .all_data
            .as_ref()
            .is_some_and(|t| t.device().is_cpu());
        let mut want_host = kv_currently_on_host;
        if prev_len == 0 {
            want_host = new_kv_len > gpu_limit;
            slot_guard.pending_restore = None;
            if let Some(st) = slot_guard.state.as_mut() {
                st.kv_on_host = want_host;
                st.aux_tail = None;
                st.verify_stash = None;
                st.valid_len = 0;
            }
        } else if !want_host && new_kv_len > gpu_limit {
            want_host = true;
            // Seamlessly migrate existing GPU K/V cache to Host RAM so 128K-256K never OOMs VRAM.
            if let Some(k_gpu) = k_sc.all_data.take() {
                k_sc.all_data = Some(k_gpu.to_device(&Device::Cpu)?);
            }
            if let Some(v_gpu) = v_sc.all_data.take() {
                v_sc.all_data = Some(v_gpu.to_device(&Device::Cpu)?);
            }
            // If we have a pending prefix-cache restore, let the restore block below populate
            // `aux_tail` directly; otherwise extract the incomplete block tail from `st.aux_raw`.
            if slot_guard.pending_restore.is_none() {
                if let Some(st) = slot_guard.state.as_mut() {
                    let tail_len = prev_len % ratio;
                    if tail_len > 0 {
                        if let Some(raw) = st.aux_raw.as_ref() {
                            let mut tails = Vec::with_capacity(b_sz);
                            for b in 0..b_sz {
                                let start = b * st.cap + (prev_len - tail_len);
                                tails.push(raw.narrow(0, start, tail_len)?.unsqueeze(0)?);
                            }
                            st.aux_tail = Some(Tensor::cat(&tails, 0)?.contiguous()?);
                        }
                    } else {
                        st.aux_tail = None;
                    }
                    // Release giant aux_raw immediately (saves 480-960 MiB VRAM across 10 layers!).
                    st.aux_raw = None;
                    st.kv_on_host = true;
                }
            }
            tracing::info!(
                "QSA layer migrated KV cache to Host RAM at kv_len={new_kv_len} (limit={gpu_limit}) for 128K-256K context"
            );
        }

        // Ensure initial or prefix-restored capacity is divisible by compress_ratio before append.
        let align_cache_cap = |sc: &mut crate::kv_cache::SingleCache| -> Result<()> {
            if sc.all_data.is_none() {
                if !sc.capacity_seq_len.is_multiple_of(ratio) {
                    sc.capacity_seq_len = sc
                        .capacity_seq_len
                        .next_multiple_of(ratio)
                        .min(sc.max_seq_len);
                }
            } else if !sc.capacity_seq_len.is_multiple_of(ratio)
                && sc.current_seq_len + seq_len <= sc.capacity_seq_len
            {
                let old = sc.all_data.as_ref().unwrap();
                let mut shape = old.dims().to_vec();
                let new_cap = sc
                    .capacity_seq_len
                    .next_multiple_of(ratio)
                    .min(sc.max_seq_len);
                shape[sc.dim] = new_cap;
                let grown = Tensor::zeros(shape, old.dtype(), old.device())?;
                grown.slice_set(old, sc.dim, 0)?;
                sc.all_data = Some(grown);
                sc.capacity_seq_len = new_cap;
            }
            Ok(())
        };
        align_cache_cap(k_sc)?;
        align_cache_cap(v_sc)?;

        // Append PURE [b_sz, n_kv_heads, seq_len, head_dim] K & V (eliminates 3rd fake aux head!).
        let v_t = if seq_len == 1 && v.is_contiguous() {
            v.reshape((b_sz, self.num_kv_heads, 1, self.head_dim))?
        } else {
            v.transpose(1, 2)?.contiguous()?
        };
        if want_host {
            let k_cpu = k.to_device(&Device::Cpu)?.contiguous()?;
            let v_cpu = v_t.to_device(&Device::Cpu)?;
            k_sc.append(&k_cpu)?;
            v_sc.append(&v_cpu)?;
        } else if b_sz == 1
            && seq_len == 1
            && try_append_1tok_cuda_d2d(k_sc, k, self.num_kv_heads, self.head_dim)?
        {
            if !try_append_1tok_cuda_d2d(v_sc, &v_t, self.num_kv_heads, self.head_dim)? {
                v_sc.append(&v_t)?;
            }
        } else {
            k_sc.append(&k.contiguous()?)?;
            v_sc.append(&v_t)?;
        }

        let cap = k_sc.capacity_seq_len;
        if !cap.is_multiple_of(ratio) {
            candle_core::bail!(
                "QSA unpaged KV capacity {cap} must be divisible by compression ratio {ratio}"
            );
        }
        let blocks_per_seq = cap / ratio;

        // Ensure UnpagedQsaState matches (b_sz, cap, want_host), preserving existing block_keys on resize.
        let need_alloc = match slot_guard.state.as_ref() {
            None => true,
            Some(st) => {
                st.b_sz != b_sz
                    || st.cap != cap
                    || st.kv_on_host != want_host
                    || (!want_host && st.aux_raw.is_none())
                    || !st.block_keys.device().same_device(device)
            }
        };
        if need_alloc {
            let new_bk = Tensor::zeros((b_sz * blocks_per_seq, self.qsa.head_dim), dtype, device)?;
            let new_raw = if want_host {
                None
            } else {
                Some(Tensor::zeros((b_sz * cap, aux_width), dtype, device)?)
            };
            let mut preserved_tail = None;
            let mut preserved_valid_len = 0usize;
            let pending_will_restore = slot_guard
                .pending_restore
                .as_ref()
                .is_some_and(|s| b_sz == 1 && prev_len <= s.valid_len);
            if !pending_will_restore {
                if let Some(old) = slot_guard.state.as_ref() {
                    if old.b_sz == b_sz && prev_len > 0 {
                        let old_bps = old.cap / ratio;
                        let copy_bps = old_bps.min(blocks_per_seq);
                        let copy_toks = old.cap.min(cap);
                        for b in 0..b_sz {
                            if copy_bps > 0 {
                                let old_slice = old.block_keys.narrow(0, b * old_bps, copy_bps)?;
                                new_bk.slice_set(&old_slice, 0, b * blocks_per_seq)?;
                            }
                            if let (Some(dst_raw), Some(src_raw)) = (&new_raw, &old.aux_raw) {
                                if copy_toks > 0 {
                                    let r_slice = src_raw.narrow(0, b * old.cap, copy_toks)?;
                                    dst_raw.slice_set(&r_slice, 0, b * cap)?;
                                }
                            }
                        }
                        preserved_tail = old.aux_tail.clone();
                        preserved_valid_len = old.valid_len;
                    }
                }
            }
            let tables_vec: Vec<u32> = (0..b_sz as u32).collect();
            let block_tables = Tensor::from_vec(tables_vec, (b_sz, 1), device)?;
            slot_guard.state = Some(UnpagedQsaState {
                b_sz,
                cap,
                valid_len: preserved_valid_len,
                aux_raw: new_raw,
                aux_tail: preserved_tail,
                block_keys: new_bk,
                block_tables,
                kv_on_host: want_host,
                verify_stash: None,
            });
        }
        let pending_restore = slot_guard.pending_restore.take();
        let state = slot_guard.state.as_mut().unwrap();

        // Apply CPU-offloaded QSA snapshot from PrefixCacheManagerV2 hit (works across GPU<->Host
        // transitions and independent client switches without zeroing `block_keys`).
        if let Some(snap) = pending_restore {
            if b_sz != 1 || prev_len > snap.valid_len {
                candle_core::bail!(
                    "QSA unpaged prefix restore mismatch: b_sz={b_sz}, prev_len={prev_len}, snap_valid_len={}",
                    snap.valid_len
                );
            }
            let valid_blocks = prev_len / ratio;
            let tail_len = prev_len % ratio;
            if prev_len < snap.valid_len && tail_len > 0 {
                candle_core::bail!(
                    "QSA unpaged prefix restore cannot slice incomplete tail: prev_len={prev_len}, snap_valid_len={}",
                    snap.valid_len
                );
            }
            if valid_blocks > 0 {
                if valid_blocks > blocks_per_seq {
                    candle_core::bail!(
                        "QSA unpaged prefix restore exceeds block_keys capacity: valid_blocks={valid_blocks}, blocks_per_seq={blocks_per_seq}"
                    );
                }
                let bk_src = if valid_blocks == snap.block_keys.dim(0)? {
                    snap.block_keys.clone()
                } else {
                    snap.block_keys.narrow(0, 0, valid_blocks)?
                };
                let bk_dev = bk_src.to_device(device)?.to_dtype(dtype)?;
                state.block_keys.slice_set(&bk_dev, 0, 0)?;
            }
            if tail_len > 0 {
                let Some(t_cpu) = &snap.tail_aux else {
                    candle_core::bail!(
                        "QSA unpaged prefix restore missing tail_aux for prev_len={prev_len} (tail_len={tail_len})"
                    );
                };
                let t_dev = t_cpu.to_device(device)?.to_dtype(dtype)?.contiguous()?;
                if want_host {
                    state.aux_tail = Some(t_dev);
                } else if let Some(aux_raw) = state.aux_raw.as_ref() {
                    let t_2d = t_dev.reshape((tail_len, aux_width))?;
                    aux_raw.slice_set(&t_2d, 0, valid_blocks * ratio)?;
                }
            } else {
                state.aux_tail = None;
            }
            state.valid_len = prev_len;
        }

        // Helper to snapshot `block_keys[start_block..end_block]` before speculative verify mutation.
        let save_verify_blocks = |bk: &Tensor| -> Result<(usize, usize, Option<Tensor>)> {
            let start_block = prev_len / ratio;
            let end_block = new_kv_len / ratio;
            let count = end_block.saturating_sub(start_block);
            if count == 0 {
                return Ok((start_block, 0, None));
            }
            let mut per_b = Vec::with_capacity(b_sz);
            for b in 0..b_sz {
                let slice = bk
                    .narrow(0, b * blocks_per_seq + start_block, count)?
                    .copy()?
                    .unsqueeze(0)?;
                per_b.push(slice);
            }
            Ok((start_block, count, Some(Tensor::cat(&per_b, 0)?.contiguous()?)))
        };

        let paged = kernels::PagedView {
            block_tables: &state.block_tables,
            kv_lens: kv_lens_dev,
            block_size: cap,
        };
        let shape = kernels::QsaShape {
            ratio,
            topk: self.qsa.block_topk(),
            half_rot,
            n_index_heads: self.qsa.n_heads,
        };

        if !want_host {
            if step.save_verify_stash && seq_len > 1 {
                let (saved_block_start, saved_block_count, saved_block_keys) =
                    save_verify_blocks(&state.block_keys)?;
                state.verify_stash = Some(QsaVerifyRollbackStash {
                    prev_len,
                    b_sz,
                    blocks_per_seq,
                    was_host: false,
                    saved_aux_tail: state.aux_tail.clone(),
                    saved_block_start,
                    saved_block_count,
                    saved_block_keys,
                    step_aux: None,
                });
            } else {
                state.verify_stash = None;
            }

            // Fast GPU-resident path: write aux & finalize completed blocks via native CUDA kernels.
            let owned_slot_mapping;
            let slot_mapping_dev: &Tensor =
                if let (1, 1, Some(shared)) = (b_sz, seq_len, step.slot_mapping_1d) {
                    shared
                } else {
                    let mut slot_mapping = vec![-1i64; n_tokens];
                    for b in 0..b_sz {
                        for s in 0..seq_len {
                            let t = b * seq_len + s;
                            if let Some(pos) = step.positions[t] {
                                slot_mapping[t] = (b * cap + pos) as i64;
                            }
                        }
                    }
                    owned_slot_mapping = Tensor::from_vec(slot_mapping, n_tokens, device)?;
                    &owned_slot_mapping
                };
            let aux_raw = state.aux_raw.as_ref().unwrap();
            let owned_cos_sin;
            let (aux_cos, aux_sin): (&Tensor, &Tensor) = if let Some(cs) = step.cos_sin_aux {
                cs
            } else {
                owned_cos_sin = (
                    cos_sin.0.to_dtype(dtype)?.reshape((n_tokens, half_rot))?,
                    cos_sin.1.to_dtype(dtype)?.reshape((n_tokens, half_rot))?,
                );
                (&owned_cos_sin.0, &owned_cos_sin.1)
            };
            kernels::qsa_aux_write(
                &raw_key.reshape((n_tokens, self.qsa.head_dim))?,
                aux_cos,
                aux_sin,
                slot_mapping_dev,
                aux_raw,
            )?;
            // On 1-token decode, `q4_qsa_finalize_kernel` early-returns whenever `(pos + 1) % ratio != 0`;
            // skip launching it on the 3 out of 4 tokens that do not complete a compressed block.
            let need_finalize = if b_sz == 1 && seq_len == 1 {
                step.positions
                    .first()
                    .and_then(|p| *p)
                    .is_none_or(|p| (p + 1).is_multiple_of(ratio))
            } else {
                true
            };
            if need_finalize {
                kernels::qsa_finalize(kernels::QsaFinalizeArgs {
                    aux: aux_raw,
                    block_keys: &state.block_keys,
                    layout,
                    paged: &paged,
                    norm_weight: &self.index_k_norm_f32,
                    shape: &shape,
                    eps: self.eps,
                })?;
            }
            state.valid_len = new_kv_len;

            // Dense prefill (seq_len > 1, kv_len <= 2051): use fast cuBLAS SDPA directly on live K/V.
            if matches!(step.mode, QsaMode::Dense) && seq_len > 1 {
                let keys_live = k_sc.current_data()?.unwrap();
                let vals_live = v_sc.current_data()?.unwrap();
                let y = Sdpa.run_attention(
                    q,
                    &keys_live,
                    &vals_live,
                    attention_mask,
                    Some(flash_params),
                    &self.sdpa_params,
                )?;
                return y.transpose(1, 2)?.reshape((b_sz, seq_len, ()));
            }

            // Decode (all lengths) & Sparse prefill (> 2051): native GPU QSA select + attention!
            let selection = if let QsaMode::Sparse { max_blocks } = step.mode {
                let index_q_rot = if index_q_rotated {
                    index_q.reshape((n_tokens, self.qsa.n_heads, self.qsa.head_dim))?
                } else {
                    self.index_query(index_q, cos_sin)?.reshape((
                        n_tokens,
                        self.qsa.n_heads,
                        self.qsa.head_dim,
                    ))?
                };
                Some(kernels::qsa_select(
                    &index_q_rot,
                    &state.block_keys,
                    layout,
                    &paged,
                    &shape,
                    max_blocks,
                )?)
            } else {
                None
            };

            let k_all = k_sc.all_data().unwrap();
            let v_all = v_sc.all_data().unwrap();
            let q_tokens = if seq_len == 1 && q.is_contiguous() {
                q.reshape((n_tokens, self.num_heads, self.head_dim))?
            } else {
                q.transpose(1, 2)?.contiguous()?.reshape((
                    n_tokens,
                    self.num_heads,
                    self.head_dim,
                ))?
            };
            let max_kv_len = step
                .positions
                .iter()
                .filter_map(|&p| p.map(|x| x + 1))
                .max()
                .map_or(new_kv_len, |m| m.max(new_kv_len));
            let y = kernels::qsa_attention_with_max_kv_len(
                kernels::QsaAttentionArgs {
                    q: &q_tokens,
                    key_cache: k_all,
                    value_cache: v_all,
                    layout,
                    paged: &paged,
                    selection: selection
                        .as_ref()
                        .map(|(selected, counts)| (selected, counts)),
                    shape: &shape,
                    n_kv_heads: self.num_kv_heads,
                    scale: self.sdpa_params.softmax_scale,
                    out_buf: step.out_scratch,
                },
                Some(max_kv_len),
            )?;
            return y.reshape((b_sz, seq_len, ()));
        }

        // ---- Host-KV 128K-256K path: rolling tail block_keys + GPU qsa_select + sparse gather ----
        let step_aux = Tensor::cat(
            &[
                raw_key.to_dtype(dtype)?.contiguous()?,
                cos_sin.0.to_dtype(dtype)?.contiguous()?,
                cos_sin.1.to_dtype(dtype)?.contiguous()?,
            ],
            D::Minus1,
        )?;
        if step.save_verify_stash && seq_len > 1 {
            let (saved_block_start, saved_block_count, saved_block_keys) =
                save_verify_blocks(&state.block_keys)?;
            state.verify_stash = Some(QsaVerifyRollbackStash {
                prev_len,
                b_sz,
                blocks_per_seq,
                was_host: true,
                saved_aux_tail: state.aux_tail.clone(),
                saved_block_start,
                saved_block_count,
                saved_block_keys,
                step_aux: Some(step_aux.clone()),
            });
        } else {
            state.verify_stash = None;
        }
        let prev_tail_len = prev_len % ratio;
        let combined = match state.aux_tail.as_ref() {
            Some(tail) if prev_tail_len > 0 => {
                if tail.dim(1)? != prev_tail_len {
                    candle_core::bail!(
                        "QSA Host-KV aux_tail length mismatch: got {}, expected {prev_tail_len} at prev_len={prev_len}",
                        tail.dim(1)?
                    );
                }
                Tensor::cat(&[tail, &step_aux], 1)?.contiguous()?
            }
            None if prev_tail_len > 0 => {
                candle_core::bail!(
                    "QSA Host-KV missing aux_tail for misaligned prev_len={prev_len} (tail_len={prev_tail_len})"
                );
            }
            _ => step_aux,
        };
        let comb_len = combined.dim(1)?;
        let n_complete = comb_len / ratio;
        let start_block = prev_len / ratio;
        if n_complete > 0 {
            let complete = combined.narrow(1, 0, n_complete * ratio)?;
            let new_bk =
                self.compute_block_keys_from_aux(&complete, b_sz, n_complete, aux_width, dtype)?;
            for b in 0..b_sz {
                let row = new_bk.i(b)?.contiguous()?;
                state
                    .block_keys
                    .slice_set(&row, 0, b * blocks_per_seq + start_block)?;
            }
        }
        let new_tail_len = comb_len % ratio;
        state.aux_tail = if new_tail_len > 0 {
            Some(
                combined
                    .narrow(1, n_complete * ratio, new_tail_len)?
                    .contiguous()?,
            )
        } else {
            None
        };
        state.valid_len = new_kv_len;

        // Run GPU qsa_select against GPU-resident block_keys (~80-160 MiB for 128K-256K).
        let selection = if let QsaMode::Sparse { max_blocks } = step.mode {
            let index_q_rot = if index_q_rotated {
                index_q.reshape((n_tokens, self.qsa.n_heads, self.qsa.head_dim))?
            } else {
                self.index_query(index_q, cos_sin)?.reshape((
                    n_tokens,
                    self.qsa.n_heads,
                    self.qsa.head_dim,
                ))?
            };
            Some(kernels::qsa_select(
                &index_q_rot,
                &state.block_keys,
                layout,
                &paged,
                &shape,
                max_blocks,
            )?)
        } else {
            None
        };

        // Collect unique referenced 4-token blocks from Host RAM into compact GPU `[U, kv_heads, 4, head_dim]`.
        let max_logical_blocks = new_kv_len.div_ceil(ratio).max(1);
        let mut referenced = vec![false; b_sz * max_logical_blocks];
        if let Some((sel_dev, cnt_dev)) = &selection {
            let sel_host = sel_dev.flatten_all()?.to_vec1::<i32>()?;
            let cnt_host = cnt_dev.flatten_all()?.to_vec1::<i32>()?;
            let topk_blocks = self.qsa.block_topk();
            for b in 0..b_sz {
                for s in 0..seq_len {
                    let t = b * seq_len + s;
                    let Some(pos) = step.positions[t] else {
                        continue;
                    };
                    let n_sel = (cnt_host[t].max(0) as usize).min(topk_blocks);
                    for j in 0..n_sel {
                        let blk = sel_host[t * topk_blocks + j] as usize;
                        if blk < max_logical_blocks {
                            referenced[b * max_logical_blocks + blk] = true;
                        }
                    }
                    // Include the incomplete tail block containing `pos`.
                    let tail_blk = pos / ratio;
                    if tail_blk < max_logical_blocks {
                        referenced[b * max_logical_blocks + tail_blk] = true;
                    }
                }
            }
        } else {
            referenced.fill(true);
        }

        let mut compact_tables = vec![0u32; b_sz * max_logical_blocks];
        let mut gather_list: Vec<(usize, usize)> = Vec::new();
        for b in 0..b_sz {
            for lb in 0..max_logical_blocks {
                let idx = b * max_logical_blocks + lb;
                if referenced[idx] {
                    compact_tables[idx] = gather_list.len() as u32;
                    gather_list.push((b, lb));
                }
            }
        }
        if gather_list.is_empty() {
            gather_list.push((0, 0));
        }

        let k_cpu_all = k_sc.all_data().unwrap();
        let v_cpu_all = v_sc.all_data().unwrap();
        let (k_compact, v_compact) = gather_host_kv_blocks_to_gpu(
            k_cpu_all,
            v_cpu_all,
            &gather_list,
            self.num_kv_heads,
            cap,
            new_kv_len,
            ratio,
            self.head_dim,
            device,
        )?;
        let compact_tables_dev =
            Tensor::from_vec(compact_tables, (b_sz, max_logical_blocks), device)?;
        let compact_paged = kernels::PagedView {
            block_tables: &compact_tables_dev,
            kv_lens: kv_lens_dev,
            block_size: ratio,
        };
        let q_tokens = if seq_len == 1 && q.is_contiguous() {
            q.reshape((n_tokens, self.num_heads, self.head_dim))?
        } else {
            q.transpose(1, 2)?.contiguous()?.reshape((
                n_tokens,
                self.num_heads,
                self.head_dim,
            ))?
        };
        let max_kv_len = step
            .positions
            .iter()
            .filter_map(|&p| p.map(|x| x + 1))
            .max()
            .map_or(new_kv_len, |m| m.max(new_kv_len));
        let y = kernels::qsa_attention_with_max_kv_len(
            kernels::QsaAttentionArgs {
                q: &q_tokens,
                key_cache: &k_compact,
                value_cache: &v_compact,
                layout,
                paged: &compact_paged,
                selection: selection
                    .as_ref()
                    .map(|(selected, counts)| (selected, counts)),
                shape: &shape,
                n_kv_heads: self.num_kv_heads,
                scale: self.sdpa_params.softmax_scale,
                out_buf: step.out_scratch,
            },
            Some(max_kv_len),
        )?;
        y.reshape((b_sz, seq_len, ()))
    }

    /// Additive `[b, 1, s, kv]` mask admitting each query's selected blocks and incomplete tail.
    fn selection_mask(
        &self,
        index_q: &Tensor,
        aux: &Tensor,
        step: &QsaStep<'_>,
        b_sz: usize,
        seq_len: usize,
        dtype: DType,
    ) -> Result<Tensor> {
        let ratio = self.qsa.compress_ratio;
        let topk = self.qsa.block_topk();
        let half_rot = self.rotary_emb_half_dim();
        let kv_len = aux.dim(1)?;
        let n_blocks = kv_len / ratio;
        let d = self.qsa.head_dim;
        let block_starts = aux.narrow(1, 0, n_blocks * ratio)?;
        let pooled = block_starts
            .narrow(D::Minus1, 0, d)?
            .contiguous()?
            .reshape((b_sz, n_blocks, ratio, d))?
            .to_dtype(DType::F32)?
            .mean(2)?
            .to_dtype(aux.dtype())?;
        let starts = block_starts
            .reshape((b_sz, n_blocks, ratio, aux.dim(D::Minus1)?))?
            .i((.., .., 0, ..))?;
        let cos = starts.narrow(D::Minus1, d, half_rot)?.contiguous()?;
        let sin = starts
            .narrow(D::Minus1, d + half_rot, half_rot)?
            .contiguous()?;
        let block_keys = rms_norm_partial_rotary_neox(
            &pooled.unsqueeze(2)?,
            self.index_k_norm.weight(),
            &cos,
            &sin,
            self.eps as f32,
        )?
        .squeeze(2)?;
        // [b, s, heads, d] x [b, blocks, d] -> [b, s, heads, blocks]
        let scores = index_q
            .to_dtype(DType::F32)?
            .reshape((b_sz, seq_len * self.qsa.n_heads, d))?
            .matmul(&block_keys.to_dtype(DType::F32)?.transpose(1, 2)?)?
            .relu()?
            .reshape((b_sz, seq_len, self.qsa.n_heads, n_blocks))?
            .sum(2)?;
        let scores = (scores / (d as f64).sqrt())?
            .to_device(&Device::Cpu)?
            .to_vec3::<f32>()?;
        let mut mask = vec![f32::NEG_INFINITY; b_sz * seq_len * kv_len];
        for b in 0..b_sz {
            for i in 0..seq_len {
                let Some(pos) = step.positions[b * seq_len + i] else {
                    continue;
                };
                let row = &mut mask[(b * seq_len + i) * kv_len..(b * seq_len + i + 1) * kv_len];
                let nb = (pos + 1) / ratio;
                let mut blocks = (0..nb).collect::<Vec<_>>();
                if nb > topk {
                    let s = &scores[b][i];
                    blocks.select_nth_unstable_by(topk, |x, y| s[*y].total_cmp(&s[*x]));
                    blocks.truncate(topk);
                }
                for block in blocks {
                    row[block * ratio..(block + 1) * ratio].fill(0.0);
                }
                row[nb * ratio..=pos].fill(0.0);
            }
        }
        Tensor::from_vec(mask, (b_sz, 1, seq_len, kv_len), index_q.device())?.to_dtype(dtype)
    }
}

struct PagedQsaInputs<'a> {
    paged_attn: &'a PagedAttention,
    q: &'a Tensor,
    k: &'a Tensor,
    v: &'a Tensor,
    index_q: &'a Tensor,
    index_q_rotated: bool,
    raw_key: &'a Tensor,
    cos_sin: &'a (Tensor, Tensor),
    attention_mask: &'a AttentionMask,
    key_cache: Tensor,
    value_cache: Tensor,
    metadata: &'a PagedAttentionInputMetadata,
    flash_params: &'a FlashParams,
    step: &'a QsaStep<'a>,
}

struct UnpagedQsaInputs<'a> {
    q: &'a Tensor,
    k: &'a Tensor,
    v: &'a Tensor,
    index_q: &'a Tensor,
    index_q_rotated: bool,
    raw_key: &'a Tensor,
    cos_sin: &'a (Tensor, Tensor),
    attention_mask: &'a AttentionMask,
    kv_cache: &'a mut KvCache,
    flash_params: &'a FlashParams,
    step: &'a QsaStep<'a>,
}

#[cfg(feature = "cuda")]
fn per_sequence_block_tables(block_tables: &Tensor, n_seqs: usize) -> Result<Tensor> {
    let (rows, width) = block_tables.dims2()?;
    if rows == n_seqs {
        return Ok(block_tables.clone());
    }
    if n_seqs == 0 || !rows.is_multiple_of(n_seqs) {
        candle_core::bail!("QSA block tables have {rows} rows for {n_seqs} sequences");
    }
    block_tables
        .reshape((n_seqs, rows / n_seqs, width))?
        .i((.., 0, ..))?
        .contiguous()
}

#[cfg(feature = "cuda")]
fn last_row_per_sequence(lens: &Tensor, n_seqs: usize) -> Result<Tensor> {
    let rows = lens.dim(0)?;
    if rows == n_seqs {
        return Ok(lens.clone());
    }
    if n_seqs == 0 || !rows.is_multiple_of(n_seqs) {
        candle_core::bail!("QSA context lengths have {rows} rows for {n_seqs} sequences");
    }
    let q_len = rows / n_seqs;
    lens.reshape((n_seqs, q_len))?
        .i((.., q_len - 1))?
        .contiguous()
}

#[cfg(feature = "cuda")]
std::thread_local! {
    static HOST_KV_GATHER_BF16_SCRATCH: std::cell::RefCell<Vec<half::bf16>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static HOST_KV_GATHER_F16_SCRATCH: std::cell::RefCell<Vec<half::f16>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn gather_host_kv_blocks_to_gpu(
    k_cpu: &Tensor,
    v_cpu: &Tensor,
    gather_list: &[(usize, usize)],
    n_kv_heads: usize,
    cap: usize,
    kv_len: usize,
    ratio: usize,
    head_dim: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    use candle_core::{CpuStorage, Storage};

    let u_total = gather_list.len();
    let total_elems = u_total * n_kv_heads * ratio * head_dim;

    let copy_typed = |src_tensor: &Tensor| -> Result<Tensor> {
        let (storage, layout) = src_tensor.storage_and_layout();
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            candle_core::bail!("Host-KV backing tensor must be contiguous with zero offset");
        }
        let Storage::Cpu(cpu_storage) = &*storage else {
            candle_core::bail!("Expected CPU storage for Host-KV QSA gather");
        };
        match cpu_storage {
            CpuStorage::BF16(src) => HOST_KV_GATHER_BF16_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                if scratch.len() < total_elems {
                    scratch.resize(total_elems, half::bf16::ZERO);
                }
                let dst = &mut scratch[..total_elems];
                for (phys, &(seq, lb)) in gather_list.iter().enumerate() {
                    let t0 = lb * ratio;
                    let valid = kv_len.saturating_sub(t0).min(ratio);
                    let copy_len = valid * head_dim;
                    let full_len = ratio * head_dim;
                    for g in 0..n_kv_heads {
                        let dst_off = ((phys * n_kv_heads + g) * ratio) * head_dim;
                        if copy_len > 0 {
                            let src_off = ((seq * n_kv_heads + g) * cap + t0) * head_dim;
                            dst[dst_off..dst_off + copy_len]
                                .copy_from_slice(&src[src_off..src_off + copy_len]);
                        }
                        if copy_len < full_len {
                            dst[dst_off + copy_len..dst_off + full_len].fill(half::bf16::ZERO);
                        }
                    }
                }
                Tensor::from_slice(dst, (u_total, n_kv_heads, ratio, head_dim), device)
            }),
            CpuStorage::F16(src) => HOST_KV_GATHER_F16_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                if scratch.len() < total_elems {
                    scratch.resize(total_elems, half::f16::ZERO);
                }
                let dst = &mut scratch[..total_elems];
                for (phys, &(seq, lb)) in gather_list.iter().enumerate() {
                    let t0 = lb * ratio;
                    let valid = kv_len.saturating_sub(t0).min(ratio);
                    let copy_len = valid * head_dim;
                    let full_len = ratio * head_dim;
                    for g in 0..n_kv_heads {
                        let dst_off = ((phys * n_kv_heads + g) * ratio) * head_dim;
                        if copy_len > 0 {
                            let src_off = ((seq * n_kv_heads + g) * cap + t0) * head_dim;
                            dst[dst_off..dst_off + copy_len]
                                .copy_from_slice(&src[src_off..src_off + copy_len]);
                        }
                        if copy_len < full_len {
                            dst[dst_off + copy_len..dst_off + full_len].fill(half::f16::ZERO);
                        }
                    }
                }
                Tensor::from_slice(dst, (u_total, n_kv_heads, ratio, head_dim), device)
            }),
            _ => candle_core::bail!(
                "Host-KV QSA gather requires BF16/F16, got {:?}",
                src_tensor.dtype()
            ),
        }
    };

    let k_compact = copy_typed(k_cpu)?;
    let v_compact = copy_typed(v_cpu)?;
    Ok((k_compact, v_compact))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_is_dense_until_the_budget_is_exceeded() {
        let qsa = QsaConfig {
            n_heads: 4,
            head_dim: 128,
            budget: 2048,
            compress_ratio: 4,
        };
        assert_eq!(QsaMode::for_max_kv_len(&qsa, 2051), QsaMode::Dense);
        assert_eq!(
            QsaMode::for_max_kv_len(&qsa, 2052),
            QsaMode::Sparse { max_blocks: 513 }
        );
        let decode = QsaMode::Sparse { max_blocks: 65536 };
        assert_eq!(decode.with_table_capacity(&qsa, 2048), QsaMode::Dense);
        assert_eq!(decode.with_table_capacity(&qsa, 2051), QsaMode::Dense);
        assert_eq!(
            decode.with_table_capacity(&qsa, 2080),
            QsaMode::Sparse { max_blocks: 520 }
        );
        assert_eq!(
            QsaMode::Dense.with_table_capacity(&qsa, 16384),
            QsaMode::Dense
        );
    }
}
