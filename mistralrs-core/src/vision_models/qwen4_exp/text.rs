#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Linear;
use mistralrs_quant::{
    embedding::{EmbeddingSource, ManagedEmbedding},
    DirectNvmeReader, ExpertBacking, GgufEmbedding, GgufEndian, LayerExpertSource, MoeEngineConfig,
    MoeTieredEngine, QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder,
};

use super::{
    config::{LayerType, QsaConfig, TextConfig},
    mtp::Qwen4ExpMtpHead,
    ple::{PleBatch, PleLayer, PleStash, PleState},
    qsa::{QsaAttention, QsaMode, QsaProjected, QsaStep},
};
#[cfg(feature = "cuda")]
use super::qsa::QsaLayerUnpagedSnapshot;

#[cfg(feature = "cuda")]
struct Qwen4ExpUnpagedAuxSnapshot {
    layers: Vec<(usize, QsaLayerUnpagedSnapshot)>,
    mtp: Option<super::mtp::MtpContiguousSnapshot>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChunkLogits {
    /// Standard path: slice via `ctx.logits(&xn)` and run `lm_head`.
    FromContext,
    /// Intermediate non-paged prefill chunk: skip final norm and `lm_head`.
    Skip,
    /// Final non-paged prefill chunk: slice only this chunk's last token (`seq_len - 1`).
    LastTokenOnly,
}
use crate::{
    attention::AttentionMask,
    device_map::{DeviceMappedMask, DeviceMapper},
    gdn::{
        GatedDeltaNet, GdnConfig, GdnGateActivation, GdnInputProjectionKind, GdnLayerCache,
        GdnSpeculativeStash, GdnVHeadLayout,
    },
    kv_cache::{
        HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
        RecurrentStateSpec,
    },
    layers::{self, GatedResidual, Qwen3VLRotaryEmbedding},
    moe::{MoEExperts, MoEExpertsConfig},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    pipeline::{
        EitherCache, IsqModel, ModelForwardContext, NormalLoadingMetadata, RecurrentBatchKind,
    },
    speculative::{
        gdn_transitions::GdnTransitionLayers,
        hybrid_state::{
            refresh_gdn_stash_slots, replay_gdn_prefixes, should_stash_gdn_replay,
            GdnLayerRollback, GdnLayerStash, GdnReplayStash, SpecCapture, SpecGraphState,
        },
        SpeculativeCommitRow,
    },
    utils::{progress::NiceProgressBar, unvarbuilder::UnVarBuilder},
    vision_models::qwen3_5::packed_gdn::{forward_packed_gdn, packed_gdn_layout},
};

impl GdnConfig for TextConfig {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn rms_norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }
    fn linear_conv_kernel_dim(&self) -> usize {
        self.linear_conv_kernel_dim
    }
    fn linear_key_head_dim(&self) -> usize {
        self.linear_key_head_dim
    }
    fn linear_value_head_dim(&self) -> usize {
        self.linear_value_head_dim
    }
    fn linear_num_key_heads(&self) -> usize {
        self.linear_num_key_heads
    }
    fn linear_num_value_heads(&self) -> usize {
        self.linear_num_value_heads
    }
    fn quantization_config(&self) -> &Option<QuantizedConfig> {
        &self.quantization_config
    }
    fn v_head_layout(&self) -> GdnVHeadLayout {
        self.gdn_v_head_layout
    }
    fn output_gate_activation(&self) -> GdnGateActivation {
        self.output_gate_activation()
            .expect("output gate activation is validated at load")
    }
}

pub(super) struct SparseMoeDevices {
    pub layer: Device,
    pub experts: Device,
}

pub(super) struct SparseMoeBlock {
    gate: Linear,
    experts: Option<MoEExperts>,
    tiered: Option<(Arc<MoeTieredEngine>, usize)>,
    mtp_q8: Option<Arc<mistralrs_quant::MtpQ8MoeEngine>>,
    expert_device: Device,
    shared_expert: layers::Mlp,
    shared_expert_gate: Linear,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
}

impl SparseMoeBlock {
    pub(super) fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        devices: SparseMoeDevices,
        loading_isq: bool,
        comm: &Arc<mistralrs_quant::Comm>,
    ) -> Result<Self> {
        Self::new_inner(cfg, vb, devices, loading_isq, comm, None, None)
    }

    pub(super) fn new_with_tiered(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        devices: SparseMoeDevices,
        loading_isq: bool,
        comm: &Arc<mistralrs_quant::Comm>,
        tiered: Option<(Arc<MoeTieredEngine>, usize)>,
    ) -> Result<Self> {
        Self::new_inner(cfg, vb, devices, loading_isq, comm, tiered, None)
    }

    pub(super) fn new_with_mtp_q8(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        devices: SparseMoeDevices,
        loading_isq: bool,
        comm: &Arc<mistralrs_quant::Comm>,
        mtp_q8: Arc<mistralrs_quant::MtpQ8MoeEngine>,
    ) -> Result<Self> {
        Self::new_inner(cfg, vb, devices, loading_isq, comm, None, Some(mtp_q8))
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        devices: SparseMoeDevices,
        loading_isq: bool,
        comm: &Arc<mistralrs_quant::Comm>,
        tiered: Option<(Arc<MoeTieredEngine>, usize)>,
        mtp_q8: Option<Arc<mistralrs_quant::MtpQ8MoeEngine>>,
    ) -> Result<Self> {
        let gate = layers::linear_no_bias(
            cfg.hidden_size,
            cfg.num_experts,
            vb.pp("gate").set_device(devices.layer.clone()),
        )?;
        let experts = if tiered.is_some() || mtp_q8.is_some() {
            None
        } else {
            Some(MoEExperts::new(
                &MoEExpertsConfig {
                    num_experts: cfg.num_experts,
                    num_experts_per_tok: cfg.num_experts_per_tok,
                    hidden_size: cfg.hidden_size,
                    moe_intermediate_size: cfg.moe_intermediate_size,
                    expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
                },
                vb.clone(),
                devices.experts.clone(),
                comm,
                loading_isq,
                &cfg.quantization_config,
                cfg.hidden_act,
            )?)
        };
        let shared_expert = layers::Mlp::new(
            vb.pp("shared_expert"),
            cfg.hidden_size,
            cfg.shared_expert_intermediate_size,
            &cfg.quantization_config,
            cfg.hidden_act,
            comm,
        )?;
        let shared_expert_gate = Linear::new(
            vb.pp("shared_expert_gate")
                .get((1, cfg.hidden_size), "weight")?
                .to_device(&devices.layer)?,
            None,
        );
        Ok(Self {
            gate,
            experts,
            tiered,
            mtp_q8,
            expert_device: devices.experts,
            shared_expert,
            shared_expert_gate,
            num_experts_per_tok: cfg.num_experts_per_tok,
            norm_topk_prob: cfg.norm_topk_prob,
        })
    }

    pub(super) fn add_residual_tensors(&self, uvb: &UnVarBuilder) {
        uvb.pp("gate")
            .add_tensor("weight", self.gate.weight().clone());
        uvb.pp("shared_expert_gate")
            .add_tensor("weight", self.shared_expert_gate.weight().clone());
    }

    pub(super) fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b_size, seq_len, hidden_dim) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden_dim))?;
        let router_logits = crate::layers::router_linear(&self.gate, &xs_flat)?;
        let topk = crate::ops::moe_router_topk(
            &router_logits,
            crate::ops::MoeRouterTopKConfig {
                top_k: self.num_experts_per_tok,
                score_function: crate::ops::MoeRouterScoreFunction::Softmax,
                selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                renormalize: self.norm_topk_prob,
                norm_min: 0.0,
                output_scale: 1.0,
                logit_clip: None,
            },
            None,
            None,
        )?;
        if let Some((engine, layer_idx)) = &self.tiered {
            #[cfg(feature = "cuda")]
            if xs.device().is_cuda() {
                let (y, (shared_out, shared_gate)) = engine.forward_overlapped_cuda(
                    *layer_idx,
                    &xs_flat,
                    &topk.indices,
                    &topk.values,
                    || {
                        let shared_gate =
                            crate::layers::router_linear(&self.shared_expert_gate, &xs_flat)?
                                .reshape((b_size, seq_len, 1))?;
                        let shared_out = self.shared_expert.forward(xs)?;
                        Ok((shared_out, shared_gate))
                    },
                )?;
                let y = y.reshape((b_size, seq_len, hidden_dim))?;
                return crate::layers::sigmoid_gated_add(&y, &shared_out, &shared_gate);
            }

            let batch_flat = b_size * seq_len;
            let x_host = xs_flat.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
            let ids_host = topk
                .indices
                .to_dtype(DType::U32)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            let w_host = topk
                .values
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut out_host = vec![0.0f32; batch_flat * hidden_dim];
            engine.forward_cpu_only(
                *layer_idx,
                &x_host,
                &ids_host,
                &w_host,
                batch_flat,
                self.num_experts_per_tok,
                &mut out_host,
            )?;
            let y = Tensor::from_vec(out_host, (b_size, seq_len, hidden_dim), xs.device())?
                .to_dtype(xs.dtype())?;
            let shared_gate = crate::layers::router_linear(&self.shared_expert_gate, &xs_flat)?
                .reshape((b_size, seq_len, 1))?;
            let shared_out = self.shared_expert.forward(xs)?;
            return crate::layers::sigmoid_gated_add(&y, &shared_out, &shared_gate);
        }

        if let Some(mtp_q8) = &self.mtp_q8 {
            let batch_flat = b_size * seq_len;
            #[cfg(feature = "cuda")]
            if xs.device().is_cuda() {
                if let Some((y_flat, (shared_out, shared_gate))) = mtp_q8.forward_cuda_overlapped(
                    &xs_flat,
                    &topk.indices,
                    &topk.values,
                    batch_flat,
                    self.num_experts_per_tok,
                    || {
                        let shared_gate =
                            crate::layers::router_linear(&self.shared_expert_gate, &xs_flat)?
                                .reshape((b_size, seq_len, 1))?;
                        let shared_out = self.shared_expert.forward(xs)?;
                        Ok((shared_out, shared_gate))
                    },
                )? {
                    let y = y_flat.reshape((b_size, seq_len, hidden_dim))?;
                    return crate::layers::sigmoid_gated_add(&y, &shared_out, &shared_gate);
                }
            }
            // Fallback for batch > MAX_VERIFY_BATCH (e.g. prompt prefill) or CPU.
            let shared_gate = crate::layers::router_linear(&self.shared_expert_gate, &xs_flat)?
                .reshape((b_size, seq_len, 1))?;
            let shared_out = self.shared_expert.forward(xs)?;
            let x_host = xs_flat
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let ids_host = if topk.indices.dtype() == DType::U32 {
                topk.indices.flatten_all()?.to_vec1::<u32>()?
            } else {
                topk.indices
                    .to_dtype(DType::U32)?
                    .flatten_all()?
                    .to_vec1::<u32>()?
            };
            let w_host = if topk.values.dtype() == DType::F32 {
                topk.values.flatten_all()?.to_vec1::<f32>()?
            } else {
                topk.values
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
            };
            let mut out_host = vec![0.0f32; batch_flat * hidden_dim];
            mtp_q8.forward_host(
                &x_host,
                &ids_host,
                &w_host,
                batch_flat,
                self.num_experts_per_tok,
                &mut out_host,
            );
            let y = Tensor::from_vec(out_host, (b_size, seq_len, hidden_dim), xs.device())?
                .to_dtype(xs.dtype())?;
            return crate::layers::sigmoid_gated_add(&y, &shared_out, &shared_gate);
        }

        let hybrid_cpu = self.expert_device.is_cpu() && !xs.device().is_cpu();
        let expert_xs = xs.to_device(&self.expert_device)?;
        let expert_weights = topk.values.to_device(&self.expert_device)?;
        let expert_ids = topk.indices.to_device(&self.expert_device)?;
        let (expert_xs, expert_weights) = if hybrid_cpu {
            (
                expert_xs.to_dtype(DType::F32)?,
                expert_weights.to_dtype(DType::F32)?,
            )
        } else {
            (expert_xs, expert_weights)
        };
        let y = self
            .experts
            .as_ref()
            .expect("legacy MoEExperts present when tiered engine is inactive")
            .forward(&expert_xs, expert_weights, &expert_ids)?
            .to_device(xs.device())?;
        let y = if hybrid_cpu {
            y.to_dtype(xs.dtype())?
        } else {
            y
        }
        .reshape((b_size, seq_len, hidden_dim))?;
        let shared_gate = crate::layers::router_linear(&self.shared_expert_gate, &xs_flat)?
            .reshape((b_size, seq_len, 1))?;
        let shared_out = self.shared_expert.forward(xs)?;
        crate::layers::sigmoid_gated_add(&y, &shared_out, &shared_gate)
    }
}

fn try_build_tiered_moe(
    cfg: &TextConfig,
    vb: &ShardedVarBuilder,
    mapper: &dyn DeviceMapper,
    vb_l: &ShardedVarBuilder,
) -> Result<Option<Arc<MoeTieredEngine>>> {
    if std::env::var("MISTRALRS_DISABLE_TIERED_MOE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return Ok(None);
    }
    if cfg.hidden_act != crate::layers::Activation::Silu
        || cfg.hidden_size % 256 != 0
        || cfg.moe_intermediate_size % 256 != 0
    {
        return Ok(None);
    }
    let Some(archive) = vb.raw_gguf() else {
        return Ok(None);
    };
    if archive
        .shards()
        .iter()
        .any(|s| s.endian() != GgufEndian::Little)
    {
        return Ok(None);
    }

    let force = std::env::var("MISTRALRS_FORCE_TIERED_MOE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let any_host = (0..cfg.num_hidden_layers).any(|i| {
        let prefix = format!("{}.experts", vb_l.pp(i).pp("mlp").prefix());
        mapper.uses_host_memory_for_resource(&prefix)
    });
    if !any_host && !force {
        return Ok(None);
    }

    const Q6_K_GGUF_RAW: u32 = 14;
    let use_direct_nvme = std::env::var("MISTRALRS_DIRECT_NVME")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let mut direct_readers: Vec<Option<Arc<DirectNvmeReader>>> =
        vec![None; archive.shards().len()];
    if use_direct_nvme {
        for (idx, shard) in archive.shards().iter().enumerate() {
            match DirectNvmeReader::open(shard.path()) {
                Ok(r) => {
                    tracing::info!(
                        "Qwen4ExpTextModel: Direct Win32 NVMe IOCP reader opened for shard {idx} ({}, sector={}B)",
                        shard.path().display(),
                        r.sector_size()
                    );
                    direct_readers[idx] = Some(Arc::new(r));
                }
                Err(err) => {
                    tracing::warn!(
                        "Qwen4ExpTextModel: DirectNvmeReader::open failed for shard {idx} ({err}); falling back to mmap"
                    );
                }
            }
        }
    }

    let gate_shape = [cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size];
    let down_shape = [cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size];
    let mut layer_sources = Vec::with_capacity(cfg.num_hidden_layers);

    for i in 0..cfg.num_hidden_layers {
        let lookup = |suffix: &str, expected: &[usize; 3]| -> Option<ExpertBacking> {
            let name = format!("blk.{i}.{suffix}");
            let info = archive.tensor_info(&name).ok()?;
            if info.dtype().raw() != Q6_K_GGUF_RAW || info.shape() != expected {
                return None;
            }
            let range = info.data_range()?;
            let shard_idx = info.shard_index();
            if let Some(reader) = direct_readers.get(shard_idx).and_then(|r| r.as_ref()) {
                return Some(ExpertBacking::DirectNvme {
                    reader: Arc::clone(reader),
                    base_offset: range.start as u64,
                });
            }
            Some(ExpertBacking::Mmap {
                archive: Arc::clone(&archive),
                shard_index: shard_idx,
                base_offset: range.start,
            })
        };
        let (Some(gate), Some(up), Some(down)) = (
            lookup("ffn_gate_exps.weight", &gate_shape),
            lookup("ffn_up_exps.weight", &gate_shape),
            lookup("ffn_down_exps.weight", &down_shape),
        ) else {
            return Ok(None);
        };
        layer_sources.push(LayerExpertSource { gate, up, down });
    }

    let engine = MoeTieredEngine::new(
        MoeEngineConfig {
            num_layers: cfg.num_hidden_layers,
            num_experts: cfg.num_experts,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.moe_intermediate_size,
            topk: cfg.num_experts_per_tok,
            ram_budget_bytes: None,
            num_threads: None,
        },
        layer_sources,
    )?;
    Ok(Some(engine))
}

enum Mixer {
    Attention(QsaAttention),
    Linear(GatedDeltaNet),
}

struct DecoderLayer {
    mixer: Mixer,
    ple: Option<PleLayer>,
    attn_hc: GatedResidual,
    mlp_hc: GatedResidual,
    moe: SparseMoeBlock,
}

/// Recurrent-pool layer index that holds the PLE state (one past the decoder layers).
fn ple_state_layer(cfg: &TextConfig) -> usize {
    cfg.num_hidden_layers
}

/// Zero-overhead opt-in per-stage decode profiler (`MISTRALRS_PROFILE_TOKEN=1`).
struct TokenProfiler {
    enabled: bool,
    steps: AtomicU64,
    setup_us: AtomicU64,
    ple_us: AtomicU64,
    hc_us: AtomicU64,
    gdn_us: AtomicU64,
    qsa_us: AtomicU64,
    moe_us: AtomicU64,
    end_step_us: AtomicU64,
    lm_head_us: AtomicU64,
    outer_us: AtomicU64,
    last_exit: Mutex<Option<Instant>>,
}

impl TokenProfiler {
    fn from_env() -> Self {
        let enabled = std::env::var("MISTRALRS_PROFILE_TOKEN")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        Self {
            enabled,
            steps: AtomicU64::new(0),
            setup_us: AtomicU64::new(0),
            ple_us: AtomicU64::new(0),
            hc_us: AtomicU64::new(0),
            gdn_us: AtomicU64::new(0),
            qsa_us: AtomicU64::new(0),
            moe_us: AtomicU64::new(0),
            end_step_us: AtomicU64::new(0),
            lm_head_us: AtomicU64::new(0),
            outer_us: AtomicU64::new(0),
            last_exit: Mutex::new(None),
        }
    }

    #[inline]
    fn on_enter_decode(&self) {
        if !self.enabled {
            return;
        }
        if let Some(prev) = *self.last_exit.lock().unwrap() {
            let dt = prev.elapsed().as_micros() as u64;
            if dt < 5_000_000 {
                self.outer_us.fetch_add(dt, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn on_exit_decode(&self) {
        if !self.enabled {
            return;
        }
        *self.last_exit.lock().unwrap() = Some(Instant::now());
        let s = self.steps.fetch_add(1, Ordering::Relaxed) + 1;
        if s % 16 == 0 {
            let div = 16_000.0f64;
            let setup = self.setup_us.swap(0, Ordering::Relaxed) as f64 / div;
            let ple = self.ple_us.swap(0, Ordering::Relaxed) as f64 / div;
            let hc = self.hc_us.swap(0, Ordering::Relaxed) as f64 / div;
            let gdn = self.gdn_us.swap(0, Ordering::Relaxed) as f64 / div;
            let qsa = self.qsa_us.swap(0, Ordering::Relaxed) as f64 / div;
            let moe = self.moe_us.swap(0, Ordering::Relaxed) as f64 / div;
            let end_s = self.end_step_us.swap(0, Ordering::Relaxed) as f64 / div;
            let lm = self.lm_head_us.swap(0, Ordering::Relaxed) as f64 / div;
            let outer = self.outer_us.swap(0, Ordering::Relaxed) as f64 / div;
            let total = setup + ple + hc + gdn + qsa + moe + end_s + lm + outer;
            tracing::info!(
                "TokenProf step={s} | total={total:.2}ms ({:.1} T/s) | setup={setup:.2} ple={ple:.2} hc={hc:.2} gdn={gdn:.2} qsa={qsa:.2} moe={moe:.2} end={end_s:.2} lm={lm:.2} outer={outer:.2}",
                if total > 0.0 { 1000.0 / total } else { 0.0 }
            );
        }
    }
}

#[cfg(feature = "cuda")]
mod decode_graphs {
    use std::mem::Discriminant;
    use std::ptr::NonNull;
    use std::sync::Arc;

    use candle_core::{
        cuda::cudarc::driver::{
            sys, CudaStream, DevicePtr, DeviceRepr, PinnedHostSlice, ValidAsZeroBits,
        },
        CudaDevice, DType, Device, Result, Storage, Tensor,
    };

    use crate::{
        kv_cache::RecurrentStateLayout, pipeline::cuda_graph::CudaGraphHandle,
    };

    const SCALAR_RING: usize = 4;

    pub(super) struct PinnedBuf<T> {
        allocation: PinnedHostSlice<T>,
        ptr: NonNull<T>,
    }

    // Safety: `PinnedBuf` exclusively owns `allocation` and all accesses are serialized under
    // `Qwen4ExpTextModel::decode_graphs`.
    unsafe impl<T: Send> Send for PinnedBuf<T> {}

    impl<T: DeviceRepr + ValidAsZeroBits> PinnedBuf<T> {
        pub(super) fn new(stream: &Arc<CudaStream>, len: usize) -> Result<Self> {
            let mut allocation = unsafe { stream.context().alloc_pinned::<T>(len) }
                .map_err(candle_core::Error::wrap)?;
            let ptr = NonNull::new(allocation.as_mut_ptr().map_err(candle_core::Error::wrap)?)
                .ok_or_else(|| candle_core::Error::msg("CUDA returned a null pinned pointer"))?;
            Ok(Self { allocation, ptr })
        }

        pub(super) fn as_mut_slice(&mut self) -> &mut [T] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.allocation.len()) }
        }

        pub(super) fn as_ptr(&self) -> *const T {
            self.ptr.as_ptr()
        }
    }

    pub(super) fn tensor_cuda_ptr_bytes(
        t: &Tensor,
        stream: &Arc<CudaStream>,
    ) -> Result<(sys::CUdeviceptr, usize)> {
        let (storage, layout) = t.storage_and_layout();
        if !layout.is_contiguous() {
            candle_core::bail!("decode_graphs expects contiguous CUDA tensor");
        }
        let elems = layout.shape().elem_count();
        let off = layout.start_offset();
        let Storage::Cuda(c) = &*storage else {
            candle_core::bail!("decode_graphs expects CUDA tensor");
        };
        let (ptr, bytes) = match t.dtype() {
            DType::BF16 => {
                let s = c.as_cuda_slice::<half::bf16>()?.slice(off..off + elems);
                let (p, _g) = s.device_ptr(stream);
                (p, elems * 2)
            }
            DType::F16 => {
                let s = c.as_cuda_slice::<half::f16>()?.slice(off..off + elems);
                let (p, _g) = s.device_ptr(stream);
                (p, elems * 2)
            }
            DType::F32 => {
                let s = c.as_cuda_slice::<f32>()?.slice(off..off + elems);
                let (p, _g) = s.device_ptr(stream);
                (p, elems * 4)
            }
            DType::U32 => {
                let s = c.as_cuda_slice::<u32>()?.slice(off..off + elems);
                let (p, _g) = s.device_ptr(stream);
                (p, elems * 4)
            }
            DType::I32 => {
                let s = c.as_cuda_slice::<i32>()?.slice(off..off + elems);
                let (p, _g) = s.device_ptr(stream);
                (p, elems * 4)
            }
            DType::I64 => {
                let s = c.as_cuda_slice::<i64>()?.slice(off..off + elems);
                let (p, _g) = s.device_ptr(stream);
                (p, elems * 8)
            }
            dt => candle_core::bail!("decode_graphs unsupported tensor dtype {dt:?}"),
        };
        Ok((ptr, bytes))
    }

    pub(super) fn copy_d2d_async(
        dst: &Tensor,
        src: &Tensor,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        let src = if src.is_contiguous() {
            src.clone()
        } else {
            src.contiguous()?
        };
        let (dst_ptr, dst_bytes) = tensor_cuda_ptr_bytes(dst, stream)?;
        let (src_ptr, src_bytes) = tensor_cuda_ptr_bytes(&src, stream)?;
        if dst_bytes != src_bytes {
            candle_core::bail!(
                "decode_graphs D2D size mismatch: dst={dst_bytes} vs src={src_bytes}"
            );
        }
        if dst_ptr != src_ptr && dst_bytes > 0 {
            let st = unsafe {
                sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, dst_bytes, stream.cu_stream())
            };
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("decode_graphs cuMemcpyDtoDAsync_v2 failed: {st:?}");
            }
        }
        Ok(())
    }

    /// Pure device-only D2D copy into a fixed raw device address (used to pack D2H payload
    /// inside Pre-MoE graphs without introducing any host-pinned nodes into WDDM graphs!).
    pub(super) fn copy_d2d_async_to_ptr(
        dst_ptr: sys::CUdeviceptr,
        src: &Tensor,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        let src = if src.is_contiguous() {
            src.clone()
        } else {
            src.contiguous()?
        };
        let (src_ptr, src_bytes) = tensor_cuda_ptr_bytes(&src, stream)?;
        if src_bytes > 0 && dst_ptr != src_ptr {
            let st = unsafe {
                sys::cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, src_bytes, stream.cu_stream())
            };
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("decode_graphs cuMemcpyDtoDAsync_v2 (pack) failed: {st:?}");
            }
        }
        Ok(())
    }

    pub(super) fn copy_cpu_tensor_to_cuda_ptr_async(
        dst_ptr: sys::CUdeviceptr,
        src_cpu: &Tensor,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        let src_cpu = if src_cpu.is_contiguous() {
            src_cpu.clone()
        } else {
            src_cpu.contiguous()?
        };
        let (storage, layout) = src_cpu.storage_and_layout();
        let candle_core::Storage::Cpu(cpu) = &*storage else {
            candle_core::bail!("copy_cpu_tensor_to_cuda_ptr_async expects CPU tensor");
        };
        let start = layout.start_offset();
        let elems = layout.shape().elem_count();
        let (ptr, bytes): (*const std::ffi::c_void, usize) = match cpu {
            candle_core::CpuStorage::BF16(v) => (v[start..].as_ptr().cast(), elems * 2),
            candle_core::CpuStorage::F16(v) => (v[start..].as_ptr().cast(), elems * 2),
            candle_core::CpuStorage::F32(v) => (v[start..].as_ptr().cast(), elems * 4),
            _ => candle_core::bail!(
                "unsupported CPU tensor dtype for async H2D: {:?}",
                src_cpu.dtype()
            ),
        };
        if bytes > 0 {
            let st = unsafe { sys::cuMemcpyHtoDAsync_v2(dst_ptr, ptr, bytes, stream.cu_stream()) };
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("decode_graphs cuMemcpyHtoDAsync_v2 (ple_emb) failed: {st:?}");
            }
        }
        Ok(())
    }

    /// Captures a stateless pure-GPU graph (`qsa_pre`, `qsa_post_router`, `shared_expert`, `post_moe`).
    /// Runs `f` once eagerly under `enable_cuda_graph_htod_cache()` to both produce this step's exact
    /// outputs in the fixed scratch buffers AND populate 100% of Candle's H2D parameter cache before
    /// stream capture, then records and uploads the graph (no redundant replay on the capture step).
    pub(super) fn capture_stateless<F>(cuda_dev: &CudaDevice, mut f: F) -> Result<CudaGraphHandle>
    where
        F: FnMut() -> Result<()>,
    {
        let stream = cuda_dev.cuda_stream();
        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
        // 1. Eager run: computes exact outputs for the current step + populates H2D param cache.
        f()?;
        stream
            .synchronize()
            .map_err(|e| candle_core::Error::msg(format!("CUDA sync before capture failed: {e}")))?;
        let was_tracking = stream.context().is_event_tracking();
        if was_tracking {
            unsafe { stream.context().disable_event_tracking() };
        }
        if let Err(err) =
            stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            if was_tracking {
                unsafe { stream.context().enable_event_tracking() };
            }
            return Err(candle_core::Error::msg(format!(
                "CUDA graph begin_capture failed: {err}"
            )));
        }
        let run_res = f();
        // Pure device-only graphs (0 cuMemAllocAsync nodes): instantiate with flags = 0.
        let end_res = CudaGraphHandle::end_capture_with_flags(&stream, 0);
        if was_tracking {
            unsafe { stream.context().enable_event_tracking() };
        }
        run_res?;
        let graph = end_res?.ok_or_else(|| {
            candle_core::Error::msg("CUDA graph capture returned empty graph")
        })?;
        graph.upload()?;
        Ok(graph)
    }

    /// Captures a stateless pure-GPU graph whose output shape/dtype is discovered on the first
    /// eager run (e.g. `PostMoE(last) + final_mixer.mix + lm_head`), stores the eager result into
    /// `*out_slot` so this step needs no redundant replay, and captures writes directly into it.
    pub(super) fn capture_stateless_returning<F>(
        cuda_dev: &CudaDevice,
        out_slot: &mut Option<Tensor>,
        mut f: F,
    ) -> Result<CudaGraphHandle>
    where
        F: FnMut() -> Result<Tensor>,
    {
        let stream = cuda_dev.cuda_stream();
        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
        let eager_out = f()?.contiguous()?;
        *out_slot = Some(eager_out);
        let dst = out_slot.as_ref().expect("out_slot initialized");
        stream
            .synchronize()
            .map_err(|e| candle_core::Error::msg(format!("CUDA sync before capture failed: {e}")))?;
        let was_tracking = stream.context().is_event_tracking();
        if was_tracking {
            unsafe { stream.context().disable_event_tracking() };
        }
        if let Err(err) =
            stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            if was_tracking {
                unsafe { stream.context().enable_event_tracking() };
            }
            return Err(candle_core::Error::msg(format!(
                "CUDA graph begin_capture failed: {err}"
            )));
        }
        let run_res = (|| -> Result<()> {
            let out = f()?;
            copy_d2d_async(dst, &out, &stream)?;
            Ok(())
        })();
        let end_res = CudaGraphHandle::end_capture_with_flags(&stream, 0);
        if was_tracking {
            unsafe { stream.context().enable_event_tracking() };
        }
        run_res?;
        let graph = end_res?.ok_or_else(|| {
            candle_core::Error::msg("CUDA graph capture returned empty graph")
        })?;
        graph.upload()?;
        Ok(graph)
    }

    pub(super) fn capture_and_launch<F>(cuda_dev: &CudaDevice, f: F) -> Result<CudaGraphHandle>
    where
        F: FnOnce() -> Result<()>,
    {
        let stream = cuda_dev.cuda_stream();
        stream
            .synchronize()
            .map_err(|e| candle_core::Error::msg(format!("CUDA sync before capture failed: {e}")))?;
        let was_tracking = stream.context().is_event_tracking();
        if was_tracking {
            unsafe { stream.context().disable_event_tracking() };
        }
        let _htod_guard = cuda_dev.enable_cuda_graph_htod_cache();
        if let Err(err) =
            stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            if was_tracking {
                unsafe { stream.context().enable_event_tracking() };
            }
            return Err(candle_core::Error::msg(format!(
                "CUDA graph begin_capture failed: {err}"
            )));
        }
        let run_res = f();
        let end_res = CudaGraphHandle::end_capture_with_flags(&stream, 0);
        if was_tracking {
            unsafe { stream.context().enable_event_tracking() };
        }
        run_res?;
        let graph = end_res?.ok_or_else(|| {
            candle_core::Error::msg("CUDA graph capture returned empty graph")
        })?;
        graph.upload()?;
        graph.launch_unchecked()?;
        Ok(graph)
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) struct GdnPreMoeKey {
        pub conv_ptr: u64,
        pub rec_ptr: u64,
        pub def_ptr: u64,
        pub layout: Discriminant<RecurrentStateLayout>,
        pub has_pending_norm: bool,
        pub fused_prev_post: bool,
    }

    pub(super) struct CapturedGdnPreMoe {
        pub key: GdnPreMoeKey,
        pub graph: CudaGraphHandle,
    }

    #[derive(Default)]
    pub(super) struct LayerDecodeGraphs {
        pub ple_decode: Option<(CudaGraphHandle, u64)>,
        pub gdn_pre_moe: Option<CapturedGdnPreMoe>,
        pub qsa_pre: Option<(CudaGraphHandle, bool, bool)>,
        pub qsa_post_router: Option<CudaGraphHandle>,
        pub shared_expert: Option<CudaGraphHandle>,
        pub post_moe: Option<(CudaGraphHandle, bool)>,
    }

    pub(super) struct DecodeGraphScratch {
        pub g_xs_in: Tensor,
        pub g_xs_in_ptr: u64,
        pub g_pos_ids: Tensor,
        pub g_res_in: Tensor,
        pub g_xn_in: Tensor,
        pub g_res_mid: Tensor,
        pub g_cos: Tensor,
        pub g_sin: Tensor,
        pub g_cos_aux: Tensor,
        pub g_sin_aux: Tensor,
        pub g_attn_inject: Tensor,
        pub g_qsa_q: Tensor,
        pub g_qsa_k: Tensor,
        pub g_qsa_v: Tensor,
        pub g_qsa_gate: Tensor,
        pub g_qsa_idx_q: Tensor,
        pub g_qsa_raw_k: Tensor,
        pub g_qsa_y: Tensor,
        pub g_qsa_y_ptr: u64,
        pub g_ple_emb: Option<Tensor>,
        pub g_ple_emb_ptr: u64,
        pub g_mlp_inject: Tensor,
        pub g_h_mlp: Tensor,
        pub g_h_mlp_flat: Tensor,
        pub g_topk_ids: Tensor,
        pub g_topk_weights: Tensor,
        pub g_shared_out: Tensor,
        pub g_shared_gate: Tensor,
        pub g_slot_idx: Tensor,
        pub g_slot_idx_ptr: u64,
        pub g_kv_len_1d: Tensor,
        pub g_kv_len_1d_ptr: u64,
        pub g_slot_mapping_1d: Tensor,
        pub g_slot_mapping_1d_ptr: u64,
        pub g_input_id_u32: Tensor,
        pub g_input_id_u32_ptr: u64,
        pub g_logits: Option<Tensor>,
        pub cached_slot_idx: Option<u32>,
        pub d_gpu_partial: Tensor,
        pub d_cpu_partial: Tensor,
        pub d_gpu_partial_ptr: u64,
        pub d_cpu_partial_ptr: u64,
        pub d_d2h_pack_ptr: u64,
        pub d2h_pack_bytes: usize,
        pub d2h_pack_topk: usize,
        pinned_u32: PinnedBuf<u32>,
        pinned_i64: PinnedBuf<i64>,
        pinned_xs_u16: PinnedBuf<u16>,
        pinned_ple_u16: Option<PinnedBuf<u16>>,
        scalar_ring: usize,
        stream: Arc<CudaStream>,
    }

    impl Drop for DecodeGraphScratch {
        fn drop(&mut self) {
            // Ensure any in-flight async H2D from pinned host buffers finishes before freeing them.
            let _ = self.stream.synchronize();
        }
    }

    impl DecodeGraphScratch {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn new(
            device: &Device,
            stream: &Arc<CudaStream>,
            dtype: DType,
            hc: usize,
            hidden: usize,
            topk: usize,
            half_rot: usize,
            qsa_dims: (usize, usize, usize, usize, usize),
            ple_embed_dim: Option<usize>,
            d_gpu_partial: Tensor,
            d_cpu_partial: Tensor,
            d2h_pack: (u64, usize, usize),
        ) -> Result<Self> {
            let hc_hidden = hc * hidden;
            let (num_heads, num_kv_heads, head_dim, qsa_n_heads, qsa_head_dim) = qsa_dims;
            let g_xs_in = Tensor::zeros((1, 1, hidden), dtype, device)?;
            let g_xs_in_ptr = tensor_cuda_ptr_bytes(&g_xs_in, stream)?.0;
            let g_pos_ids = Tensor::zeros((3, 1, 1), DType::I64, device)?;
            let g_cos = Tensor::zeros((1, 1, half_rot), dtype, device)?;
            let g_sin = Tensor::zeros((1, 1, half_rot), dtype, device)?;
            let g_cos_aux = g_cos.reshape((1, half_rot))?;
            let g_sin_aux = g_sin.reshape((1, half_rot))?;
            let g_h_mlp = Tensor::zeros((1, 1, hidden), dtype, device)?;
            let g_h_mlp_flat = g_h_mlp.reshape((1, hidden))?;
            let g_qsa_y = Tensor::zeros((1, 1, num_heads * head_dim), dtype, device)?;
            let g_qsa_y_ptr = tensor_cuda_ptr_bytes(&g_qsa_y, stream)?.0;
            let (g_ple_emb, g_ple_emb_ptr) = if let Some(edim) = ple_embed_dim {
                let t = Tensor::zeros((1, edim), dtype, device)?;
                let p = tensor_cuda_ptr_bytes(&t, stream)?.0;
                (Some(t), p)
            } else {
                (None, 0)
            };
            let g_slot_idx = Tensor::zeros(1, DType::U32, device)?;
            let g_slot_idx_ptr = tensor_cuda_ptr_bytes(&g_slot_idx, stream)?.0;
            let g_kv_len_1d = Tensor::zeros(1, DType::U32, device)?;
            let g_kv_len_1d_ptr = tensor_cuda_ptr_bytes(&g_kv_len_1d, stream)?.0;
            let g_slot_mapping_1d = Tensor::zeros(1, DType::I64, device)?;
            let g_slot_mapping_1d_ptr = tensor_cuda_ptr_bytes(&g_slot_mapping_1d, stream)?.0;
            let g_input_id_u32 = Tensor::zeros(1, DType::U32, device)?;
            let g_input_id_u32_ptr = tensor_cuda_ptr_bytes(&g_input_id_u32, stream)?.0;
            let pinned_u32 = PinnedBuf::new(stream, SCALAR_RING * 3)?;
            let pinned_i64 = PinnedBuf::new(stream, SCALAR_RING)?;
            let pinned_xs_u16 = PinnedBuf::new(stream, hidden)?;
            let pinned_ple_u16 = ple_embed_dim
                .map(|edim| PinnedBuf::new(stream, edim))
                .transpose()?;
            let d_gpu_partial_ptr = tensor_cuda_ptr_bytes(&d_gpu_partial, stream)?.0;
            let d_cpu_partial_ptr = tensor_cuda_ptr_bytes(&d_cpu_partial, stream)?.0;
            Ok(Self {
                g_xs_in,
                g_xs_in_ptr,
                g_pos_ids,
                g_res_in: Tensor::zeros((1, 1, hc_hidden), dtype, device)?,
                g_xn_in: Tensor::zeros((1, 1, hc_hidden), dtype, device)?,
                g_res_mid: Tensor::zeros((1, 1, hc_hidden), dtype, device)?,
                g_cos,
                g_sin,
                g_cos_aux,
                g_sin_aux,
                g_attn_inject: Tensor::zeros((1, 1, hc), dtype, device)?,
                g_qsa_q: Tensor::zeros((1, num_heads, 1, head_dim), dtype, device)?,
                g_qsa_k: Tensor::zeros((1, num_kv_heads, 1, head_dim), dtype, device)?,
                g_qsa_v: Tensor::zeros((1, 1, num_kv_heads, head_dim), dtype, device)?,
                g_qsa_gate: Tensor::zeros((1, 1, num_heads * head_dim), dtype, device)?,
                g_qsa_idx_q: Tensor::zeros((1, 1, qsa_n_heads, qsa_head_dim), dtype, device)?,
                g_qsa_raw_k: Tensor::zeros((1, 1, qsa_head_dim), dtype, device)?,
                g_qsa_y,
                g_qsa_y_ptr,
                g_ple_emb,
                g_ple_emb_ptr,
                g_mlp_inject: Tensor::zeros((1, 1, hc), dtype, device)?,
                g_h_mlp,
                g_h_mlp_flat,
                g_topk_ids: Tensor::zeros((1, topk), DType::U32, device)?,
                g_topk_weights: Tensor::zeros((1, topk), DType::F32, device)?,
                g_shared_out: Tensor::zeros((1, 1, hidden), dtype, device)?,
                g_shared_gate: Tensor::zeros((1, 1, 1), dtype, device)?,
                g_slot_idx,
                g_slot_idx_ptr,
                g_kv_len_1d,
                g_kv_len_1d_ptr,
                g_slot_mapping_1d,
                g_slot_mapping_1d_ptr,
                g_input_id_u32,
                g_input_id_u32_ptr,
                g_logits: None,
                cached_slot_idx: None,
                d_gpu_partial,
                d_cpu_partial,
                d_gpu_partial_ptr,
                d_cpu_partial_ptr,
                d_d2h_pack_ptr: d2h_pack.0,
                d2h_pack_bytes: d2h_pack.1,
                d2h_pack_topk: d2h_pack.2,
                pinned_u32,
                pinned_i64,
                pinned_xs_u16,
                pinned_ple_u16,
                scalar_ring: 0,
                stream: Arc::clone(stream),
            })
        }

        pub(super) fn advance_scalar_ring(&mut self) {
            self.scalar_ring = (self.scalar_ring + 1) % SCALAR_RING;
        }

        pub(super) fn write_slot_idx_async(
            &mut self,
            val: u32,
            stream: &Arc<CudaStream>,
        ) -> Result<()> {
            let idx = self.scalar_ring * 3;
            self.pinned_u32.as_mut_slice()[idx] = val;
            let src = unsafe { self.pinned_u32.as_ptr().add(idx) };
            let st = unsafe {
                sys::cuMemcpyHtoDAsync_v2(self.g_slot_idx_ptr, src.cast(), 4, stream.cu_stream())
            };
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("decode_graphs cuMemcpyHtoDAsync_v2 (slot_idx) failed: {st:?}");
            }
            Ok(())
        }

        pub(super) fn write_kv_len_async(
            &mut self,
            val: u32,
            stream: &Arc<CudaStream>,
        ) -> Result<()> {
            let idx = self.scalar_ring * 3 + 1;
            self.pinned_u32.as_mut_slice()[idx] = val;
            let src = unsafe { self.pinned_u32.as_ptr().add(idx) };
            let st = unsafe {
                sys::cuMemcpyHtoDAsync_v2(self.g_kv_len_1d_ptr, src.cast(), 4, stream.cu_stream())
            };
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("decode_graphs cuMemcpyHtoDAsync_v2 (kv_len) failed: {st:?}");
            }
            Ok(())
        }

        pub(super) fn write_input_id_async(
            &mut self,
            val: u32,
            stream: &Arc<CudaStream>,
        ) -> Result<()> {
            let idx = self.scalar_ring * 3 + 2;
            self.pinned_u32.as_mut_slice()[idx] = val;
            let src = unsafe { self.pinned_u32.as_ptr().add(idx) };
            let st = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    self.g_input_id_u32_ptr,
                    src.cast(),
                    4,
                    stream.cu_stream(),
                )
            };
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("decode_graphs cuMemcpyHtoDAsync_v2 (input_id) failed: {st:?}");
            }
            Ok(())
        }

        pub(super) fn write_slot_mapping_async(
            &mut self,
            val: i64,
            stream: &Arc<CudaStream>,
        ) -> Result<()> {
            let idx = self.scalar_ring;
            self.pinned_i64.as_mut_slice()[idx] = val;
            let src = unsafe { self.pinned_i64.as_ptr().add(idx) };
            let st = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    self.g_slot_mapping_1d_ptr,
                    src.cast(),
                    8,
                    stream.cu_stream(),
                )
            };
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!(
                    "decode_graphs cuMemcpyHtoDAsync_v2 (slot_mapping) failed: {st:?}"
                );
            }
            Ok(())
        }

        pub(super) fn copy_xs_cpu_bf16_async(
            &mut self,
            src_cpu: &Tensor,
            stream: &Arc<CudaStream>,
        ) -> Result<bool> {
            let (storage, layout) = src_cpu.storage_and_layout();
            if !layout.is_contiguous() {
                return Ok(false);
            }
            let Storage::Cpu(cpu) = &*storage else {
                return Ok(false);
            };
            let start = layout.start_offset();
            let elems = layout.shape().elem_count();
            let dst = self.pinned_xs_u16.as_mut_slice();
            if dst.len() != elems {
                return Ok(false);
            }
            match cpu {
                candle_core::CpuStorage::F32(v) => {
                    for (d, &s) in dst.iter_mut().zip(&v[start..start + elems]) {
                        *d = half::bf16::from_f32(s).to_bits();
                    }
                }
                candle_core::CpuStorage::BF16(v) => {
                    for (d, &s) in dst.iter_mut().zip(&v[start..start + elems]) {
                        *d = s.to_bits();
                    }
                }
                candle_core::CpuStorage::F16(v) => {
                    for (d, &s) in dst.iter_mut().zip(&v[start..start + elems]) {
                        *d = half::bf16::from_f32(s.to_f32()).to_bits();
                    }
                }
                _ => return Ok(false),
            }
            let st = unsafe {
                sys::cuMemcpyHtoDAsync_v2(
                    self.g_xs_in_ptr,
                    self.pinned_xs_u16.as_ptr().cast(),
                    elems * 2,
                    stream.cu_stream(),
                )
            };
            if st != sys::cudaError_enum::CUDA_SUCCESS {
                candle_core::bail!("decode_graphs cuMemcpyHtoDAsync_v2 (xs) failed: {st:?}");
            }
            Ok(true)
        }

        pub(super) fn copy_ple_emb_cpu_async(
            &mut self,
            src_cpu: &Tensor,
            stream: &Arc<CudaStream>,
        ) -> Result<()> {
            let src_cpu = if src_cpu.is_contiguous() {
                src_cpu.clone()
            } else {
                src_cpu.contiguous()?
            };
            let (storage, layout) = src_cpu.storage_and_layout();
            let Storage::Cpu(cpu) = &*storage else {
                candle_core::bail!("copy_ple_emb_cpu_async expects CPU tensor");
            };
            let start = layout.start_offset();
            let elems = layout.shape().elem_count();
            if let Some(pinned) = self.pinned_ple_u16.as_mut() {
                let dst = pinned.as_mut_slice();
                if dst.len() == elems {
                    let copied = match cpu {
                        candle_core::CpuStorage::BF16(v) => {
                            for (d, &s) in dst.iter_mut().zip(&v[start..start + elems]) {
                                *d = s.to_bits();
                            }
                            true
                        }
                        candle_core::CpuStorage::F16(v) => {
                            for (d, &s) in dst.iter_mut().zip(&v[start..start + elems]) {
                                *d = s.to_bits();
                            }
                            true
                        }
                        _ => false,
                    };
                    if copied {
                        let st = unsafe {
                            sys::cuMemcpyHtoDAsync_v2(
                                self.g_ple_emb_ptr,
                                pinned.as_ptr().cast(),
                                elems * 2,
                                stream.cu_stream(),
                            )
                        };
                        if st != sys::cudaError_enum::CUDA_SUCCESS {
                            candle_core::bail!(
                                "decode_graphs cuMemcpyHtoDAsync_v2 (pinned ple_emb) failed: {st:?}"
                            );
                        }
                        return Ok(());
                    }
                }
            }
            drop(storage);
            copy_cpu_tensor_to_cuda_ptr_async(self.g_ple_emb_ptr, &src_cpu, stream)
        }
    }

    pub(super) struct DecodeGraphRuntime {
        pub enabled: bool,
        pub warmup_done: bool,
        pub logged_capture: bool,
        pub scratch: Option<DecodeGraphScratch>,
        pub setup_graph: Option<CudaGraphHandle>,
        pub final_lm_head: Option<CudaGraphHandle>,
        pub layers: Vec<LayerDecodeGraphs>,
    }

    impl DecodeGraphRuntime {
        pub(super) fn new(num_layers: usize) -> Self {
            let enabled = std::env::var("MISTRALRS_QWEN4_DECODE_GRAPHS")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                .unwrap_or(true);
            Self {
                enabled,
                warmup_done: false,
                logged_capture: false,
                scratch: None,
                setup_graph: None,
                final_lm_head: None,
                layers: (0..num_layers)
                    .map(|_| LayerDecodeGraphs::default())
                    .collect(),
            }
        }
    }

    /// Stateless per-layer CUDA Graphs for fixed-shape multi-token MTP verify (`batch == 1, seq_len == 2..=8`).
    /// Fuses `PostMoE(i-1) + attn_hc`, `attn_hc.combine + mlp_hc + router_topk`, `shared_expert`,
    /// and `PostMoE(last)` while keeping `PLE`, `GDN TransitionLog`, and `QSA` 100% untouched!
    #[derive(Default)]
    pub(super) struct LayerVerifyGraphs {
        pub post_moe_to_attn: Option<CudaGraphHandle>,
        pub post_moe_only: Option<CudaGraphHandle>,
        pub attn_hc_only: Option<CudaGraphHandle>,
        pub post_mixer_router: Option<CudaGraphHandle>,
        pub shared_expert: Option<CudaGraphHandle>,
    }

    pub(super) struct VerifyGraphScratch {
        pub seq_len: usize,
        pub v_res_in: Tensor,
        pub v_xn_in: Tensor,
        pub v_res_mid: Tensor,
        pub v_cos: Tensor,
        pub v_sin: Tensor,
        pub v_attn_h: Tensor,
        pub v_attn_out: Tensor,
        pub v_attn_inject: Tensor,
        pub v_qsa_q: Tensor,
        pub v_qsa_k: Tensor,
        pub v_qsa_v: Tensor,
        pub v_qsa_gate: Tensor,
        pub v_qsa_idx_q: Tensor,
        pub v_qsa_raw_k: Tensor,
        pub v_qsa_y: Tensor,
        pub v_qsa_y_ptr: u64,
        pub v_mlp_h: Tensor,
        pub v_mlp_h_flat: Tensor,
        pub v_mlp_inject: Tensor,
        pub v_topk_ids: Tensor,
        pub v_topk_weights: Tensor,
        pub v_shared_out: Tensor,
        pub v_shared_gate: Tensor,
        pub d_gpu_partial: Tensor,
        pub d_cpu_partial: Tensor,
        pub d_gpu_partial_ptr: u64,
        pub d_cpu_partial_ptr: u64,
        pub d_verify_d2h_pack_ptr: u64,
    }

    impl VerifyGraphScratch {
        #[allow(clippy::too_many_arguments)]
        pub(super) fn new(
            device: &Device,
            stream: &Arc<CudaStream>,
            dtype: DType,
            seq_len: usize,
            hc: usize,
            hidden: usize,
            topk: usize,
            half_rot: usize,
            qsa_dims: (usize, usize, usize, usize, usize),
            d_gpu_partial: Tensor,
            d_cpu_partial: Tensor,
            d_verify_d2h_pack_ptr: u64,
        ) -> Result<Self> {
            let hc_hidden = hc * hidden;
            let (num_heads, num_kv_heads, head_dim, qsa_n_heads, qsa_head_dim) = qsa_dims;
            let v_mlp_h = Tensor::zeros((1, seq_len, hidden), dtype, device)?;
            let v_mlp_h_flat = v_mlp_h.reshape((seq_len, hidden))?;
            let v_qsa_y = Tensor::zeros((1, seq_len, num_heads * head_dim), dtype, device)?;
            let v_qsa_y_ptr = tensor_cuda_ptr_bytes(&v_qsa_y, stream)?.0;
            let d_gpu_partial_ptr = tensor_cuda_ptr_bytes(&d_gpu_partial, stream)?.0;
            let d_cpu_partial_ptr = tensor_cuda_ptr_bytes(&d_cpu_partial, stream)?.0;
            Ok(Self {
                seq_len,
                v_res_in: Tensor::zeros((1, seq_len, hc_hidden), dtype, device)?,
                v_xn_in: Tensor::zeros((1, seq_len, hc_hidden), dtype, device)?,
                v_res_mid: Tensor::zeros((1, seq_len, hc_hidden), dtype, device)?,
                v_cos: Tensor::zeros((1, seq_len, half_rot), dtype, device)?,
                v_sin: Tensor::zeros((1, seq_len, half_rot), dtype, device)?,
                v_attn_h: Tensor::zeros((1, seq_len, hidden), dtype, device)?,
                v_attn_out: Tensor::zeros((1, seq_len, hidden), dtype, device)?,
                v_attn_inject: Tensor::zeros((1, seq_len, hc), dtype, device)?,
                v_qsa_q: Tensor::zeros((1, num_heads, seq_len, head_dim), dtype, device)?,
                v_qsa_k: Tensor::zeros((1, num_kv_heads, seq_len, head_dim), dtype, device)?,
                v_qsa_v: Tensor::zeros((1, seq_len, num_kv_heads, head_dim), dtype, device)?,
                v_qsa_gate: Tensor::zeros((1, seq_len, num_heads * head_dim), dtype, device)?,
                v_qsa_idx_q: Tensor::zeros((1, seq_len, qsa_n_heads, qsa_head_dim), dtype, device)?,
                v_qsa_raw_k: Tensor::zeros((1, seq_len, qsa_head_dim), dtype, device)?,
                v_qsa_y,
                v_qsa_y_ptr,
                v_mlp_h,
                v_mlp_h_flat,
                v_mlp_inject: Tensor::zeros((1, seq_len, hc), dtype, device)?,
                v_topk_ids: Tensor::zeros((seq_len, topk), DType::U32, device)?,
                v_topk_weights: Tensor::zeros((seq_len, topk), DType::F32, device)?,
                v_shared_out: Tensor::zeros((1, seq_len, hidden), dtype, device)?,
                v_shared_gate: Tensor::zeros((1, seq_len, 1), dtype, device)?,
                d_gpu_partial,
                d_cpu_partial,
                d_gpu_partial_ptr,
                d_cpu_partial_ptr,
                d_verify_d2h_pack_ptr,
            })
        }
    }

    pub(super) struct VerifyGraphRuntime {
        pub enabled: bool,
        pub warmup_done: bool,
        pub logged_capture: bool,
        pub scratch: Option<VerifyGraphScratch>,
        pub final_post_moe: Option<CudaGraphHandle>,
        pub layers: Vec<LayerVerifyGraphs>,
    }

    impl VerifyGraphRuntime {
        pub(super) fn new(num_layers: usize) -> Self {
            let enabled = std::env::var("MISTRALRS_QWEN4_VERIFY_GRAPHS")
                .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
                .unwrap_or(true);
            Self {
                enabled,
                warmup_done: false,
                logged_capture: false,
                scratch: None,
                final_post_moe: None,
                layers: (0..num_layers)
                    .map(|_| LayerVerifyGraphs::default())
                    .collect(),
            }
        }
    }
}

#[cfg(feature = "cuda")]
enum GraphedDecodeOutput {
    Logits(Tensor),
    Hidden(Tensor, Option<Tensor>),
}

pub struct Qwen4ExpTextModel {
    embed_tokens: Option<Arc<dyn QuantMethod>>,
    embed_tokens_mmap: Option<ManagedEmbedding>,
    layers: Vec<DecoderLayer>,
    final_mixer: GatedResidual,
    pub(super) layer_types: Vec<LayerType>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    lm_head: Arc<dyn QuantMethod>,
    rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    qsa: QsaConfig,
    hc: usize,
    pub(super) cache: EitherCache,
    pub(super) cfg: ModelConfigMetadata,
    pub(super) device: Device,
    pub(super) dtype: DType,
    pub(super) max_seq_len: usize,
    pub(super) aux_dim: usize,
    pub(super) dense_kv_cap: usize,
    pub(super) mtp: Option<Qwen4ExpMtpHead>,
    store_spec_hidden: AtomicBool,
    enable_verify_rollback: AtomicBool,
    // Pre-final-mixer residual of the rows the sampler sees, for the MTP proposer
    last_spec_capture: Mutex<Option<SpecCapture>>,
    // Same, over every row of a prompt chunk
    last_full_capture: Mutex<Option<SpecCapture>>,
    gdn_replay_stash: Mutex<Option<GdnReplayStash>>,
    ple_stash: Mutex<Option<PleStash>>,
    tiered_moe: Option<Arc<MoeTieredEngine>>,
    #[cfg(feature = "cuda")]
    pub(super) use_paged: bool,
    #[cfg(feature = "cuda")]
    single_gpu: bool,
    #[cfg(feature = "cuda")]
    half_rot: usize,
    #[cfg(feature = "cuda")]
    decode_graphs: Mutex<decode_graphs::DecodeGraphRuntime>,
    #[cfg(feature = "cuda")]
    verify_graphs: Mutex<decode_graphs::VerifyGraphRuntime>,
    profiler: TokenProfiler,
}

fn text_model_vb(vb: &ShardedVarBuilder) -> ShardedVarBuilder {
    vb.pp(super::checkpoint::text_model_prefix(
        layers::contains_tensor_or_uqff(vb, super::checkpoint::ALTERNATE_TEXT_EMBEDDING),
    ))
}

impl Qwen4ExpTextModel {
    pub(super) fn has_tiered_moe(&self) -> bool {
        self.tiered_moe.is_some()
    }

    #[cfg(feature = "cuda")]
    pub(super) fn prepare_optional_weights(
        &mut self,
        budget: &dyn Fn(&Device) -> Result<crate::memory_plan::WeightAllocationBudget>,
    ) -> Result<()> {
        for layer in &mut self.layers {
            if let Some(ple) = layer.ple.as_mut() {
                ple.prepare_table(budget)?;
            }
        }
        if let Some(engine) = &self.tiered_moe {
            if let Device::Cuda(cuda_dev) = &self.device {
                let keep_tracking = std::env::var("MISTRALRS_KEEP_EVENT_TRACKING")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                if self.single_gpu && !keep_tracking && cuda_dev.is_event_tracking() {
                    unsafe { cuda_dev.disable_event_tracking() };
                    tracing::info!(
                        "Qwen4ExpTextModel: disabled cudarc event tracking on single-stream CUDA"
                    );
                }

                let avail = budget(&self.device)?.persistent_bytes;
                let reserve = if self.use_paged {
                    192usize << 20
                } else {
                    // Reserve 1.4 GiB on Windows WDDM so 8K-16K GPU KV + prefill activations +
                    // desktop apps (OpenCode/Chrome) never spill VramHotBank over PCIe!
                    1400usize << 20
                };
                let mut vram_budget = avail.saturating_sub(reserve);
                let _ = cuda_dev.cuda_stream().context().bind_to_thread();
                let live_free = candle_core::cuda::cudarc::driver::result::mem_get_info()
                    .ok()
                    .map(|(free, _)| free);
                if !self.use_paged {
                    if let Some(free_vram) = live_free {
                        let live_usable = free_vram.saturating_sub(reserve);
                        vram_budget = vram_budget.max(live_usable);
                    }
                }
                tracing::info!(
                    "Qwen4ExpTextModel VRAM Hot Bank sizing: use_paged={} budget_avail={} MiB live_free={} MiB reserve={} MiB -> allocating {} MiB",
                    self.use_paged,
                    avail >> 20,
                    live_free.unwrap_or(0) >> 20,
                    reserve >> 20,
                    vram_budget >> 20,
                );
                let _ = engine.init_vram_bank(cuda_dev, vram_budget)?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn reclaimable_weight_cache_bytes(&self) -> Vec<(Device, usize)> {
        self.layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref()?.reclaimable_weight_cache_bytes())
            .collect()
    }

    pub fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        tie: bool,
        mtp: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        cfg.validate()?;
        let qsa = cfg.qsa()?.ok_or_else(|| {
            candle_core::Error::msg("Qwen4-Exp checkpoints without a QSA indexer are unsupported")
        })?;
        let ple = cfg.ple()?;
        let mapper = normal_loading_metadata.mapper;
        let vb_m = text_model_vb(&vb);
        let vb_l = vb_m.pp("layers");
        let real_device = normal_loading_metadata.real_device.clone();
        let use_paged = matches!(attention_mechanism, AttentionImplementation::PagedAttention);
        let tiered_moe = try_build_tiered_moe(cfg, &vb, &*mapper, &vb_l)?;

        // When MoE experts are host-backed and embeddings are untied, read `token_embd.weight`
        // directly from the zero-copy GGUF mmap (0 VRAM, 0 RAM commit -> frees ~417-508 MiB
        // dedicated VRAM = +173..210 extra Tier-1 Hot Expert slots, at ~5 us/tok lookup cost!).
        let force_embed_gpu = std::env::var("MISTRALRS_EMBED_ON_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let mut embed_tokens_mmap: Option<ManagedEmbedding> = None;
        let embed_tokens: Option<Arc<dyn QuantMethod>> =
            if !tie && tiered_moe.is_some() && !force_embed_gpu && real_device.is_cuda() {
                if let Some(archive) = vb.raw_gguf() {
                    if let Ok(table) = GgufEmbedding::new(archive, "token_embd.weight") {
                        if table.rows() == cfg.vocab_size && table.columns() == cfg.hidden_size {
                            embed_tokens_mmap = Some(ManagedEmbedding::new(
                                EmbeddingSource::gguf(table),
                                &real_device,
                            )?);
                            tracing::info!(
                                "Qwen4ExpTextModel: using zero-copy GGUF mmap embed_tokens on host (0 VRAM, 0 RAM commit; frees ~417-508 MiB dedicated VRAM for Tier-1 Hot Experts)"
                            );
                        }
                    }
                }
                if embed_tokens_mmap.is_some() {
                    None
                } else {
                    Some(layers::embedding_with_legacy_tied_uqff(
                        cfg.vocab_size,
                        cfg.hidden_size,
                        mapper.set_nm_device(
                            vb_m.pp("embed_tokens"),
                            normal_loading_metadata.loading_isq,
                        ),
                        None,
                        &cfg.quantization_config,
                    )?)
                }
            } else {
                Some(layers::embedding_with_legacy_tied_uqff(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    mapper.set_nm_device(
                        vb_m.pp("embed_tokens"),
                        normal_loading_metadata.loading_isq,
                    ),
                    tie.then(|| {
                        mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq)
                    }),
                    &cfg.quantization_config,
                )?)
            };

        let layer_types = cfg.layer_types();
        let yarn = cfg.yarn_rope_config()?;
        let make_rope = |device: &Device| -> Result<Qwen3VLRotaryEmbedding> {
            match yarn.as_ref() {
                Some(yarn) => {
                    Qwen3VLRotaryEmbedding::new_yarn(yarn, device, cfg.mrope_section().to_vec())
                }
                None => Qwen3VLRotaryEmbedding::new(
                    cfg.rope_theta() as f32,
                    cfg.rot_dim(),
                    device,
                    cfg.mrope_section().to_vec(),
                ),
            }
        };
        let rotary_emb = Arc::new(make_rope(&real_device)?);
        let mut ropes = HashMap::new();
        for (layer_idx, layer_type) in layer_types.iter().enumerate() {
            if *layer_type != LayerType::FullAttention {
                continue;
            }
            let device = mapper.device_for(layer_idx, false).unwrap_or(&real_device);
            if let std::collections::hash_map::Entry::Vacant(entry) = ropes.entry(device.location())
            {
                entry.insert(Arc::new(make_rope(device)?));
            }
        }
        let layers = NiceProgressBar::<_, 'b'>(
            0..cfg.num_hidden_layers,
            "Loading repeating layers",
            &normal_loading_metadata.multi_progress,
        )
        .par_iter_if_isq(|layer_idx| {
            let comm = mapper.get_comm_for(layer_idx)?;
            let layer_device = mapper
                .device_for(layer_idx, false)
                .cloned()
                .unwrap_or(real_device.clone());
            let vb_layer = vb_l.pp(layer_idx);
            let mixer = match layer_types[layer_idx] {
                LayerType::FullAttention => Mixer::Attention(QsaAttention::load(
                    mapper.set_device(
                        layer_idx,
                        vb_layer.pp("self_attn"),
                        normal_loading_metadata.loading_isq,
                    ),
                    mapper.set_device(layer_idx, vb_layer.pp("self_attn"), false),
                    cfg,
                    qsa,
                    ropes
                        .get(&layer_device.location())
                        .expect("rope per attention device")
                        .clone(),
                    use_paged,
                    &comm,
                )?),
                LayerType::LinearAttention => Mixer::Linear(GatedDeltaNet::load(
                    vb_layer.clone(),
                    cfg as &dyn GdnConfig,
                    &*mapper,
                    layer_idx,
                    normal_loading_metadata.loading_isq,
                    &comm,
                    GdnInputProjectionKind::Split,
                )?),
            };
            let vb_plain = mapper.set_device(layer_idx, vb_layer.clone(), false);
            let ple = match &ple {
                Some(ple_cfg) if ple_cfg.layer_idx == layer_idx => {
                    Some(PleLayer::load(cfg, ple_cfg, vb_plain.pp("ple"))?)
                }
                _ => None,
            };
            let vb_mlp = mapper.set_device(
                layer_idx,
                vb_layer.pp("mlp"),
                normal_loading_metadata.loading_isq,
            );
            let expert_device =
                if mapper.uses_host_memory_for_resource(&format!("{}.experts", vb_mlp.prefix())) {
                    Device::Cpu
                } else {
                    layer_device.clone()
                };
            let moe = SparseMoeBlock::new_with_tiered(
                cfg,
                vb_mlp,
                SparseMoeDevices {
                    layer: layer_device,
                    experts: expert_device,
                },
                normal_loading_metadata.loading_isq,
                &comm,
                tiered_moe.as_ref().map(|e| (Arc::clone(e), layer_idx)),
            )?;
            Ok(DecoderLayer {
                mixer,
                ple,
                attn_hc: GatedResidual::load(
                    &cfg.gated_residual_config(),
                    &cfg.quantization_config,
                    vb_plain.pp("attn_hyper_connection"),
                    true,
                )?,
                mlp_hc: GatedResidual::load(
                    &cfg.gated_residual_config(),
                    &cfg.quantization_config,
                    vb_plain.pp("mlp_hyper_connection"),
                    true,
                )?,
                moe,
            })
        })?;

        #[cfg(feature = "cuda")]
        let mut layers = layers;
        #[cfg(feature = "cuda")]
        for layer in &mut layers {
            if let Some(ple) = layer.ple.as_mut() {
                ple.allow_resident_table =
                    !mapper.uses_host_memory_for_resource(ple.table_resource_id());
            }
        }
        let mtp = if mtp {
            Some(Qwen4ExpMtpHead::load(
                &vb,
                cfg,
                qsa,
                &*mapper,
                normal_loading_metadata.loading_isq,
                &real_device,
                &attention_mechanism,
                rotary_emb.clone(),
            )?)
        } else if let Ok(mtp_path) = std::env::var("MISTRALRS_MTP_GGUF") {
            let trimmed = mtp_path.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(Qwen4ExpMtpHead::load_from_gguf(
                    std::path::Path::new(trimmed),
                    cfg,
                    qsa,
                    &*mapper,
                    &real_device,
                    vb.dtype(),
                    &attention_mechanism,
                    rotary_emb.clone(),
                    tiered_moe.as_ref().cloned(),
                )?)
            }
        } else {
            None
        };
        let final_mixer = GatedResidual::load(
            &cfg.gated_residual_config(),
            &cfg.quantization_config,
            mapper.set_nm_device(vb_m.pp("hyper_connection_mixer"), false),
            false,
        )?;
        let lm_head = if !tie {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                mapper.set_nm_device(vb.pp("lm_head"), normal_loading_metadata.loading_isq),
            )?
        } else {
            embed_tokens
                .clone()
                .expect("tied embed_tokens present on GPU")
        };

        let mut hybrid_layer_types = layer_types
            .iter()
            .map(|lt| match lt {
                LayerType::FullAttention => HybridLayerType::Attention,
                LayerType::LinearAttention => HybridLayerType::Recurrent,
            })
            .collect::<Vec<_>>();
        let mut layer_devices = (0..cfg.num_hidden_layers)
            .map(|layer_idx| {
                mapper
                    .device_for(layer_idx, false)
                    .unwrap_or(&real_device)
                    .clone()
            })
            .collect::<Vec<_>>();
        let mut overrides = HashMap::new();
        if let Some(ple_cfg) = &ple {
            hybrid_layer_types.push(HybridLayerType::Recurrent);
            layer_devices.push(layer_devices[ple_cfg.layer_idx].clone());
            overrides.insert(
                ple_state_layer(cfg),
                RecurrentLayerConfig {
                    conv_dim: cfg.hc_hidden_size(),
                    conv_width: ple_cfg.conv_state_len(),
                    state: RecurrentStateSpec::Opaque {
                        dims: vec![ple_cfg.context_len()],
                    },
                    recurrent_dtype: Some(DType::F32),
                },
            );
        }
        let hybrid_cache = HybridCache::new_with_recurrent_overrides(
            HybridCacheConfig {
                layer_types: hybrid_layer_types,
                max_seq_len: cfg.max_position_embeddings,
                recurrent: RecurrentLayerConfig {
                    conv_dim: cfg.linear_conv_dim(),
                    conv_width: cfg.linear_conv_kernel_dim,
                    state: RecurrentStateSpec::Gdn {
                        heads: cfg.linear_num_value_heads,
                        key_dim: cfg.linear_key_head_dim,
                        value_dim: cfg.linear_value_head_dim,
                    },
                    recurrent_dtype: Some(cfg.mamba_ssm_dtype.dtype()),
                },
            },
            vb_m.dtype(),
            &layer_devices,
            &overrides,
        )
        .map_err(|e| candle_core::Error::Msg(format!("Failed to create hybrid cache: {e}")))?;

        #[cfg(feature = "cuda")]
        let single_gpu = real_device.is_cuda()
            && (0..cfg.num_hidden_layers).all(|i| {
                mapper
                    .device_for(i, false)
                    .is_none_or(|d| d.same_device(&real_device))
            });
        #[cfg(feature = "cuda")]
        let num_layers_for_graphs = layers.len();

        Ok(Self {
            embed_tokens,
            embed_tokens_mmap,
            layers,
            final_mixer,
            layer_types,
            rotary_emb,
            qsa,
            aux_dim: qsa.aux_cache_elements_per_token(cfg.rot_dim()),
            dense_kv_cap: qsa.max_selected_tokens(),
            hc: cfg.hc_count,
            lm_head,
            cache: EitherCache::Hybrid(Arc::new(Mutex::new(hybrid_cache))),
            max_seq_len: cfg.max_position_embeddings,
            cfg: ModelConfigMetadata {
                max_seq_len: cfg.max_position_embeddings,
                num_layers: cfg.num_hidden_layers + cfg.mtp_layers(mtp.is_some()),
                hidden_size: cfg.hidden_size,
                num_attn_heads: cfg.num_attention_heads,
                num_kv_heads: cfg.num_key_value_heads,
                sliding_window: None,
                k_head_dim: cfg.head_dim,
                v_head_dim: cfg.head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
            device: real_device,
            dtype: vb.dtype(),
            mapper,
            mtp,
            store_spec_hidden: AtomicBool::new(false),
            enable_verify_rollback: AtomicBool::new(false),
            last_spec_capture: Mutex::new(None),
            last_full_capture: Mutex::new(None),
            gdn_replay_stash: Mutex::new(None),
            ple_stash: Mutex::new(None),
            tiered_moe,
            #[cfg(feature = "cuda")]
            use_paged,
            #[cfg(feature = "cuda")]
            single_gpu,
            #[cfg(feature = "cuda")]
            half_rot: cfg.rot_dim() / 2,
            #[cfg(feature = "cuda")]
            decode_graphs: Mutex::new(decode_graphs::DecodeGraphRuntime::new(
                num_layers_for_graphs,
            )),
            #[cfg(feature = "cuda")]
            verify_graphs: Mutex::new(decode_graphs::VerifyGraphRuntime::new(
                num_layers_for_graphs,
            )),
            profiler: TokenProfiler::from_env(),
        })
    }

    pub(super) fn lm_head(&self) -> &Arc<dyn QuantMethod> {
        &self.lm_head
    }

    pub(super) fn set_store_spec_hidden(&self, store: bool) {
        self.store_spec_hidden.store(store, Ordering::Relaxed);
        if !store {
            *self
                .last_spec_capture
                .lock()
                .expect("spec capture poisoned") = None;
            *self
                .last_full_capture
                .lock()
                .expect("spec capture poisoned") = None;
            if !self.enable_verify_rollback.load(Ordering::Relaxed) {
                self.clear_speculative_stash();
            }
        }
    }

    pub(super) fn set_enable_verify_rollback(&self, enable: bool) {
        self.enable_verify_rollback.store(enable, Ordering::Relaxed);
        if !enable && !self.store_spec_hidden.load(Ordering::Relaxed) {
            self.clear_speculative_stash();
        }
    }

    pub(super) fn last_spec_capture(&self) -> Option<SpecCapture> {
        self.last_spec_capture
            .lock()
            .expect("spec capture poisoned")
            .clone()
    }

    pub(super) fn last_full_capture(&self) -> Option<SpecCapture> {
        self.last_full_capture
            .lock()
            .expect("spec capture poisoned")
            .clone()
    }

    pub(super) fn take_spec_graph_state(&self) -> Option<SpecGraphState> {
        if !self.store_spec_hidden.load(Ordering::Relaxed) {
            return None;
        }
        Some(SpecGraphState {
            spec_capture: self
                .last_spec_capture
                .lock()
                .expect("spec capture poisoned")
                .take(),
            full_capture: self
                .last_full_capture
                .lock()
                .expect("spec capture poisoned")
                .take(),
            gdn_stash: self
                .gdn_replay_stash
                .lock()
                .expect("gdn stash poisoned")
                .take(),
            aux: self
                .ple_stash
                .lock()
                .expect("ple stash poisoned")
                .take()
                .map(PleStash::into_tensors)
                .unwrap_or_default(),
        })
    }

    /// Reinstalls a replayed graph's outputs; the stashes take the live batch's slots.
    pub(super) fn install_spec_graph_state(&self, state: &SpecGraphState) -> Result<()> {
        let mut gdn_stash = state.gdn_stash.clone();
        let slots = self
            .cache
            .hybrid()
            .state_indices_host()
            .map(ToOwned::to_owned);
        if let (Some(stash), Some(slots)) = (gdn_stash.as_mut(), slots.as_deref()) {
            refresh_gdn_stash_slots(stash, slots)?;
        }
        let ple_stash = match (&gdn_stash, state.aux.is_empty()) {
            (_, true) => None,
            (Some(gdn), false) => Some(PleStash::from_tensors(&state.aux, gdn.slots.clone())?),
            (None, false) => candle_core::bail!("Qwen4-Exp PLE graph stash has no slot table"),
        };
        *self
            .last_spec_capture
            .lock()
            .expect("spec capture poisoned") = state.spec_capture.clone();
        *self
            .last_full_capture
            .lock()
            .expect("spec capture poisoned") = state.full_capture.clone();
        *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = gdn_stash;
        *self.ple_stash.lock().expect("ple stash poisoned") = ple_stash;
        Ok(())
    }

    pub(super) fn clear_speculative_stash(&self) {
        *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = None;
        *self.ple_stash.lock().expect("ple stash poisoned") = None;
    }

    /// Undoes the rejected tail of the last verify: each `(batch_idx, keep_rows)` keeps only its prefix.
    pub(super) fn replay_recurrent_prefixes(&self, rows: &[(usize, usize)]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let gdn_stash = self
            .gdn_replay_stash
            .lock()
            .expect("gdn stash poisoned")
            .take()
            .ok_or_else(|| {
                candle_core::Error::msg("no GDN replay stash for speculative rollback")
            })?;
        replay_gdn_prefixes(
            &gdn_stash,
            rows,
            &mut self.cache.hybrid(),
            |idx| match &self.layers.get(idx)?.mixer {
                Mixer::Linear(gdn) => Some(gdn),
                Mixer::Attention(_) => None,
            },
        )?;
        self.rollback_ple_prefixes(rows)
    }

    pub(super) fn rollback_ple_prefixes(&self, rows: &[(usize, usize)]) -> Result<()> {
        let Some(ple) = self.ple_stash.lock().expect("ple stash poisoned").take() else {
            return Ok(());
        };
        if rows.is_empty() {
            return Ok(());
        }
        let hybrid_cache = self.cache.hybrid();
        let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get(self.layers.len()) else {
            candle_core::bail!("Qwen4-Exp PLE state pool is missing");
        };
        ple.rollback(rows, &pool.conv_state, &pool.recurrent_state)
    }

    fn gdn_transition_layers(&self) -> GdnTransitionLayers<'_> {
        GdnTransitionLayers {
            layers: self
                .layers
                .iter()
                .enumerate()
                .filter_map(|(idx, layer)| match &layer.mixer {
                    Mixer::Linear(gdn) => Some((idx, gdn)),
                    Mixer::Attention(_) => None,
                })
                .collect(),
            dtype: self.dtype,
            device: &self.device,
        }
    }

    pub(super) fn supports_recurrent_speculative_transitions(&self) -> bool {
        self.gdn_transition_layers().supported(&self.cache.hybrid())
    }

    pub(super) fn reserve_recurrent_transition_storage(&self) -> Result<bool> {
        self.gdn_transition_layers()
            .reserve(&mut self.cache.hybrid())
    }

    pub(super) fn reserve_recurrent_decode_deferred_storage(&self) -> Result<bool> {
        crate::gdn::reserve_deferred_decode_state(
            &mut self.cache.hybrid(),
            self.gdn_transition_layers().layers,
            self.dtype,
        )
    }

    pub(super) fn disable_recurrent_decode_deferred_storage(&self) -> Result<bool> {
        self.cache.hybrid().disable_gdn_deferred_state()
    }

    pub(super) fn apply_current_recurrent_transitions(&self) -> Result<bool> {
        self.gdn_transition_layers()
            .apply_pending_for_current_batch(&self.cache.hybrid())
    }

    pub(super) fn flush_current_recurrent_state(&self) -> Result<()> {
        let cache = self.cache.hybrid();
        let has_slots = cache
            .state_indices()
            .is_some_and(|slots| slots.elem_count() != 0);
        if has_slots
            && cache.uses_recurrent_transition_log()
            && !self
                .gdn_transition_layers()
                .apply_pending_for_current_batch(&cache)?
        {
            candle_core::bail!("Qwen4-Exp pending recurrent transitions cannot be applied");
        }
        cache.materialize_deferred_state_for_current_batch()?;
        Ok(())
    }

    pub(super) fn flush_recurrent_transitions_for_sequences(
        &self,
        seq_ids: &[usize],
    ) -> Result<()> {
        let cache = self.cache.hybrid();
        let slots = cache.recurrent_slots_for_sequences(seq_ids);
        if cache.uses_recurrent_transition_log()
            && !self
                .gdn_transition_layers()
                .apply_pending_for_slots(&cache, &slots)?
            && !slots.is_empty()
        {
            candle_core::bail!("Qwen4-Exp pending recurrent transitions cannot be applied");
        }
        cache.materialize_deferred_state_for_slots(&slots)?;
        Ok(())
    }

    /// Publishes every row's accepted prefix to the transition log; `false` means the stash needs a replay.
    pub(super) fn stage_recurrent_prefixes(&self, rows: &[SpeculativeCommitRow]) -> Result<bool> {
        if rows.is_empty() {
            return Ok(true);
        }
        let Some(stash) = self
            .gdn_replay_stash
            .lock()
            .expect("gdn stash poisoned")
            .clone()
        else {
            candle_core::bail!("no GDN transition stash for speculative commit");
        };
        self.gdn_transition_layers()
            .stage_prefixes(&self.cache.hybrid(), &stash, rows)
    }

    pub(super) fn snapshot_unpaged_qsa_aux_state(
        &self,
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
        #[cfg(feature = "cuda")]
        {
            if self.use_paged {
                return Ok(None);
            }
            let mut layers = Vec::new();
            for (i, layer) in self.layers.iter().enumerate() {
                if let Mixer::Attention(attn) = &layer.mixer {
                    if let Some(snap) = attn.snapshot_unpaged_state()? {
                        layers.push((i, snap));
                    }
                }
            }
            let mtp_snap = match &self.mtp {
                Some(m) => m.snapshot_contiguous_state()?,
                None => None,
            };
            if layers.is_empty() && mtp_snap.is_none() {
                Ok(None)
            } else {
                Ok(Some(Arc::new(Qwen4ExpUnpagedAuxSnapshot {
                    layers,
                    mtp: mtp_snap,
                })))
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            Ok(None)
        }
    }

    pub(super) fn restore_unpaged_qsa_aux_state(
        &self,
        state: &(dyn std::any::Any + Send + Sync),
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            if self.use_paged {
                return Ok(());
            }
            let Some(snaps) = state.downcast_ref::<Qwen4ExpUnpagedAuxSnapshot>() else {
                return Ok(());
            };
            for (i, snap) in &snaps.layers {
                if let Some(layer) = self.layers.get(*i) {
                    if let Mixer::Attention(attn) = &layer.mixer {
                        attn.restore_unpaged_state(snap);
                    }
                }
            }
            if let (Some(m), Some(mtp_snap)) = (&self.mtp, &snaps.mtp) {
                m.restore_contiguous_state(mtp_snap)?;
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = state;
            Ok(())
        }
    }

    pub(super) fn commit_or_rollback_qsa_verify(
        &self,
        rows: &[SpeculativeCommitRow],
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            if self.use_paged || rows.is_empty() {
                return Ok(());
            }
            let accepted_all = rows.iter().all(|r| r.accepted_all);
            let keep_rows = rows.iter().map(|r| r.keep_rows).min().unwrap_or(0);
            for layer in &self.layers {
                if let Mixer::Attention(attn) = &layer.mixer {
                    attn.commit_or_rollback_unpaged_verify(keep_rows, accepted_all)?;
                }
            }
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = rows;
            Ok(())
        }
    }

    /// The decode step is graph-capturable unless PLE rows or routed experts cross to the host.
    #[cfg(feature = "cuda")]
    pub fn supports_decode_graphs(&self) -> bool {
        self.tiered_moe.is_none()
            && self
                .layers
                .iter()
                .all(|layer| !layer.moe.expert_device.is_cpu())
            && self
                .layers
                .iter()
                .filter_map(|layer| layer.ple.as_ref())
                .all(PleLayer::gathers_on_device)
    }

    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        if let Some(mmap_emb) = &self.embed_tokens_mmap {
            let mut out_shape = input_ids.dims().to_vec();
            out_shape.push(self.cfg.hidden_size);
            let ids_u32 = if input_ids.dtype() == DType::U32 {
                input_ids.flatten_all()?.to_vec1::<u32>()?
            } else {
                input_ids
                    .to_dtype(DType::U32)?
                    .flatten_all()?
                    .to_vec1::<u32>()?
            };
            let rows: Vec<u64> = ids_u32.into_iter().map(u64::from).collect();
            #[cfg(feature = "cuda")]
            if rows.len() == 1
                && input_ids.dims() == [1, 1]
                && self.single_gpu
                && self.dtype == DType::BF16
                && !self.store_spec_hidden.load(Ordering::Relaxed)
            {
                if let Device::Cuda(cuda_dev) = &self.device {
                    let emb_cpu = mmap_emb.gather_host(&rows, &Device::Cpu)?;
                    let mut rt = self.decode_graphs.lock().expect("decode graphs poisoned");
                    if rt.enabled {
                        if let Some(scratch) = rt.scratch.as_mut() {
                            let stream = cuda_dev.cuda_stream();
                            if scratch.copy_xs_cpu_bf16_async(&emb_cpu, &stream)? {
                                return Ok(scratch.g_xs_in.clone());
                            }
                        }
                    }
                    drop(rt);
                    return emb_cpu
                        .to_dtype(self.dtype)?
                        .to_device(&self.device)?
                        .reshape(out_shape);
                }
            }
            if rows.len() <= 16 {
                return mmap_emb
                    .gather_host(&rows, &Device::Cpu)?
                    .to_dtype(self.dtype)?
                    .to_device(&self.device)?
                    .reshape(out_shape);
            }
            return mmap_emb
                .gather_host(&rows, &self.device)?
                .to_dtype(self.dtype)?
                .reshape(out_shape);
        }
        self.embed_tokens
            .as_ref()
            .expect("embed_tokens present")
            .embedding_forward(input_ids, self.dtype.into())
    }

    /// `(start, len)` of every logical sequence on the flattened token axis of `xs: [b, s, h]`.
    fn sequence_spans(xs: &Tensor, ctx: &ModelForwardContext<'_>) -> Result<Vec<(usize, usize)>> {
        let (batch, seq_len, _) = xs.dims3()?;
        let query_lens = ctx
            .paged_input_metadata()
            .and_then(|metadata| metadata.query_lens.clone());
        if ctx.flash_params().packed {
            let query_lens = query_lens.ok_or_else(|| {
                candle_core::Error::msg("packed Qwen4-Exp prefill requires query lengths")
            })?;
            let mut start = 0;
            return Ok(query_lens
                .into_iter()
                .map(|len| {
                    let span = (start, len);
                    start += len;
                    span
                })
                .collect());
        }
        Ok((0..batch)
            .map(|b| {
                let len = query_lens
                    .as_ref()
                    .and_then(|lens| lens.get(b).copied())
                    .unwrap_or(seq_len)
                    .min(seq_len);
                (b * seq_len, len)
            })
            .collect())
    }

    /// Kv length after this step of every logical sequence.
    fn kv_lens(spans: &[(usize, usize)], ctx: &ModelForwardContext<'_>) -> Vec<usize> {
        if let Some(lens) = ctx
            .paged_input_metadata()
            .and_then(|metadata| metadata.full_paged_context_lens_cpu.clone())
            .filter(|lens| lens.len() == spans.len())
        {
            return lens;
        }
        let offsets = ctx.seqlen_offsets();
        spans
            .iter()
            .enumerate()
            .map(|(i, (_, len))| offsets.get(i).copied().unwrap_or(0) + len)
            .collect()
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_decode_layers_graphed(
        &self,
        xs: &Tensor,
        input_ids: &Tensor,
        position_ids: &Tensor,
        attention_mask: &DeviceMappedMask,
        hybrid_cache: &mut std::sync::MutexGuard<'_, HybridCache>,
        recurrent_metadata: &crate::pipeline::RecurrentMetadata,
        ctx: &ModelForwardContext<'_>,
        mode: QsaMode,
        positions: &[Option<usize>],
        spans: &[(usize, usize)],
        kv_lens: &[usize],
        rectangular: bool,
        fuse_final_lm_head: bool,
        prof_decode: bool,
    ) -> Result<Option<GraphedDecodeOutput>> {
        use decode_graphs::{
            capture_and_launch, capture_stateless, capture_stateless_returning, copy_d2d_async,
            copy_d2d_async_to_ptr, tensor_cuda_ptr_bytes, CapturedGdnPreMoe, DecodeGraphScratch,
            GdnPreMoeKey,
        };

        let Some(engine) = &self.tiered_moe else {
            return Ok(None);
        };
        let Device::Cuda(cuda_dev) = &self.device else {
            return Ok(None);
        };
        let mut rt = self.decode_graphs.lock().expect("decode graphs poisoned");
        if !rt.enabled {
            return Ok(None);
        }
        if !rt.warmup_done {
            // Run one eager decode step first so cuBLAS handles, GDN/HC/router modules, and
            // deferred state buffers are fully initialized prior to CUDA Graph capture.
            rt.warmup_done = true;
            return Ok(None);
        }
        let Some((d_gpu_partial, d_cpu_partial)) = engine.vram_decode_partial_tensors() else {
            return Ok(None);
        };
        let Some(d2h_pack) = engine.vram_decode_d2h_pack_info() else {
            return Ok(None);
        };

        let stream = cuda_dev.cuda_stream();
        let d_gpu_ptr = tensor_cuda_ptr_bytes(&d_gpu_partial, &stream)?.0;
        let d_cpu_ptr = tensor_cuda_ptr_bytes(&d_cpu_partial, &stream)?.0;
        let need_reinit = match &rt.scratch {
            Some(s) => {
                s.d_gpu_partial_ptr != d_gpu_ptr
                    || s.d_cpu_partial_ptr != d_cpu_ptr
                    || s.d_d2h_pack_ptr != d2h_pack.0
                    || s.d2h_pack_bytes != d2h_pack.1
                    || s.d2h_pack_topk != d2h_pack.2
            }
            None => true,
        };
        if need_reinit {
            let topk = self
                .layers
                .first()
                .map_or(8, |l| l.moe.num_experts_per_tok);
            let qsa_dims = self
                .layers
                .iter()
                .find_map(|l| match &l.mixer {
                    Mixer::Attention(a) => Some((
                        a.num_heads(),
                        a.num_kv_heads(),
                        a.head_dim(),
                        a.qsa_cfg().n_heads,
                        a.qsa_cfg().head_dim,
                    )),
                    Mixer::Linear(_) => None,
                })
                .unwrap_or((1, 1, 1, 1, 1));
            let ple_embed_dim = self
                .layers
                .iter()
                .find_map(|l| l.ple.as_ref().map(|p| p.embed_dim()));
            rt.scratch = Some(DecodeGraphScratch::new(
                &self.device,
                &stream,
                self.dtype,
                self.hc,
                self.cfg.hidden_size,
                topk,
                self.half_rot,
                qsa_dims,
                ple_embed_dim,
                d_gpu_partial,
                d_cpu_partial,
                d2h_pack,
            )?);
            rt.setup_graph = None;
            rt.final_lm_head = None;
            for lg in &mut rt.layers {
                *lg = Default::default();
            }
        }

        let decode_graphs::DecodeGraphRuntime {
            scratch,
            setup_graph,
            final_lm_head,
            layers: layer_graphs,
            logged_capture,
            ..
        } = &mut *rt;
        let scratch = scratch.as_mut().expect("scratch initialized");
        scratch.advance_scalar_ring();

        // Keep persistent `[1]` U32 slot index tensor in sync (0 work during steady-state decode;
        // async pinned H2D on slot change).
        if let Some(slot) = recurrent_metadata
            .state_indices_host()
            .and_then(|s| s.first().copied())
        {
            if scratch.cached_slot_idx != Some(slot) {
                scratch.write_slot_idx_async(slot, &stream)?;
                scratch.cached_slot_idx = Some(slot);
            }
        } else if let Some(indices) = hybrid_cache.state_indices_for_layer(0)? {
            copy_d2d_async(&scratch.g_slot_idx, &indices, &stream)?;
            scratch.cached_slot_idx = None;
        } else {
            return Ok(None);
        }

        let n_layers = self.layers.len();
        let hidden = self.cfg.hidden_size;

        // Async PLE prefetch BEFORE `setup_graph` while the GPU stream is empty: `ple_hash` only
        // reads `input_ids`, `g_slot_idx`, and `pool.recurrent_state` (zero dependency on cos/sin,
        // res, kv_lens, or slot_mapping), so its 64-byte D2H never waits behind setup kernels!
        let ple_prefetch_plan: Option<(usize, Vec<u64>)> = {
            let mut plan = None;
            for (idx, l) in self.layers.iter().enumerate() {
                if idx > 0 {
                    if let Some(ple) = &l.ple {
                        if !ple.gathers_on_device() {
                            let t_ple_hash = prof_decode.then(Instant::now);
                            let input_ids_dev = if input_ids.device().same_device(&self.device)
                                && input_ids.dtype() == DType::U32
                            {
                                input_ids.clone()
                            } else if input_ids.device().is_cpu() && input_ids.elem_count() == 1 {
                                let tok = if input_ids.dtype() == DType::U32 {
                                    input_ids.flatten_all()?.to_vec1::<u32>()?[0]
                                } else {
                                    input_ids
                                        .to_dtype(DType::U32)?
                                        .flatten_all()?
                                        .to_vec1::<u32>()?[0]
                                };
                                scratch.write_input_id_async(tok, &stream)?;
                                scratch.g_input_id_u32.clone()
                            } else {
                                input_ids.to_device(&self.device)?
                            };
                            let Some(HybridLayerCache::Recurrent(pool)) =
                                hybrid_cache.get_mut(n_layers)
                            else {
                                candle_core::bail!("Qwen4-Exp PLE state pool is missing");
                            };
                            let state = PleState {
                                conv: &pool.conv_state,
                                history: &pool.recurrent_state,
                                slots: &scratch.g_slot_idx,
                            };
                            let ple_layout =
                                crate::cuda::qwen4_exp::TokenLayout::rectangular(1, 1);
                            let rows = ple.compute_decode_rows(
                                &input_ids_dev,
                                &state,
                                &ple_layout,
                            )?;
                            if let Some(t0) = t_ple_hash {
                                self.profiler
                                    .ple_us
                                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                            }
                            plan = Some((idx, rows));
                        }
                    }
                    break;
                }
            }
            plan
        };

        let mut has_pending_norm = false;
        let mut any_layer_executed = false;
        let mut deferred_post_from: Option<usize> = None;

        let loop_res: Result<()> = rayon::in_place_scope(|scope| {
            let ple_dtype = self.dtype;
            let mut ple_rx: Option<(usize, std::sync::mpsc::Receiver<Result<Tensor>>)> =
                if let Some((ple_idx, rows)) = ple_prefetch_plan {
                    let ple_ref = self.layers[ple_idx].ple.as_ref().expect("ple checked");
                    let (tx, rx) = std::sync::mpsc::sync_channel(1);
                    scope.spawn(move |_| {
                        let _ = tx.send(ple_ref.gather_host_to_cpu(&rows, ple_dtype));
                    });
                    Some((ple_idx, rx))
                } else {
                    None
                };

            // Run graphed setup (`xs.repeat` -> `g_res_in` + `compute_cos_sin` -> `g_cos`/`g_sin`)
            // and zero-alloc async pinned scalar updates (`g_kv_len_1d`, `g_slot_mapping_1d`) in
            // parallel with the background PLE mmap gather!
            let t_gsetup = prof_decode.then(Instant::now);
            let use_graphed_setup = position_ids.dims() == [3, 1, 1]
                && position_ids.dtype() == DType::I64
                && position_ids.device().same_device(&self.device);
            if use_graphed_setup {
                copy_d2d_async(&scratch.g_xs_in, xs, &stream)?;
                copy_d2d_async(&scratch.g_pos_ids, position_ids, &stream)?;
                if let Some(g) = setup_graph.as_ref() {
                    g.launch_unchecked()?;
                } else {
                    let g = capture_stateless(cuda_dev, || {
                        let res = scratch.g_xs_in.repeat((1, 1, self.hc))?;
                        copy_d2d_async(&scratch.g_res_in, &res, &stream)?;
                        let (cos, sin) =
                            self.rotary_emb.compute_cos_sin(&scratch.g_pos_ids, self.dtype)?;
                        copy_d2d_async(&scratch.g_cos, &cos, &stream)?;
                        copy_d2d_async(&scratch.g_sin, &sin, &stream)?;
                        Ok(())
                    })?;
                    *setup_graph = Some(g);
                }
            } else {
                let (cos, sin) = self.rotary_emb.compute_cos_sin(position_ids, self.dtype)?;
                let res = xs.repeat((1, 1, self.hc))?;
                copy_d2d_async(&scratch.g_res_in, &res, &stream)?;
                copy_d2d_async(&scratch.g_cos, &cos.to_device(&self.device)?, &stream)?;
                copy_d2d_async(&scratch.g_sin, &sin.to_device(&self.device)?, &stream)?;
            }
            let g_cos_sin = (scratch.g_cos.clone(), scratch.g_sin.clone());

            let layout = if rectangular {
                crate::cuda::qwen4_exp::TokenLayout::rectangular(1, 1)
            } else if spans == [(0, 1)] && kv_lens.len() == 1 {
                scratch.write_kv_len_async(kv_lens[0] as u32, &stream)?;
                crate::cuda::qwen4_exp::TokenLayout::decode_1tok(scratch.g_kv_len_1d.clone())
            } else {
                crate::cuda::qwen4_exp::TokenLayout::from_host(spans, kv_lens, 1, &self.device)?
            };
            let has_slot_mapping_1d = !ctx.is_paged();
            if has_slot_mapping_1d {
                let pos_i64 = positions[0].map_or(-1i64, |p| p as i64);
                scratch.write_slot_mapping_async(pos_i64, &stream)?;
            }
            if let Some(t0) = t_gsetup {
                self.profiler
                    .setup_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }

            for (i, layer) in self.layers.iter().enumerate() {
                let lg = &mut layer_graphs[i];

                // 1. PLE (runs via cached CUDA Graph on layer 1, overlapping host gather with layer 0!).
                if let Some(ple) = &layer.ple {
                    debug_assert!(deferred_post_from.is_none());
                    let t_ple = prof_decode.then(Instant::now);
                    if ple_rx.as_ref().is_some_and(|(idx, _)| *idx == i)
                        && scratch.g_ple_emb.is_some()
                        && scratch.cached_slot_idx.is_some()
                    {
                        let Some(HybridLayerCache::Recurrent(pool)) =
                            hybrid_cache.get_mut(n_layers)
                        else {
                            candle_core::bail!("Qwen4-Exp PLE state pool is missing");
                        };
                        let (_, rx) = ple_rx.take().unwrap();
                        let emb_cpu = rx.recv().map_err(|_| {
                            candle_core::Error::msg("PLE async prefetch channel closed")
                        })??;
                        scratch.copy_ple_emb_cpu_async(&emb_cpu, &stream)?;
                        let conv_ptr = tensor_cuda_ptr_bytes(&pool.conv_state, &stream)?.0;
                        let hit = lg.ple_decode.as_ref().is_some_and(|(_, cp)| *cp == conv_ptr);
                        if hit {
                            lg.ple_decode.as_ref().unwrap().0.launch_unchecked()?;
                        } else {
                            let ple_layout =
                                crate::cuda::qwen4_exp::TokenLayout::rectangular(1, 1);
                            let g_ple_emb = scratch.g_ple_emb.as_ref().unwrap();
                            let state = PleState {
                                conv: &pool.conv_state,
                                history: &pool.recurrent_state,
                                slots: &scratch.g_slot_idx,
                            };
                            let graph = capture_and_launch(cuda_dev, || {
                                let ple_out = ple.forward_with_device_emb(
                                    &scratch.g_res_in,
                                    g_ple_emb,
                                    &state,
                                    &ple_layout,
                                )?;
                                copy_d2d_async(&scratch.g_res_in, &ple_out, &stream)?;
                                Ok(())
                            })?;
                            lg.ple_decode = Some((graph, conv_ptr));
                        }
                    } else {
                        let indices = hybrid_cache
                            .state_indices_for_layer(n_layers)?
                            .ok_or_else(|| candle_core::Error::msg("PLE state indices are missing"))?;
                        let Some(HybridLayerCache::Recurrent(pool)) =
                            hybrid_cache.get_mut(n_layers)
                        else {
                            candle_core::bail!("Qwen4-Exp PLE state pool is missing");
                        };
                        let state = PleState {
                            conv: &pool.conv_state,
                            history: &pool.recurrent_state,
                            slots: &indices,
                        };
                        let ple_out = if ple_rx.as_ref().is_some_and(|(idx, _)| *idx == i) {
                            let (_, rx) = ple_rx.take().unwrap();
                            let emb_cpu = rx.recv().map_err(|_| {
                                candle_core::Error::msg("PLE async prefetch channel closed")
                            })??;
                            ple.forward_with_prefetched_emb(
                                &scratch.g_res_in,
                                &emb_cpu,
                                &state,
                                &layout,
                            )?
                        } else {
                            let input_ids_dev = if input_ids.device().same_device(&self.device)
                                && input_ids.dtype() == DType::U32
                            {
                                input_ids.clone()
                            } else {
                                input_ids.to_device(&self.device)?
                            };
                            ple.forward(
                                &scratch.g_res_in,
                                &input_ids_dev,
                                &state,
                                &PleBatch {
                                    seqs: spans,
                                    layout: Some(&layout),
                                },
                                None,
                            )?
                        };
                        copy_d2d_async(&scratch.g_res_in, &ple_out, &stream)?;
                    }
                    has_pending_norm = false;
                    if let Some(t0) = t_ple {
                        self.profiler
                            .ple_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    }
                    any_layer_executed = true;
                }

                // 2. Pre-MoE: Fused [PostMoE(i-1) + GDN+HC+Router+Pack(i)] mega-graph (30 layers)
                //    or Fused [PostMoE(i-1) + QSA-Pre(i)] + Eager QSA + PostRouter Graph (10 layers).
                let topk_cfg = crate::ops::MoeRouterTopKConfig {
                    top_k: layer.moe.num_experts_per_tok,
                    score_function: crate::ops::MoeRouterScoreFunction::Softmax,
                    selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                    renormalize: layer.moe.norm_topk_prob,
                    norm_min: 0.0,
                    output_scale: 1.0,
                    logit_clip: None,
                };
                let prev_post = deferred_post_from.take();
                let fused_prev_post = prev_post.is_some();

                match &layer.mixer {
                    Mixer::Linear(gdn) => {
                        let t_gdn = prof_decode.then(Instant::now);
                        let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(i)
                        else {
                            candle_core::bail!("Hybrid cache layer {i} is not recurrent");
                        };
                        let conv_ptr = tensor_cuda_ptr_bytes(&pool.conv_state, &stream)?.0;
                        let rec_ptr = tensor_cuda_ptr_bytes(&pool.recurrent_state, &stream)?.0;
                        let def_ptr = match pool.deferred_state() {
                            Some(d) => tensor_cuda_ptr_bytes(&d.key, &stream)?.0,
                            None => 0,
                        };
                        let key = GdnPreMoeKey {
                            conv_ptr,
                            rec_ptr,
                            def_ptr,
                            layout: std::mem::discriminant(&pool.state_layout()),
                            has_pending_norm,
                            fused_prev_post,
                        };
                        let hit = lg
                            .gdn_pre_moe
                            .as_ref()
                            .is_some_and(|c| c.key == key);
                        if hit {
                            lg.gdn_pre_moe.as_ref().unwrap().graph.launch_unchecked()?;
                        } else {
                            let prev_layer = prev_post.map(|p| &self.layers[p]);
                            let graph = capture_and_launch(cuda_dev, || {
                                let (res_in_cur, xn) = if let Some(prev) = prev_layer {
                                    // Fused PostMoE(i-1) directly into PreMoE(i): ZERO g_res_in/g_xn_in D2D!
                                    let routed = (&scratch.d_gpu_partial + &scratch.d_cpu_partial)?
                                        .to_dtype(self.dtype)?
                                        .reshape((1, 1, hidden))?;
                                    let out_prev = crate::layers::sigmoid_gated_add(
                                        &routed,
                                        &scratch.g_shared_out,
                                        &scratch.g_shared_gate,
                                    )?;
                                    let (next_res, next_xn) = prev.mlp_hc.combine(
                                        &scratch.g_res_mid,
                                        &out_prev,
                                        &scratch.g_mlp_inject,
                                        Some(&layer.attn_hc),
                                    )?;
                                    let xn = match next_xn {
                                        Some(x) => x,
                                        None => layer.attn_hc.norm(&next_res)?,
                                    };
                                    (next_res, xn)
                                } else {
                                    let xn = if has_pending_norm {
                                        scratch.g_xn_in.clone()
                                    } else {
                                        layer.attn_hc.norm(&scratch.g_res_in)?
                                    };
                                    (scratch.g_res_in.clone(), xn)
                                };
                                let (h_attn, attn_inject) = layer.attn_hc.mix_and_inject(&xn)?;
                                let mut gdn_cache = GdnLayerCache::checkout(
                                    pool,
                                    &scratch.g_slot_idx,
                                    RecurrentBatchKind::Decode,
                                )?;
                                let out_attn = gdn.forward_with_stash(
                                    &h_attn,
                                    &mut gdn_cache,
                                    RecurrentBatchKind::Decode,
                                    1,
                                    false,
                                    None,
                                )?;
                                let (res_mid, xn_mid) = layer.attn_hc.combine(
                                    &res_in_cur,
                                    &out_attn,
                                    &attn_inject,
                                    Some(&layer.mlp_hc),
                                )?;
                                let xn_mid = match xn_mid {
                                    Some(x) => x,
                                    None => layer.mlp_hc.norm(&res_mid)?,
                                };
                                let (h_mlp, mlp_inject) = layer.mlp_hc.mix_and_inject(&xn_mid)?;
                                let h_mlp_flat = h_mlp.reshape((1, hidden))?;
                                let router_logits =
                                    crate::layers::router_linear(&layer.moe.gate, &h_mlp_flat)?;
                                let topk =
                                    crate::ops::moe_router_topk(&router_logits, topk_cfg, None, None)?;
                                let ids_u32 = if topk.indices.dtype() == DType::U32 {
                                    topk.indices
                                } else {
                                    topk.indices.to_dtype(DType::U32)?
                                };
                                let w_f32 = if topk.values.dtype() == DType::F32 {
                                    topk.values
                                } else {
                                    topk.values.to_dtype(DType::F32)?
                                };
                                copy_d2d_async(&scratch.g_res_mid, &res_mid, &stream)?;
                                copy_d2d_async(&scratch.g_mlp_inject, &mlp_inject, &stream)?;
                                copy_d2d_async(&scratch.g_h_mlp, &h_mlp, &stream)?;
                                // Pack directly into d_d2h_pack_ptr (skips redundant g_topk_ids/weights D2D!).
                                let x_bytes = (hidden * 2) as u64;
                                let ids_bytes = (scratch.d2h_pack_topk * 4) as u64;
                                copy_d2d_async_to_ptr(scratch.d_d2h_pack_ptr, &h_mlp, &stream)?;
                                copy_d2d_async_to_ptr(
                                    scratch.d_d2h_pack_ptr + x_bytes,
                                    &ids_u32,
                                    &stream,
                                )?;
                                copy_d2d_async_to_ptr(
                                    scratch.d_d2h_pack_ptr + x_bytes + ids_bytes,
                                    &w_f32,
                                    &stream,
                                )?;
                                Ok(())
                            })?;
                            lg.gdn_pre_moe = Some(CapturedGdnPreMoe { key, graph });
                        }
                        if let Some(t0) = t_gdn {
                            self.profiler
                                .gdn_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        }
                    }
                    Mixer::Attention(attn) => {
                        let t_qsa = prof_decode.then(Instant::now);
                        let pre_hit = lg
                            .qsa_pre
                            .as_ref()
                            .is_some_and(|(_, pend, fused)| {
                                *pend == has_pending_norm && *fused == fused_prev_post
                            });
                        if pre_hit {
                            lg.qsa_pre.as_ref().unwrap().0.launch_unchecked()?;
                        } else {
                            let prev_layer = prev_post.map(|p| &self.layers[p]);
                            let graph = capture_stateless(cuda_dev, || {
                                let xn = if let Some(prev) = prev_layer {
                                    let routed = (&scratch.d_gpu_partial + &scratch.d_cpu_partial)?
                                        .to_dtype(self.dtype)?
                                        .reshape((1, 1, hidden))?;
                                    let out_prev = crate::layers::sigmoid_gated_add(
                                        &routed,
                                        &scratch.g_shared_out,
                                        &scratch.g_shared_gate,
                                    )?;
                                    let (next_res, next_xn) = prev.mlp_hc.combine(
                                        &scratch.g_res_mid,
                                        &out_prev,
                                        &scratch.g_mlp_inject,
                                        Some(&layer.attn_hc),
                                    )?;
                                    copy_d2d_async(&scratch.g_res_in, &next_res, &stream)?;
                                    match next_xn {
                                        Some(x) => x,
                                        None => layer.attn_hc.norm(&next_res)?,
                                    }
                                } else if has_pending_norm {
                                    scratch.g_xn_in.clone()
                                } else {
                                    layer.attn_hc.norm(&scratch.g_res_in)?
                                };
                                let (h_attn, attn_inject) = layer.attn_hc.mix_and_inject(&xn)?;
                                let proj =
                                    attn.project_qkv_and_index_with_rotated_q(&h_attn, &g_cos_sin)?;
                                copy_d2d_async(&scratch.g_attn_inject, &attn_inject, &stream)?;
                                copy_d2d_async(&scratch.g_qsa_q, &proj.q, &stream)?;
                                copy_d2d_async(&scratch.g_qsa_k, &proj.k, &stream)?;
                                copy_d2d_async(&scratch.g_qsa_v, &proj.v, &stream)?;
                                copy_d2d_async(&scratch.g_qsa_gate, &proj.gate, &stream)?;
                                copy_d2d_async(&scratch.g_qsa_idx_q, &proj.index_q, &stream)?;
                                copy_d2d_async(&scratch.g_qsa_raw_k, &proj.raw_key, &stream)?;
                                Ok(())
                            })?;
                            lg.qsa_pre = Some((graph, has_pending_norm, fused_prev_post));
                        }

                        let Some(HybridLayerCache::Attention(kv_cache)) = hybrid_cache.get_mut(i)
                        else {
                            candle_core::bail!("Hybrid cache layer {i} is not an attention cache");
                        };
                        let proj = QsaProjected {
                            q: scratch.g_qsa_q.clone(),
                            k: scratch.g_qsa_k.clone(),
                            v: scratch.g_qsa_v.clone(),
                            gate: scratch.g_qsa_gate.clone(),
                            index_q: scratch.g_qsa_idx_q.clone(),
                            raw_key: scratch.g_qsa_raw_k.clone(),
                            index_q_rotated: true,
                        };
                        let step = QsaStep {
                            mode,
                            positions,
                            layout: Some(&layout),
                            slot_mapping_1d: has_slot_mapping_1d
                                .then_some(&scratch.g_slot_mapping_1d),
                            cos_sin_aux: Some((&scratch.g_cos_aux, &scratch.g_sin_aux)),
                            out_scratch: Some(&scratch.g_qsa_y),
                            save_verify_stash: false,
                        };
                        let y = attn.attend_projected(
                            &proj,
                            &g_cos_sin,
                            &attention_mask.get(&self.device),
                            Some(kv_cache),
                            ctx.paged_layer(i),
                            ctx.flash_params(),
                            &step,
                        )?;
                        if tensor_cuda_ptr_bytes(&y, &stream)?.0 != scratch.g_qsa_y_ptr {
                            copy_d2d_async(&scratch.g_qsa_y, &y, &stream)?;
                        }

                        if let Some(graph) = &lg.qsa_post_router {
                            graph.launch_unchecked()?;
                        } else {
                            let graph = capture_stateless(cuda_dev, || {
                                let o =
                                    attn.finish_gated_o_proj(&scratch.g_qsa_y, &scratch.g_qsa_gate)?;
                                let (res_mid, xn_mid) = layer.attn_hc.combine(
                                    &scratch.g_res_in,
                                    &o,
                                    &scratch.g_attn_inject,
                                    Some(&layer.mlp_hc),
                                )?;
                                let xn_mid = match xn_mid {
                                    Some(x) => x,
                                    None => layer.mlp_hc.norm(&res_mid)?,
                                };
                                let (h_mlp, mlp_inject) = layer.mlp_hc.mix_and_inject(&xn_mid)?;
                                let h_mlp_flat = h_mlp.reshape((1, hidden))?;
                                let router_logits =
                                    crate::layers::router_linear(&layer.moe.gate, &h_mlp_flat)?;
                                let topk =
                                    crate::ops::moe_router_topk(&router_logits, topk_cfg, None, None)?;
                                let ids_u32 = if topk.indices.dtype() == DType::U32 {
                                    topk.indices
                                } else {
                                    topk.indices.to_dtype(DType::U32)?
                                };
                                let w_f32 = if topk.values.dtype() == DType::F32 {
                                    topk.values
                                } else {
                                    topk.values.to_dtype(DType::F32)?
                                };
                                copy_d2d_async(&scratch.g_res_mid, &res_mid, &stream)?;
                                copy_d2d_async(&scratch.g_mlp_inject, &mlp_inject, &stream)?;
                                copy_d2d_async(&scratch.g_h_mlp, &h_mlp, &stream)?;
                                let x_bytes = (hidden * 2) as u64;
                                let ids_bytes = (scratch.d2h_pack_topk * 4) as u64;
                                copy_d2d_async_to_ptr(scratch.d_d2h_pack_ptr, &h_mlp, &stream)?;
                                copy_d2d_async_to_ptr(
                                    scratch.d_d2h_pack_ptr + x_bytes,
                                    &ids_u32,
                                    &stream,
                                )?;
                                copy_d2d_async_to_ptr(
                                    scratch.d_d2h_pack_ptr + x_bytes + ids_bytes,
                                    &w_f32,
                                    &stream,
                                )?;
                                Ok(())
                            })?;
                            lg.qsa_post_router = Some(graph);
                        }
                        if let Some(t0) = t_qsa {
                            self.profiler
                                .qsa_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        }
                    }
                }

                // 3. Hybrid Tier-1 VRAM (8-bucket direct-ptr graph) + Tier-2/2.5 CPU MoE overlapped with SharedExpert Graph.
                let t_moe = prof_decode.then(Instant::now);
                let shared_slot = &mut lg.shared_expert;
                let did_partials = engine.forward_overlapped_cuda_decode_partials_pre_d2h(
                    i,
                    &scratch.g_h_mlp_flat,
                    &scratch.g_topk_ids,
                    &scratch.g_topk_weights,
                    layer.moe.num_experts_per_tok,
                    || {
                        if let Some(g) = shared_slot.as_ref() {
                            g.launch_unchecked()
                        } else {
                            let g = capture_stateless(cuda_dev, || {
                                let shared_gate = crate::layers::router_linear(
                                    &layer.moe.shared_expert_gate,
                                    &scratch.g_h_mlp_flat,
                                )?
                                .reshape((1, 1, 1))?;
                                let shared_out = layer.moe.shared_expert.forward(&scratch.g_h_mlp)?;
                                copy_d2d_async(&scratch.g_shared_out, &shared_out, &stream)?;
                                copy_d2d_async(&scratch.g_shared_gate, &shared_gate, &stream)?;
                                Ok(())
                            })?;
                            *shared_slot = Some(g);
                            Ok(())
                        }
                    },
                )?;
                if did_partials.is_none() {
                    if any_layer_executed {
                        candle_core::bail!(
                            "Qwen4ExpTextModel: VRAM decode partials became unavailable mid-forward at layer {i}"
                        );
                    }
                    return Ok(());
                }

                // 4. Fuse PostMoE(i) directly into PreMoE(i+1) whenever layer i+1 has no PLE,
                //    or into the fused `final_lm_head` graph on the last layer!
                let fuse_into_next = (i + 1 < n_layers && self.layers[i + 1].ple.is_none())
                    || (i + 1 == n_layers && fuse_final_lm_head);
                if fuse_into_next {
                    deferred_post_from = Some(i);
                    has_pending_norm = true;
                } else {
                    let next = match self.layers.get(i + 1) {
                        Some(next) if next.ple.is_none() => Some(&next.attn_hc),
                        Some(_) => None,
                        None => Some(&self.final_mixer),
                    };
                    let writes_xn = next.is_some();
                    let post_hit = lg
                        .post_moe
                        .as_ref()
                        .is_some_and(|(_, w)| *w == writes_xn);
                    if post_hit {
                        lg.post_moe.as_ref().unwrap().0.launch_unchecked()?;
                    } else {
                        let graph = capture_stateless(cuda_dev, || {
                            let routed = (&scratch.d_gpu_partial + &scratch.d_cpu_partial)?
                                .to_dtype(self.dtype)?
                                .reshape((1, 1, hidden))?;
                            let out = crate::layers::sigmoid_gated_add(
                                &routed,
                                &scratch.g_shared_out,
                                &scratch.g_shared_gate,
                            )?;
                            let (next_res, next_xn) = layer.mlp_hc.combine(
                                &scratch.g_res_mid,
                                &out,
                                &scratch.g_mlp_inject,
                                next,
                            )?;
                            copy_d2d_async(&scratch.g_res_in, &next_res, &stream)?;
                            if let Some(xn) = next_xn {
                                copy_d2d_async(&scratch.g_xn_in, &xn, &stream)?;
                            }
                            Ok(())
                        })?;
                        lg.post_moe = Some((graph, writes_xn));
                    }
                    has_pending_norm = writes_xn;
                }
                any_layer_executed = true;
                if let Some(t0) = t_moe {
                    self.profiler
                        .moe_us
                        .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
            Ok(())
        });
        loop_res?;
        if !any_layer_executed {
            return Ok(None);
        }

        if let Some(last_idx) = deferred_post_from.take() {
            let t_lm = prof_decode.then(Instant::now);
            let last_layer = &self.layers[last_idx];
            if let Some(graph) = final_lm_head.as_ref() {
                graph.launch_unchecked()?;
            } else {
                let d_gpu_partial = &scratch.d_gpu_partial;
                let d_cpu_partial = &scratch.d_cpu_partial;
                let g_shared_out = &scratch.g_shared_out;
                let g_shared_gate = &scratch.g_shared_gate;
                let g_res_mid = &scratch.g_res_mid;
                let g_mlp_inject = &scratch.g_mlp_inject;
                let graph =
                    capture_stateless_returning(cuda_dev, &mut scratch.g_logits, || {
                        let routed = (d_gpu_partial + d_cpu_partial)?
                            .to_dtype(self.dtype)?
                            .reshape((1, 1, hidden))?;
                        let out = crate::layers::sigmoid_gated_add(
                            &routed,
                            g_shared_out,
                            g_shared_gate,
                        )?;
                        let (next_res, next_xn) = last_layer.mlp_hc.combine(
                            g_res_mid,
                            &out,
                            g_mlp_inject,
                            Some(&self.final_mixer),
                        )?;
                        let xn = match next_xn {
                            Some(x) => x,
                            None => self.final_mixer.norm(&next_res)?,
                        };
                        let xs_out = self.final_mixer.mix(&xn)?;
                        self.lm_head.forward(&xs_out)
                    })?;
                *final_lm_head = Some(graph);
            }
            if let Some(t0) = t_lm {
                self.profiler
                    .lm_head_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if !*logged_capture {
                *logged_capture = true;
                tracing::info!(
                    "Qwen4ExpTextModel: active per-layer piecewise decode CUDA Graphs ({n_layers} layers: Setup, GDN+HC+Router, QSA-HC+IdxQ+Router, SharedExpert, VramHotBank[1..=8], Fused PostMoE+LmHead)"
                );
            }
            return Ok(Some(GraphedDecodeOutput::Logits(
                scratch
                    .g_logits
                    .as_ref()
                    .expect("g_logits initialized")
                    .clone(),
            )));
        }

        if !*logged_capture {
            *logged_capture = true;
            tracing::info!(
                "Qwen4ExpTextModel: active per-layer piecewise decode CUDA Graphs ({n_layers} layers: Setup, GDN+HC+Router, QSA-HC+IdxQ+Router, SharedExpert, VramHotBank[1..=8], PostMoE Combine)"
            );
        }

        Ok(Some(GraphedDecodeOutput::Hidden(
            scratch.g_res_in.clone(),
            has_pending_norm.then(|| scratch.g_xn_in.clone()),
        )))
    }

    /// Stateless per-layer piecewise CUDA Graph path for multi-token MTP speculative verify
    /// (`batch == 1, seq_len == 2..=8, is_verify && transition_gdn && BF16`).
    /// Fuses `PostMoE(i-1) + attn_hc`, `attn_hc.combine + mlp_hc + router_topk`, `shared_expert`,
    /// and `PostMoE(39)` while keeping `PLE` (`ple_stash`), `GDN TransitionLog` (`gdn_stash`),
    /// and `QSA` (`save_verify_stash` + 256K host-spill) 100% untouched and mathematically bit-exact!
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn forward_verify_layers_graphed(
        &self,
        xs: &Tensor,
        input_ids: &Tensor,
        position_ids: &Tensor,
        attention_mask: &DeviceMappedMask,
        hybrid_cache: &mut std::sync::MutexGuard<'_, HybridCache>,
        recurrent_metadata: &crate::pipeline::RecurrentMetadata,
        ctx: &ModelForwardContext<'_>,
        mode: QsaMode,
        positions: &[Option<usize>],
        spans: &[(usize, usize)],
        kv_lens: &[usize],
        rectangular: bool,
        batch_kind: RecurrentBatchKind,
        checkpoint_lanes: usize,
        transition_gdn: bool,
        stash: bool,
        gdn_stash: &mut Option<GdnReplayStash>,
        ple_stash: &mut Option<PleStash>,
        stash_slots_vec: &[u32],
        prof_decode: bool,
    ) -> Result<Option<GraphedDecodeOutput>> {
        use decode_graphs::{
            capture_stateless, copy_d2d_async, copy_d2d_async_to_ptr, tensor_cuda_ptr_bytes,
            VerifyGraphScratch,
        };

        let Some(engine) = &self.tiered_moe else {
            return Ok(None);
        };
        let Device::Cuda(cuda_dev) = &self.device else {
            return Ok(None);
        };
        let (batch, seq_len, _) = xs.dims3()?;
        if batch != 1 || !(2..=8).contains(&seq_len) {
            return Ok(None);
        }

        let mut rt = self.verify_graphs.lock().expect("verify graphs poisoned");
        if !rt.enabled {
            return Ok(None);
        }
        if !rt.warmup_done {
            rt.warmup_done = true;
            return Ok(None);
        }
        let Some((d_gpu_partial, d_cpu_partial)) = engine.vram_verify_partial_tensors(seq_len)?
        else {
            return Ok(None);
        };
        let Some((d_verify_d2h_pack_ptr, _)) = engine.vram_verify_d2h_pack_ptr() else {
            return Ok(None);
        };

        let stream = cuda_dev.cuda_stream();
        let d_gpu_ptr = tensor_cuda_ptr_bytes(&d_gpu_partial, &stream)?.0;
        let d_cpu_ptr = tensor_cuda_ptr_bytes(&d_cpu_partial, &stream)?.0;
        let need_reinit = match &rt.scratch {
            Some(s) => {
                s.seq_len != seq_len
                    || s.d_gpu_partial_ptr != d_gpu_ptr
                    || s.d_cpu_partial_ptr != d_cpu_ptr
                    || s.d_verify_d2h_pack_ptr != d_verify_d2h_pack_ptr
            }
            None => true,
        };
        if need_reinit {
            let topk = self
                .layers
                .first()
                .map_or(8, |l| l.moe.num_experts_per_tok);
            let qsa_dims = self
                .layers
                .iter()
                .find_map(|l| match &l.mixer {
                    Mixer::Attention(a) => Some((
                        a.num_heads(),
                        a.num_kv_heads(),
                        a.head_dim(),
                        a.qsa_cfg().n_heads,
                        a.qsa_cfg().head_dim,
                    )),
                    Mixer::Linear(_) => None,
                })
                .unwrap_or((1, 1, 1, 1, 1));
            rt.scratch = Some(VerifyGraphScratch::new(
                &self.device,
                &stream,
                self.dtype,
                seq_len,
                self.hc,
                self.cfg.hidden_size,
                topk,
                self.half_rot,
                qsa_dims,
                d_gpu_partial,
                d_cpu_partial,
                d_verify_d2h_pack_ptr,
            )?);
            rt.final_post_moe = None;
            for lg in &mut rt.layers {
                *lg = Default::default();
            }
        }

        let decode_graphs::VerifyGraphRuntime {
            scratch,
            final_post_moe,
            layers: layer_graphs,
            logged_capture,
            ..
        } = &mut *rt;
        let scratch = scratch.as_mut().expect("verify scratch initialized");
        let n_layers = self.layers.len();
        let hidden = self.cfg.hidden_size;

        let res0 = xs.repeat((1, 1, self.hc))?;
        copy_d2d_async(&scratch.v_res_in, &res0, &stream)?;
        let cos_sin = self.rotary_emb.compute_cos_sin(position_ids, self.dtype)?;
        copy_d2d_async(&scratch.v_cos, &cos_sin.0, &stream)?;
        copy_d2d_async(&scratch.v_sin, &cos_sin.1, &stream)?;
        let v_cos_sin = (scratch.v_cos.clone(), scratch.v_sin.clone());
        let layout = if rectangular {
            crate::cuda::qwen4_exp::TokenLayout::rectangular(1, seq_len)
        } else {
            crate::cuda::qwen4_exp::TokenLayout::from_host(
                spans,
                kv_lens,
                seq_len,
                &self.device,
            )?
        };
        let step = QsaStep {
            mode,
            positions,
            layout: Some(&layout),
            slot_mapping_1d: None,
            cos_sin_aux: None,
            out_scratch: Some(&scratch.v_qsa_y),
            save_verify_stash: !ctx.is_paged(),
        };

        // Async PLE prefetch BEFORE Layer 0 so the ~3.5-4.0ms host mmap PLE gather for `seq_len`
        // tokens overlaps completely behind Layer 0's GDN + MoE execution!
        // IMPORTANT: when `stash == true`, snapshot `(pre_conv, pre_history)` BEFORE `ple_hash`
        // advances `pool.recurrent_state` so speculative rollback remains 100% exact!
        let ple_prefetch_plan: Option<(usize, Vec<u64>, Tensor, Option<(Tensor, Tensor)>)> = {
            let mut plan = None;
            for (idx, l) in self.layers.iter().enumerate() {
                if idx > 0 {
                    if let Some(ple) = &l.ple {
                        if !ple.gathers_on_device() {
                            let t_ple_hash = prof_decode.then(Instant::now);
                            let input_ids_dev = if input_ids.device().same_device(&self.device)
                                && input_ids.dtype() == DType::U32
                            {
                                input_ids.clone()
                            } else {
                                input_ids.to_device(&self.device)?
                            };
                            let indices = hybrid_cache
                                .state_indices_for_layer(n_layers)?
                                .ok_or_else(|| {
                                    candle_core::Error::msg("PLE state indices are missing")
                                })?;
                            let Some(HybridLayerCache::Recurrent(pool)) =
                                hybrid_cache.get_mut(n_layers)
                            else {
                                candle_core::bail!("Qwen4-Exp PLE state pool is missing");
                            };
                            let pre_state = stash
                                .then(|| -> Result<_> {
                                    Ok((
                                        pool.gather_conv_state(&indices)?,
                                        pool.gather_recurrent_state(&indices)?,
                                    ))
                                })
                                .transpose()?;
                            let state = PleState {
                                conv: &pool.conv_state,
                                history: &pool.recurrent_state,
                                slots: &indices,
                            };
                            let rows = ple.compute_decode_rows(&input_ids_dev, &state, &layout)?;
                            if let Some(t0) = t_ple_hash {
                                self.profiler
                                    .ple_us
                                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                            }
                            plan = Some((idx, rows, input_ids_dev, pre_state));
                        }
                    }
                    break;
                }
            }
            plan
        };

        let mut prefetched_ple_meta: Option<(Tensor, Option<(Tensor, Tensor)>)> = None;
        let loop_ok: bool = rayon::in_place_scope(|scope| -> Result<bool> {
            let ple_dtype = self.dtype;
            let mut ple_rx: Option<(usize, std::sync::mpsc::Receiver<Result<Tensor>>)> =
                if let Some((ple_idx, rows, input_ids_dev, pre_state)) = ple_prefetch_plan {
                    prefetched_ple_meta = Some((input_ids_dev, pre_state));
                    let ple_ref = self.layers[ple_idx].ple.as_ref().expect("ple checked");
                    let (tx, rx) = std::sync::mpsc::sync_channel(1);
                    scope.spawn(move |_| {
                        let _ = tx.send(ple_ref.gather_host_to_cpu(&rows, ple_dtype));
                    });
                    Some((ple_idx, rx))
                } else {
                    None
                };

            for (i, layer) in self.layers.iter().enumerate() {
                // 1. Pre-Mixer: Fused [PostMoE(i-1) + attn_hc(i) (+ QSA-Pre projections for QSA layers!)].
                if i > 0 && layer.ple.is_none() {
                    let t_hc1 = prof_decode.then(Instant::now);
                    let prev_layer = &self.layers[i - 1];
                    let lg = &mut layer_graphs[i];
                    if let Some(graph) = lg.post_moe_to_attn.as_ref() {
                        graph.launch_unchecked()?;
                    } else {
                        let graph = capture_stateless(cuda_dev, || {
                            let routed = (&scratch.d_gpu_partial + &scratch.d_cpu_partial)?
                                .to_dtype(self.dtype)?
                                .reshape((1, seq_len, hidden))?;
                            let out = crate::layers::sigmoid_gated_add(
                                &routed,
                                &scratch.v_shared_out,
                                &scratch.v_shared_gate,
                            )?;
                            let (next_res, next_xn) = prev_layer.mlp_hc.combine(
                                &scratch.v_res_mid,
                                &out,
                                &scratch.v_mlp_inject,
                                Some(&layer.attn_hc),
                            )?;
                            let xn = match next_xn {
                                Some(x) => x,
                                None => layer.attn_hc.norm(&next_res)?,
                            };
                            let (h, inject) = layer.attn_hc.mix_and_inject(&xn)?;
                            copy_d2d_async(&scratch.v_res_in, &next_res, &stream)?;
                            copy_d2d_async(&scratch.v_attn_inject, &inject, &stream)?;
                            if let Mixer::Attention(attn) = &layer.mixer {
                                let proj =
                                    attn.project_qkv_and_index_with_rotated_q(&h, &v_cos_sin)?;
                                copy_d2d_async(&scratch.v_qsa_q, &proj.q, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_k, &proj.k, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_v, &proj.v, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_gate, &proj.gate, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_idx_q, &proj.index_q, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_raw_k, &proj.raw_key, &stream)?;
                            } else {
                                copy_d2d_async(&scratch.v_attn_h, &h, &stream)?;
                            }
                            Ok(())
                        })?;
                        lg.post_moe_to_attn = Some(graph);
                    }
                    if let Some(t0) = t_hc1 {
                        self.profiler
                            .hc_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    }
                } else {
                    if i > 0 {
                        let t_hc0 = prof_decode.then(Instant::now);
                        let prev_layer = &self.layers[i - 1];
                        let prev_lg = &mut layer_graphs[i - 1];
                        if let Some(graph) = prev_lg.post_moe_only.as_ref() {
                            graph.launch_unchecked()?;
                        } else {
                            let graph = capture_stateless(cuda_dev, || {
                                let routed = (&scratch.d_gpu_partial + &scratch.d_cpu_partial)?
                                    .to_dtype(self.dtype)?
                                    .reshape((1, seq_len, hidden))?;
                                let out = crate::layers::sigmoid_gated_add(
                                    &routed,
                                    &scratch.v_shared_out,
                                    &scratch.v_shared_gate,
                                )?;
                                let (next_res, _) = prev_layer.mlp_hc.combine(
                                    &scratch.v_res_mid,
                                    &out,
                                    &scratch.v_mlp_inject,
                                    None,
                                )?;
                                copy_d2d_async(&scratch.v_res_in, &next_res, &stream)?;
                                Ok(())
                            })?;
                            prev_lg.post_moe_only = Some(graph);
                        }
                        if let Some(t0) = t_hc0 {
                            self.profiler
                                .hc_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        }
                    }
                    if let Some(ple) = &layer.ple {
                        let t_ple = prof_decode.then(Instant::now);
                        let indices = hybrid_cache
                            .state_indices_for_layer(n_layers)?
                            .ok_or_else(|| {
                                candle_core::Error::msg("PLE state indices are missing")
                            })?;
                        let Some(HybridLayerCache::Recurrent(pool)) =
                            hybrid_cache.get_mut(n_layers)
                        else {
                            candle_core::bail!("Qwen4-Exp PLE state pool is missing");
                        };
                        let state = PleState {
                            conv: &pool.conv_state,
                            history: &pool.recurrent_state,
                            slots: &indices,
                        };
                        let mut conv_inputs = None;
                        let (ple_out, pre_state, input_ids_dev) =
                            if ple_rx.as_ref().is_some_and(|(idx, _)| *idx == i) {
                                let (_, rx) = ple_rx.take().unwrap();
                                let emb_cpu = rx.recv().map_err(|_| {
                                    candle_core::Error::msg(
                                        "PLE async verify prefetch channel closed",
                                    )
                                })??;
                                let (ids_dev, pre_st) = prefetched_ple_meta
                                    .take()
                                    .expect("prefetched_ple_meta checked");
                                let out = ple.forward_with_prefetched_emb_and_stash(
                                    &scratch.v_res_in,
                                    &emb_cpu,
                                    &state,
                                    &layout,
                                    pre_st.as_ref().map(|_| &mut conv_inputs),
                                )?;
                                (out, pre_st, ids_dev)
                            } else {
                                let ids_dev = input_ids.to_device(&self.device)?;
                                let pre_st = stash
                                    .then(|| -> Result<_> {
                                        Ok((
                                            pool.gather_conv_state(&indices)?,
                                            pool.gather_recurrent_state(&indices)?,
                                        ))
                                    })
                                    .transpose()?;
                                let out = ple.forward(
                                    &scratch.v_res_in,
                                    &ids_dev,
                                    &state,
                                    &PleBatch {
                                        seqs: spans,
                                        layout: Some(&layout),
                                    },
                                    pre_st.as_ref().map(|_| &mut conv_inputs),
                                )?;
                                (out, pre_st, ids_dev)
                            };
                        copy_d2d_async(&scratch.v_res_in, &ple_out, &stream)?;
                        if let (Some((conv, history)), Some(conv_inputs)) = (pre_state, conv_inputs)
                        {
                            let tokens = (input_ids_dev.to_dtype(DType::F32)? + 1.0)?;
                            *ple_stash = Some(PleStash {
                                slots: stash_slots_vec.to_vec(),
                                conv,
                                history,
                                conv_inputs: conv_inputs.reshape((1, seq_len, ()))?,
                                tokens,
                            });
                        }
                        if let Some(t0) = t_ple {
                            self.profiler
                                .ple_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        }
                    }
                    let t_hc1 = prof_decode.then(Instant::now);
                    let lg = &mut layer_graphs[i];
                    if let Some(graph) = lg.attn_hc_only.as_ref() {
                        graph.launch_unchecked()?;
                    } else {
                        let graph = capture_stateless(cuda_dev, || {
                            let xn = layer.attn_hc.norm(&scratch.v_res_in)?;
                            let (h, inject) = layer.attn_hc.mix_and_inject(&xn)?;
                            copy_d2d_async(&scratch.v_attn_inject, &inject, &stream)?;
                            if let Mixer::Attention(attn) = &layer.mixer {
                                let proj =
                                    attn.project_qkv_and_index_with_rotated_q(&h, &v_cos_sin)?;
                                copy_d2d_async(&scratch.v_qsa_q, &proj.q, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_k, &proj.k, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_v, &proj.v, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_gate, &proj.gate, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_idx_q, &proj.index_q, &stream)?;
                                copy_d2d_async(&scratch.v_qsa_raw_k, &proj.raw_key, &stream)?;
                            } else {
                                copy_d2d_async(&scratch.v_attn_h, &h, &stream)?;
                            }
                            Ok(())
                        })?;
                        lg.attn_hc_only = Some(graph);
                    }
                    if let Some(t0) = t_hc1 {
                        self.profiler
                            .hc_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    }
                }

                // 2. Mixer: QSA dynamic attention ONLY (projections & o_proj are graphed!) or GDN TransitionLog.
                match &layer.mixer {
                    Mixer::Attention(attn) => {
                        let t_qsa = prof_decode.then(Instant::now);
                        let Some(HybridLayerCache::Attention(kv_cache)) = hybrid_cache.get_mut(i)
                        else {
                            candle_core::bail!("Hybrid cache layer {i} is not an attention cache");
                        };
                        let proj = QsaProjected {
                            q: scratch.v_qsa_q.clone(),
                            k: scratch.v_qsa_k.clone(),
                            v: scratch.v_qsa_v.clone(),
                            gate: scratch.v_qsa_gate.clone(),
                            index_q: scratch.v_qsa_idx_q.clone(),
                            raw_key: scratch.v_qsa_raw_k.clone(),
                            index_q_rotated: true,
                        };
                        let y = attn.attend_projected(
                            &proj,
                            &v_cos_sin,
                            &attention_mask.get(&self.device),
                            Some(kv_cache),
                            ctx.paged_layer(i),
                            ctx.flash_params(),
                            &step,
                        )?;
                        if tensor_cuda_ptr_bytes(&y, &stream)?.0 != scratch.v_qsa_y_ptr {
                            copy_d2d_async(&scratch.v_qsa_y, &y, &stream)?;
                        }
                        if let Some(t0) = t_qsa {
                            self.profiler
                                .qsa_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        }
                    }
                    Mixer::Linear(gdn) => {
                        let t_gdn = prof_decode.then(Instant::now);
                        let indices = hybrid_cache.state_indices_for_layer(i)?.ok_or_else(|| {
                            candle_core::Error::msg(format!(
                                "Hybrid cache layer {i} has no state indices"
                            ))
                        })?;
                        let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(i)
                        else {
                            candle_core::bail!("Hybrid cache layer {i} is not recurrent");
                        };
                        let mut gdn_cache = GdnLayerCache::checkout(pool, &indices, batch_kind)?;
                        let mut projected = None;
                        let o = gdn.forward_with_stash(
                            &scratch.v_attn_h,
                            &mut gdn_cache,
                            batch_kind,
                            if transition_gdn { checkpoint_lanes } else { 1 },
                            transition_gdn,
                            gdn_stash.as_ref().map(|_| &mut projected),
                        )?;
                        if let Some(st) = gdn_stash.as_mut() {
                            match projected {
                                Some(GdnSpeculativeStash::Transition(transitions)) => {
                                    st.layers.push(GdnLayerStash {
                                        layer_idx: i,
                                        state_layout: pool.state_layout(),
                                        rollback: GdnLayerRollback::Transition(transitions),
                                    });
                                }
                                _ => candle_core::bail!(
                                    "Qwen4-Exp graphed GDN verify returned no Transition stash"
                                ),
                            }
                        }
                        gdn_cache.commit(pool, &indices, recurrent_metadata.state_indices_host())?;
                        copy_d2d_async(&scratch.v_attn_out, &o, &stream)?;
                        if let Some(t0) = t_gdn {
                            self.profiler
                                .gdn_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        }
                    }
                }

                // 3. Fused [(QSA o_proj +) attn_hc.combine + mlp_hc + router_topk + packed D2H staging] Graph!
                let t_hc2 = prof_decode.then(Instant::now);
                let topk_k = layer.moe.num_experts_per_tok;
                let topk_cfg = crate::ops::MoeRouterTopKConfig {
                    top_k: topk_k,
                    score_function: crate::ops::MoeRouterScoreFunction::Softmax,
                    selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                    renormalize: layer.moe.norm_topk_prob,
                    norm_min: 0.0,
                    output_scale: 1.0,
                    logit_clip: None,
                };
                let lg = &mut layer_graphs[i];
                if let Some(graph) = lg.post_mixer_router.as_ref() {
                    graph.launch_unchecked()?;
                } else {
                    let x_bytes = (seq_len * hidden * 2) as u64;
                    let ids_bytes = (seq_len * topk_k * 4) as u64;
                    let graph = capture_stateless(cuda_dev, || {
                        let attn_out_storage;
                        let attn_out_ref = if let Mixer::Attention(attn) = &layer.mixer {
                            attn_out_storage =
                                attn.finish_gated_o_proj(&scratch.v_qsa_y, &scratch.v_qsa_gate)?;
                            &attn_out_storage
                        } else {
                            &scratch.v_attn_out
                        };
                        let (res_mid, xn_mid) = layer.attn_hc.combine(
                            &scratch.v_res_in,
                            attn_out_ref,
                            &scratch.v_attn_inject,
                            Some(&layer.mlp_hc),
                        )?;
                        let xn_mid = match xn_mid {
                            Some(x) => x,
                            None => layer.mlp_hc.norm(&res_mid)?,
                        };
                        let (h_mlp, mlp_inject) = layer.mlp_hc.mix_and_inject(&xn_mid)?;
                        let h_mlp_flat = h_mlp.reshape((seq_len, hidden))?;
                        let router_logits =
                            crate::layers::router_linear(&layer.moe.gate, &h_mlp_flat)?;
                        let topk =
                            crate::ops::moe_router_topk(&router_logits, topk_cfg, None, None)?;
                        let ids_u32 = if topk.indices.dtype() == DType::U32 {
                            topk.indices
                        } else {
                            topk.indices.to_dtype(DType::U32)?
                        };
                        let w_f32 = if topk.values.dtype() == DType::F32 {
                            topk.values
                        } else {
                            topk.values.to_dtype(DType::F32)?
                        };
                        copy_d2d_async(&scratch.v_res_mid, &res_mid, &stream)?;
                        copy_d2d_async(&scratch.v_mlp_h, &h_mlp, &stream)?;
                        copy_d2d_async(&scratch.v_mlp_inject, &mlp_inject, &stream)?;
                        // Pack `[h_mlp_bf16 || ids_u32 || w_f32]` contiguously so verify D2H issues
                        // ONE single PCIe DMA per layer (40 DMAs/step instead of 120!).
                        copy_d2d_async_to_ptr(scratch.d_verify_d2h_pack_ptr, &h_mlp_flat, &stream)?;
                        copy_d2d_async_to_ptr(
                            scratch.d_verify_d2h_pack_ptr + x_bytes,
                            &ids_u32,
                            &stream,
                        )?;
                        copy_d2d_async_to_ptr(
                            scratch.d_verify_d2h_pack_ptr + x_bytes + ids_bytes,
                            &w_f32,
                            &stream,
                        )?;
                        Ok(())
                    })?;
                    lg.post_mixer_router = Some(graph);
                }
                if let Some(t0) = t_hc2 {
                    self.profiler
                        .hc_us
                        .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }

                // 4. Zero-alloc Hybrid Verify MoE (1-shot packed D2H overlapped with Graphed SharedExpert!).
                let t_moe = prof_decode.then(Instant::now);
                let ran_partials = engine.forward_overlapped_cuda_verify_partials_packed(
                    i,
                    &scratch.v_mlp_h_flat,
                    &scratch.v_topk_ids,
                    &scratch.v_topk_weights,
                    seq_len,
                    topk_k,
                    || {
                        if let Some(graph) = lg.shared_expert.as_ref() {
                            graph.launch_unchecked()?;
                        } else {
                            let graph = capture_stateless(cuda_dev, || {
                                let sg = crate::layers::router_linear(
                                    &layer.moe.shared_expert_gate,
                                    &scratch.v_mlp_h_flat,
                                )?
                                .reshape((1, seq_len, 1))?;
                                let so = layer.moe.shared_expert.forward(&scratch.v_mlp_h)?;
                                copy_d2d_async(&scratch.v_shared_gate, &sg, &stream)?;
                                copy_d2d_async(&scratch.v_shared_out, &so, &stream)?;
                                Ok(())
                            })?;
                            lg.shared_expert = Some(graph);
                        }
                        Ok(())
                    },
                )?;
                if ran_partials.is_none() {
                    return Ok(false);
                }
                if let Some(t0) = t_moe {
                    self.profiler
                        .moe_us
                        .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
            Ok(true)
        })?;
        if !loop_ok {
            return Ok(None);
        }

        // 5. Final PostMoE(last) + final_mixer.norm Graph!
        let t_hc_end = prof_decode.then(Instant::now);
        let last_layer = &self.layers[n_layers - 1];
        if let Some(graph) = final_post_moe.as_ref() {
            graph.launch_unchecked()?;
        } else {
            let graph = capture_stateless(cuda_dev, || {
                let routed = (&scratch.d_gpu_partial + &scratch.d_cpu_partial)?
                    .to_dtype(self.dtype)?
                    .reshape((1, seq_len, hidden))?;
                let out = crate::layers::sigmoid_gated_add(
                    &routed,
                    &scratch.v_shared_out,
                    &scratch.v_shared_gate,
                )?;
                let (next_res, next_xn) = last_layer.mlp_hc.combine(
                    &scratch.v_res_mid,
                    &out,
                    &scratch.v_mlp_inject,
                    Some(&self.final_mixer),
                )?;
                let xn = match next_xn {
                    Some(x) => x,
                    None => self.final_mixer.norm(&next_res)?,
                };
                copy_d2d_async(&scratch.v_res_in, &next_res, &stream)?;
                copy_d2d_async(&scratch.v_xn_in, &xn, &stream)?;
                Ok(())
            })?;
            *final_post_moe = Some(graph);
        }
        if let Some(t0) = t_hc_end {
            self.profiler
                .hc_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        if !*logged_capture {
            *logged_capture = true;
            tracing::info!(
                "Qwen4ExpTextModel: active per-layer piecewise VERIFY CUDA Graphs (seq_len={seq_len}, {n_layers} layers: PostMoE+AttnHC, AttnCombine+MlpHC+Router, SharedExpert, FinalPostMoE)"
            );
        }

        // Snapshot final residual & norm out of fixed graph scratch (48 KB D2D, zero aliasing with `last_spec_capture`).
        let out_res = Tensor::zeros(scratch.v_res_in.shape(), self.dtype, &self.device)?;
        let out_xn = Tensor::zeros(scratch.v_xn_in.shape(), self.dtype, &self.device)?;
        copy_d2d_async(&out_res, &scratch.v_res_in, &stream)?;
        copy_d2d_async(&out_xn, &scratch.v_xn_in, &stream)?;
        Ok(Some(GraphedDecodeOutput::Hidden(out_res, Some(out_xn))))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeds(
        &self,
        xs: Tensor,
        input_ids: &Tensor,
        attention_mask: &AttentionMask,
        position_ids: &Tensor,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        self.forward_embeds_impl(
            xs,
            input_ids,
            attention_mask,
            position_ids,
            ctx,
            None,
            ChunkLogits::FromContext,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_embeds_chunk(
        &self,
        xs: Tensor,
        input_ids: &Tensor,
        attention_mask: &AttentionMask,
        position_ids: &Tensor,
        ctx: &ModelForwardContext<'_>,
        override_offsets: &[usize],
        chunk_logits: ChunkLogits,
    ) -> Result<Tensor> {
        self.forward_embeds_impl(
            xs,
            input_ids,
            attention_mask,
            position_ids,
            ctx,
            Some(override_offsets),
            chunk_logits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_embeds_impl(
        &self,
        xs: Tensor,
        input_ids: &Tensor,
        attention_mask: &AttentionMask,
        position_ids: &Tensor,
        ctx: &ModelForwardContext<'_>,
        override_offsets: Option<&[usize]>,
        chunk_logits: ChunkLogits,
    ) -> Result<Tensor> {
        let (batch, seq_len, _) = xs.dims3()?;
        let prof_decode = self.profiler.enabled && batch == 1 && seq_len <= 8;
        if prof_decode {
            self.profiler.on_enter_decode();
        }
        let t_setup = prof_decode.then(Instant::now);
        let mut hybrid_cache = self.cache.hybrid();
        let recurrent_metadata = ctx
            .recurrent_metadata()
            .cloned()
            .ok_or_else(|| candle_core::Error::msg("Qwen4-Exp requires recurrent metadata"))?;
        let packed_layout = packed_gdn_layout(&xs, ctx)?;
        let attention_mask = DeviceMappedMask::new(attention_mask.clone(), &*self.mapper)?;

        let batch_kind = recurrent_metadata.batch_kind();
        // Multi-token verify rows arrive as decode metadata but run like a prompt chunk per sequence
        let is_verify = batch_kind == RecurrentBatchKind::SpeculativeDecode && seq_len > 1;
        let is_decode = !is_verify
            && ctx
                .paged_input_metadata()
                .is_some_and(|metadata| metadata.is_decode_step());
        let checkpoint_lanes = hybrid_cache.checkpoint_lanes();
        let transition_log = hybrid_cache.uses_recurrent_transition_log();
        let transition_gdn = is_verify
            && transition_log
            && seq_len <= checkpoint_lanes.min(crate::cuda::gdn::GDN_SPEC_FUSED_MAX_TOKENS)
            && self.gdn_transition_layers().supported(&hybrid_cache);
        if transition_log && !transition_gdn {
            let has_slots = hybrid_cache
                .state_indices()
                .is_some_and(|slots| slots.elem_count() != 0);
            if !self
                .gdn_transition_layers()
                .apply_pending_for_current_batch(&hybrid_cache)?
                && has_slots
            {
                candle_core::bail!("Qwen4-Exp pending recurrent transitions cannot be applied");
            }
        }
        let store_spec = self.store_spec_hidden.load(Ordering::Relaxed);
        let verify_rollback = store_spec || self.enable_verify_rollback.load(Ordering::Relaxed);
        let stash = should_stash_gdn_replay(
            false,
            verify_rollback,
            seq_len,
            Some(batch_kind),
            ctx.paged_input_metadata().map_or(
                batch_kind == RecurrentBatchKind::SpeculativeDecode,
                |meta| !meta.is_first_prompt_chunk && meta.num_cached_tokens.is_none(),
            ),
        );
        let stash_slots = || {
            recurrent_metadata
                .state_indices_host()
                .map(<[u32]>::to_vec)
                .unwrap_or_else(|| (0..batch as u32).collect())
        };
        let mut gdn_stash = stash.then(|| GdnReplayStash {
            slots: stash_slots(),
            layers: Vec::new(),
        });
        let mut ple_stash = None;
        let spans = if is_decode {
            (0..batch).map(|b| (b, 1)).collect::<Vec<_>>()
        } else {
            Self::sequence_spans(&xs, ctx)?
        };
        let kv_lens = match override_offsets {
            Some(offsets) => spans
                .iter()
                .enumerate()
                .map(|(i, (_, len))| offsets.get(i).copied().unwrap_or(0) + len)
                .collect(),
            None => Self::kv_lens(&spans, ctx),
        };
        // Decode and verify rows read kv lengths from the paged metadata on device, which keeps them graph-safe
        // and off the dense paged kernels; under the budget the selection keeps every block
        let rectangular = is_decode || (is_verify && ctx.is_paged());
        let mode = if rectangular {
            QsaMode::Sparse {
                max_blocks: self.max_seq_len / self.qsa.compress_ratio,
            }
        } else {
            QsaMode::for_max_kv_len(&self.qsa, kv_lens.iter().copied().max().unwrap_or(0))
        };
        let mut positions = vec![None; batch * seq_len];
        if !ctx.is_paged() {
            for (&(start, len), &kv_len) in spans.iter().zip(&kv_lens) {
                for local in 0..len {
                    positions[start + local] = Some(kv_len - len + local);
                }
            }
        }
        if let Some(t0) = t_setup {
            self.profiler
                .setup_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        #[cfg(feature = "cuda")]
        let fuse_final_lm_head = ctx.needs_logits()
            && matches!(chunk_logits, ChunkLogits::FromContext)
            && ctx.context_lens() == [(0, 1)];
        #[cfg(feature = "cuda")]
        let graphed_out = if self.single_gpu
            && batch == 1
            && seq_len == 1
            && !store_spec
            && !is_verify
            && packed_layout.is_none()
            && batch_kind == RecurrentBatchKind::Decode
            && self.dtype == DType::BF16
            && xs.device().is_cuda()
            && self.tiered_moe.is_some()
        {
            match self.forward_decode_layers_graphed(
                &xs,
                input_ids,
                position_ids,
                &attention_mask,
                &mut hybrid_cache,
                &recurrent_metadata,
                ctx,
                mode,
                &positions,
                &spans,
                &kv_lens,
                rectangular,
                fuse_final_lm_head,
                prof_decode,
            ) {
                Ok(out) => out,
                Err(err) => {
                    tracing::warn!(
                        "Qwen4ExpTextModel: disabling per-layer decode CUDA Graphs after error: {err}"
                    );
                    self.decode_graphs.lock().expect("decode graphs poisoned").enabled = false;
                    return Err(err);
                }
            }
        } else if self.single_gpu
            && batch == 1
            && (2..=8).contains(&seq_len)
            && is_verify
            && transition_gdn
            && packed_layout.is_none()
            && self.dtype == DType::BF16
            && xs.device().is_cuda()
            && self.tiered_moe.is_some()
        {
            let slots_vec = stash_slots();
            match self.forward_verify_layers_graphed(
                &xs,
                input_ids,
                position_ids,
                &attention_mask,
                &mut hybrid_cache,
                &recurrent_metadata,
                ctx,
                mode,
                &positions,
                &spans,
                &kv_lens,
                rectangular,
                batch_kind,
                checkpoint_lanes,
                transition_gdn,
                stash,
                &mut gdn_stash,
                &mut ple_stash,
                &slots_vec,
                prof_decode,
            ) {
                Ok(out) => out,
                Err(err) => {
                    tracing::warn!(
                        "Qwen4ExpTextModel: disabling per-layer verify CUDA Graphs after error: {err}"
                    );
                    self.verify_graphs.lock().expect("verify graphs poisoned").enabled = false;
                    return Err(err);
                }
            }
        } else {
            None
        };

        #[cfg(feature = "cuda")]
        let (mut res, mut pending_norm, ran_graphed) = match graphed_out {
            Some(GraphedDecodeOutput::Logits(logits)) => {
                if verify_rollback {
                    *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = gdn_stash;
                    *self.ple_stash.lock().expect("ple stash poisoned") = ple_stash;
                }
                // Run MoE promotion & step bookkeeping AFTER enqueueing `lm_head` on GPU so CPU
                // promotion planning/disk reads overlap with the 398 MB `lm_head` GEMV (Bug #9 fix).
                let t_end = prof_decode.then(Instant::now);
                if let Some(engine) = &self.tiered_moe {
                    engine.end_step(false);
                }
                if let Some(t0) = t_end {
                    self.profiler
                        .end_step_us
                        .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
                if prof_decode {
                    self.profiler.on_exit_decode();
                }
                return Ok(logits);
            }
            Some(GraphedDecodeOutput::Hidden(next_res, next_xn)) => (next_res, next_xn, true),
            None => (xs.repeat((1, 1, self.hc))?, None, false),
        };
        #[cfg(not(feature = "cuda"))]
        let (mut res, mut pending_norm, ran_graphed) = (xs.repeat((1, 1, self.hc))?, None, false);

        if !ran_graphed {
        let cos_sin = self.rotary_emb.compute_cos_sin(position_ids, xs.dtype())?;
        let n_layers = self.layers.len();
        #[cfg(feature = "cuda")]
        let mut layouts = HashMap::new();
        #[cfg(feature = "cuda")]
        let mut slot_mappings_1d: HashMap<candle_core::DeviceLocation, Tensor> = HashMap::new();
        // Populate Candle's H2D param cache on the eager decode/verify warmup step so graphs
        // capture with zero h2d cache misses on step 2.
        #[cfg(feature = "cuda")]
        let _warmup_htod_guard = if batch == 1
            && ((seq_len == 1 && batch_kind == RecurrentBatchKind::Decode)
                || ((2..=8).contains(&seq_len) && is_verify && transition_gdn))
            && self.tiered_moe.is_some()
        {
            if let Device::Cuda(cuda_dev) = &self.device {
                Some(cuda_dev.enable_cuda_graph_htod_cache())
            } else {
                None
            }
        } else {
            None
        };
        for (i, layer) in self.layers.iter().enumerate() {
            res = self.mapper.map(res, i)?;
            #[cfg(feature = "cuda")]
            let (layout, slot_mapping_1d) = if res.device().is_cuda() {
                let location = res.device().location();
                if let std::collections::hash_map::Entry::Vacant(entry) = layouts.entry(location) {
                    entry.insert(if rectangular {
                        crate::cuda::qwen4_exp::TokenLayout::rectangular(batch, seq_len)
                    } else {
                        crate::cuda::qwen4_exp::TokenLayout::from_host(
                            &spans,
                            &kv_lens,
                            batch * seq_len,
                            res.device(),
                        )?
                    });
                }
                if !ctx.is_paged() && batch == 1 && seq_len == 1 {
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        slot_mappings_1d.entry(location)
                    {
                        let pos_i64 = positions[0].map_or(-1i64, |p| p as i64);
                        entry.insert(Tensor::from_vec(vec![pos_i64], 1, res.device())?);
                    }
                }
                (layouts.get(&location), slot_mappings_1d.get(&location))
            } else {
                (None, None)
            };
            let step = QsaStep {
                mode,
                positions: &positions,
                #[cfg(feature = "cuda")]
                layout,
                #[cfg(feature = "cuda")]
                slot_mapping_1d,
                #[cfg(feature = "cuda")]
                cos_sin_aux: None,
                #[cfg(feature = "cuda")]
                out_scratch: None,
                #[cfg(feature = "cuda")]
                save_verify_stash: is_verify && !ctx.is_paged(),
            };
            if let Some(ple) = &layer.ple {
                let t_ple = prof_decode.then(Instant::now);
                let indices = hybrid_cache
                    .state_indices_for_layer(n_layers)?
                    .ok_or_else(|| candle_core::Error::msg("PLE state indices are missing"))?;
                let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(n_layers) else {
                    candle_core::bail!("Qwen4-Exp PLE state pool is missing");
                };
                let state = PleState {
                    conv: &pool.conv_state,
                    history: &pool.recurrent_state,
                    slots: &indices,
                };
                let pre_state = stash
                    .then(|| -> Result<_> {
                        Ok((
                            pool.gather_conv_state(&indices)?,
                            pool.gather_recurrent_state(&indices)?,
                        ))
                    })
                    .transpose()?;
                let mut conv_inputs = None;
                res = ple.forward(
                    &res,
                    &input_ids.to_device(res.device())?,
                    &state,
                    &PleBatch {
                        seqs: &spans,
                        #[cfg(feature = "cuda")]
                        layout,
                    },
                    pre_state.as_ref().map(|_| &mut conv_inputs),
                )?;
                if let (Some((conv, history)), Some(conv_inputs)) = (pre_state, conv_inputs) {
                    let tokens = (input_ids.to_device(res.device())?.to_dtype(DType::F32)? + 1.0)?;
                    ple_stash = Some(PleStash {
                        slots: stash_slots(),
                        conv,
                        history,
                        conv_inputs: conv_inputs.reshape((batch, seq_len, ()))?,
                        tokens,
                    });
                }
                pending_norm = None;
                if let Some(t0) = t_ple {
                    self.profiler
                        .ple_us
                        .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
            let t_hc1 = prof_decode.then(Instant::now);
            let xn = match pending_norm.take() {
                Some(xn) if xn.device().same_device(res.device()) => xn,
                _ => layer.attn_hc.norm(&res)?,
            };
            let (h, inject) = layer.attn_hc.mix_and_inject(&xn)?;
            if let Some(t0) = t_hc1 {
                self.profiler
                    .hc_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            let out = match &layer.mixer {
                Mixer::Attention(attn) => {
                    let t_qsa = prof_decode.then(Instant::now);
                    let Some(HybridLayerCache::Attention(kv_cache)) = hybrid_cache.get_mut(i)
                    else {
                        candle_core::bail!("Hybrid cache layer {i} is not an attention cache");
                    };
                    let o = attn.forward(
                        &h,
                        &attention_mask.get(h.device()),
                        &cos_sin,
                        Some(kv_cache),
                        ctx.paged_layer(i),
                        ctx.flash_params(),
                        &step,
                    )?;
                    if let Some(t0) = t_qsa {
                        self.profiler
                            .qsa_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    }
                    o
                }
                Mixer::Linear(gdn) => {
                    let t_gdn = prof_decode.then(Instant::now);
                    let indices = hybrid_cache.state_indices_for_layer(i)?.ok_or_else(|| {
                        candle_core::Error::msg(format!(
                            "Hybrid cache layer {i} has no state indices"
                        ))
                    })?;
                    let Some(HybridLayerCache::Recurrent(pool)) = hybrid_cache.get_mut(i) else {
                        candle_core::bail!("Hybrid cache layer {i} is not recurrent");
                    };
                    let pre_state = (gdn_stash.is_some() && !transition_gdn)
                        .then(|| -> Result<_> {
                            Ok((
                                pool.gather_conv_state(&indices)?,
                                pool.gather_recurrent_state(&indices)?,
                            ))
                        })
                        .transpose()?;
                    let mut gdn_cache = if packed_layout.is_some() {
                        GdnLayerCache::gathered(
                            pool.gather_conv_state(&indices)?,
                            pool.gather_recurrent_state(&indices)?,
                            pool.state_layout(),
                        )
                    } else {
                        GdnLayerCache::checkout(pool, &indices, batch_kind)?
                    };
                    let mut projected = None;
                    let out = match &packed_layout {
                        Some(packed) => {
                            forward_packed_gdn(gdn, &h, &mut gdn_cache, batch_kind, packed)?
                        }
                        None => gdn.forward_with_stash(
                            &h,
                            &mut gdn_cache,
                            batch_kind,
                            if transition_gdn { checkpoint_lanes } else { 1 },
                            transition_gdn,
                            gdn_stash.as_ref().map(|_| &mut projected),
                        )?,
                    };
                    if let Some(stash) = gdn_stash.as_mut() {
                        let rollback = match (projected, pre_state) {
                            (Some(GdnSpeculativeStash::Transition(transitions)), None) => {
                                GdnLayerRollback::Transition(transitions)
                            }
                            (
                                Some(GdnSpeculativeStash::Replay(projected)),
                                Some((conv_state, recurrent_state)),
                            ) => GdnLayerRollback::Replay {
                                projected,
                                conv_state,
                                recurrent_state,
                            },
                            _ => candle_core::bail!(
                                "Qwen4-Exp GDN verify returned no matching rollback stash"
                            ),
                        };
                        stash.layers.push(GdnLayerStash {
                            layer_idx: i,
                            state_layout: pool.state_layout(),
                            rollback,
                        });
                    }
                    gdn_cache.commit(pool, &indices, recurrent_metadata.state_indices_host())?;
                    if let Some(t0) = t_gdn {
                        self.profiler
                            .gdn_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    }
                    out
                }
            };
            let t_hc2 = prof_decode.then(Instant::now);
            let (next_res, xn) = layer
                .attn_hc
                .combine(&res, &out, &inject, Some(&layer.mlp_hc))?;
            res = next_res;
            let xn = match xn {
                Some(xn) => xn,
                None => layer.mlp_hc.norm(&res)?,
            };
            let (h, inject) = layer.mlp_hc.mix_and_inject(&xn)?;
            if let Some(t0) = t_hc2 {
                self.profiler
                    .hc_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            let t_moe = prof_decode.then(Instant::now);
            let out = layer.moe.forward(&h)?;
            if let Some(t0) = t_moe {
                self.profiler
                    .moe_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            let t_hc3 = prof_decode.then(Instant::now);
            let next = match self.layers.get(i + 1) {
                Some(next) if next.ple.is_none() => Some(&next.attn_hc),
                Some(_) => None,
                None => Some(&self.final_mixer),
            };
            let (next_res, xn) = layer.mlp_hc.combine(&res, &out, &inject, next)?;
            res = next_res;
            pending_norm = xn;
            if let Some(t0) = t_hc3 {
                self.profiler
                    .hc_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
        }
        if matches!(chunk_logits, ChunkLogits::Skip) {
            if store_spec && batch_kind == RecurrentBatchKind::Prefill {
                let res_dev = res.to_device(&self.device)?;
                let positions = position_ids.to_device(&self.device)?;
                *self
                    .last_full_capture
                    .lock()
                    .expect("spec capture poisoned") = Some(SpecCapture {
                    hidden: res_dev,
                    positions,
                    taps: Vec::new(),
                });
            }
            return Tensor::zeros((0,), self.dtype, &self.device);
        }
        let t_lm = prof_decode.then(Instant::now);
        let res = res.to_device(&self.device)?;
        if verify_rollback {
            *self.gdn_replay_stash.lock().expect("gdn stash poisoned") = gdn_stash;
            *self.ple_stash.lock().expect("ple stash poisoned") = ple_stash;
        }
        if store_spec {
            let positions = position_ids.to_device(&self.device)?;
            *self
                .last_full_capture
                .lock()
                .expect("spec capture poisoned") = (batch_kind == RecurrentBatchKind::Prefill)
                .then(|| SpecCapture {
                    hidden: res.clone(),
                    positions: positions.clone(),
                    taps: Vec::new(),
                });
            let (spec_hidden, spec_positions) = match chunk_logits {
                ChunkLogits::LastTokenOnly => (
                    res.narrow(1, seq_len - 1, 1)?.contiguous()?,
                    positions.narrow(2, seq_len - 1, 1)?.contiguous()?,
                ),
                ChunkLogits::FromContext => (
                    ctx.logits(&res)?,
                    ctx.logits(&positions.permute((1, 2, 0))?.contiguous()?)?
                        .permute((2, 0, 1))?
                        .contiguous()?,
                ),
                ChunkLogits::Skip => unreachable!(),
            };
            *self
                .last_spec_capture
                .lock()
                .expect("spec capture poisoned") = Some(SpecCapture {
                hidden: spec_hidden,
                positions: spec_positions,
                taps: Vec::new(),
            });
        }
        let xn = match pending_norm {
            Some(xn) if xn.device().same_device(&self.device) => xn,
            _ => self.final_mixer.norm(&res)?,
        };
        let xn = match chunk_logits {
            ChunkLogits::FromContext => ctx.logits(&xn)?,
            ChunkLogits::LastTokenOnly => xn.narrow(1, seq_len - 1, 1)?.contiguous()?,
            ChunkLogits::Skip => unreachable!(),
        };
        let xs = self.final_mixer.mix(&xn)?;
        let logits = ctx.lm_head(&*self.lm_head, &xs)?;
        if let Some(t0) = t_lm {
            self.profiler
                .lm_head_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        // Run MoE promotion & step bookkeeping AFTER enqueueing `lm_head` on GPU so CPU
        // promotion planning/disk reads overlap with the 398 MB `lm_head` GEMV (Bug #9 fix).
        let t_end = prof_decode.then(Instant::now);
        if let Some(engine) = &self.tiered_moe {
            engine.end_step(batch_kind == RecurrentBatchKind::Prefill);
        }
        if let Some(t0) = t_end {
            self.profiler
                .end_step_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if prof_decode {
            self.profiler.on_exit_decode();
        }
        Ok(logits)
    }
}

impl IsqModel for Qwen4ExpTextModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_lm = uvb.pp("model").pp("language_model");
        if let Some(embed_tokens) = &self.embed_tokens {
            uvb_lm.pp("embed_tokens").add(embed_tokens);
        }
        let add_hc = |uvb: &UnVarBuilder, hc: &GatedResidual| {
            uvb.pp("hc_norm")
                .add_tensor("weight", (&hc.norm_weight - 1.0).expect("hc norm weight"));
        };
        add_hc(&uvb_lm.pp("hyper_connection_mixer"), &self.final_mixer);
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let uvb_l = uvb_lm.pp("layers").pp(layer_idx);
            add_hc(&uvb_l.pp("attn_hyper_connection"), &layer.attn_hc);
            add_hc(&uvb_l.pp("mlp_hyper_connection"), &layer.mlp_hc);
            match &layer.mixer {
                Mixer::Attention(attn) => {
                    let sa = uvb_l.pp("self_attn");
                    sa.pp("q_norm").add(&attn.q_norm);
                    sa.pp("k_norm").add(&attn.k_norm);
                    sa.pp("indexer").pp("q_layernorm").add(&attn.index_q_norm);
                    sa.pp("indexer").pp("k_layernorm").add(&attn.index_k_norm);
                }
                Mixer::Linear(gdn) => {
                    let la = uvb_l.pp("linear_attn");
                    la.add_tensor("conv1d.weight", gdn.conv1d_weight.clone());
                    la.add_tensor("dt_bias", gdn.dt_bias.clone());
                    la.add_tensor("A_log", gdn.a_log.clone());
                    la.pp("norm").add_tensor("weight", gdn.norm.weight.clone());
                }
            }
            layer.moe.add_residual_tensors(&uvb_l.pp("mlp"));
        }
        if let Some(mtp) = &self.mtp {
            mtp.residual_tensors(&uvb);
        }
        uvb.to_safetensors()
    }
}
