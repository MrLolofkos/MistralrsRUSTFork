#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use crate::attention::AttentionMask;
use crate::layers_masker::CausalMaskConfig;
use std::{
    any::Any,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

/// Default prefill chunk size for non-paged (Windows) execution when `--max-prefill-chunk-tokens`
/// is propagated from the server builder or overridden via `MISTRALRS_PREFILL_CHUNK_TOKENS`.
static UNPAGED_PREFILL_CHUNK_TOKENS: AtomicUsize = AtomicUsize::new(2048);

pub(crate) const PREFILL_CANCELED_MARKER: &str = "__MISTRALRS_PREFILL_CANCELED__";

std::thread_local! {
    static PREFILL_CANCEL_CHECK: std::cell::RefCell<Option<Box<dyn Fn() -> bool>>> =
        std::cell::RefCell::new(None);
}

pub(crate) struct PrefillCancelGuard;

impl PrefillCancelGuard {
    pub(crate) fn install(check: impl Fn() -> bool + 'static) -> Self {
        PREFILL_CANCEL_CHECK.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(check));
        });
        Self
    }
}

impl Drop for PrefillCancelGuard {
    fn drop(&mut self) {
        PREFILL_CANCEL_CHECK.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
}

fn is_prefill_canceled() -> bool {
    PREFILL_CANCEL_CHECK.with(|slot| slot.borrow().as_ref().is_some_and(|check| check()))
}

/// Configure the unpaged prefill chunk size for Qwen4-Exp (used on Windows / non-paged schedulers
/// where `--max-prefill-chunk-tokens` would otherwise be dropped by `DefaultScheduler`).
pub fn set_unpaged_prefill_chunk_tokens(tokens: usize) {
    UNPAGED_PREFILL_CHUNK_TOKENS.store(tokens, Ordering::Relaxed);
}

fn unpaged_prefill_chunk_tokens() -> usize {
    if let Ok(raw) = std::env::var("MISTRALRS_PREFILL_CHUNK_TOKENS") {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            return parsed;
        }
    }
    UNPAGED_PREFILL_CHUNK_TOKENS.load(Ordering::Relaxed)
}

use candle_core::{Device, Result, Tensor, D};
use mistralrs_quant::ShardedVarBuilder;
use text::Qwen4ExpTextModel;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    layers::CausalMasker,
    layers_masker::PastKvLenCache,
    paged_attention::{
        encoder_cache::{CacheModality, EncoderCacheManager},
        AttentionImplementation, HybridPagedKvCacheConfig, ModelConfigLike, ModelConfigMetadata,
    },
    pipeline::{
        EitherCache, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
    },
    vision_models::{
        multimodal_layout::PackedMultimodalLayout,
        qwen3_5::packed_visual::{PackedVisualEncoder, PackedVisualInput},
        qwen3_vl::{
            concatenate_visual_items, vision::Qwen3VLVisionModel, Qwen3VLVisionSpecificArgs,
            VisualEncoder,
        },
    },
};

pub(crate) mod checkpoint;
pub(crate) mod config;
mod mtp;
mod ple;
mod qsa;
mod speculative;
mod text;

pub(crate) use crate::vision_models::qwen3_vl::Qwen3VLProcessor as Qwen4ExpProcessor;
pub(crate) use checkpoint::layer_resources;
pub(crate) use config::Config;

/// Hybrid paged config that also budgets for the per-token QSA aux cache beside the KV cache.
pub(crate) struct Qwen4ExpPagedConfig {
    inner: HybridPagedKvCacheConfig,
    aux_dim: usize,
    dense_kv_cap: usize,
}

impl Qwen4ExpPagedConfig {
    pub(crate) fn new(
        base: ModelConfigMetadata,
        layer_types: &[config::LayerType],
        aux_dim: usize,
        dense_kv_cap: usize,
    ) -> Self {
        Self {
            inner: HybridPagedKvCacheConfig::new(
                base,
                layer_types
                    .iter()
                    .map(|ty| matches!(ty, config::LayerType::FullAttention))
                    .collect(),
            )
            .with_uniform_prefix_prefill_attention_features(Default::default()),
            aux_dim,
            dense_kv_cap,
        }
    }
}

impl ModelConfigLike for Qwen4ExpPagedConfig {
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len()
    }
    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size()
    }
    fn num_kv_heads(&self) -> usize {
        self.inner.num_kv_heads()
    }
    fn num_attn_heads(&self) -> usize {
        self.inner.num_attn_heads()
    }
    fn k_head_dim(&self) -> usize {
        self.inner.k_head_dim()
    }
    fn v_head_dim(&self) -> usize {
        self.inner.v_head_dim()
    }
    fn attention_backend_kind(&self) -> crate::paged_attention::AttentionBackendKind {
        self.inner.attention_backend_kind()
    }
    fn attention_backend_kind_for_layer(
        &self,
        layer_idx: usize,
    ) -> crate::paged_attention::AttentionBackendKind {
        self.inner.attention_backend_kind_for_layer(layer_idx)
    }
    // Token-major rows keep sparse gathers coalesced; decode never runs FlashInfer's group-limited kernels
    fn kv_cache_layout(&self) -> crate::paged_attention::KvCacheLayout {
        if cfg!(feature = "cuda") {
            crate::paged_attention::KvCacheLayout::FlashInferHnd
        } else {
            self.inner.kv_cache_layout()
        }
    }
    fn kv_cache_layout_for_layer(&self, layer_idx: usize) -> crate::paged_attention::KvCacheLayout {
        if cfg!(feature = "cuda") {
            crate::paged_attention::KvCacheLayout::FlashInferHnd
        } else {
            self.inner.kv_cache_layout_for_layer(layer_idx)
        }
    }
    fn kv_cache_elements_per_token(&self) -> usize {
        self.inner.kv_cache_elements_per_token()
    }
    fn layer_has_paged_kv_cache(&self, layer_idx: usize) -> bool {
        self.inner.layer_has_paged_kv_cache(layer_idx)
    }
    fn layer_kv_cache_elements_per_token(&self, layer_idx: usize) -> Option<usize> {
        self.inner
            .layer_kv_cache_elements_per_token(layer_idx)
            .map(|elements| elements + self.aux_dim)
    }
    fn prefix_prefill_attention_features(
        &self,
        layer_idx: usize,
    ) -> Option<crate::paged_attention::PrefixPrefillAttentionFeatures> {
        self.inner.prefix_prefill_attention_features(layer_idx)
    }
    fn prefix_prefill_kv_len_cap(&self) -> Option<usize> {
        Some(self.dense_kv_cap)
    }
}

pub struct Qwen4ExpModel {
    text: Qwen4ExpTextModel,
    mtp_n_predict: std::sync::atomic::AtomicUsize,
    mtp_auto_depth: std::sync::atomic::AtomicBool,
    mtp_proposer: crate::speculative::builtin_mtp::BuiltinMtpProposer,
    prompt_lookup_proposer: crate::speculative::PromptLookupProposer,
    draft_lm_head: Mutex<Option<Arc<dyn mistralrs_quant::QuantMethod>>>,
    vision: Option<Qwen3VLVisionModel>,
    vision_on_cpu: bool,
    spatial_merge_size: usize,
    image_token_id: u32,
    video_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl Qwen4ExpModel {
    pub fn new(
        cfg: &Config,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let real_device = normal_loading_metadata.real_device.clone();
        // Use top-level quantization_config if present, otherwise fall back to text_config's
        let mut text_config = cfg.text_config.clone();
        if cfg.quantization_config.is_some() {
            text_config.quantization_config = cfg.quantization_config.clone();
        }
        let text = Qwen4ExpTextModel::new(
            &text_config,
            vb.clone(),
            cfg.tie_word_embeddings,
            cfg.mtp,
            normal_loading_metadata,
            attention_mechanism,
        )?;
        let text_only = std::env::var("MISTRALRS_QWEN4_TEXT_ONLY")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let force_vision_gpu = std::env::var("MISTRALRS_VISION_ON_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let force_vision_cpu = std::env::var("MISTRALRS_VISION_ON_CPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        // When MoE experts are host-backed (VRAM-constrained GPU), place the vision tower on CPU
        // by default so every MiB of dedicated VRAM powers Tier-1 Hot Experts.
        let vision_on_cpu = !text_only
            && real_device.is_cuda()
            && !force_vision_gpu
            && (force_vision_cpu || text.has_tiered_moe());
        let vision_device = if vision_on_cpu {
            Device::Cpu
        } else {
            real_device
        };
        let vision_vb = if vb.contains_tensor("vision_tower.patch_embed.proj.weight") {
            vb.pp("vision_tower")
        } else {
            vb.pp("model").pp("visual")
        }
        .without_lora_registry();
        let vision = if text_only {
            if cfg.vision_config.is_some() {
                tracing::info!(
                    "Qwen4ExpModel: skipping vision tower (MISTRALRS_QWEN4_TEXT_ONLY=1)"
                );
            }
            None
        } else {
            let loaded = cfg
                .vision_config
                .as_ref()
                .map(|vision_cfg| {
                    Qwen3VLVisionModel::new(
                        vision_cfg,
                        &cfg.quantization_config
                            .clone()
                            .or_else(|| cfg.text_config.quantization_config.clone()),
                        vision_vb.set_device(vision_device.clone()),
                    )
                })
                .transpose()?;
            if loaded.is_some() && vision_on_cpu {
                tracing::info!(
                    "Qwen4ExpModel: offloaded vision tower to CPU to free dedicated VRAM for Tier-1 MoE Hot Bank"
                );
            }
            loaded
        };
        Ok(Self {
            text,
            mtp_n_predict: std::sync::atomic::AtomicUsize::new(0),
            mtp_auto_depth: std::sync::atomic::AtomicBool::new(false),
            mtp_proposer: Default::default(),
            prompt_lookup_proposer: Default::default(),
            draft_lm_head: Mutex::new(None),
            vision,
            vision_on_cpu,
            spatial_merge_size: cfg
                .vision_config
                .as_ref()
                .map_or(0, |vision| vision.spatial_merge_size),
            image_token_id: cfg.image_token_id,
            video_token_id: cfg.video_token_id,
            vision_start_token_id: cfg.vision_start_token_id,
            vision_end_token_id: cfg.vision_end_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(32))),
        })
    }

    fn vision(&self) -> Result<&Qwen3VLVisionModel> {
        self.vision
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("this Qwen4-Exp checkpoint has no vision tower"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        input_ids: &Tensor,
        input_ids_full: &Tensor,
        pixel_values: Option<Tensor>,
        pixel_values_videos: Option<Tensor>,
        image_grid_thw: Option<Tensor>,
        video_grid_thw: Option<Tensor>,
        rope_img_grid_thw: Option<Tensor>,
        rope_vid_grid_thw: Option<Tensor>,
        seqlens: Vec<usize>,
        continuous_img_pad: Vec<Vec<(usize, usize)>>,
        continuous_vid_pad: Vec<Vec<(usize, usize)>>,
        image_hashes: &[u64],
        video_hashes: &[u64],
        packed_layout: Option<&PackedMultimodalLayout>,
        prompt_position_ids: Option<&Tensor>,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let seqlen_offsets = ctx.seqlen_offsets();
        let (batch_sz, seq_len) = input_ids.dims2()?;

        // Bug #8 fix (Part 1): Honor `--max-prefill-chunk-tokens` on non-paged Windows schedulers
        // for single-sequence text prefill so 16K-256K prompts never blow up peak activation VRAM
        // or allocate O(N^2) causal masks.
        let chunk_limit = unpaged_prefill_chunk_tokens();
        let mtp_active = self.mtp_n_predict.load(Ordering::Relaxed) > 0 && self.text.mtp.is_some();
        let can_chunk_unpaged_prefill = !ctx.is_paged()
            && self.text.device.is_cuda()
            && chunk_limit > 0
            && batch_sz == 1
            && seq_len > chunk_limit
            && pixel_values.is_none()
            && pixel_values_videos.is_none()
            && packed_layout.is_none()
            && rope_img_grid_thw.is_none()
            && rope_vid_grid_thw.is_none()
            && ctx
                .recurrent_metadata()
                .is_some_and(|m| m.batch_kind() == crate::pipeline::RecurrentBatchKind::Prefill)
            && ctx.context_lens() == [(seq_len - 1, 1)];
        if can_chunk_unpaged_prefill {
            let base_offset = seqlen_offsets.first().copied().unwrap_or(0);
            let all_prompt_toks = if mtp_active {
                Some(
                    input_ids
                        .flatten_all()?
                        .to_dtype(candle_core::DType::U32)?
                        .to_vec1::<u32>()?,
                )
            } else {
                None
            };
            let mut start = 0usize;
            while start < seq_len {
                if is_prefill_canceled() {
                    return Err(candle_core::Error::Msg(
                        PREFILL_CANCELED_MARKER.to_string(),
                    ));
                }
                let len = (seq_len - start).min(chunk_limit);
                let is_last = start + len == seq_len;
                let chunk_offset = base_offset + start;
                let chunk_offsets = vec![chunk_offset];
                let chunk_ids = input_ids.narrow(1, start, len)?.contiguous()?;
                let chunk_max_kv_len = chunk_offset + len;
                // Native CUDA QsaMode::Sparse (`kv_len > dense_kv_cap`) enforces causality in-kernel
                // and ignores `attention_mask` -> skip CausalMasker completely (0 bytes VRAM!).
                let chunk_offsets_slice: &[usize] = &chunk_offsets;
                let chunk_mask = if len <= 1 || chunk_max_kv_len > self.text.dense_kv_cap {
                    AttentionMask::None
                } else {
                    CausalMasker.make_causal_mask(
                        &chunk_ids,
                        &chunk_offsets_slice as &dyn PastKvLenCache,
                        self.text.dtype,
                        &CausalMaskConfig {
                            sliding_window: self.text.cfg.sliding_window,
                            ..Default::default()
                        },
                    )?
                };
                let chunk_embeds = self.text.embed_tokens(&chunk_ids)?;
                let chunk_position_ids =
                    crate::vision_models::text_mrope_position_ids(&chunk_ids, &chunk_offsets)?;
                let logits_mode = if is_last {
                    text::ChunkLogits::LastTokenOnly
                } else {
                    text::ChunkLogits::Skip
                };
                let out = self.text.forward_embeds_chunk(
                    chunk_embeds,
                    &chunk_ids,
                    &chunk_mask,
                    &chunk_position_ids,
                    ctx,
                    &chunk_offsets,
                    logits_mode,
                )?;
                if let Some(all_toks) = &all_prompt_toks {
                    if let Some(cap) = self.text.last_full_capture() {
                        self.mtp_proposer.prefill_contiguous_chunk(
                            self,
                            usize::MAX,
                            &all_toks[start..start + len],
                            all_toks.get(start + len).copied(),
                            &cap.hidden,
                            &cap.positions,
                            chunk_offset,
                            is_last,
                        )?;
                    }
                }
                if is_last {
                    return Ok(out);
                }
                start += len;
            }
        }

        // Bug #8 fix (Part 2): On unpaged CUDA in `QsaMode::Sparse` (`max_kv_len > dense_kv_cap`),
        // `qsa_select` + `qsa_attention` enforce causality natively and ignore `attention_mask`,
        // so skip allocating an unused O(N^2) BF16 GPU mask (512 MiB @ 16K -> 8 GiB OOM @ 64K).
        let max_kv_len = seqlen_offsets.iter().copied().max().unwrap_or(0) + seq_len;
        let skip_sparse_cuda_mask =
            self.text.device.is_cuda() && !ctx.is_paged() && max_kv_len > self.text.dense_kv_cap;
        // Later chunks and 1-token decode rows attend through the cache; multi-token contiguous
        // speculative verification also needs a causal mask over `[seq_len, base_len + seq_len]`
        // when in Dense mode.
        let attention_mask = if !skip_sparse_cuda_mask
            && (ctx.is_first_prompt_chunk() || (!ctx.is_paged() && seq_len > 1))
        {
            CausalMasker.make_causal_mask(
                input_ids,
                &seqlen_offsets as &dyn PastKvLenCache,
                self.text.dtype,
                &CausalMaskConfig {
                    sliding_window: self.text.cfg.sliding_window,
                    ..Default::default()
                },
            )?
        } else {
            AttentionMask::None
        };

        let input_embeds = self.text.embed_tokens(input_ids)?;
        if let Some(layout) = packed_layout {
            let position_ids = prompt_position_ids.ok_or_else(|| {
                candle_core::Error::msg("packed Qwen4-Exp prefill is missing prompt position IDs")
            })?;
            let input_embeds = if pixel_values.is_none() && pixel_values_videos.is_none() {
                input_embeds
            } else if self.vision_on_cpu {
                let target_dev = input_embeds.device().clone();
                let pv_cpu = pixel_values
                    .as_ref()
                    .map(|t| t.to_device(&Device::Cpu))
                    .transpose()?;
                let pvv_cpu = pixel_values_videos
                    .as_ref()
                    .map(|t| t.to_device(&Device::Cpu))
                    .transpose()?;
                let ig_cpu = image_grid_thw
                    .as_ref()
                    .map(|t| t.to_device(&Device::Cpu))
                    .transpose()?;
                let vg_cpu = video_grid_thw
                    .as_ref()
                    .map(|t| t.to_device(&Device::Cpu))
                    .transpose()?;
                PackedVisualEncoder::new(
                    self.vision()?,
                    &self.encoder_cache,
                    self.spatial_merge_size,
                )
                .prepare(PackedVisualInput {
                    input_embeds: input_embeds.to_device(&Device::Cpu)?,
                    pixel_values: pv_cpu.as_ref(),
                    pixel_values_videos: pvv_cpu.as_ref(),
                    image_grid_thw: ig_cpu.as_ref(),
                    video_grid_thw: vg_cpu.as_ref(),
                    image_hashes,
                    video_hashes,
                    layout,
                })?
                .input_embeds
                .to_device(&target_dev)?
            } else {
                PackedVisualEncoder::new(
                    self.vision()?,
                    &self.encoder_cache,
                    self.spatial_merge_size,
                )
                .prepare(PackedVisualInput {
                    input_embeds,
                    pixel_values: pixel_values.as_ref(),
                    pixel_values_videos: pixel_values_videos.as_ref(),
                    image_grid_thw: image_grid_thw.as_ref(),
                    video_grid_thw: video_grid_thw.as_ref(),
                    image_hashes,
                    video_hashes,
                    layout,
                })?
                .input_embeds
            };
            return self.text.forward_embeds(
                input_embeds,
                input_ids,
                &attention_mask,
                position_ids,
                ctx,
            );
        }
        let mut input_embeds = input_embeds;
        let hidden_dim = input_embeds.dim(D::Minus1)?;
        for (media, grid, hashes, pads, modality) in [
            (
                pixel_values.as_ref(),
                image_grid_thw.as_ref(),
                image_hashes,
                &continuous_img_pad,
                CacheModality::Image,
            ),
            (
                pixel_values_videos.as_ref(),
                video_grid_thw.as_ref(),
                video_hashes,
                &continuous_vid_pad,
                CacheModality::Video,
            ),
        ] {
            let Some(media) = media else {
                continue;
            };
            let Some(grid) = grid else {
                candle_core::bail!("{modality:?} pixel values require a grid_thw");
            };
            let mut media = media.clone();
            if media.rank() > 2 {
                let last_dim = media.dim(D::Minus1)?;
                media = media.reshape(((), last_dim))?;
            }
            let vision = self.vision()?;
            let (media_v, grid_v) = if self.vision_on_cpu {
                (media.to_device(&Device::Cpu)?, grid.to_device(&Device::Cpu)?)
            } else {
                (media, grid.clone())
            };
            let (embeds, _) = if hashes.is_empty() {
                vision.forward(&media_v, &grid_v)?
            } else {
                let items =
                    VisualEncoder::new(vision, &self.encoder_cache, self.spatial_merge_size)
                        .encode(&media_v, &grid_v, hashes, modality)?;
                concatenate_visual_items(&items)?
            };
            let embeds = embeds
                .to_device(input_embeds.device())?
                .to_dtype(self.text.dtype)?;
            let expected: usize = pads
                .iter()
                .flat_map(|spans| spans.iter().map(|(s, e)| e - s))
                .sum();
            if embeds.dim(0)? != expected {
                candle_core::bail!(
                    "{modality:?} embedding length {} does not match placeholder tokens {expected}",
                    embeds.dim(0)?
                );
            }
            let mut offset = 0usize;
            for (batch, spans) in pads.iter().enumerate() {
                for &(start, end) in spans {
                    let len = end - start;
                    input_embeds = input_embeds.slice_assign(
                        &[batch..batch + 1, start..end, 0..hidden_dim],
                        &embeds.narrow(0, offset, len)?.unsqueeze(0)?,
                    )?;
                    offset += len;
                }
            }
        }

        let position_ids = if rope_img_grid_thw.is_none() && rope_vid_grid_thw.is_none() {
            // Text-only rows use plain positions on all three MRoPE planes; no host round trip needed
            match crate::vision_models::text_decode_mrope_position_ids_from_context(input_ids, ctx)?
            {
                Some(position_ids) => Some(position_ids),
                None => Some(crate::vision_models::text_mrope_position_ids(
                    input_ids,
                    seqlen_offsets,
                )?),
            }
        } else {
            None
        };
        let position_ids = match position_ids {
            Some(position_ids) => position_ids,
            None => {
                let mut ropeidx_attn_mask_bs = Vec::new();
                let max_seqlens = *seqlens
                    .iter()
                    .max()
                    .ok_or(candle_core::Error::Msg("seqlens is empty".to_string()))?;
                for len in &seqlens {
                    ropeidx_attn_mask_bs.push(Tensor::new(
                        [vec![1f32; *len], vec![0f32; max_seqlens - len]].concat(),
                        input_ids.device(),
                    )?);
                }
                let ropeidx_attn_mask = Tensor::stack(&ropeidx_attn_mask_bs, 0)?;
                let (position_ids, mrope_position_deltas) = super::qwen3_vl::get_rope_index(
                    input_ids_full,
                    rope_img_grid_thw.as_ref(),
                    rope_vid_grid_thw.as_ref(),
                    &AttentionMask::Custom(ropeidx_attn_mask),
                    self.spatial_merge_size,
                    self.image_token_id,
                    self.video_token_id,
                    self.vision_start_token_id,
                    self.vision_end_token_id,
                )?;
                crate::vision_models::mrope_position_ids_for_input(
                    &position_ids,
                    &mrope_position_deltas,
                    input_ids,
                    seqlen_offsets,
                )?
            }
        };

        let out = self.text.forward_embeds(
            input_embeds,
            input_ids,
            &attention_mask,
            &position_ids,
            ctx,
        )?;
        if mtp_active
            && !ctx.is_paged()
            && batch_sz == 1
            && ctx
                .recurrent_metadata()
                .is_some_and(|m| m.batch_kind() == crate::pipeline::RecurrentBatchKind::Prefill)
        {
            if let Some(cap) = self.text.last_full_capture() {
                let toks = input_ids
                    .flatten_all()?
                    .to_dtype(candle_core::DType::U32)?
                    .to_vec1::<u32>()?;
                let base_offset = seqlen_offsets.first().copied().unwrap_or(0);
                self.mtp_proposer.prefill_contiguous_chunk(
                    self,
                    usize::MAX,
                    &toks,
                    None,
                    &cap.hidden,
                    &cap.positions,
                    base_offset,
                    true,
                )?;
            }
        }
        Ok(out)
    }
}

impl crate::block_diffusion::BlockDiffusionMixin for Qwen4ExpModel {}

impl MultimodalModel for Qwen4ExpModel {
    #[cfg(feature = "cuda")]
    fn prepare_optional_weights(
        &mut self,
        budget: &dyn Fn(&Device) -> Result<crate::memory_plan::WeightAllocationBudget>,
    ) -> Result<()> {
        self.text.prepare_optional_weights(budget)
    }

    #[cfg(feature = "cuda")]
    fn reclaimable_weight_cache_bytes(&self) -> Vec<(Device, usize)> {
        self.text.reclaimable_weight_cache_bytes()
    }

    fn supports_packed_prefill(&self) -> bool {
        true
    }

    fn supports_mixed_media_batches(&self) -> bool {
        true
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut crate::pipeline::ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let Qwen3VLVisionSpecificArgs {
            input_ids_full,
            pixel_values_videos,
            image_grid_thw,
            video_grid_thw,
            rope_img_grid_thw,
            rope_vid_grid_thw,
            seqlens,
            continuous_img_pad,
            continuous_vid_pad,
            image_hashes,
            video_hashes,
            packed_layout,
            prompt_position_ids,
        } = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `Qwen3VLVisionSpecificArgs`");
        let pixel_values_video = pixel_values_videos.or_else(|| {
            (image_grid_thw.is_none() && video_grid_thw.is_some())
                .then(|| pixel_values.clone())
                .flatten()
        });
        let pixel_values = (image_grid_thw.is_some()).then_some(pixel_values).flatten();
        let rope_img = rope_img_grid_thw.or(image_grid_thw.clone());
        let rope_vid = rope_vid_grid_thw.or(video_grid_thw.clone());
        self.forward(
            input_ids,
            &input_ids_full,
            pixel_values,
            pixel_values_video,
            image_grid_thw,
            video_grid_thw,
            rope_img,
            rope_vid,
            seqlens,
            continuous_img_pad,
            continuous_vid_pad,
            &image_hashes,
            &video_hashes,
            packed_layout.as_ref(),
            prompt_position_ids.as_ref(),
            ctx,
        )
    }
    fn cache(&self) -> &EitherCache {
        &self.text.cache
    }
    fn device(&self) -> &Device {
        &self.text.device
    }
    fn max_seq_len(&self) -> usize {
        self.text.max_seq_len
    }
    #[cfg(feature = "cuda")]
    fn supports_cuda_decode_graphs(&self) -> bool {
        self.text.supports_decode_graphs()
    }
    #[cfg(feature = "cuda")]
    fn supports_cuda_decode_graphs_for_args(&self, model_specific_args: &dyn Any) -> bool {
        self.supports_cuda_decode_graphs()
            && model_specific_args
                .downcast_ref::<Qwen3VLVisionSpecificArgs>()
                .is_some()
    }
    fn config(&self) -> &ModelConfigMetadata {
        &self.text.cfg
    }
    fn model_config(&self) -> Arc<dyn ModelConfigLike + Send + Sync> {
        let mut layer_types = self.text.layer_types.clone();
        layer_types.extend(
            self.text
                .mtp
                .as_ref()
                .map(|_| config::LayerType::FullAttention),
        );
        Arc::new(Qwen4ExpPagedConfig::new(
            self.text.cfg.clone(),
            &layer_types,
            self.text.aux_dim,
            self.text.dense_kv_cap,
        ))
    }
    fn default_model_specific_args(&self, input_ids: &Tensor) -> Box<dyn Any> {
        let (batch_size, seq_len) = input_ids.dims2().expect("input ids must be rank 2");
        Box::new(Qwen3VLVisionSpecificArgs {
            input_ids_full: input_ids.clone(),
            pixel_values_videos: None,
            image_grid_thw: None,
            video_grid_thw: None,
            rope_img_grid_thw: None,
            rope_vid_grid_thw: None,
            seqlens: vec![seq_len; batch_size],
            continuous_img_pad: vec![],
            continuous_vid_pad: vec![],
            image_hashes: vec![],
            video_hashes: vec![],
            packed_layout: None,
            prompt_position_ids: None,
        })
    }
    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }
    fn encoder_cache_counters(
        &self,
    ) -> Option<(
        Arc<std::sync::atomic::AtomicUsize>,
        Arc<std::sync::atomic::AtomicUsize>,
    )> {
        Some(
            self.encoder_cache
                .lock()
                .expect("encoder cache poisoned")
                .counters(),
        )
    }
}

impl IsqModel for Qwen4ExpModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let mut tensors = self.text.residual_tensors();
        if let Some(vision) = &self.vision {
            tensors.extend(vision.residual_tensors());
        }
        tensors
    }
}

impl AnyMoeBaseModelMixin for Qwen4ExpModel {}
