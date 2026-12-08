//! Multi-token prediction head shipped inside Qwen4-Exp checkpoints (`mtp.*`).
//!
//! Mirrors vLLM's `Qwen4ExpMultiTokenPredictor`: `fc_embedding(norm(embed(next_token)))` is added to every
//! stream of `fc_hidden(norm(target_hidden))`, then one QSA + MoE block with hyper-connections runs and the
//! head's own final mixer collapses the streams for `lm_head`. The pre-mixer 4-stream residual feeds the next
//! chained draft.

use std::sync::{Arc, Mutex};

use candle_core::{DType, Device, Module, Result, Tensor};
use mistralrs_quant::{GgufArchive, GgufWeightSource, QuantMethod, ReplicatedLayer, ShardedVarBuilder};

use super::{
    config::{QsaConfig, TextConfig},
    qsa::{QsaAttention, QsaMode, QsaStep},
    text::{SparseMoeBlock, SparseMoeDevices},
};
use crate::{
    attention::AttentionMask,
    device_map::DeviceMapper,
    kv_cache::KvCache,
    layers::{CausalMasker, GatedResidual, GemmaRmsNorm, Qwen3VLRotaryEmbedding},
    layers_masker::{CausalMaskConfig, PastKvLenCache},
    paged_attention::AttentionImplementation,
    pipeline::text_models_inputs_processor::FlashParams,
    speculative::builtin_mtp::{MtpAttentionInputs, MtpDraftOutput},
    utils::unvarbuilder::UnVarBuilder,
};

pub const MTP_FC_WEIGHT: &str = "mtp.fc_embedding.weight";

#[cfg(feature = "cuda")]
#[derive(Clone)]
pub(super) struct MtpContiguousSnapshot {
    pub(super) kv_len: usize,
    pub(super) k_cpu: Option<Tensor>,
    pub(super) v_cpu: Option<Tensor>,
    pub(super) qsa_aux: Option<super::qsa::QsaLayerUnpagedSnapshot>,
}

pub(super) struct Qwen4ExpMtpHead {
    pre_fc_norm_embedding: GemmaRmsNorm,
    pre_fc_norm_hidden: GemmaRmsNorm,
    fc_embedding: Arc<dyn QuantMethod>,
    fc_hidden: Arc<dyn QuantMethod>,
    attn: QsaAttention,
    attn_hc: GatedResidual,
    mlp_hc: GatedResidual,
    moe: SparseMoeBlock,
    mixer: GatedResidual,
    rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    qsa: QsaConfig,
    max_seq_len: usize,
    kv_layer_idx: usize,
    hc: usize,
    hidden: usize,
    device: Device,
    dtype: DType,
    /// Private contiguous KV cache for non-paged (Windows STRATA) MTP execution (1 QSA layer = ~16 MiB).
    contiguous_kv: Mutex<KvCache>,
}

impl Qwen4ExpMtpHead {
    /// Loads a standalone Qwen4-Exp MTP sidecar GGUF (e.g. `mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf`)
    /// with dense QSA/HC/shared weights on `device` (~55 MiB VRAM) and the 256 routed experts on
    /// `Device::Cpu` (~855 MiB RAM, 0 MiB VRAM!) unless `MISTRALRS_MTP_EXPERTS_GPU=1`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_from_gguf(
        path: &std::path::Path,
        cfg: &TextConfig,
        qsa: QsaConfig,
        mapper: &dyn DeviceMapper,
        device: &Device,
        dtype: DType,
        attention_mechanism: &AttentionImplementation,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
        tiered_moe: Option<Arc<mistralrs_quant::MoeTieredEngine>>,
    ) -> Result<Self> {
        let archive = Arc::new(
            GgufArchive::open_file(path)
                .map_err(|e| candle_core::Error::Msg(format!("Failed to open MTP GGUF `{}`: {e}", path.display())))?,
        );
        let mtp_prefix = archive
            .tensors()
            .keys()
            .find_map(|name| name.strip_suffix(".nextn.eh_proj.weight"))
            .ok_or_else(|| candle_core::Error::Msg("MTP GGUF missing `blk.<N>.nextn.eh_proj.weight`".into()))?
            .to_string();
        let bindings = crate::gguf::qwen4exp::build_qwen4exp_mtp_bindings(&archive)
            .map_err(|e| candle_core::Error::Msg(format!("Failed to bind MTP GGUF `{}`: {e}", path.display())))?;
        let source = Arc::new(GgufWeightSource::new(archive.clone(), &bindings, dtype)?);
        let vb = source.sharded_var_builder(device.clone());
        let experts_on_gpu = std::env::var("MISTRALRS_MTP_EXPERTS_GPU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let mtp_q8 = if !experts_on_gpu {
            if let Some(main_eng) = tiered_moe {
                mistralrs_quant::MtpQ8MoeEngine::try_new(
                    archive,
                    &mtp_prefix,
                    cfg.num_experts,
                    cfg.hidden_size,
                    cfg.moe_intermediate_size,
                    main_eng,
                )?
                .map(Arc::new)
            } else {
                None
            }
        } else {
            None
        };
        let expert_device = if experts_on_gpu {
            device.clone()
        } else {
            Device::Cpu
        };
        tracing::info!(
            "Qwen4ExpMtpHead: loaded sidecar GGUF `{}` (dense={:?}, routed_experts={})",
            path.display(),
            device,
            if mtp_q8.is_some() {
                "MtpQ8MoeEngine(7-core AVX2, 0 MiB VRAM)"
            } else if experts_on_gpu {
                "CUDA GPU"
            } else {
                "Legacy CPU"
            }
        );
        Self::load_with_expert_device(
            &vb,
            cfg,
            qsa,
            mapper,
            false,
            device,
            expert_device,
            mtp_q8,
            attention_mechanism,
            rotary_emb,
        )
    }

    /// `vb` is the checkpoint root; the head lives on the non-mapped device with `lm_head`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        vb: &ShardedVarBuilder,
        cfg: &TextConfig,
        qsa: QsaConfig,
        mapper: &dyn DeviceMapper,
        loading_isq: bool,
        device: &Device,
        attention_mechanism: &AttentionImplementation,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    ) -> Result<Self> {
        Self::load_with_expert_device(
            vb,
            cfg,
            qsa,
            mapper,
            loading_isq,
            device,
            device.clone(),
            None,
            attention_mechanism,
            rotary_emb,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_with_expert_device(
        vb: &ShardedVarBuilder,
        cfg: &TextConfig,
        qsa: QsaConfig,
        mapper: &dyn DeviceMapper,
        loading_isq: bool,
        device: &Device,
        expert_device: Device,
        mtp_q8: Option<Arc<mistralrs_quant::MtpQ8MoeEngine>>,
        attention_mechanism: &AttentionImplementation,
        rotary_emb: Arc<Qwen3VLRotaryEmbedding>,
    ) -> Result<Self> {
        if !crate::layers::contains_tensor_or_uqff(vb, MTP_FC_WEIGHT) {
            candle_core::bail!(
                "`--mtp` requested but the checkpoint has no built-in MTP head (`{MTP_FC_WEIGHT}`)."
            );
        }
        if cfg.mtp_num_hidden_layers > 1 {
            candle_core::bail!(
                "Qwen4-Exp MTP supports at most one MTP layer, config has {}",
                cfg.mtp_num_hidden_layers
            );
        }
        if cfg.mtp_use_dedicated_embeddings {
            candle_core::bail!("Qwen4-Exp MTP with dedicated embeddings is not supported");
        }
        let device = device.clone();
        let vb_mtp = vb.pp("mtp");
        let vb_quant = mapper.set_nm_device(vb_mtp.clone(), loading_isq);
        let vb_plain = mapper.set_nm_device(vb_mtp, false);
        let kv_layer_idx = cfg.num_hidden_layers;
        let comm = mapper.get_comm_for(kv_layer_idx)?;
        let hc_hidden = cfg.hc_hidden_size();

        let linear = |vb: ShardedVarBuilder| {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb,
            )
        };
        let vb_layer_quant = vb_quant.pp("layers").pp(0);
        let vb_layer = vb_plain.pp("layers").pp(0);
        let contiguous_kv = KvCache::new_normal(2, cfg.max_position_embeddings, 256);
        Ok(Self {
            pre_fc_norm_embedding: GemmaRmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_plain.pp("pre_fc_norm_embedding"),
            )?,
            pre_fc_norm_hidden: GemmaRmsNorm::new(
                hc_hidden,
                cfg.rms_norm_eps,
                vb_plain.pp("pre_fc_norm_hidden"),
            )?,
            fc_embedding: linear(vb_quant.pp("fc_embedding"))?,
            fc_hidden: linear(vb_quant.pp("fc_hidden"))?,
            attn: QsaAttention::load(
                vb_layer_quant.pp("self_attn"),
                vb_layer.pp("self_attn"),
                cfg,
                qsa,
                rotary_emb.clone(),
                matches!(attention_mechanism, AttentionImplementation::PagedAttention),
                &comm,
            )?,
            attn_hc: GatedResidual::load(
                &cfg.gated_residual_config(),
                &cfg.quantization_config,
                vb_layer.pp("attn_hyper_connection"),
                true,
            )?,
            mlp_hc: GatedResidual::load(
                &cfg.gated_residual_config(),
                &cfg.quantization_config,
                vb_layer.pp("mlp_hyper_connection"),
                true,
            )?,
            moe: if let Some(q8_eng) = mtp_q8 {
                SparseMoeBlock::new_with_mtp_q8(
                    cfg,
                    vb_layer_quant.pp("mlp"),
                    SparseMoeDevices {
                        layer: device.clone(),
                        experts: expert_device,
                    },
                    loading_isq,
                    &comm,
                    q8_eng,
                )?
            } else {
                SparseMoeBlock::new(
                    cfg,
                    vb_layer_quant.pp("mlp"),
                    SparseMoeDevices {
                        layer: device.clone(),
                        experts: expert_device,
                    },
                    loading_isq,
                    &comm,
                )?
            },
            mixer: GatedResidual::load(
                &cfg.gated_residual_config(),
                &cfg.quantization_config,
                vb_plain.pp("hyper_connection_mixer"),
                false,
            )?,
            rotary_emb,
            qsa,
            max_seq_len: cfg.max_position_embeddings,
            kv_layer_idx,
            hc: cfg.hc_count,
            hidden: cfg.hidden_size,
            device,
            dtype: vb.dtype(),
            contiguous_kv: Mutex::new(contiguous_kv),
        })
    }

    pub(super) fn device(&self) -> &Device {
        &self.device
    }

    pub(super) fn dtype(&self) -> DType {
        self.dtype
    }

    /// Absolute paged-KV layer index the head writes to and reads from.
    pub(super) fn kv_layer_idx(&self) -> usize {
        self.kv_layer_idx
    }

    /// One drafter forward over `[b, rows, hidden]` embeddings and `[b, rows, hc * hidden]` target (or chained)
    /// residuals with `[3, b, rows]` MRoPE positions.
    pub(super) fn forward(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
    ) -> Result<MtpDraftOutput> {
        let (batch, rows, _) = input_embeds.dims3()?;
        let embeds = self
            .fc_embedding
            .forward(&self.pre_fc_norm_embedding.forward(input_embeds)?)?;
        let hidden = self.pre_fc_norm_hidden.forward(target_hidden)?.reshape((
            batch,
            rows * self.hc,
            self.hidden,
        ))?;
        let hidden =
            self.fc_hidden
                .forward(&hidden)?
                .reshape((batch, rows, self.hc, self.hidden))?;
        let res = hidden.broadcast_add(&embeds.unsqueeze(2)?)?.reshape((
            batch,
            rows,
            self.hc * self.hidden,
        ))?;

        let cos_sin = self.rotary_emb.compute_cos_sin(positions, res.dtype())?;
        let n_tokens = batch * rows;
        let (mode, spans, kv_lens) = match attention.chunk_ranges {
            Some(ranges) => {
                let spans = ranges
                    .iter()
                    .enumerate()
                    .map(|(b, (start, end))| (b * rows, end - start))
                    .collect::<Vec<_>>();
                let kv_lens = ranges.iter().map(|(_, end)| *end).collect::<Vec<_>>();
                let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
                (QsaMode::for_max_kv_len(&self.qsa, max_kv), spans, kv_lens)
            }
            None => (
                QsaMode::Sparse {
                    max_blocks: self.max_seq_len / self.qsa.compress_ratio,
                },
                Vec::new(),
                Vec::new(),
            ),
        };
        #[cfg(feature = "cuda")]
        let layout = if !res.device().is_cuda() {
            None
        } else if attention.chunk_ranges.is_some() {
            Some(crate::cuda::qwen4_exp::TokenLayout::from_host(
                &spans,
                &kv_lens,
                n_tokens,
                res.device(),
            )?)
        } else {
            Some(crate::cuda::qwen4_exp::TokenLayout::rectangular(
                n_tokens, 1,
            ))
        };
        #[cfg(not(feature = "cuda"))]
        let _ = (spans, kv_lens, n_tokens);
        let step = QsaStep {
            mode,
            positions: &[],
            #[cfg(feature = "cuda")]
            layout: layout.as_ref(),
            #[cfg(feature = "cuda")]
            slot_mapping_1d: None,
            #[cfg(feature = "cuda")]
            cos_sin_aux: None,
            #[cfg(feature = "cuda")]
            out_scratch: None,
            #[cfg(feature = "cuda")]
            save_verify_stash: false,
        };

        let xn = self.attn_hc.norm(&res)?;
        let (h, inject) = self.attn_hc.mix_and_inject(&xn)?;
        let out = self.attn.forward(
            &h,
            attention.attention_mask,
            &cos_sin,
            None,
            Some((attention.kv_cache, attention.metadata)),
            attention.flash_params,
            &step,
        )?;
        let (res, xn) = self
            .attn_hc
            .combine(&res, &out, &inject, Some(&self.mlp_hc))?;
        let xn = match xn {
            Some(xn) => xn,
            None => self.mlp_hc.norm(&res)?,
        };
        let (h, inject) = self.mlp_hc.mix_and_inject(&xn)?;
        let out = self.moe.forward(&h)?;
        let (res, xn) = self
            .mlp_hc
            .combine(&res, &out, &inject, Some(&self.mixer))?;
        let xn = match xn {
            Some(xn) => xn,
            None => self.mixer.norm(&res)?,
        };
        Ok(MtpDraftOutput {
            logits_hidden: self.mixer.mix(&xn)?,
            chain_hidden: Some(res),
        })
    }

    /// Contiguous (non-paged) MTP forward for single-sequence Windows STRATA execution.
    /// Writes positions `[kv_offset .. kv_offset + rows)` into `self.contiguous_kv`.
    pub(super) fn forward_contiguous(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        kv_offset: usize,
    ) -> Result<MtpDraftOutput> {
        let (batch, rows, _) = input_embeds.dims3()?;
        if batch != 1 {
            candle_core::bail!("contiguous MTP forward expects batch=1, got {batch}");
        }
        let embeds = self
            .fc_embedding
            .forward(&self.pre_fc_norm_embedding.forward(input_embeds)?)?;
        let hidden = self.pre_fc_norm_hidden.forward(target_hidden)?.reshape((
            batch,
            rows * self.hc,
            self.hidden,
        ))?;
        let hidden =
            self.fc_hidden
                .forward(&hidden)?
                .reshape((batch, rows, self.hc, self.hidden))?;
        let res = hidden.broadcast_add(&embeds.unsqueeze(2)?)?.reshape((
            batch,
            rows,
            self.hc * self.hidden,
        ))?;

        let cos_sin = self.rotary_emb.compute_cos_sin(positions, res.dtype())?;
        let xn = self.attn_hc.norm(&res)?;
        let (h, inject) = self.attn_hc.mix_and_inject(&xn)?;
        let out = {
            let mut kv = self.contiguous_kv.lock().expect("mtp contiguous_kv poisoned");
            if kv_offset == 0 {
                kv.reset();
            } else if kv.current_seq_len() > kv_offset {
                kv.set_len(kv_offset)?;
            }
            let actual_kv_offset = kv.current_seq_len();
            let total_kv = actual_kv_offset + rows;
            let mode = QsaMode::for_max_kv_len(&self.qsa, total_kv);
            let spans = [(0usize, rows)];
            let kv_lens = [total_kv];
            let pos_opts: Vec<Option<usize>> = (actual_kv_offset..total_kv).map(Some).collect();

            let attention_mask = if rows <= 1 || total_kv > self.qsa.max_selected_tokens() {
                AttentionMask::None
            } else {
                let dummy = Tensor::zeros((1, rows), DType::U32, &self.device)?;
                let offsets = [actual_kv_offset];
                let offsets_slice: &[usize] = &offsets;
                CausalMasker.make_causal_mask(
                    &dummy,
                    &offsets_slice as &dyn PastKvLenCache,
                    self.dtype,
                    &CausalMaskConfig::default(),
                )?
            };

            #[cfg(feature = "cuda")]
            let layout = if res.device().is_cuda() {
                Some(crate::cuda::qwen4_exp::TokenLayout::from_host(
                    &spans,
                    &kv_lens,
                    rows,
                    res.device(),
                )?)
            } else {
                None
            };
            #[cfg(not(feature = "cuda"))]
            let _ = (spans, kv_lens);

            let step = QsaStep {
                mode,
                positions: &pos_opts,
                #[cfg(feature = "cuda")]
                layout: layout.as_ref(),
                #[cfg(feature = "cuda")]
                slot_mapping_1d: None,
                #[cfg(feature = "cuda")]
                cos_sin_aux: None,
                #[cfg(feature = "cuda")]
                out_scratch: None,
                #[cfg(feature = "cuda")]
                save_verify_stash: false,
            };

            self.attn.forward(
                &h,
                &attention_mask,
                &cos_sin,
                Some(&mut *kv),
                None,
                &FlashParams::empty(false),
                &step,
            )?
        };
        let (res, xn) = self
            .attn_hc
            .combine(&res, &out, &inject, Some(&self.mlp_hc))?;
        let xn = match xn {
            Some(xn) => xn,
            None => self.mlp_hc.norm(&res)?,
        };
        let (h, inject) = self.mlp_hc.mix_and_inject(&xn)?;
        let out = self.moe.forward(&h)?;
        let (res, xn) = self
            .mlp_hc
            .combine(&res, &out, &inject, Some(&self.mixer))?;
        let xn = match xn {
            Some(xn) => xn,
            None => self.mixer.norm(&res)?,
        };
        Ok(MtpDraftOutput {
            logits_hidden: self.mixer.mix(&xn)?,
            chain_hidden: Some(res),
        })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn snapshot_qsa_aux(&self) -> Result<Option<super::qsa::QsaDraftRollbackMark>> {
        self.attn.snapshot_unpaged_draft_mark()
    }

    #[cfg(feature = "cuda")]
    pub(super) fn restore_qsa_aux(&self, mark: &super::qsa::QsaDraftRollbackMark) {
        self.attn.restore_unpaged_draft_mark(mark);
        let _ = self.truncate_contiguous_kv(mark.valid_len);
    }

    pub(super) fn truncate_contiguous_kv(&self, len: usize) -> Result<()> {
        let mut kv = self.contiguous_kv.lock().expect("mtp contiguous_kv poisoned");
        if len == 0 {
            kv.reset();
        } else if kv.current_seq_len() > len {
            kv.set_len(len)?;
        }
        Ok(())
    }

    pub(super) fn reset_contiguous_kv(&self) {
        let mut kv = self.contiguous_kv.lock().expect("mtp contiguous_kv poisoned");
        kv.reset();
    }

    #[cfg(feature = "cuda")]
    pub(super) fn snapshot_contiguous_state(&self) -> Result<Option<MtpContiguousSnapshot>> {
        let kv = self.contiguous_kv.lock().expect("mtp contiguous_kv poisoned");
        let kv_len = kv.current_seq_len();
        if kv_len == 0 {
            return Ok(None);
        }
        let (k_cpu, v_cpu) = match &*kv {
            KvCache::Normal { k, v } => (
                k.current_data()?
                    .map(|t| t.to_device(&Device::Cpu)?.contiguous())
                    .transpose()?,
                v.current_data()?
                    .map(|t| t.to_device(&Device::Cpu)?.contiguous())
                    .transpose()?,
            ),
            _ => (None, None),
        };
        drop(kv);
        let qsa_aux = self.attn.snapshot_unpaged_state()?;
        Ok(Some(MtpContiguousSnapshot {
            kv_len,
            k_cpu,
            v_cpu,
            qsa_aux,
        }))
    }

    #[cfg(feature = "cuda")]
    pub(super) fn restore_contiguous_state(&self, snap: &MtpContiguousSnapshot) -> Result<()> {
        let mut kv = self.contiguous_kv.lock().expect("mtp contiguous_kv poisoned");
        kv.reset();
        if let (Some(k_cpu), Some(v_cpu)) = (&snap.k_cpu, &snap.v_cpu) {
            let k_dev = k_cpu.to_device(&self.device)?;
            let v_dev = v_cpu.to_device(&self.device)?;
            let _ = kv.append(&k_dev, &v_dev)?;
        }
        drop(kv);
        if let Some(aux) = &snap.qsa_aux {
            self.attn.restore_unpaged_state(aux);
        }
        Ok(())
    }

    pub(super) fn residual_tensors(&self, uvb: &UnVarBuilder) {
        let uvb_mtp = uvb.pp("mtp");
        uvb_mtp
            .pp("pre_fc_norm_embedding")
            .add(&self.pre_fc_norm_embedding);
        uvb_mtp
            .pp("pre_fc_norm_hidden")
            .add(&self.pre_fc_norm_hidden);
        let add_hc = |uvb: &UnVarBuilder, hc: &GatedResidual| {
            uvb.pp("hc_norm")
                .add_tensor("weight", (&hc.norm_weight - 1.0).expect("hc norm weight"));
        };
        add_hc(&uvb_mtp.pp("hyper_connection_mixer"), &self.mixer);
        let uvb_l = uvb_mtp.pp("layers").pp(0);
        add_hc(&uvb_l.pp("attn_hyper_connection"), &self.attn_hc);
        add_hc(&uvb_l.pp("mlp_hyper_connection"), &self.mlp_hc);
        let sa = uvb_l.pp("self_attn");
        sa.pp("q_norm").add(&self.attn.q_norm);
        sa.pp("k_norm").add(&self.attn.k_norm);
        sa.pp("indexer")
            .pp("q_layernorm")
            .add(&self.attn.index_q_norm);
        sa.pp("indexer")
            .pp("k_layernorm")
            .add(&self.attn.index_k_norm);
        self.moe.add_residual_tensors(&uvb_l.pp("mlp"));
    }
}
