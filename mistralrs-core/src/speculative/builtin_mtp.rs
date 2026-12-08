//! Built-in MTP head proposer shared by hybrid GDN targets (Qwen3.5 / Qwen3.8, Qwen4-Exp).
//!
//! Follows vLLM's EAGLE-style proposer: after every target step the drafter is refreshed over the
//! accepted rows (input token shifted by one, target hidden state, same position), which writes its
//! own paged KV for those positions and yields the first draft; further drafts are chained from the
//! drafter's own hidden state at consecutive positions.

#![allow(clippy::cast_possible_truncation)]

use std::{collections::HashMap, sync::Mutex};

use candle_core::{DType, Device, Result, Tensor};

use crate::{
    attention::AttentionMask,
    get_mut_arcmutex,
    layers::CausalMasker,
    layers_masker::CausalMaskConfig,
    pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata},
    speculative::{
        hybrid_state::SpecCapture, paged_rows::make_paged_rows_metadata,
        proposer::sample_draft_rows, SpeculativeKvCache, SpeculativePrefillCtx,
        SpeculativePrefixReplay, SpeculativeProposal, SpeculativeProposalBatch,
        SpeculativeProposeBatchCtx, TargetAttentionInputs,
    },
};

const MROPE_DIMS: usize = 3;
// Stands in for the not-yet-sampled next token; the bootstrap refresh rewrites its KV
const PLACEHOLDER_TOKEN: u32 = 0;
// Target-only block hashes can alias MTP rows with different next-token inputs, including interior blocks.
pub(crate) const BUILTIN_MTP_PREFIX_REPLAY: SpeculativePrefixReplay = SpeculativePrefixReplay::Full;

pub struct MtpAttentionInputs<'a> {
    pub kv_cache: (Tensor, Tensor),
    pub metadata: &'a PagedAttentionInputMetadata,
    pub attention_mask: &'a AttentionMask,
    pub flash_params: &'a FlashParams,
    /// `[start, end)` of each batch row for a prompt-chunk prefill; `None` when every row is its own decode query.
    pub chunk_ranges: Option<&'a [(usize, usize)]>,
}

/// Output of one drafter forward, `[b, rows, *]`.
pub(crate) struct MtpDraftOutput {
    pub(crate) logits_hidden: Tensor,
    // Next chained target-hidden input when it differs from `logits_hidden`
    pub(crate) chain_hidden: Option<Tensor>,
}

impl MtpDraftOutput {
    fn chain(&self) -> &Tensor {
        self.chain_hidden.as_ref().unwrap_or(&self.logits_hidden)
    }
}

/// Target-side hooks the built-in MTP proposer drives.
pub(crate) trait BuiltinMtpHost {
    fn mtp_device(&self) -> &Device;
    fn mtp_dtype(&self) -> DType;
    /// Absolute paged-KV layer index the head writes to and reads from.
    fn mtp_kv_layer_idx(&self) -> usize;
    fn mtp_embed_tokens(&self, tokens: &Tensor) -> Result<Tensor>;
    /// `positions` are `[3, b, rows]` MRoPE ids; `target_hidden` is the capture (or chained) hidden.
    fn mtp_forward(
        &self,
        input_embeds: &Tensor,
        target_hidden: &Tensor,
        positions: &Tensor,
        attention: MtpAttentionInputs<'_>,
    ) -> Result<MtpDraftOutput>;
    /// `[1, rows, hidden]` -> `[rows, vocab]`
    fn mtp_draft_logits(&self, hidden: &Tensor) -> Result<Tensor>;
    fn mtp_spec_capture(&self) -> Option<SpecCapture>;
    fn mtp_full_capture(&self) -> Option<SpecCapture>;

    /// Contiguous (non-paged) MTP hooks for single-sequence STRATA execution.
    fn mtp_supports_contiguous(&self) -> bool {
        false
    }
    fn mtp_forward_contiguous(
        &self,
        _input_embeds: &Tensor,
        _target_hidden: &Tensor,
        _positions: &Tensor,
        _kv_offset: usize,
    ) -> Result<MtpDraftOutput> {
        candle_core::bail!("contiguous MTP forward is not supported by this model")
    }
    fn mtp_truncate_contiguous(&self, _len: usize) -> Result<()> {
        Ok(())
    }
    fn mtp_snapshot_contiguous_aux(&self) -> Result<Option<Box<dyn std::any::Any + Send + Sync>>> {
        Ok(None)
    }
    fn mtp_restore_contiguous_aux(&self, _snap: &(dyn std::any::Any + Send + Sync)) {}
}

/// The last prompt position of a sequence: its next token is only known once sampled, so the
/// drafter processes it during bootstrap instead of prefill.
pub(crate) struct PendingPromptTail {
    pub(crate) position: usize,
    pub(crate) hidden: Tensor,
    pub(crate) mrope: [u32; MROPE_DIMS],
}

/// One drafter query row: which sequence, at which target position, fed which (shifted) token.
struct DraftRow {
    seq_id: usize,
    position: usize,
    token: u32,
    mrope: [u32; MROPE_DIMS],
}

#[derive(Default)]
pub(crate) struct BuiltinMtpProposer {
    pending_prompt_tails: Mutex<HashMap<usize, PendingPromptTail>>,
    #[cfg(feature = "cuda")]
    ranked_topk_ws: Mutex<Option<crate::ops::CudaRankedTopKPackedWorkspace>>,
}

impl BuiltinMtpProposer {
    fn take_prompt_tails(&self, seq_ids: &[usize]) -> Vec<Option<PendingPromptTail>> {
        let mut tails = self
            .pending_prompt_tails
            .lock()
            .expect("mtp tails poisoned");
        seq_ids.iter().map(|seq_id| tails.remove(seq_id)).collect()
    }

    pub(crate) fn release_sequences(&self, seq_ids: &[usize]) {
        drop(self.take_prompt_tails(seq_ids));
    }

    /// Runs the drafter over `rows` (all sequences flattened, `[1, rows]`), writing drafter KV at each
    /// row's position.
    fn drafter_forward<H: BuiltinMtpHost + ?Sized>(
        host: &H,
        rows: &[DraftRow],
        target_hidden: &Tensor,
        kv_cache: &(Tensor, Tensor),
        paged_meta: &crate::pipeline::text_models_inputs_processor::PagedAttentionMeta,
    ) -> Result<MtpDraftOutput> {
        let device = host.mtp_device();
        let n = rows.len();
        let tokens = Tensor::from_vec(
            rows.iter().map(|row| row.token).collect::<Vec<_>>(),
            (1, n),
            device,
        )?;
        let mut mrope = Vec::with_capacity(MROPE_DIMS * n);
        for dim in 0..MROPE_DIMS {
            mrope.extend(rows.iter().map(|row| row.mrope[dim]));
        }
        let positions = Tensor::from_vec(mrope, (MROPE_DIMS, 1, n), device)?;
        let seq_ids = rows.iter().map(|row| row.seq_id).collect::<Vec<_>>();
        let context_lens = rows.iter().map(|row| row.position + 1).collect::<Vec<_>>();
        let metadata = make_paged_rows_metadata(&seq_ids, &context_lens, paged_meta, device)?;
        let embeds = host.mtp_embed_tokens(&tokens)?.to_dtype(host.mtp_dtype())?;
        let target_hidden = target_hidden
            .to_device(device)?
            .to_dtype(host.mtp_dtype())?;
        host.mtp_forward(
            &embeds,
            &target_hidden,
            &positions,
            MtpAttentionInputs {
                kv_cache: kv_cache.clone(),
                metadata: &metadata,
                attention_mask: &AttentionMask::None,
                flash_params: &FlashParams::empty(false),
                chunk_ranges: None,
            },
        )
    }

    /// Catch the drafter up over a whole prompt chunk with the target's own attention inputs: one causal
    /// prefill instead of one decode query per prompt row. Row p is fed token p+1; the last row of a
    /// final chunk has no next token yet, so it gets a placeholder whose KV the bootstrap refresh rewrites.
    fn drafter_prefill_chunk<H: BuiltinMtpHost + ?Sized>(
        host: &H,
        ctx: &SpeculativePrefillCtx<'_>,
        target: TargetAttentionInputs<'_>,
        capture: &SpecCapture,
        kv_cache: &(Tensor, Tensor),
    ) -> Result<()> {
        let device = host.mtp_device();
        let (batch, seq_len, _) = capture.hidden.dims3()?;
        if batch != ctx.chunk_ranges.len() {
            candle_core::bail!(
                "MTP prefill capture has {batch} rows for {} sequences",
                ctx.chunk_ranges.len()
            );
        }
        let mut shifted = Vec::with_capacity(batch * seq_len);
        let mut offsets = Vec::with_capacity(batch);
        for ((start, end), toks) in ctx.chunk_ranges.iter().zip(ctx.tokens.iter()) {
            offsets.push(*start);
            for row in 0..seq_len {
                let position = start + row;
                let token = (position + 1 < *end || !ctx.is_final_prompt_chunk)
                    .then(|| toks.get(position + 1).copied())
                    .flatten();
                shifted.push(token.unwrap_or(PLACEHOLDER_TOKEN));
            }
        }
        let tokens = Tensor::from_vec(shifted, (batch, seq_len), device)?;
        let embeds = host.mtp_embed_tokens(&tokens)?.to_dtype(host.mtp_dtype())?;
        let target_hidden = capture
            .hidden
            .to_device(device)?
            .to_dtype(host.mtp_dtype())?;
        let positions = capture.positions.to_device(device)?;
        // Same mask policy as the target's prompt forward: explicit causal mask on the first chunk only
        let attention_mask = if target.metadata.is_first_prompt_chunk {
            CausalMasker.make_causal_mask(
                &tokens,
                &offsets.as_slice(),
                host.mtp_dtype(),
                &CausalMaskConfig::default(),
            )?
        } else {
            AttentionMask::None
        };
        host.mtp_forward(
            &embeds,
            &target_hidden,
            &positions,
            MtpAttentionInputs {
                kv_cache: kv_cache.clone(),
                metadata: target.metadata,
                attention_mask: &attention_mask,
                flash_params: target.flash_params,
                chunk_ranges: Some(ctx.chunk_ranges),
            },
        )?;
        Ok(())
    }

    /// Contiguous (non-paged) prefill hook called directly from single-sequence chunked or
    /// full prompt prefill so `mtp_head.contiguous_kv` stays 100% synced up to `prompt_len - 1`,
    /// and the final prompt token's hidden state is stashed as `PendingPromptTail` for bootstrap.
    pub(crate) fn prefill_contiguous_chunk<H: BuiltinMtpHost + ?Sized>(
        &self,
        host: &H,
        seq_id: usize,
        chunk_tokens: &[u32],
        next_token_after_chunk: Option<u32>,
        target_hidden: &Tensor,
        positions: &Tensor,
        chunk_offset: usize,
        is_last_chunk: bool,
    ) -> Result<()> {
        let len = chunk_tokens.len();
        if len == 0 {
            return Ok(());
        }
        let device = host.mtp_device();
        let dtype = host.mtp_dtype();
        let pos_u32 = positions.to_dtype(DType::U32)?;
        let mrope = match pos_u32.rank() {
            3 => pos_u32.to_vec3::<u32>()?,
            2 => {
                let p = pos_u32.to_vec2::<u32>()?;
                vec![p.clone(), p.clone(), p]
            }
            r => candle_core::bail!("unexpected MTP contiguous prefill positions rank {r}"),
        };

        // Feed rows `0..feed_len` into MTP contiguous KV (`row r` gets shifted token `r + 1`).
        let feed_len = if is_last_chunk { len.saturating_sub(1) } else { len };
        if feed_len > 0 {
            let mut shifted = Vec::with_capacity(feed_len);
            for r in 0..feed_len {
                let tok = if r + 1 < len {
                    chunk_tokens[r + 1]
                } else {
                    next_token_after_chunk.unwrap_or(PLACEHOLDER_TOKEN)
                };
                shifted.push(tok);
            }
            let tok_t = Tensor::from_vec(shifted, (1, feed_len), device)?;
            let embeds = host.mtp_embed_tokens(&tok_t)?.to_dtype(dtype)?;
            let hid = target_hidden
                .narrow(1, 0, feed_len)?
                .contiguous()?
                .to_device(device)?
                .to_dtype(dtype)?;
            let pos_slice = pos_u32.narrow(2, 0, feed_len)?.contiguous()?.to_device(device)?;
            let _ = host.mtp_forward_contiguous(&embeds, &hid, &pos_slice, chunk_offset)?;
        }

        if is_last_chunk {
            let tail_row = len - 1;
            let tail_mrope = [
                mrope[0][0][tail_row],
                mrope[1][0][tail_row],
                mrope[2][0][tail_row],
            ];
            let tail_hidden = target_hidden
                .narrow(1, tail_row, 1)?
                .contiguous()?
                .to_device(device)?
                .to_dtype(dtype)?;
            let mut tails = self
                .pending_prompt_tails
                .lock()
                .expect("mtp tails poisoned");
            tails.insert(
                seq_id,
                PendingPromptTail {
                    position: chunk_offset + tail_row,
                    hidden: tail_hidden,
                    mrope: tail_mrope,
                },
            );
        }
        Ok(())
    }

    fn drafter_forward_contiguous<H: BuiltinMtpHost + ?Sized>(
        host: &H,
        rows: &[DraftRow],
        target_hidden: &Tensor,
        kv_offset: usize,
    ) -> Result<MtpDraftOutput> {
        let device = host.mtp_device();
        let n = rows.len();
        let tokens = Tensor::from_vec(
            rows.iter().map(|row| row.token).collect::<Vec<_>>(),
            (1, n),
            device,
        )?;
        let mut mrope = Vec::with_capacity(MROPE_DIMS * n);
        for dim in 0..MROPE_DIMS {
            mrope.extend(rows.iter().map(|row| row.mrope[dim]));
        }
        let positions = Tensor::from_vec(mrope, (MROPE_DIMS, 1, n), device)?;
        let embeds = host.mtp_embed_tokens(&tokens)?.to_dtype(host.mtp_dtype())?;
        let target_hidden = target_hidden
            .to_device(device)?
            .to_dtype(host.mtp_dtype())?;
        host.mtp_forward_contiguous(&embeds, &target_hidden, &positions, kv_offset)
    }

    pub(crate) fn propose<H: BuiltinMtpHost + ?Sized>(
        &self,
        host: &H,
        ctx: SpeculativeProposeBatchCtx<'_>,
        max_n: usize,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        let n_predict = ctx.proposal_len;
        let batch = ctx.sequences.len();
        if batch == 0 || max_n == 0 {
            return Ok(None);
        }
        if n_predict == 0 || n_predict > max_n {
            candle_core::bail!(
                "MTP proposal length {n_predict} is outside the configured range 1..={max_n}"
            );
        }
        if ctx.target_rows.len() != batch || ctx.base_lens.len() != batch {
            candle_core::bail!(
                "MTP batch shape mismatch: sequences={batch}, target_rows={}, base_lens={}",
                ctx.target_rows.len(),
                ctx.base_lens.len()
            );
        }

        // Contiguous (non-paged) fast path for single-sequence Windows STRATA mode!
        if matches!(ctx.cache, SpeculativeKvCache::None) && host.mtp_supports_contiguous() {
            if batch != 1 {
                return Ok(None);
            }
            let Some(capture) = host.mtp_spec_capture() else {
                return Ok(None);
            };
            let CaptureView { hidden, mrope } = capture_view(&capture)?;
            let seq = ctx.sequences[0];
            let seq_id = ctx.seq_ids[0];
            let (batch_idx, count) = ctx.target_rows[0];
            let base_len = ctx.base_lens[0];
            let toks = seq.get_toks();
            if count == 0 || base_len < count || toks.len() <= base_len {
                return Ok(None);
            }
            let pending_tail = self
                .take_prompt_tails(&[seq_id, usize::MAX])
                .into_iter()
                .flatten()
                .next();
            let mut rows = Vec::with_capacity(count + 1);
            let mut hidden_rows = Vec::with_capacity(2);
            if let Some(tail) = pending_tail {
                if tail.position + 1 < toks.len() && tail.position < base_len - count {
                    rows.push(DraftRow {
                        seq_id,
                        position: tail.position,
                        token: toks[tail.position + 1],
                        mrope: tail.mrope,
                    });
                    hidden_rows.push(tail.hidden.to_device(hidden.device())?);
                }
            }
            for r in 0..count {
                let position = base_len - count + r;
                rows.push(DraftRow {
                    seq_id,
                    position,
                    token: toks[position + 1],
                    mrope: mrope_at(&mrope, batch_idx, r)?,
                });
            }
            hidden_rows.push(hidden.narrow(0, batch_idx, 1)?.narrow(1, 0, count)?);
            let target_hidden = if hidden_rows.len() == 1 {
                hidden_rows.pop().unwrap()
            } else {
                Tensor::cat(&hidden_rows, 1)?
            };
            let refresh_offset = rows[0].position;
            let refreshed = Self::drafter_forward_contiguous(host, &rows, &target_hidden, refresh_offset)?;
            let last_pos_in_refresh = rows.len() - 1;
            let mut cur_hidden = MtpDraftOutput {
                logits_hidden: refreshed.logits_hidden.narrow(1, last_pos_in_refresh, 1)?,
                chain_hidden: refreshed
                    .chain_hidden
                    .map(|c| c.narrow(1, last_pos_in_refresh, 1))
                    .transpose()?,
            };
            let mut cursor_pos = rows[last_pos_in_refresh].position;
            let mut cursor_mrope = rows[last_pos_in_refresh].mrope;

            // Snapshot QSA aux state before speculative draft chaining so rollback to `base_len` is exact.
            let aux_snap = if n_predict > 1 {
                host.mtp_snapshot_contiguous_aux()?
            } else {
                None
            };

            let mut contexts = vec![toks.to_vec()];
            let mut draft_tokens = Vec::with_capacity(n_predict);
            #[cfg(feature = "cuda")]
            let cuda_plan = ctx.sequences[0]
                .sampler()
                .cuda_resident_sampling_plan(false);
            #[cfg(feature = "cuda")]
            let sparse_topk_k = cuda_plan.and_then(|plan| match plan.kind {
                crate::sampler::CudaBatchSamplingKind::TopK { k }
                    if k > 0
                        && k <= crate::cuda::speculative_rejection::SPARSE_REJECTION_MAX_Q_WIDTH =>
                {
                    Some((k, plan))
                }
                _ => None,
            });
            #[cfg(feature = "cuda")]
            let greedy_cuda = cuda_plan.is_some_and(|p| p.kind.is_argmax());

            #[cfg(feature = "cuda")]
            let mut sparse_ids: Vec<u32> = Vec::new();
            #[cfg(feature = "cuda")]
            let mut sparse_probs: Vec<f32> = Vec::new();
            #[cfg(feature = "cuda")]
            let mut sparse_device: Option<Device> = None;
            #[cfg(feature = "cuda")]
            let mut used_sparse = false;

            let mut logits = Vec::with_capacity(n_predict);
            for step in 0..n_predict {
                let step_logits = host.mtp_draft_logits(&cur_hidden.logits_hidden)?;
                let mut d_tok_opt: Option<u32> = None;

                #[cfg(feature = "cuda")]
                if let Some((k, plan)) = sparse_topk_k {
                    if step_logits.device().is_cuda()
                        && crate::ops::cuda_topk_ranked_packed_max_k(
                            step_logits.dims().last().copied().unwrap_or(0),
                        )
                        .is_some_and(|max_k| k <= max_k)
                    {
                        let packed = {
                            let mut ws = self
                                .ranked_topk_ws
                                .lock()
                                .expect("mtp ranked_topk_ws poisoned");
                            crate::ops::cuda_topk_ranked_packed_batched_with_workspace(
                                &step_logits.contiguous()?,
                                k,
                                &mut ws,
                            )?
                        };
                        let vals = packed.packed.flatten_all()?.to_vec1::<f32>()?;
                        if vals.len() == 2 * k {
                            let top_v = &vals[..k];
                            let top_i = &vals[k..2 * k];
                            let max_scaled = top_v[0] * plan.inverse_temperature;
                            if max_scaled.is_finite() {
                                let mut probs = Vec::with_capacity(k);
                                let mut sum = 0.0f32;
                                for &v in top_v {
                                    let p = (v * plan.inverse_temperature - max_scaled).exp();
                                    probs.push(p);
                                    sum += p;
                                }
                                if sum > 0.0 && sum.is_finite() {
                                    for p in &mut probs {
                                        *p /= sum;
                                    }
                                    if plan.top_p > 0.0 && plan.top_p < 1.0 {
                                        let mut cum = 0.0f32;
                                        for (idx, p) in probs.iter_mut().enumerate() {
                                            if idx > 0 && cum >= plan.top_p {
                                                *p = 0.0;
                                            } else {
                                                cum += *p;
                                            }
                                        }
                                    }
                                    if plan.min_p > 0.0 && plan.min_p < 1.0 {
                                        let thresh = probs[0] * plan.min_p;
                                        for (idx, p) in probs.iter_mut().enumerate() {
                                            if idx > 0 && *p < thresh {
                                                *p = 0.0;
                                            }
                                        }
                                    }
                                    let renorm: f32 = probs.iter().sum();
                                    if renorm > 0.0 && renorm.is_finite() {
                                        for p in &mut probs {
                                            *p /= renorm;
                                        }
                                        let u = {
                                            let seq_rng = ctx.sequences[0].sampling_rng(&ctx.rng);
                                            let mut guard =
                                                seq_rng.lock().expect("could not lock rng mutex");
                                            crate::sampler::Sampler::draw_cuda_resident_uniform(
                                                &mut guard,
                                            )
                                        };
                                        let mut acc = 0.0f32;
                                        let mut chosen = 0usize;
                                        for (idx, &p) in probs.iter().enumerate() {
                                            acc += p;
                                            if u <= acc {
                                                chosen = idx;
                                                break;
                                            }
                                        }
                                        let ids_row: Vec<u32> =
                                            top_i.iter().map(|&x| x as u32).collect();
                                        let d_tok = ids_row[chosen];
                                        contexts[0].push(d_tok);
                                        sparse_ids.extend_from_slice(&ids_row);
                                        sparse_probs.extend_from_slice(&probs);
                                        sparse_device = Some(step_logits.device().clone());
                                        used_sparse = true;
                                        d_tok_opt = Some(d_tok);
                                    }
                                }
                            }
                        }
                    }
                }

                let d_tok = if let Some(tok) = d_tok_opt {
                    tok
                } else {
                    let drafts =
                        sample_draft_rows(&step_logits, ctx.sequences, &mut contexts, &ctx.rng)?;
                    #[cfg(feature = "cuda")]
                    if !greedy_cuda {
                        logits.push(step_logits);
                    }
                    #[cfg(not(feature = "cuda"))]
                    logits.push(step_logits);
                    drafts[0]
                };
                draft_tokens.push(d_tok);
                if step + 1 == n_predict {
                    break;
                }
                cursor_pos += 1;
                for v in cursor_mrope.iter_mut() {
                    *v += 1;
                }
                let chain_row = [DraftRow {
                    seq_id,
                    position: cursor_pos,
                    token: d_tok,
                    mrope: cursor_mrope,
                }];
                cur_hidden = Self::drafter_forward_contiguous(
                    host,
                    &chain_row,
                    cur_hidden.chain(),
                    cursor_pos,
                )?;
            }

            if n_predict > 1 {
                host.mtp_truncate_contiguous(base_len)?;
                if let Some(snap) = aux_snap.as_deref() {
                    host.mtp_restore_contiguous_aux(snap);
                }
            }

            #[cfg(feature = "cuda")]
            if used_sparse {
                if let (Some((k, _)), Some(dev)) = (sparse_topk_k, sparse_device) {
                    if sparse_ids.len() == n_predict * k && sparse_probs.len() == n_predict * k {
                        let ids_t = Tensor::from_vec(sparse_ids, (n_predict, k), &dev)?;
                        let probs_t = Tensor::from_vec(sparse_probs, (n_predict, k), &dev)?;
                        return Ok(Some(SpeculativeProposalBatch::new(vec![
                            SpeculativeProposal::with_sparse_probs(draft_tokens, ids_t, probs_t)?,
                        ])));
                    }
                }
            }
            #[cfg(feature = "cuda")]
            if greedy_cuda && logits.is_empty() {
                return Ok(Some(SpeculativeProposalBatch::new(vec![
                    SpeculativeProposal::new(draft_tokens),
                ])));
            }

            // `[n_predict, 1, vocab]` -> `[n_predict, vocab]`
            let logits = Tensor::stack(&logits, 1)?.get(0)?;
            return Ok(Some(SpeculativeProposalBatch::new(vec![
                SpeculativeProposal::with_logits(draft_tokens, logits),
            ])));
        }

        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache
        else {
            candle_core::bail!("built-in MTP speculative decoding requires PagedAttention");
        };
        let kv_cache = kv_cache
            .get(host.mtp_kv_layer_idx())
            .ok_or_else(|| candle_core::Error::msg("paged cache has no MTP layer"))?
            .clone();
        let Some(capture) = host.mtp_spec_capture() else {
            return Ok(None);
        };
        let CaptureView { hidden, mrope } = capture_view(&capture)?;

        // Reserve blocks for the drafter's chained positions and the next verify step up front.
        {
            let mut kv_mgr = get_mut_arcmutex!(paged_meta.kv_cache_manager);
            for (seq_id, base_len) in ctx.seq_ids.iter().zip(ctx.base_lens.iter()) {
                if kv_mgr
                    .allocate_slots(*seq_id, base_len + n_predict, &[])
                    .is_none()
                {
                    return Ok(None);
                }
            }
        }

        // Refresh over the anchor + accepted rows of every sequence, flattened into one forward.
        let mut rows = Vec::new();
        let mut hidden_rows = Vec::with_capacity(batch);
        let mut last_row_idx = Vec::with_capacity(batch);
        let pending_tails = self.take_prompt_tails(ctx.seq_ids);
        for (i, (seq, tail)) in ctx.sequences.iter().zip(pending_tails).enumerate() {
            let (batch_idx, count) = ctx.target_rows[i];
            let base_len = ctx.base_lens[i];
            let toks = seq.get_toks();
            if count == 0 || base_len < count || toks.len() <= base_len {
                candle_core::bail!(
                    "MTP refresh rows out of range: base_len={base_len}, count={count}, toks={}",
                    toks.len()
                );
            }
            if let Some(tail) = tail {
                if tail.position + 1 < toks.len() {
                    rows.push(DraftRow {
                        seq_id: ctx.seq_ids[i],
                        position: tail.position,
                        token: toks[tail.position + 1],
                        mrope: tail.mrope,
                    });
                    hidden_rows.push(tail.hidden.to_device(hidden.device())?);
                }
            }
            for r in 0..count {
                let position = base_len - count + r;
                rows.push(DraftRow {
                    seq_id: ctx.seq_ids[i],
                    position,
                    token: toks[position + 1],
                    mrope: mrope_at(&mrope, batch_idx, r)?,
                });
            }
            hidden_rows.push(hidden.narrow(0, batch_idx, 1)?.narrow(1, 0, count)?);
            last_row_idx.push(rows.len() - 1);
        }
        let target_hidden = Tensor::cat(&hidden_rows, 1)?;
        let refreshed = Self::drafter_forward(host, &rows, &target_hidden, &kv_cache, paged_meta)?;
        let last_idx = Tensor::from_vec(
            last_row_idx.iter().map(|i| *i as u32).collect::<Vec<_>>(),
            (batch,),
            refreshed.logits_hidden.device(),
        )?;
        let mut hidden = MtpDraftOutput {
            logits_hidden: refreshed.logits_hidden.index_select(&last_idx, 1)?,
            chain_hidden: refreshed
                .chain_hidden
                .map(|chain| chain.index_select(&last_idx, 1))
                .transpose()?,
        };
        let mut cursor = last_row_idx
            .iter()
            .map(|i| (rows[*i].position, rows[*i].mrope))
            .collect::<Vec<_>>();

        let mut contexts = ctx
            .sequences
            .iter()
            .map(|seq| seq.get_toks().to_vec())
            .collect::<Vec<_>>();
        let mut tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(n_predict); batch];
        let mut logits = Vec::with_capacity(n_predict);
        for step in 0..n_predict {
            let step_logits = host.mtp_draft_logits(&hidden.logits_hidden)?;
            let drafts = sample_draft_rows(&step_logits, ctx.sequences, &mut contexts, &ctx.rng)?;
            for (i, draft) in drafts.iter().enumerate() {
                tokens[i].push(*draft);
            }
            logits.push(step_logits);
            if step + 1 == n_predict {
                break;
            }
            // Chain: the draft becomes the next input at the next position, hidden state carried over.
            let chained = ctx
                .seq_ids
                .iter()
                .zip(cursor.iter_mut())
                .zip(drafts.iter())
                .map(|((seq_id, (position, mrope)), draft)| {
                    *position += 1;
                    for value in mrope.iter_mut() {
                        *value += 1;
                    }
                    DraftRow {
                        seq_id: *seq_id,
                        position: *position,
                        token: *draft,
                        mrope: *mrope,
                    }
                })
                .collect::<Vec<_>>();
            hidden = Self::drafter_forward(host, &chained, hidden.chain(), &kv_cache, paged_meta)?;
        }

        // [n_predict, batch, vocab] -> per sequence [n_predict, vocab]
        let logits = Tensor::stack(&logits, 1)?;
        let proposals = tokens
            .into_iter()
            .enumerate()
            .map(|(row, tokens)| Ok(SpeculativeProposal::with_logits(tokens, logits.get(row)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(SpeculativeProposalBatch::new(proposals)))
    }

    /// Catch the drafter up over a prompt chunk: every position gets (next token, target hidden),
    /// except the last prompt position whose next token is only known once sampled (bootstrap).
    pub(crate) fn prefill<H: BuiltinMtpHost + ?Sized>(
        &self,
        host: &H,
        ctx: SpeculativePrefillCtx<'_>,
    ) -> Result<()> {
        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache
        else {
            candle_core::bail!("built-in MTP speculative decoding requires PagedAttention");
        };
        let kv_cache = kv_cache
            .get(host.mtp_kv_layer_idx())
            .ok_or_else(|| candle_core::Error::msg("paged cache has no MTP layer"))?
            .clone();
        let Some(capture) = host.mtp_full_capture() else {
            return Ok(());
        };
        let CaptureView { hidden, mrope } = capture_view(&capture)?;

        let mut rows = Vec::new();
        let mut hidden_rows = Vec::new();
        let mut pending_tails = self
            .pending_prompt_tails
            .lock()
            .expect("mtp tails poisoned");
        for (i, seq_id) in ctx.seq_ids.iter().enumerate() {
            let batch_idx = ctx.batch_indices[i];
            let toks = ctx.tokens[i];
            let (start, end) = ctx.chunk_ranges[i];
            if end <= start || hidden.dim(1)? < end - start {
                candle_core::bail!(
                    "MTP prefill rows out of range: chunk=({start}, {end}), hidden rows={}",
                    hidden.dim(1)?
                );
            }
            let last = if ctx.is_final_prompt_chunk {
                let tail_row = end - 1 - start;
                pending_tails.insert(
                    *seq_id,
                    PendingPromptTail {
                        position: end - 1,
                        hidden: hidden.narrow(0, batch_idx, 1)?.narrow(1, tail_row, 1)?,
                        mrope: mrope_at(&mrope, batch_idx, tail_row)?,
                    },
                );
                end - 1
            } else {
                end
            };
            if ctx.target_attention.is_some() {
                continue;
            }
            let count = last - start;
            if count == 0 {
                continue;
            }
            if toks.len() <= last {
                candle_core::bail!(
                    "MTP prefill tokens out of range: chunk=({start}, {end}), toks={}",
                    toks.len()
                );
            }
            for r in 0..count {
                let position = start + r;
                rows.push(DraftRow {
                    seq_id: *seq_id,
                    position,
                    token: toks[position + 1],
                    mrope: mrope_at(&mrope, batch_idx, r)?,
                });
            }
            hidden_rows.push(hidden.narrow(0, batch_idx, 1)?.narrow(1, 0, count)?);
        }
        drop(pending_tails);
        if let Some(target) = ctx.target_attention {
            return Self::drafter_prefill_chunk(host, &ctx, target, &capture, &kv_cache);
        }
        if rows.is_empty() {
            return Ok(());
        }
        let target_hidden = Tensor::cat(&hidden_rows, 1)?;
        Self::drafter_forward(host, &rows, &target_hidden, &kv_cache, paged_meta)?;
        Ok(())
    }
}

pub(crate) struct CaptureView {
    pub(crate) hidden: Tensor,
    pub(crate) mrope: Vec<Vec<Vec<u32>>>,
}

pub(crate) fn capture_view(capture: &SpecCapture) -> Result<CaptureView> {
    let hidden = match capture.hidden.rank() {
        3 => capture.hidden.clone(),
        2 => capture.hidden.unsqueeze(1)?,
        rank => candle_core::bail!("unexpected MTP hidden rank {rank}"),
    };
    let positions = capture.positions.to_dtype(candle_core::DType::U32)?;
    let mrope = match positions.rank() {
        3 => positions.to_vec3::<u32>()?,
        2 => {
            let positions = positions.to_vec2::<u32>()?;
            vec![positions.clone(), positions.clone(), positions]
        }
        rank => candle_core::bail!("unexpected MTP position rank {rank}"),
    };
    Ok(CaptureView { hidden, mrope })
}

pub(crate) fn mrope_at(
    mrope: &[Vec<Vec<u32>>],
    batch_idx: usize,
    row: usize,
) -> Result<[u32; MROPE_DIMS]> {
    let mut out = [0u32; MROPE_DIMS];
    for (dim, slot) in out.iter_mut().enumerate() {
        *slot = *mrope
            .get(dim)
            .and_then(|b| b.get(batch_idx))
            .and_then(|r| r.get(row))
            .ok_or_else(|| {
                candle_core::Error::msg(format!(
                    "MTP position ids missing for batch {batch_idx} row {row}"
                ))
            })?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_replay_rejects_interior_blocks_with_different_shifted_tokens() {
        let cached = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        let next = [0, 1, 2, 3, 9, 5, 6, 7, 8];
        let target_cached_tokens = 8;
        let retained = crate::speculative::target::clamp_speculative_prefix_cache_hit(
            target_cached_tokens,
            4,
            BUILTIN_MTP_PREFIX_REPLAY,
        );
        assert_eq!(&cached[..4], &next[..4]);
        assert_ne!(cached[4], next[4]);
        assert_eq!(retained, 0);
    }

    #[test]
    fn interleaved_batches_preserve_pending_prompt_tails() -> Result<()> {
        let proposer = BuiltinMtpProposer::default();
        for seq_id in [1, 2, 3] {
            proposer.pending_prompt_tails.lock().unwrap().insert(
                seq_id,
                PendingPromptTail {
                    position: seq_id,
                    hidden: Tensor::zeros((1, 1, 1), DType::F32, &Device::Cpu)?,
                    mrope: [seq_id as u32; MROPE_DIMS],
                },
            );
        }
        let first = proposer.take_prompt_tails(&[1]);
        assert_eq!(first[0].as_ref().unwrap().position, 1);
        proposer.release_sequences(&[3]);
        let second = proposer.take_prompt_tails(&[2, 3]);
        assert_eq!(second[0].as_ref().unwrap().position, 2);
        assert!(second[1].is_none());
        assert!(proposer
            .take_prompt_tails(&[1, 2])
            .iter()
            .all(Option::is_none));
        Ok(())
    }
}
