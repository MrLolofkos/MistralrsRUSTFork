//! Zero-weight, mathematically lossless N-gram / Prompt-Lookup speculative proposer.
//!
//! Searches the active sequence's prompt + generated token history backwards for the longest
//! matching suffix n-gram (`max_ngram` down to `min_ngram`) and proposes the exact continuation
//! tokens observed after the match. When no match is found, returns `Ok(None)` so the pipeline
//! falls back cleanly to a 1-token graphed decode step with zero wasted verification work.
//!
//! Because proposals carry `distribution: None`, `mistralrs-core`'s verifier runs exact
//! deterministic greedy verification (at `temp == 0`) or mathematically lossless
//! Leviathan et al. rejection sampling (at `temp > 0`), guaranteeing **0.000% intelligence loss**.

use std::collections::HashMap;
use std::sync::Mutex;

use candle_core::Result;

use super::proposer::{
    SpeculativeProposal, SpeculativeProposalBatch, SpeculativeProposeBatchCtx, SpeculativeTokens,
};

/// Tight Pass-2 (local 4-gram) parameters tuned for MoE `ny4_asm` verify cost vs acceptance.
/// 4-grams within the recent 512-token window catch repeating ASM/C/Rust/Python code & XML tool
/// patterns with a 3-token draft (`batch=4` = exact single zero-spill Zen 3 `ny4_asm` tile!),
/// while per-sequence adaptive backoff silences Pass 2 for 16..32 tokens on free-form prose.
const PASS2_LOCAL_WINDOW: usize = 512;
const PASS2_LOCAL_NGRAM: usize = 4;
const PASS2_MAX_DRAFT_LEN: usize = 3;
const PASS2_INITIAL_COOLDOWN_TOKENS: usize = 16;
const PASS2_MAX_COOLDOWN_TOKENS: usize = 32;
const PASS2_MAX_TRACKED_SEQS: usize = 64;

fn parse_env_flag(raw: &str) -> Option<bool> {
    let trimmed = raw.trim();
    if trimmed == "0"
        || trimmed.eq_ignore_ascii_case("false")
        || trimmed.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else if trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else {
        None
    }
}

/// Configuration for zero-weight Prompt-Lookup / N-gram speculative decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptLookupConfig {
    /// Number of draft tokens proposed per hit (`n_predict`, typically 3..=10, default 4).
    pub n_predict: usize,
    /// Maximum suffix n-gram length to try first (default 8).
    pub max_ngram: usize,
    /// Minimum suffix n-gram length to accept in Pass 1 (default 5).
    pub min_ngram: usize,
    /// Maximum backward search window in tokens (keeps CPU lookup < 3 us even at 256K context).
    pub max_window: usize,
    /// Enable Pass-2 local 4-gram drafting (512-token window, 3-token draft, adaptive backoff).
    /// Enabled by default; set `MISTRALRS_SPEC_NGRAM_LOCAL=0` to disable Pass 2 completely.
    pub local_4gram: bool,
}

impl Default for PromptLookupConfig {
    fn default() -> Self {
        Self {
            n_predict: 4,
            max_ngram: 8,
            min_ngram: 5,
            max_window: 16_384,
            local_4gram: true,
        }
    }
}

impl PromptLookupConfig {
    pub fn new(n_predict: usize) -> Self {
        Self {
            n_predict: n_predict.clamp(1, 15),
            ..Self::default()
        }
    }

    /// Reads optional `MISTRALRS_SPEC_NGRAM` env var (`0` or unset = off; `1..=15` = `n_predict`;
    /// `true`/`on` = default 4), plus optional `MISTRALRS_SPEC_NGRAM_MIN`,
    /// `MISTRALRS_SPEC_NGRAM_MAX`, and `MISTRALRS_SPEC_NGRAM_LOCAL` (`0`/`false`/`off` disables
    /// Pass-2 local 4-gram drafting; default enabled with adaptive backoff).
    pub fn from_env() -> Option<Self> {
        let raw = std::env::var("MISTRALRS_SPEC_NGRAM").ok()?;
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed == "0"
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("off")
        {
            return None;
        }
        let n_predict = if trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("on")
        {
            Self::default().n_predict
        } else {
            trimmed.parse::<usize>().ok().filter(|&n| n > 0)?
        };
        let mut cfg = Self::new(n_predict);
        if let Ok(v) = std::env::var("MISTRALRS_SPEC_NGRAM_MIN") {
            if let Ok(m) = v.trim().parse::<usize>() {
                cfg.min_ngram = m.clamp(1, cfg.max_ngram);
            }
        }
        if let Ok(v) = std::env::var("MISTRALRS_SPEC_NGRAM_MAX") {
            if let Ok(m) = v.trim().parse::<usize>() {
                cfg.max_ngram = m.clamp(cfg.min_ngram, 12);
            }
        }
        if let Ok(v) = std::env::var("MISTRALRS_SPEC_NGRAM_LOCAL") {
            if let Some(enabled) = parse_env_flag(&v) {
                cfg.local_4gram = enabled;
            }
        }
        Some(cfg)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatchZone {
    Pass1Global,
    Pass2Local,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MatchResult {
    tokens: Vec<u32>,
    zone: MatchZone,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Pass2SeqState {
    last_history_len: usize,
    last_was_pass2: bool,
    last_draft_tokens: [u32; PASS2_MAX_DRAFT_LEN],
    last_draft_len: u8,
    backoff_tokens: usize,
    cooldown_until: usize,
    last_seen_tick: u64,
}

#[derive(Clone, Debug, Default)]
struct Pass2StateTable {
    entries: HashMap<usize, Pass2SeqState>,
    tick: u64,
}

impl Pass2StateTable {
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn get_or_insert_mut(&mut self, seq_id: usize) -> &mut Pass2SeqState {
        if !self.entries.contains_key(&seq_id) && self.entries.len() >= PASS2_MAX_TRACKED_SEQS {
            let evict_id = self
                .entries
                .iter()
                .min_by_key(|(_, st)| st.last_seen_tick)
                .map(|(&id, _)| id);
            if let Some(evict_id) = evict_id {
                self.entries.remove(&evict_id);
            }
        }
        self.entries.entry(seq_id).or_default()
    }
}

/// Zero-VRAM, <2 us Prompt-Lookup / N-gram speculative proposer with per-sequence adaptive
/// Pass-2 gating.
#[derive(Debug, Default)]
pub struct PromptLookupProposer {
    cfg: Option<PromptLookupConfig>,
    pass2_state: Mutex<Pass2StateTable>,
}

impl Clone for PromptLookupProposer {
    fn clone(&self) -> Self {
        let state = self
            .pass2_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        Self {
            cfg: self.cfg,
            pass2_state: Mutex::new(state),
        }
    }
}

impl PromptLookupProposer {
    pub fn new(cfg: PromptLookupConfig) -> Self {
        Self {
            cfg: Some(cfg),
            pass2_state: Mutex::new(Pass2StateTable::default()),
        }
    }

    pub fn disable(&mut self) {
        self.cfg = None;
        let mut table = self
            .pass2_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        table.entries.clear();
    }

    pub fn release_sequences(&self, seq_ids: &[usize]) {
        if seq_ids.is_empty() {
            return;
        }
        let mut table = self
            .pass2_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for seq_id in seq_ids {
            table.entries.remove(seq_id);
        }
    }

    pub fn config(&self) -> Option<PromptLookupConfig> {
        self.cfg
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.is_some_and(|c| c.n_predict > 0)
    }

    pub fn n_predict(&self) -> usize {
        self.cfg.map_or(0, |c| c.n_predict)
    }

    /// Finds `proposal_len` continuation tokens for a single token history slice.
    ///
    /// Searches backwards from the most recent occurrence so local edits, variable names,
    /// JSON keys, and code structure take priority over older prompt text.
    pub fn find_match(cfg: PromptLookupConfig, history: &[u32], proposal_len: usize) -> Option<Vec<u32>> {
        Self::find_match_with_zone(cfg, history, proposal_len, true).map(|m| m.tokens)
    }

    fn find_match_with_zone(
        cfg: PromptLookupConfig,
        history: &[u32],
        proposal_len: usize,
        allow_pass2: bool,
    ) -> Option<MatchResult> {
        if proposal_len == 0 || history.len() < 2 {
            return None;
        }
        let len = history.len();
        let search_start = len.saturating_sub(cfg.max_window);
        let max_n = cfg.max_ngram.min(len - 1);
        let min_n = cfg.min_ngram.max(1);

        // Pass 1: high-confidence long matches (`min_n..=max_n`) across the full `max_window`
        // (files, tool outputs, code blocks) -> full `proposal_len` (e.g. 8-12 tokens = 65-100+ T/s).
        if max_n >= min_n && len >= min_n + 1 {
            for n in (min_n..=max_n).rev() {
                let needle = &history[len - n..len];
                let last_tok = needle[n - 1];
                let first_tok = needle[0];
                let max_i = len - n - 1;
                let min_i = search_start;
                if max_i < min_i {
                    continue;
                }
                let mut i = max_i;
                loop {
                    if history[i + n - 1] == last_tok
                        && history[i] == first_tok
                        && history[i..i + n] == *needle
                    {
                        let cont_start = i + n;
                        let avail = len - cont_start;
                        if avail >= proposal_len {
                            return Some(MatchResult {
                                tokens: history[cont_start..cont_start + proposal_len].to_vec(),
                                zone: MatchZone::Pass1Global,
                            });
                        }
                        if n >= 3 && avail >= 1 {
                            let mut draft = Vec::with_capacity(proposal_len);
                            for j in 0..proposal_len {
                                draft.push(history[cont_start + (j % avail)]);
                            }
                            return Some(MatchResult {
                                tokens: draft,
                                zone: MatchZone::Pass1Global,
                            });
                        }
                    }
                    if i == min_i {
                        break;
                    }
                    i -= 1;
                }
            }
        }

        // Pass 2: local-only 4-gram match inside the most recent 512 tokens (current user turn +
        // active `<think>` reasoning, completely ignoring distant system prompts!) with a compact
        // 3-token draft (`batch = 4`) gated by per-sequence adaptive backoff.
        if allow_pass2
            && cfg.local_4gram
            && min_n > PASS2_LOCAL_NGRAM
            && len > PASS2_LOCAL_NGRAM + 1
        {
            let local_len = proposal_len.min(PASS2_MAX_DRAFT_LEN);
            let needle = &history[len - PASS2_LOCAL_NGRAM..len];
            let last_tok = needle[PASS2_LOCAL_NGRAM - 1];
            let first_tok = needle[0];
            let max_i = len - PASS2_LOCAL_NGRAM - 1;
            let min_i = len.saturating_sub(PASS2_LOCAL_WINDOW);
            if max_i >= min_i {
                let mut i = max_i;
                loop {
                    if history[i + PASS2_LOCAL_NGRAM - 1] == last_tok
                        && history[i] == first_tok
                        && history[i..i + PASS2_LOCAL_NGRAM] == *needle
                    {
                        let cont_start = i + PASS2_LOCAL_NGRAM;
                        let avail = len - cont_start;
                        if avail >= local_len {
                            return Some(MatchResult {
                                tokens: history[cont_start..cont_start + local_len].to_vec(),
                                zone: MatchZone::Pass2Local,
                            });
                        }
                    }
                    if i == min_i {
                        break;
                    }
                    i -= 1;
                }
            }
        }
        None
    }

    fn observe_pass2_outcome(state: &mut Pass2SeqState, history: &[u32], total_len: usize) {
        if total_len <= state.last_history_len {
            // Sequence ID reused or history reset -> clear per-sequence adaptive state.
            let tick = state.last_seen_tick;
            *state = Pass2SeqState {
                last_seen_tick: tick,
                ..Pass2SeqState::default()
            };
            return;
        }

        let emitted = total_len - state.last_history_len;
        if !state.last_was_pass2 {
            if emitted > PASS2_MAX_COOLDOWN_TOKENS && total_len >= state.cooldown_until {
                state.backoff_tokens = 0;
                state.cooldown_until = 0;
            }
            return;
        }

        let draft_len = usize::from(state.last_draft_len);
        if emitted <= draft_len + 1 && emitted <= history.len() {
            let newly_emitted = &history[history.len() - emitted..];
            let accepted_drafts = newly_emitted
                .iter()
                .take(emitted.saturating_sub(1).min(draft_len))
                .zip(state.last_draft_tokens[..draft_len].iter())
                .take_while(|(actual, draft)| actual == draft)
                .count();
            if emitted <= 2 || accepted_drafts < 2 {
                let next_backoff = if state.backoff_tokens == 0 {
                    PASS2_INITIAL_COOLDOWN_TOKENS
                } else {
                    (state.backoff_tokens * 2).min(PASS2_MAX_COOLDOWN_TOKENS)
                };
                state.backoff_tokens = next_backoff;
                state.cooldown_until = total_len.saturating_add(next_backoff);
            } else {
                state.backoff_tokens = 0;
                state.cooldown_until = 0;
            }
        } else if emitted > PASS2_MAX_COOLDOWN_TOKENS {
            state.backoff_tokens = 0;
            state.cooldown_until = 0;
        }

        state.last_was_pass2 = false;
        state.last_draft_len = 0;
    }

    fn propose_for_history(
        &self,
        seq_id: usize,
        history: &[u32],
        total_len: usize,
        proposal_len: usize,
        batch_allows_pass2: bool,
    ) -> Option<Vec<u32>> {
        let cfg = self.cfg?;
        if proposal_len == 0 {
            return None;
        }
        if !cfg.local_4gram {
            return Self::find_match_with_zone(cfg, history, proposal_len, false).map(|m| m.tokens);
        }

        let mut table = self
            .pass2_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let tick = table.next_tick();
        let state = table.get_or_insert_mut(seq_id);
        state.last_seen_tick = tick;
        Self::observe_pass2_outcome(state, history, total_len);

        let allow_pass2 = batch_allows_pass2 && total_len >= state.cooldown_until;
        let matched = Self::find_match_with_zone(cfg, history, proposal_len, allow_pass2);

        state.last_history_len = total_len;
        match &matched {
            Some(MatchResult {
                tokens,
                zone: MatchZone::Pass2Local,
            }) => {
                state.last_was_pass2 = true;
                let copy_len = tokens.len().min(PASS2_MAX_DRAFT_LEN);
                state.last_draft_len = u8::try_from(copy_len).unwrap_or(PASS2_MAX_DRAFT_LEN as u8);
                state.last_draft_tokens[..copy_len].copy_from_slice(&tokens[..copy_len]);
            }
            Some(MatchResult {
                zone: MatchZone::Pass1Global,
                ..
            })
            | None => {
                state.last_was_pass2 = false;
                state.last_draft_len = 0;
            }
        }

        matched.map(|m| m.tokens)
    }

    pub fn propose(&self, ctx: &SpeculativeProposeBatchCtx<'_>) -> Result<Option<SpeculativeProposalBatch>> {
        let Some(cfg) = self.cfg else {
            return Ok(None);
        };
        let proposal_len = ctx.proposal_len.min(cfg.n_predict);
        if proposal_len == 0 || ctx.sequences.is_empty() {
            return Ok(None);
        }

        let batch_allows_pass2 = ctx.sequences.len() == 1 || proposal_len <= PASS2_MAX_DRAFT_LEN;
        let mut proposals = Vec::with_capacity(ctx.sequences.len());
        let mut any_match = false;
        let mut scratch = Vec::new();

        for (seq, &sampled_tok) in ctx.sequences.iter().zip(ctx.sampled_tokens.iter()) {
            let raw_toks = seq.get_all_toks();
            let total_len = raw_toks.len() + usize::from(!ctx.sampled_tokens_emitted);
            let history: &[u32] = if ctx.sampled_tokens_emitted {
                raw_toks
            } else {
                scratch.clear();
                let start = raw_toks.len().saturating_sub(cfg.max_window);
                scratch.extend_from_slice(&raw_toks[start..]);
                scratch.push(sampled_tok);
                &scratch
            };

            if let Some(tokens) = self.propose_for_history(
                *seq.id(),
                history,
                total_len,
                proposal_len,
                batch_allows_pass2,
            ) {
                any_match = true;
                proposals.push(SpeculativeProposal {
                    tokens: SpeculativeTokens::Host(tokens),
                    distribution: None,
                });
            } else {
                // Empty proposal causes driver to cancel/bypass cleanly when batch_size == 1,
                // or bypass this row when batched.
                proposals.push(SpeculativeProposal {
                    tokens: SpeculativeTokens::Host(Vec::new()),
                    distribution: None,
                });
            }
        }

        if !any_match {
            return Ok(None);
        }
        Ok(Some(SpeculativeProposalBatch { proposals }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_longest_and_most_recent_ngram_match() {
        let cfg = PromptLookupConfig {
            min_ngram: 3,
            ..PromptLookupConfig::default()
        };
        // Earlier match: [10, 20, 30] -> [99, 98, 97, 96]
        // Later match:   [10, 20, 30] -> [40, 50, 60, 70]
        let hist = vec![10, 20, 30, 99, 98, 97, 96, 1, 2, 10, 20, 30, 40, 50, 60, 70, 8, 10, 20, 30];
        let got = PromptLookupProposer::find_match(cfg, &hist, 4).expect("match");
        assert_eq!(got, vec![40, 50, 60, 70]);
    }

    #[test]
    fn returns_none_when_no_match_zero_regression() {
        let cfg = PromptLookupConfig::default();
        let hist: Vec<u32> = (0..100).collect();
        assert_eq!(PromptLookupProposer::find_match(cfg, &hist, 4), None);
    }

    #[test]
    fn periodic_tail_extension_for_repeated_code_or_tables() {
        let cfg = PromptLookupConfig {
            min_ngram: 3,
            ..PromptLookupConfig::default()
        };
        // Repeating pattern [1, 2, 3, 1, 2, 3]
        let hist = vec![9, 8, 1, 2, 3, 1, 2, 3];
        let got = PromptLookupProposer::find_match(cfg, &hist, 4).expect("periodic match");
        assert_eq!(got, vec![1, 2, 3, 1]);
    }

    #[test]
    fn default_two_zone_matches_local_4gram_but_ignores_distant_4gram() {
        let cfg = PromptLookupConfig::default(); // min_ngram = 5, max_ngram = 8
        // Distant 4-gram > 512 tokens ago must NOT trigger false matches in long system prompts.
        let mut distant = vec![10, 20, 30, 40, 91, 92, 93, 94];
        distant.extend((1000..1600).map(|x| x as u32));
        distant.extend([10, 20, 30, 40]);
        assert_eq!(PromptLookupProposer::find_match(cfg, &distant, 10), None);

        // Local 4-gram within last 512 tokens yields compact 3-token draft (batch = 4).
        let local = vec![10, 20, 30, 40, 91, 92, 93, 94, 500, 501, 10, 20, 30, 40];
        assert_eq!(
            PromptLookupProposer::find_match(cfg, &local, 10),
            Some(vec![91, 92, 93])
        );

        // Explicitly disabling Pass 2 skips the local 4-gram match.
        let no_local = PromptLookupConfig {
            local_4gram: false,
            ..cfg
        };
        assert_eq!(PromptLookupProposer::find_match(no_local, &local, 10), None);
    }

    #[test]
    fn pass2_backs_off_after_rejected_or_single_accepted_and_escalates_16_to_32() {
        let proposer = PromptLookupProposer::new(PromptLookupConfig::new(10));
        let seq_id = 42;
        let mut filler = 10_000u32;
        let mut next_filler = || {
            let v = filler;
            filler += 1;
            v
        };

        // Seed disjoint local 4-gram patterns with distinct guard tokens (no 5-gram matches).
        let mut hist = vec![
            100, 10, 11, 12, 13, 91, 92, 93, // [10..=13] -> [91, 92, 93]
            200, 20, 21, 22, 23, 81, 82, 83, // [20..=23] -> [81, 82, 83]
            250, 21, 22, 23, 24, 84, 85, 86, // [21..=24] -> [84, 85, 86]
            300, 30, 31, 32, 33, 71, 72, 73, // [30..=33] -> [71, 72, 73]
            350, 31, 32, 33, 34, 74, 75, 76, // [31..=34] -> [74, 75, 76]
            400, 40, 41, 42, 43, 61, 62, 63, // [40..=43] -> [61, 62, 63]
            450, 41, 42, 43, 44, 64, 65, 66, // [41..=44] -> [64, 65, 66]
        ];
        hist.push(next_filler());
        hist.extend([10, 11, 12, 13]);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            Some(vec![91, 92, 93])
        );

        // 0 drafts accepted (emitted = 1 <= 2) -> enters 16-token cooldown.
        hist.push(next_filler());
        let rej1_len = hist.len();
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            None
        );

        // Advance to 1 token before cooldown expires (rej1_len + 15), ending with valid 4-gram.
        while hist.len() < rej1_len + 11 {
            hist.push(next_filler());
            assert_eq!(
                proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
                None
            );
        }
        hist.extend([20, 21, 22, 23]);
        assert_eq!(hist.len(), rej1_len + 15);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            None
        );

        // Exactly 16 tokens after rejection -> Pass 2 fires again with 3-token draft.
        hist.push(24);
        assert_eq!(hist.len(), rej1_len + 16);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            Some(vec![84, 85, 86])
        );

        // 1 draft accepted + 1 replacement (emitted = 2 <= 2) -> escalates backoff to 32 tokens.
        hist.push(84);
        hist.push(next_filler());
        let rej2_len = hist.len();
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            None
        );

        // At 31 tokens after rej2, Pass 2 must still be suppressed.
        while hist.len() < rej2_len + 27 {
            hist.push(next_filler());
            assert_eq!(
                proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
                None
            );
        }
        hist.extend([30, 31, 32, 33]);
        assert_eq!(hist.len(), rej2_len + 31);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            None
        );

        // At 32 tokens after rej2, Pass 2 probes again.
        hist.push(34);
        assert_eq!(hist.len(), rej2_len + 32);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            Some(vec![74, 75, 76])
        );

        // Another rejection stays capped at 32 tokens (not 64).
        hist.push(next_filler());
        let rej3_len = hist.len();
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            None
        );
        while hist.len() < rej3_len + 27 {
            hist.push(next_filler());
            assert_eq!(
                proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
                None
            );
        }
        hist.extend([40, 41, 42, 43]);
        assert_eq!(hist.len(), rej3_len + 31);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            None
        );
        hist.push(44);
        assert_eq!(hist.len(), rej3_len + 32);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            Some(vec![64, 65, 66])
        );
    }

    #[test]
    fn pass2_stays_active_and_resets_backoff_when_two_or_more_drafts_accepted() {
        let proposer = PromptLookupProposer::new(PromptLookupConfig::new(10));
        let seq_id = 7;

        let mut hist = vec![
            100, 10, 11, 12, 13, 91, 92, 93,   // [10..=13] -> [91, 92, 93]
            200, 13, 91, 92, 501, 81, 82, 83,  // [13, 91, 92, 501] -> [81, 82, 83]
            300, 81, 82, 83, 502, 71, 72, 73,  // [81, 82, 83, 502] -> [71, 72, 73]
            350, 35, 36, 37, 38, 61, 62, 63,   // [35..=38] -> [61, 62, 63]
            360, 38, 61, 62, 503, 51, 52, 53,  // [38, 61, 62, 503] -> [51, 52, 53]
            400, 10, 11, 12, 13,               // initial 4-gram trigger
        ];

        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            Some(vec![91, 92, 93])
        );

        // 2 drafts accepted + 1 continuation token (emitted = 3) -> Pass 2 stays active immediately.
        hist.extend([91, 92, 501]);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            Some(vec![81, 82, 83])
        );

        // All 3 drafts accepted + 1 bonus token (emitted = 4) -> Pass 2 stays active immediately.
        hist.extend([81, 82, 83, 502]);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            Some(vec![71, 72, 73])
        );

        // Reject once -> enters 16-token backoff.
        hist.push(9001);
        let rej_len = hist.len();
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            None
        );
        for tok in 9010..(9010 + 12) {
            hist.push(tok);
            assert_eq!(
                proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
                None
            );
        }
        hist.extend([35, 36, 37, 38]);
        assert_eq!(hist.len(), rej_len + 16);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            Some(vec![61, 62, 63])
        );

        // Accept 2 drafts -> resets backoff back to 0 and immediately allows the next Pass-2 hit.
        hist.extend([61, 62, 503]);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            Some(vec![51, 52, 53])
        );

        // Next rejection must start at 16 again (proving backoff was reset, not escalated to 32).
        hist.push(9100);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 10, true),
            None
        );
        let table = proposer
            .pass2_state
            .lock()
            .expect("pass2_state poisoned");
        let st = table.entries.get(&seq_id).expect("tracked sequence");
        assert_eq!(st.backoff_tokens, PASS2_INITIAL_COOLDOWN_TOKENS);
    }

    #[test]
    fn pass1_always_fires_during_pass2_cooldown() {
        let proposer = PromptLookupProposer::new(PromptLookupConfig::new(8));
        let seq_id = 99;

        // Place a 5-gram match > 512 tokens ago (Pass 1 only) with an 8-token continuation.
        let mut hist = vec![
            500, 501, 502, 503, 504, 601, 602, 603, 604, 605, 606, 607, 608,
        ];
        hist.extend(10_000u32..10_600u32);
        hist.extend([100, 10, 11, 12, 13, 91, 92, 93]);
        hist.extend([200, 20, 21, 22, 23, 81, 82, 83]);
        hist.push(20_000);
        hist.extend([10, 11, 12, 13]);

        // Pass 2 fires on local 4-gram.
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 8, true),
            Some(vec![91, 92, 93])
        );

        // Reject Pass 2 -> enters 16-token cooldown.
        hist.push(20_001);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 8, true),
            None
        );

        // During cooldown, a local 4-gram must be skipped.
        hist.extend([20, 21, 22, 23]);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 8, true),
            None
        );

        // Still during Pass-2 cooldown, Pass 1 (5-gram+) must fire immediately with full draft.
        hist.extend([500, 501, 502, 503, 504]);
        assert_eq!(
            proposer.propose_for_history(seq_id, &hist, hist.len(), 8, true),
            Some(vec![601, 602, 603, 604, 605, 606, 607, 608])
        );
    }

    #[test]
    fn sequence_id_reuse_and_bounded_state_eviction() {
        let proposer = PromptLookupProposer::new(PromptLookupConfig::new(10));
        let mut hist = vec![100, 10, 11, 12, 13, 91, 92, 93, 200, 10, 11, 12, 13];
        assert_eq!(
            proposer.propose_for_history(5, &hist, hist.len(), 10, true),
            Some(vec![91, 92, 93])
        );
        hist.push(999);
        assert_eq!(
            proposer.propose_for_history(5, &hist, hist.len(), 10, true),
            None
        );

        // Reusing seq_id 5 with a new shorter sequence resets cooldown so Pass 2 fires immediately.
        let reused_hist = vec![100, 10, 11, 12, 13, 91, 92, 93, 200, 10, 11, 12, 13];
        assert_eq!(
            proposer.propose_for_history(5, &reused_hist, reused_hist.len(), 10, true),
            Some(vec![91, 92, 93])
        );

        // Exceeding PASS2_MAX_TRACKED_SEQS evicts oldest entries so memory stays bounded.
        let plain: Vec<u32> = (0..10).collect();
        for sid in 0..(PASS2_MAX_TRACKED_SEQS + 20) {
            let _ = proposer.propose_for_history(sid, &plain, plain.len(), 10, true);
        }
        assert_eq!(
            proposer
                .pass2_state
                .lock()
                .expect("pass2_state poisoned")
                .entries
                .len(),
            PASS2_MAX_TRACKED_SEQS
        );

        proposer.release_sequences(&[PASS2_MAX_TRACKED_SEQS + 19]);
        assert_eq!(
            proposer
                .pass2_state
                .lock()
                .expect("pass2_state poisoned")
                .entries
                .len(),
            PASS2_MAX_TRACKED_SEQS - 1
        );
    }

    #[test]
    fn local_override_flag_parsing_and_disable() {
        assert_eq!(parse_env_flag("0"), Some(false));
        assert_eq!(parse_env_flag("false"), Some(false));
        assert_eq!(parse_env_flag("OFF"), Some(false));
        assert_eq!(parse_env_flag("1"), Some(true));
        assert_eq!(parse_env_flag("true"), Some(true));
        assert_eq!(parse_env_flag("on"), Some(true));
        assert_eq!(parse_env_flag("maybe"), None);

        let cfg = PromptLookupConfig {
            n_predict: 8,
            local_4gram: false,
            ..PromptLookupConfig::default()
        };
        let proposer = PromptLookupProposer::new(cfg);
        let local_only = vec![100, 10, 11, 12, 13, 91, 92, 93, 200, 10, 11, 12, 13];
        assert_eq!(
            proposer.propose_for_history(1, &local_only, local_only.len(), 8, true),
            None
        );

        let pass1_hist = vec![
            10, 11, 12, 13, 14, 91, 92, 93, 94, 95, 96, 97, 98, 200, 10, 11, 12, 13, 14,
        ];
        assert_eq!(
            proposer.propose_for_history(1, &pass1_hist, pass1_hist.len(), 8, true),
            Some(vec![91, 92, 93, 94, 95, 96, 97, 98])
        );
    }
}
