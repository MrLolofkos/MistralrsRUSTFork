#[derive(Clone, Debug)]
pub enum SpeculativeAttachKind {
    Mtp {
        assistant: String,
        n_predict: usize,
    },
    PromptLookup {
        n_predict: usize,
        min_ngram: usize,
        max_ngram: usize,
    },
}

#[derive(Clone, Debug)]
pub struct SpeculativeAttachInfo {
    pub kind: SpeculativeAttachKind,
}

impl SpeculativeAttachInfo {
    pub fn mtp(assistant: String, n_predict: usize) -> Self {
        Self {
            kind: SpeculativeAttachKind::Mtp {
                assistant,
                n_predict,
            },
        }
    }

    pub fn prompt_lookup(n_predict: usize, min_ngram: usize, max_ngram: usize) -> Self {
        Self {
            kind: SpeculativeAttachKind::PromptLookup {
                n_predict,
                min_ngram,
                max_ngram,
            },
        }
    }
}

pub fn log_attach(info: &SpeculativeAttachInfo) {
    match &info.kind {
        SpeculativeAttachKind::Mtp {
            assistant,
            n_predict,
        } => tracing::info!(
            "Speculative decoding enabled: MTP assistant `{assistant}` with n_predict={n_predict}"
        ),
        SpeculativeAttachKind::PromptLookup {
            n_predict,
            min_ngram,
            max_ngram,
        } => tracing::info!(
            "Speculative decoding enabled: zero-loss Prompt-Lookup N-gram (n_predict={n_predict}, ngram={min_ngram}..={max_ngram}, 0 VRAM)"
        ),
    }
}
