//! Kimodo's text encoder: LLM2Vec over Meta-Llama-3-8B-Instruct. A
//! BIDIRECTIONAL forward (no causal mask) of the chat-wrapped prompt, final
//! norm, then the mean of the last rows (the prompt text and `<|eot_id|>`; the
//! wrapper header is the skipped "instruction"). One 4096 vector per prompt.

use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::residency::WeightResidency;
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::Workspace;

use crate::llm::decoder::LlmError;
use crate::llm::dense::{DenseStack, Io, Names, Rows, StackDims, rope_rows, table_row};
use crate::llm::kernels::{LlmPipelines, Mask, act_bytes};

/// Meta-Llama-3-8B-Instruct (`rope_scaling` null: plain rope).
pub const LLAMA3_8B: StackDims = StackDims {
    hidden: 4096,
    layers: 32,
    heads: 32,
    kv_heads: 8,
    head_dim: 128,
    ffn: 14336,
    eps: 1e-5,
    rope_theta: 500_000.0,
    qk_norm: false,
};

const EMBED: &str = "token_embd.weight";

/// LLM2Vec `max_length`: longer prompts are truncated.
pub const MAX_TOKENS: usize = 512;

/// The two strings the caller tokenizes, as LLM2Vec builds them: `full` (with
/// the tokenizer's special tokens, i.e. a leading `<|begin_of_text|>`) is the
/// forward; `pooled` (WITHOUT special tokens) counts the trailing rows the
/// mean covers. LLM2Vec strips the joined `separator + text`, so only the
/// text's trailing whitespace goes.
pub struct PromptText {
    pub full: String,
    pub pooled: String,
}

pub fn prompt_text(text: &str) -> PromptText {
    let body = format!("{}<|eot_id|>", text.trim_end());
    PromptText {
        full: format!("<|start_header_id|>user<|end_header_id|>\n\n{body}"),
        pooled: body,
    }
}

/// Kimodo's CLI segmentation: one prompt per sentence (split on `.`), each
/// sanitized as the model sees it.
pub fn sentences(prompt: &str) -> Vec<String> {
    prompt
        .split('.')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| sanitize(&format!("{s}.")))
        .collect()
}

/// `sanitize_text`: collapse whitespace, trim non-alphanumeric ends (keeping
/// final punctuation), Python-`capitalize` (first upper, rest LOWER), end
/// with punctuation, capitalize each sentence.
pub fn sanitize(text: &str) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return text;
    }
    let chars: Vec<char> = text.chars().collect();
    // Python's loops leave the index on the last char when none matches.
    let start = chars
        .iter()
        .position(|c| c.is_alphanumeric())
        .unwrap_or(chars.len() - 1);
    let chars = &chars[start..];
    let mut s = capitalize(&chars.iter().collect::<String>());
    let finals = ".!?\"])'";
    let cs: Vec<char> = s.chars().collect();
    let end = cs
        .iter()
        .rposition(|c| c.is_alphanumeric() || finals.contains(*c))
        .unwrap_or(0);
    s = cs[..=end].iter().collect();
    if !s.ends_with(['.', '!', '?']) {
        s.push('.');
    }
    for brk in ['.', '!', '?'] {
        let parts: Vec<String> = s
            .split(brk)
            .map(|x| {
                let y = x.trim();
                let mut c = y.chars();
                match c.next() {
                    Some(f) => f.to_uppercase().chain(c).collect(),
                    None => String::new(),
                }
            })
            .collect();
        s = parts.join(&format!("{brk} ")).trim().to_string();
    }
    s
}

/// Python `str.capitalize`.
fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f
            .to_uppercase()
            .chain(c.flat_map(char::to_lowercase))
            .collect(),
        None => String::new(),
    }
}

pub struct Llm2Vec {
    stack: DenseStack,
}

impl Llm2Vec {
    pub async fn load<S: WeightSource>(
        backend: &Arc<WgpuBackend>,
        residency: &WeightResidency<S>,
    ) -> Result<Self, LlmError> {
        Ok(Self {
            stack: DenseStack::load(backend, residency, Names::Gguf, LLAMA3_8B).await?,
        })
    }

    /// The embedding of `ids` (the tokenized [`PromptText::full`], truncated
    /// to [`MAX_TOKENS`]): mean of the final-normed states of the last
    /// `pooled` rows.
    pub async fn embed<S: WeightSource>(
        &self,
        backend: &Arc<WgpuBackend>,
        residency: &WeightResidency<S>,
        p: &LlmPipelines,
        ws: &Workspace<WgpuBackend>,
        ids: &[u32],
        pooled: usize,
    ) -> Result<Vec<f32>, LlmError> {
        let ids = &ids[..ids.len().min(MAX_TOKENS)];
        let pooled = pooled.min(ids.len());
        if pooled == 0 {
            return Err(LlmError::Weights("llm2vec: nothing to pool".into()));
        }
        let h = LLAMA3_8B.hidden as usize;
        let t = ids.len() as u32;
        let mut x = vec![0f32; ids.len() * h];
        for (i, &id) in ids.iter().enumerate() {
            table_row(residency.source(), EMBED, id, &mut x[i * h..(i + 1) * h]).await?;
        }
        let kv = self.stack.kv(ws, t)?;
        let xb = ws.alloc(act_bytes(t, LLAMA3_8B.hidden))?;
        let rb = ws.alloc(act_bytes(t, LLAMA3_8B.head_dim))?;
        let ob = ws.alloc(act_bytes(t, LLAMA3_8B.hidden))?;
        let io = Io { backend };
        let layers = LLAMA3_8B.layers as usize;
        for (ci, first) in (0..layers).step_by(CHUNK_LAYERS).enumerate() {
            let range = first..(first + CHUNK_LAYERS).min(layers);
            let views = self
                .stack
                .views_of(residency, backend, range.clone())
                .await?;
            let s = ws.batch();
            s.accel_begin()?;
            if ci == 0 {
                io.put(&s, &xb, bytemuck::cast_slice(&x))?;
                io.put(&s, &rb, bytemuck::cast_slice(&rope_rows(&LLAMA3_8B, 0, t)))?;
            }
            let (xi, ri) = (
                s.import_copy(xb.as_buf_ref()),
                s.import_copy(rb.as_buf_ref()),
            );
            let y = self.stack.encode_layers(
                &s,
                p,
                &views,
                &kv,
                Some(ri),
                xi,
                t,
                0,
                range.clone(),
                Mask::Full,
            )?;
            if range.end == layers {
                let oi = s.import_copy(ob.as_buf_ref());
                self.stack.final_norm(&s, p, y, t, oi, Rows::All)?;
                let rows = io.submit_read(s, &ob, ids.len() * h).await?;
                return Ok(mean_rows(&rows[(ids.len() - pooled) * h..], h));
            }
            io.copy(&s, xi, y, act_bytes(t, LLAMA3_8B.hidden))?;
            s.submit_void().await?;
        }
        unreachable!("the last chunk returns")
    }
}

/// Layers per streamed chunk: ~0.9 GB at Q8_0 (~0.5 GB at Q4_K_M) plus
/// ~40 MB of adapters, so the encoder runs under any VRAM budget that holds
/// one chunk plus activations.
const CHUNK_LAYERS: usize = 4;

/// Column mean of `[n, h]` rows.
fn mean_rows(rows: &[f32], h: usize) -> Vec<f32> {
    let n = rows.len() / h;
    let mut m = vec![0f64; h];
    for r in rows.chunks_exact(h) {
        for (a, &v) in m.iter_mut().zip(r) {
            *a += v as f64;
        }
    }
    m.into_iter().map(|a| (a / n as f64) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// LLM2Vec: `prepare_for_tokenization` wraps `"!@#$%^&*()" + text` after
    /// `.strip()`, so leading spaces survive (behind the separator) and
    /// trailing ones go; the pooled tail is the text plus `<|eot_id|>`.
    #[test]
    fn prompt_matches_llm2vec_wrap() {
        let p = prompt_text(" a person walks  \n");
        assert_eq!(
            p.full,
            "<|start_header_id|>user<|end_header_id|>\n\n a person walks<|eot_id|>"
        );
        assert_eq!(p.pooled, " a person walks<|eot_id|>");
    }

    /// Outputs of Kimodo's `sanitize_text` and CLI sentence split.
    #[test]
    fn sanitize_matches_kimodo() {
        for (input, want) in [
            ("  a person WALKS   to NYC", "A person walks to nyc."),
            ("...jump!! ", "Jump! !"),
            ("he waves? then sits", "He waves? Then sits."),
            (
                "A person turns around and waves with their right hand.",
                "A person turns around and waves with their right hand.",
            ),
        ] {
            assert_eq!(sanitize(input), want, "{input:?}");
        }
        assert_eq!(
            sentences("A person walks forward. then they sit down.  waves"),
            ["A person walks forward.", "Then they sit down.", "Waves."]
        );
    }

    #[test]
    fn mean_rows_is_column_mean() {
        assert_eq!(mean_rows(&[1.0, 2.0, 3.0, 6.0], 2), vec![2.0, 4.0]);
    }
}
