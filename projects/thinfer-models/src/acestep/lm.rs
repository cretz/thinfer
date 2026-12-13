//! The 5 Hz planning LM (`acestep-5Hz-lm-1.7B`, Qwen3-1.7B with the audio
//! codes in its vocabulary, head tied to the embeddings). It writes a song's
//! plan in two passes (`llm_inference.generate_with_stop_condition`): its
//! metadata inside `<think>` (bpm, a fuller caption, duration, key,
//! language, time signature), then 5 Hz audio codes under classifier-free
//! guidance against an unconditional prompt.
//!
//! Sampling follows the reference: guidance `u + cfg (c - u)`, the
//! constraint's mask, top-p over the untempered distribution, then the
//! temperature. The codes pass scores only the head rows from `<|im_end|>`
//! through the last code (the rest can never be chosen).

use std::ops::Range;
use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::residency::WeightResidency;
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::{Workspace, WsBuf};
use zeroize::Zeroizing;

use super::codes::CODES;
use super::{AceError, err};
use crate::llm::decoder::{Registry, W, acquire};
use crate::llm::dense::{DenseStack, Io, KvPair, Names, Rows, StackDims, rope_rows, table_row};
use crate::llm::kernels::{Act, LlmPipelines, Mask, Mat, act_bytes};

/// `acestep-5Hz-lm-1.7B/config.json`.
pub const LM: StackDims = StackDims {
    hidden: 2048,
    layers: 28,
    heads: 16,
    kv_heads: 8,
    head_dim: 128,
    ffn: 6144,
    eps: 1e-6,
    rope_theta: 1_000_000.0,
    qk_norm: true,
};
/// Logits rows (the tokenizer's vocabulary with the audio codes).
pub const VOCAB: u32 = 217_204;

/// The layers (`DenseStack` HF prefix) and the tied embeddings / head.
pub const LM_STACK: &str = "lm";
pub const LM_EMBED: &str = "lm.embed_tokens.weight";

pub mod token {
    pub const IM_END: u32 = 151_645;
    pub const THINK: u32 = 151_667;
    pub const THINK_END: u32 = 151_668;
    /// `<|audio_code_0|>`; code `c` is this plus `c`.
    pub const AUDIO_CODE_0: u32 = 151_669;
}

/// Head rows the codes pass scores: `<|im_end|>` through the last code.
pub const CODE_ROWS: Range<u32> = token::IM_END..token::AUDIO_CODE_0 + CODES;

/// What may come next; `false` from [`TokenRule::mask`] means nothing can.
pub trait TokenRule {
    /// Set the logits of disallowed tokens to `-inf` (`logits[i]` scores
    /// token `base + i`).
    fn mask(&mut self, base: u32, logits: &mut [f32]) -> Result<(), String>;
    /// Record `tok`; returns the tokens the rule now forces (already
    /// recorded).
    fn accept(&mut self, tok: u32) -> Result<Vec<u32>, String>;
    fn finished(&self) -> bool;
}

/// The codes pass: exactly `want` audio codes, then `<|im_end|>`.
pub struct CodesRule {
    want: usize,
    got: usize,
    done: bool,
}

impl CodesRule {
    pub fn new(want: usize) -> Self {
        Self {
            want,
            got: 0,
            done: false,
        }
    }
}

impl TokenRule for CodesRule {
    fn mask(&mut self, base: u32, logits: &mut [f32]) -> Result<(), String> {
        let codes = token::AUDIO_CODE_0..token::AUDIO_CODE_0 + CODES;
        for (i, l) in logits.iter_mut().enumerate() {
            let t = base + i as u32;
            let ok = if self.got < self.want {
                codes.contains(&t)
            } else {
                t == token::IM_END
            };
            if !ok {
                *l = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    fn accept(&mut self, tok: u32) -> Result<Vec<u32>, String> {
        if tok == token::IM_END {
            self.done = true;
        } else {
            self.got += 1;
        }
        Ok(Vec::new())
    }

    fn finished(&self) -> bool {
        self.done
    }
}

/// Sampling settings (`GenerationParams.lm_*`).
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    /// Guidance against the unconditional prompt (1 = none).
    pub cfg: f32,
    pub seed: u64,
}

impl Sampling {
    /// The reference defaults: temperature 0.85, top-p 0.9, guidance 2.
    pub fn reference(seed: u64) -> Self {
        Self {
            temperature: 0.85,
            top_p: 0.9,
            cfg: 2.0,
            seed,
        }
    }
}

pub struct Planner {
    stack: DenseStack,
    head: W,
}

/// One sequence's decode state.
struct Seq {
    kv: Vec<KvPair>,
    pos: u32,
    x: WsBuf<WgpuBackend>,
    rope: WsBuf<WgpuBackend>,
}

impl Planner {
    pub async fn load<S: WeightSource>(
        backend: &Arc<WgpuBackend>,
        res: &WeightResidency<S>,
    ) -> Result<Self, AceError> {
        Ok(Self {
            stack: DenseStack::load(backend, res, Names::Hf(LM_STACK), LM)
                .await
                .map_err(err)?,
            head: Registry { residency: res }.dense(LM_EMBED).map_err(err)?,
        })
    }

    /// `[ids, hidden]` embedding rows.
    async fn embed<S: WeightSource>(
        &self,
        res: &WeightResidency<S>,
        ids: &[u32],
    ) -> Result<Zeroizing<Vec<f32>>, AceError> {
        let h = LM.hidden as usize;
        let mut x = Zeroizing::new(vec![0f32; ids.len() * h]);
        for (row, &id) in x.chunks_exact_mut(h).zip(ids) {
            table_row(res.source(), LM_EMBED, id, row)
                .await
                .map_err(err)?;
        }
        Ok(x)
    }

    /// Continue `cond` (and its unconditional twin `uncond`, when guiding)
    /// for up to `max_new` tokens under `rule`, scoring head `rows`.
    /// `on_token` sees each token (`false` stops). Returns the new tokens.
    #[allow(clippy::too_many_arguments)]
    pub async fn generate<S: WeightSource>(
        &self,
        backend: &Arc<WgpuBackend>,
        res: &WeightResidency<S>,
        p: &LlmPipelines,
        ws: &Workspace<WgpuBackend>,
        cond: &[u32],
        uncond: Option<&[u32]>,
        rows: Range<u32>,
        max_new: usize,
        rule: &mut dyn TokenRule,
        s: &Sampling,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Zeroizing<Vec<u32>>, AceError> {
        let views = self.stack.views(res, backend).await.map_err(err)?;
        let hv = acquire(res, backend, self.head).await.map_err(err)?;
        let h = LM.hidden;
        let n = rows.end - rows.start;
        let prompts: Vec<&[u32]> = std::iter::once(cond).chain(uncond).collect();
        let longest = prompts.iter().map(|p| p.len()).max().unwrap_or(0) as u32;
        let ctx = longest + max_new as u32 + 64;
        let mut seqs = Vec::with_capacity(prompts.len());
        for _ in &prompts {
            seqs.push(Seq {
                kv: self.stack.kv(ws, ctx).map_err(err)?,
                pos: 0,
                x: ws.alloc(act_bytes(longest.max(64), h)).map_err(err)?,
                rope: ws
                    .alloc(act_bytes(longest.max(64), LM.head_dim))
                    .map_err(err)?,
            });
        }
        // Decode rows: every sequence's feed in turn (a feed is one sampled
        // token plus any the rule forces; at most a prompt's worth).
        let step_cap = longest.max(64);
        let step_x = ws
            .alloc(act_bytes(prompts.len() as u32 * step_cap, h))
            .map_err(err)?;
        let step_rope = ws
            .alloc(act_bytes(prompts.len() as u32 * step_cap, LM.head_dim))
            .map_err(err)?;
        let hid = ws.alloc(act_bytes(prompts.len() as u32, h)).map_err(err)?;
        let logits = ws.alloc(act_bytes(prompts.len() as u32, n)).map_err(err)?;
        let io = Io { backend };
        let head_off = rows.start as u64 * h as u64 * 2;
        let head_len = n as u64 * h as u64 * 2;

        // A forward of every sequence; the logits of each last row. The
        // prompts go one by one (their lengths differ); a decode step feeds
        // every sequence the same tokens, all in one forward (one pass over
        // the weights for a guided pair), each at its own position.
        let forward = async |seqs: &mut [Seq], feeds: &[&[u32]]| -> Result<Vec<f32>, AceError> {
            let sc = ws.batch();
            sc.accel_begin().map_err(err)?;
            let hb = sc.import_copy(hid.as_buf_ref());
            let lb = sc.import_copy(logits.as_buf_ref());
            if seqs.iter().all(|q| q.pos > 0) {
                let feed = feeds[0];
                debug_assert!(feeds.iter().all(|f| *f == feed), "one feed per step");
                let t = feed.len() as u32;
                if t > step_cap {
                    return Err(AceError::Run(format!(
                        "the planner's rule forced {t} tokens at once"
                    )));
                }
                let x = self.embed(res, feed).await?;
                let xs = Zeroizing::new(x.repeat(seqs.len()));
                let rope: Vec<f32> = seqs.iter().flat_map(|q| rope_rows(&LM, q.pos, t)).collect();
                io.put(&sc, &step_x, bytemuck::cast_slice(&xs))
                    .map_err(err)?;
                io.put(&sc, &step_rope, bytemuck::cast_slice(&rope))
                    .map_err(err)?;
                let kv: Vec<&[KvPair]> = seqs.iter().map(|q| &q.kv[..]).collect();
                let pos: Vec<u32> = seqs.iter().map(|q| q.pos).collect();
                self.stack
                    .encode_seqs(
                        &sc,
                        p,
                        &views,
                        &kv,
                        Some(sc.import_copy(step_rope.as_buf_ref())),
                        sc.import_copy(step_x.as_buf_ref()),
                        t,
                        &pos,
                        hb,
                        Rows::Last,
                        Mask::Causal,
                    )
                    .map_err(err)?;
                for q in seqs.iter_mut() {
                    q.pos += t;
                }
            } else {
                for (q, (seq, ids)) in seqs.iter_mut().zip(feeds).enumerate() {
                    let t = ids.len() as u32;
                    let x = self.embed(res, ids).await?;
                    io.put(&sc, &seq.x, bytemuck::cast_slice(&x)).map_err(err)?;
                    io.put(
                        &sc,
                        &seq.rope,
                        bytemuck::cast_slice(&rope_rows(&LM, seq.pos, t)),
                    )
                    .map_err(err)?;
                    let (xi, ri) = (
                        sc.import_copy(seq.x.as_buf_ref()),
                        sc.import_copy(seq.rope.as_buf_ref()),
                    );
                    // This sequence's row of the hidden buffer.
                    let row = act_bytes(1, h);
                    let out = sc.subview(&hb, q as u64 * row, row);
                    self.stack
                        .encode(
                            &sc,
                            p,
                            &views,
                            &seq.kv,
                            Some(ri),
                            xi,
                            t,
                            seq.pos,
                            out,
                            Rows::Last,
                            Mask::Causal,
                        )
                        .map_err(err)?;
                    seq.pos += t;
                }
            }
            // The head rows over each sequence's last hidden.
            let hm = Mat {
                buf: sc.subview(&sc.import_copy(hv.buf()), head_off, head_len),
                fmt: self.head.fmt,
                slot_bytes: 0,
            };
            p.gemv(
                &sc,
                hm,
                Act::dense(hb, h),
                Act::dense(lb, n),
                None,
                seqs.len() as u32,
                n,
                h,
            )
            .map_err(err)?;
            io.submit_read(sc, &logits, seqs.len() * n as usize)
                .await
                .map_err(err)
        };

        let mut out = Zeroizing::new(Vec::new());
        let mut rng = Rng(s.seed ^ 0xACE5_0000_1A7E_57E9);
        let mut l = Zeroizing::new(forward(&mut seqs, &prompts).await?);
        while out.len() < max_new {
            let mut g = Zeroizing::new(guide(&l, n as usize, s.cfg));
            rule.mask(rows.start, &mut g)?;
            let tok = rows.start
                + sample(&g, s, &mut rng)
                    .ok_or_else(|| AceError::Run("the planner had no allowed token".into()))?;
            let forced = rule.accept(tok)?;
            let mut feed = vec![tok];
            feed.extend(forced);
            for &t in &feed {
                out.push(t);
                if !on_token(t) {
                    return Err(AceError::Cancelled);
                }
            }
            if rule.finished() {
                break;
            }
            let feeds: Vec<&[u32]> = seqs.iter().map(|_| &feed[..]).collect();
            *l = forward(&mut seqs, &feeds).await?;
        }
        Ok(out)
    }
}

/// The guided row from `[cond, uncond?]` rows of `n`.
fn guide(l: &[f32], n: usize, cfg: f32) -> Vec<f32> {
    if l.len() == n || cfg == 1.0 {
        return l[..n].to_vec();
    }
    let (c, u) = l.split_at(n);
    c.iter().zip(u).map(|(c, u)| u + cfg * (c - u)).collect()
}

/// Logits this far under the best cannot reach a top-p cut (e^-30 of the
/// best each: under 1e-7 of the mass over the whole vocabulary).
const TOP_P_SPAN: f32 = 30.0;

/// Top-p over the untempered distribution, then the temperature; `None`
/// when every token is masked.
fn sample(logits: &[f32], s: &Sampling, rng: &mut Rng) -> Option<u32> {
    let max = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return None;
    }
    let top_p = s.temperature > 0.0 && s.top_p > 0.0 && s.top_p < 1.0;
    // Under top-p only the head of the distribution is ever kept: tokens
    // more than TOP_P_SPAN below the best hold under `vocab * e^-SPAN` of
    // the mass together, so the cut always lands among the rest, and only
    // those are sorted (the whole vocabulary was a sort per token).
    let floor = if top_p {
        max - TOP_P_SPAN
    } else {
        f32::NEG_INFINITY
    };
    let mut cand: Zeroizing<Vec<u32>> = Zeroizing::new(
        (0..logits.len() as u32)
            .filter(|&i| {
                let v = logits[i as usize];
                v.is_finite() && v >= floor
            })
            .collect(),
    );
    cand.sort_unstable_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
    if s.temperature <= 0.0 {
        return Some(cand[0]);
    }
    let mut keep = cand.len();
    if top_p {
        let total: f64 = logits
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| ((v - max) as f64).exp())
            .sum();
        let mut acc = 0.0;
        for (k, &i) in cand.iter().enumerate() {
            acc += ((logits[i as usize] - max) as f64).exp() / total;
            // The first token past the mass stays (the reference shifts its
            // cut by one).
            if acc > s.top_p as f64 {
                keep = k + 1;
                break;
            }
        }
    }
    let probs: Zeroizing<Vec<f64>> = Zeroizing::new(
        cand[..keep]
            .iter()
            .map(|&i| (((logits[i as usize] - max) / s.temperature) as f64).exp())
            .collect(),
    );
    let mut r = rng.uniform() * probs.iter().sum::<f64>();
    for (k, &p) in probs.iter().enumerate() {
        r -= p;
        if r <= 0.0 {
            return Some(cand[k]);
        }
    }
    Some(cand[keep - 1])
}

/// SplitMix64, uniform in `[0, 1)`.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_rule_takes_exactly_its_codes_then_ends() {
        let mut r = CodesRule::new(2);
        let base = CODE_ROWS.start;
        let n = (CODE_ROWS.end - base) as usize;
        let mut l = vec![0.0; n];
        r.mask(base, &mut l).unwrap();
        assert!(l[0].is_infinite(), "no end before the codes");
        assert!(l[(token::AUDIO_CODE_0 - base) as usize].is_finite());
        r.accept(token::AUDIO_CODE_0).unwrap();
        r.accept(token::AUDIO_CODE_0 + 5).unwrap();
        let mut l = vec![0.0; n];
        r.mask(base, &mut l).unwrap();
        assert!(l[0].is_finite(), "the end once the codes are in");
        assert!(l[1..].iter().all(|v| v.is_infinite()));
        r.accept(token::IM_END).unwrap();
        assert!(r.finished());
    }

    #[test]
    fn top_p_keeps_the_crossing_token() {
        // Probabilities ~0.64, 0.24, 0.09, 0.03: top-p 0.7 keeps two.
        let mut l = vec![3.0f32, 2.0, 1.0, 0.0];
        let s = Sampling {
            temperature: 1.0,
            top_p: 0.7,
            cfg: 1.0,
            seed: 1,
        };
        let mut rng = Rng(7);
        for _ in 0..200 {
            let t = sample(&l, &s, &mut rng).unwrap();
            assert!(t < 2, "token {t} outside the nucleus");
        }
        l.iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
        assert_eq!(sample(&l, &s, &mut rng), None);
    }

    #[test]
    fn guidance_extrapolates_from_the_unconditional() {
        let l = [2.0, 0.0, 1.0, 1.0];
        assert_eq!(guide(&l, 2, 2.0), vec![3.0, -1.0]);
        assert_eq!(guide(&l[..2], 2, 2.0), vec![2.0, 0.0]);
    }
}
