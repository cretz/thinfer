//! The planning LM's 5 Hz audio codes to the DiT's 25 Hz context
//! (`quantizer.get_output_from_indices`, then `AudioTokenDetokenizer`).
//!
//! A code (0..64000) is six FSQ digits (levels 8, 8, 8, 5, 5, 5; first digit
//! least significant), each `d * 2 / (L - 1) - 1` (symmetric levels),
//! projected 6 -> 2048. The detokenizer embeds each, repeats it over the
//! five frames of its window plus a learned per-frame token, runs two
//! bidirectional layers within the five, a norm and a projection to the 64
//! latent channels: five latent frames per code.
//!
//! [`AudioTokenizer`] goes the other way for a cover: a source song's
//! latents to the codes its melody and structure carry.

use thinfer_core::backend::WgpuBackend;
use thinfer_core::residency::{WeightHandle, WeightResidency};
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::Workspace;
use zeroize::Zeroizing;

use super::layer::{
    Kind, Layer, Lin, acquire, copy_out, lin_bufs, lin_handles, linear, norm, read, rmsnorm,
    rope_table_seqs, upload,
};
use super::{
    AceError, DETOKENIZER_LAYERS, Dims, HIDDEN, LATENT_DIM, POOL_WINDOW, POOLER_LAYERS, err,
};
use crate::common::block::{ActBuf, BlockPipelines};
use crate::llm::dense::tensor_f32;

/// FSQ levels, least significant digit first.
pub const FSQ_LEVELS: [u32; 6] = [8, 8, 8, 5, 5, 5];
/// Distinct codes (the product of the levels).
pub const CODES: u32 = 64_000;

const DIM: u32 = HIDDEN as u32;

/// A code's six FSQ values in `[-1, 1]`.
pub fn fsq_values(code: u32) -> [f32; 6] {
    let mut rest = code;
    std::array::from_fn(|i| {
        let l = FSQ_LEVELS[i];
        let d = rest % l;
        rest /= l;
        d as f32 * 2.0 / (l - 1) as f32 - 1.0
    })
}

pub struct Detokenizer {
    /// `quantizer.project_out` `[HIDDEN, 6]` and bias (host: six inputs).
    project_w: Vec<f32>,
    project_b: Vec<f32>,
    embed: Lin,
    /// `special_tokens` `[POOL_WINDOW, HIDDEN]`.
    special: Vec<f32>,
    layers: Vec<Layer>,
    norm: WeightHandle,
    proj_out: Lin,
}

impl Detokenizer {
    pub async fn new<S: WeightSource>(res: &WeightResidency<S>) -> Result<Self, AceError> {
        let src = res.source();
        let t = async |n: &str| tensor_f32(src, n).await.map_err(err);
        Ok(Self {
            project_w: t("dit.tokenizer.quantizer.project_out.weight").await?,
            project_b: t("dit.tokenizer.quantizer.project_out.bias").await?,
            embed: Lin::new(res, "dit.detokenizer.embed_tokens", true).map_err(err)?,
            special: t("dit.detokenizer.special_tokens").await?,
            layers: (0..DETOKENIZER_LAYERS)
                .map(|i| Layer::new(res, "dit.detokenizer", i, Kind::Encoder, Dims::ENCODER))
                .collect::<Result<_, _>>()
                .map_err(err)?,
            norm: norm(res, "dit.detokenizer.norm").map_err(err)?,
            proj_out: Lin::new(res, "dit.detokenizer.proj_out", true).map_err(err)?,
        })
    }

    /// The quantized vectors of `codes`: `[codes, HIDDEN]`.
    pub fn quantized(&self, codes: &[u32]) -> Zeroizing<Vec<f32>> {
        let h = HIDDEN;
        let mut out = Zeroizing::new(vec![0f32; codes.len() * h]);
        for (row, &c) in out.chunks_exact_mut(h).zip(codes) {
            let v = fsq_values(c);
            for (o, r) in row.iter_mut().enumerate() {
                let w = &self.project_w[o * 6..o * 6 + 6];
                *r = self.project_b[o] + w.iter().zip(&v).map(|(a, b)| a * b).sum::<f32>();
            }
        }
        out
    }

    /// `[codes * POOL_WINDOW, LATENT_DIM]` latents of `codes`.
    pub async fn latents<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        bp: &BlockPipelines,
        codes: &[u32],
    ) -> Result<Zeroizing<Vec<f32>>, AceError> {
        let t = codes.len() as u32;
        let p = POOL_WINDOW as u32;
        let rows = t * p;
        let q = self.quantized(codes);
        // embed_tokens, then each code over its window plus the per-frame
        // tokens (on the host: one add per row).
        let embedded = {
            let xin = upload(backend, ws, bp, &q)?;
            let out = ws.alloc(bp.act_bytes(t * DIM)).map_err(err)?;
            let mut pins = Vec::new();
            let w = acquire(res, backend, &lin_handles(&self.embed), &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let x = ActBuf::dense(sc.import_copy(xin.as_buf_ref()));
            let y = linear(&sc, bp, x, lin_bufs(&sc, &w), t, DIM, DIM).map_err(err)?;
            copy_out(&sc, y, &out, bp.act_bytes(t * DIM))?;
            sc.submit_void().await.map_err(err)?;
            Zeroizing::new(read(backend, bp, &out, (t * DIM) as usize).await?)
        };
        let h = HIDDEN;
        let mut x = Zeroizing::new(Vec::with_capacity(rows as usize * h));
        for e in embedded.chunks_exact(h) {
            for s in self.special.chunks_exact(h) {
                x.extend(e.iter().zip(s).map(|(a, b)| a + b));
            }
        }
        let seq_bytes = bp.act_bytes(rows * DIM);
        let seq = upload(backend, ws, bp, &x)?;
        let freqs = upload(
            backend,
            ws,
            bp,
            &rope_table_seqs(rows as usize, POOL_WINDOW),
        )?;
        for layer in &self.layers {
            let mut pins = Vec::new();
            let w = acquire(res, backend, &layer.handles(), &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let x0 = ActBuf::dense(sc.import_copy(seq.as_buf_ref()));
            let fr = sc.import_copy(freqs.as_buf_ref());
            let y = layer
                .forward(&sc, bp, &w, x0, rows, t, fr, None, None)
                .map_err(err)?;
            copy_out(&sc, y, &seq, seq_bytes)?;
            sc.submit_void().await.map_err(err)?;
        }
        let out_n = rows * LATENT_DIM as u32;
        let out = ws.alloc(bp.act_bytes(out_n)).map_err(err)?;
        {
            let mut h = vec![self.norm];
            h.extend(lin_handles(&self.proj_out));
            let mut pins = Vec::new();
            let w = acquire(res, backend, &h, &mut pins).await.map_err(err)?;
            let sc = ws.batch();
            let x0 = ActBuf::dense(sc.import_copy(seq.as_buf_ref()));
            let n = rmsnorm(&sc, bp, x0, sc.import_copy(w[0]), rows, DIM).map_err(err)?;
            let y = linear(
                &sc,
                bp,
                n,
                lin_bufs(&sc, &w[1..]),
                rows,
                LATENT_DIM as u32,
                DIM,
            )
            .map_err(err)?;
            copy_out(&sc, y, &out, bp.act_bytes(out_n))?;
            sc.submit_void().await.map_err(err)?;
        }
        Ok(Zeroizing::new(
            read(backend, bp, &out, out_n as usize).await?,
        ))
    }
}

/// The FSQ code of `z` (`quantizer.project_in`'s six outputs): the
/// residual quantizer's soft clamp `tanh(z / c) c` (`c = 1 + 1 / (L - 1)`),
/// then the symmetric bound's hard clamp and digit `floor((L - 1)(z + 1) / 2
/// + 1/2)`, least significant first.
pub fn fsq_code(z: &[f32; 6]) -> u32 {
    let mut code = 0;
    let mut basis = 1;
    for (i, &v) in z.iter().enumerate() {
        let l = FSQ_LEVELS[i];
        let c = 1.0 + 1.0 / (l - 1) as f32;
        let v = ((v / c).tanh() * c).clamp(-1.0, 1.0);
        let d = (((l - 1) as f32 * (v + 1.0) / 2.0) + 0.5).floor() as u32;
        code += d.min(l - 1) * basis;
        basis *= l;
    }
    code
}

/// `AceStepAudioTokenizer` (cover): 25 Hz latents to 5 Hz codes. Each
/// window of five frames is projected (64 -> 2048, then the pooler's
/// `embed_tokens`), led by the learned special token through two
/// bidirectional layers within the window and a norm; the special token's
/// row is the window's vector, quantized ([`fsq_code`]).
pub struct AudioTokenizer {
    proj: Lin,
    embed: Lin,
    /// `special_token` `[HIDDEN]`.
    special: Vec<f32>,
    layers: Vec<Layer>,
    norm: WeightHandle,
    /// `quantizer.project_in` `[6, HIDDEN]` and bias (host: six outputs).
    project_w: Vec<f32>,
    project_b: Vec<f32>,
}

impl AudioTokenizer {
    pub async fn new<S: WeightSource>(res: &WeightResidency<S>) -> Result<Self, AceError> {
        let src = res.source();
        let t = async |n: &str| tensor_f32(src, n).await.map_err(err);
        let pooler = "dit.tokenizer.attention_pooler";
        Ok(Self {
            proj: Lin::new(res, "dit.tokenizer.audio_acoustic_proj", true).map_err(err)?,
            embed: Lin::new(res, &format!("{pooler}.embed_tokens"), true).map_err(err)?,
            special: t(&format!("{pooler}.special_token")).await?,
            layers: (0..POOLER_LAYERS)
                .map(|i| Layer::new(res, pooler, i, Kind::Encoder, Dims::ENCODER))
                .collect::<Result<_, _>>()
                .map_err(err)?,
            norm: norm(res, &format!("{pooler}.norm")).map_err(err)?,
            project_w: t("dit.tokenizer.quantizer.project_in.weight").await?,
            project_b: t("dit.tokenizer.quantizer.project_in.bias").await?,
        })
    }

    /// The codes of `latents` (`[frames, LATENT_DIM]`, `frames` a multiple
    /// of [`POOL_WINDOW`]): one per window.
    pub async fn codes<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        bp: &BlockPipelines,
        latents: &[f32],
    ) -> Result<Zeroizing<Vec<u32>>, AceError> {
        let frames = latents.len() / LATENT_DIM;
        assert_eq!(frames % POOL_WINDOW, 0, "whole windows");
        let t = (frames / POOL_WINDOW) as u32;
        let n = frames as u32;
        let h = HIDDEN;
        // Both projections in one submit.
        let embedded = {
            let xin = upload(backend, ws, bp, latents)?;
            let out = ws.alloc(bp.act_bytes(n * DIM)).map_err(err)?;
            let mut handles = lin_handles(&self.proj);
            handles.extend(lin_handles(&self.embed));
            let mut pins = Vec::new();
            let w = acquire(res, backend, &handles, &mut pins)
                .await
                .map_err(err)?;
            let (wp, we) = w.split_at(lin_handles(&self.proj).len());
            let sc = ws.batch();
            let x = ActBuf::dense(sc.import_copy(xin.as_buf_ref()));
            let y =
                linear(&sc, bp, x, lin_bufs(&sc, wp), n, DIM, LATENT_DIM as u32).map_err(err)?;
            let y = linear(&sc, bp, y, lin_bufs(&sc, we), n, DIM, DIM).map_err(err)?;
            copy_out(&sc, y, &out, bp.act_bytes(n * DIM))?;
            sc.submit_void().await.map_err(err)?;
            Zeroizing::new(read(backend, bp, &out, (n * DIM) as usize).await?)
        };
        // Each window led by the special token.
        let win = POOL_WINDOW + 1;
        let rows = t * win as u32;
        let mut x = Zeroizing::new(Vec::with_capacity(rows as usize * h));
        for w in embedded.chunks_exact(POOL_WINDOW * h) {
            x.extend_from_slice(&self.special);
            x.extend_from_slice(w);
        }
        let seq_bytes = bp.act_bytes(rows * DIM);
        let seq = upload(backend, ws, bp, &x)?;
        let freqs = upload(backend, ws, bp, &rope_table_seqs(rows as usize, win))?;
        for layer in &self.layers {
            let mut pins = Vec::new();
            let w = acquire(res, backend, &layer.handles(), &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let x0 = ActBuf::dense(sc.import_copy(seq.as_buf_ref()));
            let fr = sc.import_copy(freqs.as_buf_ref());
            let y = layer
                .forward(&sc, bp, &w, x0, rows, t, fr, None, None)
                .map_err(err)?;
            copy_out(&sc, y, &seq, seq_bytes)?;
            sc.submit_void().await.map_err(err)?;
        }
        let normed = {
            let mut pins = Vec::new();
            let w = acquire(res, backend, &[self.norm], &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let x0 = ActBuf::dense(sc.import_copy(seq.as_buf_ref()));
            let y = rmsnorm(&sc, bp, x0, sc.import_copy(w[0]), rows, DIM).map_err(err)?;
            copy_out(&sc, y, &seq, seq_bytes)?;
            sc.submit_void().await.map_err(err)?;
            Zeroizing::new(read(backend, bp, &seq, (rows * DIM) as usize).await?)
        };
        Ok(Zeroizing::new(
            normed
                .chunks_exact(win * h)
                .map(|w| {
                    let v = &w[..h];
                    let z: [f32; 6] = std::array::from_fn(|o| {
                        let row = &self.project_w[o * h..(o + 1) * h];
                        self.project_b[o] + row.iter().zip(v).map(|(a, b)| a * b).sum::<f32>()
                    });
                    fsq_code(&z)
                })
                .collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsq_code_inverts_the_levels() {
        // The code values themselves (inside the soft clamp's reach) come
        // back as their code.
        for code in [0, 1, 7 + 8 * 3, 12_345, CODES - 1] {
            let v = fsq_values(code);
            // Undo the soft clamp so the bound sees the level exactly.
            let z: [f32; 6] = std::array::from_fn(|i| {
                let l = FSQ_LEVELS[i];
                let c = 1.0 + 1.0 / (l - 1) as f32;
                (v[i] / c).atanh() * c
            });
            assert_eq!(fsq_code(&z), code);
        }
    }

    #[test]
    fn codes_decode_to_symmetric_levels() {
        assert_eq!(FSQ_LEVELS.iter().product::<u32>(), CODES);
        assert_eq!(fsq_values(0), [-1.0; 6]);
        assert_eq!(fsq_values(CODES - 1), [1.0; 6]);
        // 7 + 8 * 3: first digit 7 (of 8), second 3 (of 8).
        let v = fsq_values(7 + 8 * 3);
        assert_eq!(v[0], 1.0);
        assert!((v[1] - (3.0 * 2.0 / 7.0 - 1.0)).abs() < 1e-6);
        assert_eq!(v[2..], [-1.0; 4]);
    }
}
