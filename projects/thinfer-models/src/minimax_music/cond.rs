//! The condition encoder (`MiniMaxMusic3ConditionEncoder`): each frame's
//! eight hidden states (the global one and seven depth ones) mixed by learned
//! softmax weights and a scale, a k=3 conv to 2048, then nearest resampling
//! from 25 frames per second to the latent's ~86.13 (`frames * 44100 / 24000 *
//! 960 / 512`, truncated).
//!
//! The mix and the resample run on the host (they are tiny); the conv runs
//! f32 on the BigVGAN conv kernels.

use thinfer_core::backend::{Backend, WgpuBackend, WgpuError};
use thinfer_core::ops::ActDtype;
use thinfer_core::residency::{ResidencyError, WeightHandle, WeightResidency};
use thinfer_core::weight::{WeightId, WeightSource};
use thinfer_core::workspace::Workspace;

use super::CODEBOOKS;
use super::ar::LM;
use super::dit::COND;
use crate::common::bigvgan::{BigVganPipelines, Cl, conv1d, persist_cl};
use crate::common::loader::{LoadError, register_keep_f32};
use crate::common::seq::act_upload_bytes;
use crate::llm::dense::tensor_f32;

const HIDDEN: usize = LM.hidden as usize;

/// Latent frames for `frames` language-model frames.
pub fn latent_frames(frames: usize) -> usize {
    // 44100 / 24000 * 960 / 512 = 3.4453125 exactly (a dyadic fraction).
    ((frames as f64 * 3.445_312_5) as usize).max(1)
}

/// `F.interpolate(mode="nearest")`'s source index for output `i`: PyTorch
/// computes `floor(i * (in / out))` in f32, and f64 rounds differently where
/// the product lands on an integer (60 -> 206 frames, i = 103: f32 30, f64 29).
fn nearest_source(i: usize, input: usize, output: usize) -> usize {
    ((i as f32 * (input as f32 / output as f32)) as usize).min(input - 1)
}

#[derive(Debug)]
pub enum CondError<SE: core::fmt::Debug> {
    Wgpu(WgpuError),
    Load(LoadError),
    Residency(ResidencyError<SE, WgpuError>),
    Read(String),
}

impl<SE: core::fmt::Debug> From<WgpuError> for CondError<SE> {
    fn from(e: WgpuError) -> Self {
        Self::Wgpu(e)
    }
}
impl<SE: core::fmt::Debug> From<LoadError> for CondError<SE> {
    fn from(e: LoadError) -> Self {
        Self::Load(e)
    }
}
impl<SE: core::fmt::Debug> From<ResidencyError<SE, WgpuError>> for CondError<SE> {
    fn from(e: ResidencyError<SE, WgpuError>) -> Self {
        Self::Residency(e)
    }
}

pub struct ConditionEncoder {
    /// Softmaxed layer weights, times the layer scale.
    mix: [f32; CODEBOOKS],
    weight: WeightHandle,
    bias: WeightHandle,
}

impl ConditionEncoder {
    pub async fn new<S: WeightSource>(
        res: &WeightResidency<S>,
    ) -> Result<Self, CondError<S::Error>> {
        let read = async |n: &str| {
            tensor_f32(res.source(), n)
                .await
                .map_err(|e| CondError::Read(format!("{e:?}")))
        };
        let logits = read("cond.layer_weight_logits").await?;
        let scale = read("cond.layer_scale").await?[0];
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f64> = logits.iter().map(|&l| ((l - max) as f64).exp()).collect();
        let sum: f64 = exp.iter().sum();
        let mix = std::array::from_fn(|i| (exp[i] / sum) as f32 * scale);
        Ok(Self {
            mix,
            weight: register_keep_f32(res, &WeightId("cond.proj.weight".into()))?,
            bias: register_keep_f32(res, &WeightId("cond.proj.bias".into()))?,
        })
    }

    /// Frame hiddens (`[frames, 8 * 4096]`) to latent-aligned rows
    /// (`[latent_frames(frames), 2048]`).
    pub async fn encode<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        pl: &BigVganPipelines,
        hiddens: &[f32],
    ) -> Result<Vec<f32>, CondError<S::Error>> {
        let per = CODEBOOKS * HIDDEN;
        let frames = hiddens.len() / per;
        // Mixed, channel-major `[4096, frames]` for the conv.
        let mut x = vec![0f32; HIDDEN * frames];
        for f in 0..frames {
            let row = &hiddens[f * per..(f + 1) * per];
            for (k, &w) in self.mix.iter().enumerate() {
                for (c, &v) in row[k * HIDDEN..(k + 1) * HIDDEN].iter().enumerate() {
                    x[c * frames + f] += w * v;
                }
            }
        }
        let input = ws.alloc((x.len() * 4) as u64)?;
        backend.write_buffer(input.id(), 0, &act_upload_bytes(ActDtype::F32, &x))?;
        let w = res.acquire(self.weight, backend).await?;
        let b = res.acquire(self.bias, backend).await?;
        let y = {
            let scope = ws.batch();
            let x = Cl {
                buf: scope.import_copy(input.as_buf_ref()),
                c: HIDDEN as u32,
                l: frames as u32,
            };
            let y = conv1d(&scope, pl, x, w.buf(), b.buf(), COND, 3, 1, 1, 1, 1)?;
            let p = persist_cl(&scope, ws, y)?;
            scope.submit_void().await?;
            p.read(backend).await?
        };
        let out_len = latent_frames(frames);
        let c = COND as usize;
        let mut rows = vec![0f32; out_len * c];
        for i in 0..out_len {
            let src = nearest_source(i, frames, out_len);
            for ch in 0..c {
                rows[i * c + ch] = y[ch * frames + src];
            }
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latent_frames_match_the_reference_formula() {
        for f in [1usize, 10, 100, 200, 9000] {
            let r = (f as f64 * 44100.0 / 24000.0 * 960.0 / 512.0) as usize;
            assert_eq!(latent_frames(f), r.max(1));
        }
        assert_eq!(latent_frames(10), 34);
    }

    #[test]
    fn nearest_source_rounds_like_torch_f32() {
        assert_eq!(nearest_source(103, 60, 206), 30);
        assert_eq!(nearest_source(205, 60, 206), 59);
        assert_eq!(nearest_source(0, 60, 206), 0);
    }
}
