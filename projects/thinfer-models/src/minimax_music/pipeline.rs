//! A whole song: the autoregressive stage, then the flow-matching stage over
//! overlapping windows, then the Flow-VAE decode (`MiniMaxMusic3*Step`s).
//!
//! Windows (`before_denoise.py`, `denoise.py`, `decoders.py`): 200 frames
//! with a 100-frame hop (one window up to 200 frames). Each window after the
//! first takes the previous window's trailing latents as an overlap prompt:
//! its condition over the overlap is the previous window's, the overlap is
//! blended toward the previous latents at every step and restored after, and
//! the decoded waveforms are cropped so the windows tile the song. A window's
//! cropped audio is final once it is decoded, so [`MusicSink::audio`] gets it
//! window by window (the song can be played while the rest renders).

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::task::{Poll, Waker};

use thinfer_core::backend::WgpuBackend;
use thinfer_core::quant::QuantKind;
use thinfer_core::residency::WeightResidency;
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::Workspace;

use super::ar::{Ar, ArSpec, ArWeights, FRAME_HIDDEN, FrameSink};
use super::cond::ConditionEncoder;
use super::dit::{COND, Dit, DitPipelines, LATENT};
use super::vocoder::Vocoder;
use super::{FRAME_RATE, LATENT_HOP, MAX_FRAMES};
use crate::common::bigvgan::BigVganPipelines;
use crate::llm::kernels::LlmPipelines;
use crate::wan::pipeline::gaussian_noise;
use zeroize::Zeroizing;

/// Frames per flow-matching window, and the hop between windows.
const WINDOW: usize = 200;
const HOP: usize = 100;
/// Latent frames a window hands the next as its overlap prompt.
const OVERLAP: usize = 172;
/// Decoded latent frames dropped where windows meet: the left of every
/// window but the first, the right of every window but the last.
const CROP_LEFT: usize = 86;
const CROP_RIGHT: usize = 344 - 86;

#[derive(Debug)]
pub enum MusicError {
    Load(String),
    Generate(String),
    Cancelled,
}

/// One song's settings.
pub struct MusicParams<'a> {
    /// The conditional and unconditional prompt rows (see [`super::prompt`]).
    pub text_ids: [&'a [u32]; 2],
    /// The longest the song may run (the model may end it sooner).
    pub seconds: f32,
    pub seed: u64,
    /// Flow-matching steps and guidance per window.
    pub steps: u32,
    pub guidance: f32,
}

/// Where a song goes as it is made.
pub trait MusicSink {
    /// A language-model frame was written (`frames` so far, at most `max`).
    /// `false` cancels.
    fn frame(&mut self, frames: usize, max: usize) -> bool;
    /// Window `window` of `windows` finished a flow-matching step.
    fn step(&mut self, window: usize, windows: usize, step: u32, steps: u32) -> bool;
    /// The next span of the song, final (`[left, right]` at 44.1 kHz).
    fn audio(&mut self, samples: [&[f32]; 2]) -> bool;
}

/// The loaded model: kernels and every weight registered.
pub struct MusicModel<S: WeightSource> {
    backend: Arc<WgpuBackend>,
    residency: WeightResidency<S>,
    llm: LlmPipelines,
    dit_pipelines: DitPipelines,
    conv: BigVganPipelines,
    ar: ArWeights,
    dit: Dit,
    cond: ConditionEncoder,
    vocoder: Vocoder,
}

fn err(m: impl core::fmt::Debug) -> MusicError {
    MusicError::Load(format!("{m:?}"))
}

/// Language-model frames shared between the generation (producer) and the
/// flow-matching windows (consumer) on one executor. Job data: wiped on drop.
#[derive(Default)]
struct Frames {
    hiddens: RefCell<Zeroizing<Vec<f32>>>,
    /// `None` while generating, then whether it succeeded.
    ended: Cell<Option<bool>>,
    waker: RefCell<Option<Waker>>,
}

impl Frames {
    fn count(&self) -> usize {
        self.hiddens.borrow().len() / FRAME_HIDDEN
    }

    fn push(&self, hidden: &[f32]) {
        self.hiddens.borrow_mut().extend_from_slice(hidden);
        self.wake();
    }

    fn finish(&self, ok: bool) {
        self.ended.set(Some(ok));
        self.wake();
    }

    fn wake(&self) {
        if let Some(w) = self.waker.borrow_mut().take() {
            w.wake();
        }
    }

    /// Frames `start..end`'s hiddens, copied out (no borrow outlives an
    /// await).
    fn span(&self, start: usize, end: usize) -> Zeroizing<Vec<f32>> {
        Zeroizing::new(self.hiddens.borrow()[start * FRAME_HIDDEN..end * FRAME_HIDDEN].to_vec())
    }

    /// Once more than `n` frames exist or generation ended: the frame count
    /// and how it ended (`None`: still going).
    async fn more_than(&self, n: usize) -> (usize, Option<bool>) {
        futures::future::poll_fn(|cx| {
            let (c, ended) = (self.count(), self.ended.get());
            if c > n || ended.is_some() {
                Poll::Ready((c, ended))
            } else {
                *self.waker.borrow_mut() = Some(cx.waker().clone());
                Poll::Pending
            }
        })
        .await
    }
}

/// Frames a request may write.
pub fn max_frames(seconds: f32) -> usize {
    ((seconds as f64 * FRAME_RATE) as usize).clamp(1, MAX_FRAMES)
}

impl<S: WeightSource> MusicModel<S> {
    pub async fn load(
        backend: Arc<WgpuBackend>,
        residency: WeightResidency<S>,
    ) -> Result<Self, MusicError> {
        let llm = LlmPipelines::compile(&backend).await.map_err(err)?;
        let dit_pipelines = DitPipelines::compile(&backend, QuantKind::Q8_0)
            .await
            .map_err(err)?;
        let conv = BigVganPipelines::compile_with(
            &backend,
            "music.conv",
            thinfer_core::ops::WeightDtype::F32,
        )
        .await
        .map_err(err)?;
        let ar = ArWeights::load(&backend, &residency).await.map_err(err)?;
        let dit = Dit::new(&residency).await.map_err(err)?;
        let cond = ConditionEncoder::new(&residency).await.map_err(err)?;
        let vocoder = Vocoder::new(&residency).await.map_err(err)?;
        Ok(Self {
            backend,
            residency,
            llm,
            dit_pipelines,
            conv,
            ar,
            dit,
            cond,
            vocoder,
        })
    }

    pub fn residency(&self) -> &WeightResidency<S> {
        &self.residency
    }

    /// Generate a song; returns `[left, right]` (also streamed to `sink`).
    ///
    /// The language model runs first, then the flow-matching windows, each
    /// stage with the whole VRAM budget: run together on a budget that does
    /// not hold both working sets, the windows re-read their weights every
    /// step (measured: 3x slower on 5 GB).
    pub async fn generate(
        &self,
        p: &MusicParams<'_>,
        sink: &mut dyn MusicSink,
    ) -> Result<[Vec<f32>; 2], MusicError> {
        let ws = Workspace::new(self.backend.clone(), Arc::clone(self.residency.arbiter()));
        let max = max_frames(p.seconds);
        let sink = RefCell::new(sink);
        let frames = Frames::default();

        // Autoregressive stage: every frame's hidden, as it is made.
        struct Producer<'a, 'b> {
            frames: &'a Frames,
            sink: &'a RefCell<&'b mut dyn MusicSink>,
            max: usize,
        }
        impl FrameSink for Producer<'_, '_> {
            fn frame(&mut self, _index: usize, hidden: &[f32]) -> bool {
                self.frames.push(hidden);
                self.sink.borrow_mut().frame(self.frames.count(), self.max)
            }
        }
        let ar = Ar {
            w: &self.ar,
            residency: &self.residency,
            backend: &self.backend,
            p: &self.llm,
            ws: &ws,
        };
        let spec = ArSpec {
            text_ids: p.text_ids,
            max_frames: max,
            seed: p.seed,
            force: None,
            tap_head: 0,
            host_depth: false,
        };
        let produce = async {
            let mut producer = Producer {
                frames: &frames,
                sink: &sink,
                max,
            };
            let out = ar.generate(&spec, &mut producer).await;
            frames.finish(out.is_ok());
            out
        };
        let made = produce.await;
        // Phase boundary: the language model's weights and host-tier copies
        // go, so the flow-matching weights stay resident across steps.
        self.residency.evict_all_and_free(&*self.backend);
        made.map_err(|e| match e {
            crate::llm::decoder::LlmError::Weights(m) if m == "cancelled" => MusicError::Cancelled,
            e => MusicError::Generate(format!("{e:?}")),
        })?;
        let song = self.windows(&ws, p, max, &frames, &sink).await;
        // Dropping the residency does not free its device buffers: the
        // song's weights go now, whatever the outcome.
        self.residency.evict_all_and_free(&*self.backend);
        song
    }

    /// The flow-matching windows over `frames` as they arrive: window `k`
    /// covers frames `k * HOP..k * HOP + WINDOW`, the last up to the end.
    async fn windows(
        &self,
        ws: &Workspace<WgpuBackend>,
        p: &MusicParams<'_>,
        max: usize,
        frames: &Frames,
        sink: &RefCell<&mut dyn MusicSink>,
    ) -> Result<[Vec<f32>; 2], MusicError> {
        let fail = |e: &dyn core::fmt::Debug| MusicError::Generate(format!("{e:?}"));
        let count = |n: usize| {
            if n <= WINDOW {
                1
            } else {
                (n - HOP).div_ceil(HOP)
            }
        };
        let lat = LATENT as usize;
        let c = COND as usize;
        let mut prev: Option<(Vec<f32>, Vec<f32>, usize)> = None; // (latents [128, o], cond [o, 2048], o)
        let mut song = [Vec::new(), Vec::new()];
        for k in 0.. {
            let start = k * HOP;
            // Wait for more than this window's frames (then it is not the
            // last), or the end of generation.
            let (n, ended) = frames.more_than(start + WINDOW).await;
            let total = match ended {
                Some(false) => return Err(MusicError::Generate("generation stopped".into())),
                Some(true) if n == 0 => {
                    return Err(MusicError::Generate(
                        "the model ended the song before its first frame".into(),
                    ));
                }
                Some(true) => Some(count(n)),
                None => None,
            };
            if total.is_some_and(|t| k >= t) {
                break;
            }
            let windows = total.unwrap_or(count(max));
            let last = total == Some(k + 1);
            let end = (start + WINDOW).min(n);
            let hiddens = frames.span(start, end);
            let mut cond = self
                .cond
                .encode(&self.backend, &self.residency, ws, &self.conv, &hiddens)
                .await
                .map_err(|e| fail(&e))?;
            let t = cond.len() / c;
            let overlap = prev.as_ref().map_or(0, |(_, _, o)| (*o).min(t));
            if let Some((_, pc, _)) = &prev {
                cond[..overlap * c].copy_from_slice(&pc[..overlap * c]);
            }
            let noise = gaussian_noise(lat * t, p.seed.wrapping_add(k as u64 + 1));
            let mut latents = noise.clone();
            for step in 0..p.steps {
                // `sigmas = linspace(1, 1/steps, steps)`, inverted: time runs
                // 0 (noise) .. 1 (data) in steps of 1/steps.
                let time = step as f32 / p.steps as f32;
                if let Some((pl, _, o)) = &prev {
                    for ch in 0..lat {
                        for i in 0..overlap {
                            latents[ch * t + i] = (1.0 - (1.0 - 1e-6) * time) * noise[ch * t + i]
                                + time * pl[ch * o + i];
                        }
                    }
                }
                let x = dit_rows(&latents, &cond, t);
                let v = self
                    .dit
                    .forward(
                        &self.backend,
                        &self.residency,
                        ws,
                        &self.dit_pipelines,
                        &x,
                        time,
                        2,
                        t as u32,
                    )
                    .await
                    .map_err(|e| fail(&e))?;
                let dt = 1.0 / p.steps as f32;
                for ch in 0..lat {
                    for i in 0..t {
                        let (vc, vu) = (v[i * lat + ch], v[(t + i) * lat + ch]);
                        latents[ch * t + i] += dt * (vu + (vc - vu) * p.guidance);
                    }
                }
                if !sink.borrow_mut().step(k, windows, step + 1, p.steps) {
                    return Err(MusicError::Cancelled);
                }
            }
            if let Some((pl, _, o)) = &prev {
                for ch in 0..lat {
                    latents[ch * t..ch * t + overlap]
                        .copy_from_slice(&pl[ch * o..ch * o + overlap]);
                }
            }
            // The next window's overlap prompt.
            let o0 = t.saturating_sub(2 * OVERLAP);
            let o1 = t.saturating_sub(OVERLAP).max(o0);
            let o = o1 - o0;
            let tail: Vec<f32> = (0..lat)
                .flat_map(|ch| latents[ch * t + o0..ch * t + o1].iter().copied())
                .collect();
            prev = Some((tail, cond[o0 * c..o1 * c].to_vec(), o));

            // Decode and keep this window's span.
            let [l, r] = self
                .vocoder
                .decode(&self.backend, &self.residency, ws, &self.conv, &latents)
                .await
                .map_err(|e| fail(&e))?;
            let left = if k == 0 { 0 } else { CROP_LEFT * LATENT_HOP };
            let right = if last { 0 } else { CROP_RIGHT * LATENT_HOP };
            let keep = left..l.len() - right.min(l.len() - left);
            let span = [&l[keep.clone()], &r[keep.clone()]]
                .map(|s| s.iter().map(|v| v.clamp(-1.0, 1.0)).collect::<Vec<_>>());
            if !sink.borrow_mut().audio([&span[0], &span[1]]) {
                return Err(MusicError::Cancelled);
            }
            song[0].extend_from_slice(&span[0]);
            song[1].extend_from_slice(&span[1]);
        }
        Ok(song)
    }
}

/// DiT input rows for the CFG pair: `[latent | zeros | condition]` per latent
/// frame, the unconditional batch with a zero condition.
fn dit_rows(latents: &[f32], cond: &[f32], t: usize) -> Vec<f32> {
    let (lat, c) = (LATENT as usize, COND as usize);
    let w = 2 * lat + c;
    let mut x = vec![0f32; 2 * t * w];
    for q in 0..2 {
        for i in 0..t {
            let row = &mut x[(q * t + i) * w..(q * t + i + 1) * w];
            for ch in 0..lat {
                row[ch] = latents[ch * t + i];
            }
            if q == 0 {
                row[2 * lat..].copy_from_slice(&cond[i * c..(i + 1) * c]);
            }
        }
    }
    x
}
