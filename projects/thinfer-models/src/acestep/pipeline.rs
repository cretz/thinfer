//! A whole song (`generate_audio`, text-to-music): the caption and lyrics
//! encoded, the condition packed with a timbre (a reference's latents, or
//! silence), then the DiT's flow-matching steps from noise with the
//! differential wavelet correction (DCW, on for turbo), then the VAE.
//!
//! Steps follow `t_i = 1 - i / n` (shifted by `shift t / (1 + (shift - 1)
//! t)`), Euler from `t_i` to `t_{i+1}`; the last step jumps to the clean
//! estimate `x - v t`. The context every step reads is the silence latent
//! beside an all-ones chunk mask (generate everywhere).

use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::ops::WeightDtype;
use thinfer_core::residency::WeightResidency;
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::Workspace;
use zeroize::Zeroizing;

use super::POOL_WINDOW;
use super::codes::{AudioTokenizer, Detokenizer};
use super::cond::ConditionEncoder;
use super::dit::{CONTEXT, Dit};
use super::layer::block_cfgs;
use super::lm::{CODE_ROWS, CodesRule, Planner, Sampling, TokenRule, VOCAB, token};
use super::text::TextEncoder;
use super::vae::{Tiling, Vae};
use super::{AceError, LATENT_DIM, LATENT_HOP, SAMPLE_RATE, SILENCE_FRAMES, TIMBRE_FRAMES, err};
use crate::common::bigvgan::BigVganPipelines;
use crate::common::block::BlockPipelines;
use crate::llm::kernels::LlmPipelines;
use crate::wan::pipeline::gaussian_noise;

/// DCW's low-band (`t`-weighted) and high-band (`1 - t`-weighted) scalers.
const DCW_LOW: f32 = 0.05;
const DCW_HIGH: f32 = 0.02;
/// The shortest latent the reference builds (`max(128, frames)`).
const MIN_FRAMES: usize = 128;
/// The most tokens the planner's `<think>` pass may write.
const PLAN_TOKENS: usize = 1024;

/// One song's settings.
pub struct SongParams<'a> {
    /// Token ids of [`super::prompt::caption_prompt`].
    pub caption_ids: &'a [u32],
    /// Token ids of [`super::prompt::lyrics_prompt`].
    pub lyric_ids: &'a [u32],
    pub seconds: f32,
    pub seed: u64,
    pub steps: u32,
    /// Timestep shift (1 = the turbo default).
    pub shift: f32,
    /// A reference's latents (`[frames, LATENT_DIM]`) for the timbre; `None`
    /// reads silence.
    pub timbre: Option<&'a [f32]>,
    /// Initial noise override `[frames, LATENT_DIM]` (parity).
    pub noise: Option<&'a [f32]>,
    /// The planner's audio codes (0..64000, 5 Hz): their latents are the
    /// context instead of silence (the caption prompt then takes
    /// [`super::prompt::COVER_INSTRUCTION`]).
    pub codes: Option<&'a [u32]>,
    /// Regenerate one span of a song and keep the rest (or extend it).
    pub repaint: Option<Repaint<'a>>,
    pub tiling: Tiling,
}

/// A repaint (`task_type="repaint"`): the source's latents are the context
/// with silence over `span`; the first steps put the source back outside the
/// span (noised to the step's time), the latents cross-fade into the source
/// at the span's edges, and after decoding the source's own waveform
/// replaces everything outside the span (a short cross-fade at its edges).
/// A span past the source's end extends the song.
pub struct Repaint<'a> {
    /// The source's latents `[source frames, LATENT_DIM]`.
    pub latents: &'a [f32],
    /// The source's waveform `[left, right]` at 48 kHz.
    pub audio: [&'a [f32]; 2],
    /// Latent frames to regenerate.
    pub span: std::ops::Range<usize>,
    /// The share of the steps that put the source back.
    pub injection: f32,
    /// Latent frames of cross-fade at each edge of the span.
    pub crossfade: usize,
    /// Seconds of waveform cross-fade at each edge of the span.
    pub wav_crossfade: f32,
}

/// The reference's "balanced" repaint at strength 0.5 (its default):
/// `_resolve_repaint_config` gives injection `1 - s`, `round(25 (1 - s))`
/// latent frames (Python rounds 12.5 to 12) and `0.05 (1 - s)` seconds.
pub const REPAINT_INJECTION: f32 = 0.5;
pub const REPAINT_CROSSFADE: usize = 12;
pub const REPAINT_WAV_CROSSFADE: f32 = 0.025;

/// Where a song's progress goes; `false` cancels.
pub trait SongSink {
    fn step(&mut self, step: u32, steps: u32) -> bool;
    fn decode(&mut self, window: usize, windows: usize) -> bool;
}

/// What a song came to: the final latents and the waveform.
pub struct Song {
    pub latents: Zeroizing<Vec<f32>>,
    /// `[left, right]` at 48 kHz.
    pub audio: [Zeroizing<Vec<f32>>; 2],
}

pub struct AceModel<S: WeightSource> {
    backend: Arc<WgpuBackend>,
    residency: WeightResidency<S>,
    llm: LlmPipelines,
    block: BlockPipelines,
    conv: BigVganPipelines,
    text: TextEncoder,
    cond: ConditionEncoder,
    dit: Dit,
    vae: Vae,
    detokenizer: Detokenizer,
    tokenizer: AudioTokenizer,
    /// The planning LM, when its file is in the source.
    planner: Option<Planner>,
    /// `silence_latent` `[SILENCE_FRAMES, LATENT_DIM]`.
    silence: Vec<f32>,
}

impl<S: WeightSource> AceModel<S> {
    /// `silence`: [`silence_from_pt`] of the checkpoint's `silence_latent.pt`.
    /// `planner`: load the planning LM (its file composed into the source).
    pub async fn load(
        backend: Arc<WgpuBackend>,
        residency: WeightResidency<S>,
        silence: Vec<f32>,
        planner: bool,
    ) -> Result<Self, AceError> {
        let t0 = std::time::Instant::now();
        let block = BlockPipelines::compile(&backend, &block_cfgs())
            .await
            .map_err(err)?;
        if block.sdpa_sg_win.is_none() {
            return Err(AceError::Load(
                "ACE-Step needs the windowed f16 attention (subgroups and shader f16)".into(),
            ));
        }
        let llm = LlmPipelines::compile(&backend).await.map_err(err)?;
        let conv = BigVganPipelines::compile_with(&backend, "acestep.vae", WeightDtype::F32)
            .await
            .map_err(err)?;
        let pipelines_s = t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        let text = TextEncoder::load(&backend, &residency).await.map_err(err)?;
        let cond = ConditionEncoder::new(&residency)?;
        let dit = Dit::new(&residency).await?;
        let vae = Vae::new(&residency).await?;
        let detokenizer = Detokenizer::new(&residency).await?;
        let tokenizer = AudioTokenizer::new(&residency).await?;
        let weights_s = t0.elapsed().as_secs_f64();
        let t0 = std::time::Instant::now();
        let planner = match planner {
            true => Some(Planner::load(&backend, &residency).await?),
            false => None,
        };
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            pipelines_s, weights_s, planner_s = t0.elapsed().as_secs_f64(),
            "ACE-Step loaded",
        );
        Ok(Self {
            backend,
            residency,
            llm,
            block,
            conv,
            text,
            cond,
            dit,
            vae,
            detokenizer,
            tokenizer,
            planner,
            silence,
        })
    }

    fn planner(&self) -> Result<&Planner, AceError> {
        self.planner
            .as_ref()
            .ok_or_else(|| AceError::Load("the planning LM was not loaded".into()))
    }

    /// The planner's first pass over [`super::prompt::plan_prompt`]'s ids:
    /// its `<think>` block under `rule` (no guidance, the whole
    /// vocabulary). `on_token` sees each token.
    pub async fn plan(
        &self,
        ids: &[u32],
        rule: &mut dyn TokenRule,
        seed: u64,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Zeroizing<Vec<u32>>, AceError> {
        let planner = self.planner()?;
        self.residency.evict_all_and_free(&*self.backend);
        let out = {
            let ws = self.workspace();
            let s = Sampling {
                cfg: 1.0,
                ..Sampling::reference(seed)
            };
            planner
                .generate(
                    &self.backend,
                    &self.residency,
                    &self.llm,
                    &ws,
                    ids,
                    None,
                    0..VOCAB,
                    PLAN_TOKENS,
                    rule,
                    &s,
                    on_token,
                )
                .await?
        };
        self.residency.evict_all_and_free(&*self.backend);
        Ok(out)
    }

    /// The planner's second pass: `codes` audio codes (0..64000) after
    /// [`super::prompt::codes_prompt`]'s ids, guided against
    /// [`super::prompt::codes_uncond`]'s. `on_code(n)` after each.
    pub async fn codes(
        &self,
        cond: &[u32],
        uncond: &[u32],
        codes: usize,
        seed: u64,
        on_code: &mut dyn FnMut(usize) -> bool,
    ) -> Result<Zeroizing<Vec<u32>>, AceError> {
        let planner = self.planner()?;
        self.residency.evict_all_and_free(&*self.backend);
        let toks = {
            let ws = self.workspace();
            let mut rule = CodesRule::new(codes);
            let mut n = 0;
            planner
                .generate(
                    &self.backend,
                    &self.residency,
                    &self.llm,
                    &ws,
                    cond,
                    Some(uncond),
                    CODE_ROWS,
                    codes + 1,
                    &mut rule,
                    &Sampling::reference(seed.wrapping_add(1)),
                    &mut |t| {
                        if t == token::IM_END {
                            return true;
                        }
                        n += 1;
                        on_code(n)
                    },
                )
                .await?
        };
        self.residency.evict_all_and_free(&*self.backend);
        Ok(Zeroizing::new(
            toks.iter()
                .filter(|&&t| t >= token::AUDIO_CODE_0)
                .map(|&t| t - token::AUDIO_CODE_0)
                .collect(),
        ))
    }

    pub fn residency(&self) -> &WeightResidency<S> {
        &self.residency
    }

    /// Planar stereo `[left | right]` through the VAE encoder (posterior
    /// sample), `[frames, LATENT_DIM]`: a reference's clip
    /// ([`super::reference::segments`]) for the timbre, or a source song.
    pub async fn encode_audio(
        &self,
        planar: &[f32],
        seed: u64,
    ) -> Result<Zeroizing<Vec<f32>>, AceError> {
        self.residency.evict_all_and_free(&*self.backend);
        let out = {
            let ws = self.workspace();
            self.vae
                .encode(
                    &self.backend,
                    &self.residency,
                    &ws,
                    &self.conv,
                    planar,
                    seed,
                )
                .await?
        };
        self.residency.evict_all_and_free(&*self.backend);
        Ok(out)
    }

    /// A source song's codes for a cover (`tokenize`): its latents padded
    /// with the silence latent's first frames to whole windows, one code per
    /// five frames.
    pub async fn tokenize(&self, latents: &[f32]) -> Result<Zeroizing<Vec<u32>>, AceError> {
        let frames = latents.len() / LATENT_DIM;
        let pad = (POOL_WINDOW - frames % POOL_WINDOW) % POOL_WINDOW;
        let mut x = Zeroizing::new(latents.to_vec());
        x.extend_from_slice(&self.silence[..pad * LATENT_DIM]);
        self.residency.evict_all_and_free(&*self.backend);
        let out = {
            let ws = self.workspace();
            self.tokenizer
                .codes(&self.backend, &self.residency, &ws, &self.block, &x)
                .await?
        };
        self.residency.evict_all_and_free(&*self.backend);
        Ok(out)
    }

    fn workspace(&self) -> Workspace<WgpuBackend> {
        Workspace::new(self.backend.clone(), Arc::clone(self.residency.arbiter()))
    }

    /// `frames` rows of the silence latent (tiled past its end).
    fn silence(&self, frames: usize) -> Vec<f32> {
        let avail = self.silence.len() / LATENT_DIM;
        (0..frames)
            .flat_map(|f| {
                let r = f % avail;
                self.silence[r * LATENT_DIM..(r + 1) * LATENT_DIM]
                    .iter()
                    .copied()
            })
            .collect()
    }

    pub async fn generate(
        &self,
        p: &SongParams<'_>,
        sink: &mut dyn SongSink,
    ) -> Result<Song, AceError> {
        let backend = &*self.backend;
        let res = &self.residency;
        let bp = &self.block;
        let samples = (p.seconds * SAMPLE_RATE as f32) as usize;
        let frames = (samples / LATENT_HOP).max(MIN_FRAMES);

        // Each phase starts on a clear device: the accelerator's own memory
        // (outside the residency budget) needs the room the last phase's
        // weights would hold.
        res.evict_all_and_free(backend);
        let (caption, lyrics) = {
            let ws = self.workspace();
            let caption = self
                .text
                .encode(&self.backend, res, &self.llm, &ws, p.caption_ids)
                .await
                .map_err(err)?;
            let lyrics = self.text.embed(res, p.lyric_ids).await.map_err(err)?;
            (caption, lyrics)
        };
        res.evict_all_and_free(backend);
        let silence_timbre;
        let timbre = match p.timbre {
            Some(t) => t,
            None => {
                silence_timbre = self.silence(TIMBRE_FRAMES);
                &silence_timbre
            }
        };
        // Context: the planner's latents (silence past their end), or the
        // silence latent, beside an all-ones chunk mask.
        let mut src = self.silence(frames);
        if let Some(codes) = p.codes {
            let ws = self.workspace();
            let hints = self
                .detokenizer
                .latents(backend, res, &ws, bp, codes)
                .await?;
            let n = hints.len().min(src.len());
            src[..n].copy_from_slice(&hints[..n]);
        }
        // A repaint: the source (silence past its end) with silence over the
        // span.
        let source = p.repaint.as_ref().map(|r| {
            let span = r.span.start.min(frames)..r.span.end.min(frames);
            let n = r.latents.len().min(src.len());
            let mut clean = Zeroizing::new(src.clone());
            clean[..n].copy_from_slice(&r.latents[..n]);
            src.copy_from_slice(&clean);
            src[span.start * LATENT_DIM..span.end * LATENT_DIM].copy_from_slice(
                &self.silence(frames)[span.start * LATENT_DIM..span.end * LATENT_DIM],
            );
            (clean, span)
        });
        let src = Zeroizing::new(src);
        let mut context = Zeroizing::new(Vec::with_capacity(frames * CONTEXT));
        for f in 0..frames {
            context.extend_from_slice(&src[f * LATENT_DIM..(f + 1) * LATENT_DIM]);
            context.extend(std::iter::repeat_n(1.0f32, CONTEXT - LATENT_DIM));
        }
        let mut x = Zeroizing::new(match p.noise {
            Some(n) => n.to_vec(),
            None => gaussian_noise(frames * LATENT_DIM, p.seed),
        });
        assert_eq!(x.len(), frames * LATENT_DIM, "noise rows");
        // The repaint's injection puts the source back with this noise.
        let noise = source.as_ref().map(|_| Zeroizing::new(x.to_vec()));
        {
            let ws = self.workspace();
            let packed = self
                .cond
                .encode(backend, res, &ws, bp, &caption, &lyrics, timbre)
                .await?;
            let cond = self.dit.condition(backend, res, &ws, bp, &packed).await?;
            // Pin what fits of the DiT for the steps (pin-on-first-touch:
            // step 1 uploads as usual, later steps only stream the rest).
            let reserve = res
                .ring_reserved_bytes()
                .saturating_add(res.staging_reserve_bytes())
                .saturating_add(self.dit.workspace_estimate(frames, bp));
            let pin_budget = res.budget().vram_bytes.saturating_sub(reserve);
            // A DiT that fits whole stays resident under plain LRU: a plan
            // only matters when the steps cycle through more than fits
            // (LRU then evicts each layer just before its reuse).
            let priority = self.dit.pin_priority();
            let (pinned, count) = res.set_pin_plan(&priority, pin_budget);
            let fits = count == priority.len();
            if fits {
                res.clear_pin_plan();
            }
            tracing::info!(
                target: thinfer_core::trace::DIAG,
                pinned_mib = pinned >> 20, count, budget_mib = pin_budget >> 20, fits,
                "DiT pin plan",
            );
            let ts = schedule(p.steps, p.shift);
            for (i, &t) in ts.iter().enumerate() {
                let v = Zeroizing::new(
                    self.dit
                        .forward(backend, res, &ws, bp, &cond, &context, &x, t)
                        .await?,
                );
                match ts.get(i + 1) {
                    Some(&next) => {
                        let stepped = Zeroizing::new(
                            x.iter()
                                .zip(v.iter())
                                .map(|(a, b)| a - b * (t - next))
                                .collect::<Vec<f32>>(),
                        );
                        let denoised = Zeroizing::new(
                            x.iter()
                                .zip(v.iter())
                                .map(|(a, b)| a - b * t)
                                .collect::<Vec<f32>>(),
                        );
                        *x = dcw(&stepped, &denoised, t);
                        if let (Some(r), Some((clean, span)), Some(noise)) =
                            (&p.repaint, &source, &noise)
                            && (i as f32) < (r.injection * ts.len() as f32).round()
                        {
                            inject(&mut x, clean, noise, span, next);
                        }
                    }
                    // The clean estimate (DCW of it against itself is a no-op).
                    None => x.iter_mut().zip(v.iter()).for_each(|(a, b)| *a -= b * t),
                }
                if !sink.step(i as u32 + 1, ts.len() as u32) {
                    res.clear_pin_plan();
                    return Err(AceError::Cancelled);
                }
                ws.drain_pool();
            }
        }
        // The VAE phase (and the next request) reclaims what was pinned.
        res.clear_pin_plan();
        res.evict_all_and_free(backend);
        if let (Some(r), Some((clean, span))) = (&p.repaint, &source) {
            blend_edges(&mut x, clean, span, r.crossfade);
        }

        let ws = self.workspace();
        let [l, r] = self
            .vae
            .decode(backend, res, &ws, &self.conv, &x, p.tiling, &mut |w, n| {
                sink.decode(w, n)
            })
            .await?;
        let keep = samples.min(l.len());
        let mut audio = [
            Zeroizing::new(l[..keep].to_vec()),
            Zeroizing::new(r[..keep].to_vec()),
        ];
        if let Some(r) = &p.repaint {
            let start = (r.span.start * LATENT_HOP).min(samples);
            let end = (r.span.end * LATENT_HOP).min(samples);
            let fade = (r.wav_crossfade * SAMPLE_RATE as f32) as usize;
            for (out, src) in audio.iter_mut().zip(r.audio) {
                splice(out, src, start..end, fade);
            }
        }
        normalize_peak(&mut audio);
        res.evict_all_and_free(backend);
        Ok(Song { latents: x, audio })
    }
}

/// The saved song's level (`normalize_audio`, on by default): the peak at
/// -1 dBFS. Silence stays as it is.
pub const PEAK_DB: f32 = -1.0;

pub fn normalize_peak(audio: &mut [Zeroizing<Vec<f32>>; 2]) {
    let peak = audio
        .iter()
        .flat_map(|c| c.iter())
        .fold(0f32, |m, &v| m.max(v.abs()));
    if peak < 1e-6 {
        return;
    }
    let gain = 10f32.powf(PEAK_DB / 20.0) / peak;
    audio
        .iter_mut()
        .for_each(|c| c.iter_mut().for_each(|v| *v *= gain));
}

/// `_repaint_step_injection`: outside `span`, the source noised to `t`.
fn inject(x: &mut [f32], clean: &[f32], noise: &[f32], span: &std::ops::Range<usize>, t: f32) {
    let inside = span.start * LATENT_DIM..span.end * LATENT_DIM;
    for (i, v) in x.iter_mut().enumerate() {
        if !inside.contains(&i) {
            *v = t * noise[i] + (1.0 - t) * clean[i];
        }
    }
}

/// The weight of the generated side at index `i` of `0..n`: 1 inside
/// `span`, 0 away from it, and the reference's ramps over up to `fade` on
/// either side (`linspace(0, 1, l + 2)[1:-1]` before, `linspace(1, 0, l +
/// 2)[1:-1]` after, `l` cut short by either end).
fn edge_weight(i: usize, n: usize, span: &std::ops::Range<usize>, fade: usize) -> f32 {
    if span.contains(&i) {
        return 1.0;
    }
    if i < span.start {
        let from = span.start.saturating_sub(fade);
        let l = span.start - from;
        return match i >= from {
            true => (i - from + 1) as f32 / (l + 1) as f32,
            false => 0.0,
        };
    }
    let to = (span.end + fade).min(n);
    let l = to - span.end;
    match i < to {
        true => (to - i) as f32 / (l + 1) as f32,
        false => 0.0,
    }
}

/// `_repaint_boundary_blend`: the final latents fade into the source over
/// `fade` frames at the span's edges (the source everywhere else).
fn blend_edges(x: &mut [f32], clean: &[f32], span: &std::ops::Range<usize>, fade: usize) {
    let n = x.len() / LATENT_DIM;
    for (f, (row, src)) in x
        .chunks_exact_mut(LATENT_DIM)
        .zip(clean.chunks_exact(LATENT_DIM))
        .enumerate()
    {
        let m = edge_weight(f, n, span, fade);
        row.iter_mut()
            .zip(src)
            .for_each(|(a, b)| *a = m * *a + (1.0 - m) * b);
    }
}

/// `apply_repaint_waveform_splice`: outside `span` the source's own samples
/// (as far as the source goes; generated past its end), cross-faded over
/// `fade` samples.
fn splice(out: &mut [f32], src: &[f32], span: std::ops::Range<usize>, fade: usize) {
    let n = out.len().min(src.len());
    if span.start == 0 && span.end >= n {
        return;
    }
    let span = span.start.min(n)..span.end.min(n).max(span.start.min(n));
    for (i, (o, s)) in out[..n].iter_mut().zip(src).enumerate() {
        let m = edge_weight(i, n, &span, fade);
        *o = m * *o + (1.0 - m) * s;
    }
}

/// The flow times of `steps` steps: `1 - i / steps`, shifted.
pub fn schedule(steps: u32, shift: f32) -> Vec<f32> {
    (0..steps)
        .map(|i| {
            let t = 1.0 - i as f32 / steps as f32;
            shift * t / (1.0 + (shift - 1.0) * t)
        })
        .collect()
}

/// DCW (`dcw_double`, Haar, one level, zero padding): `x` pushed away from
/// the clean estimate `denoised` in each band of the time axis, the low band
/// by `t * DCW_LOW`, the high by `(1 - t) * DCW_HIGH`. Per frame pair `(a,
/// b)` of `d = x - denoised` (per channel), the Haar bands are `(a + b) / 2`
/// and `(a - b) / 2` in the inverse's scale.
pub fn dcw(x: &[f32], denoised: &[f32], t: f32) -> Vec<f32> {
    let (sl, sh) = (t * DCW_LOW, (1.0 - t) * DCW_HIGH);
    let frames = x.len() / LATENT_DIM;
    let mut out = x.to_vec();
    for f in (0..frames).step_by(2) {
        for c in 0..LATENT_DIM {
            let i = f * LATENT_DIM + c;
            let a = x[i] - denoised[i];
            // A trailing odd frame pairs with the zero pad.
            let b = if f + 1 < frames {
                x[i + LATENT_DIM] - denoised[i + LATENT_DIM]
            } else {
                0.0
            };
            let (lo, hi) = ((a + b) / 2.0, (a - b) / 2.0);
            out[i] += sl * lo + sh * hi;
            if f + 1 < frames {
                out[i + LATENT_DIM] += sl * lo - sh * hi;
            }
        }
    }
    out
}

/// `silence_latent.pt` (`[1, LATENT_DIM, SILENCE_FRAMES]`) as frame-major
/// `[SILENCE_FRAMES, LATENT_DIM]`.
pub fn silence_from_pt(bytes: &[u8]) -> Result<Vec<f32>, AceError> {
    let tree = thinfer_core::format::pytorch::load_tree(bytes).map_err(err)?;
    let t = tree
        .tensor()
        .ok_or_else(|| AceError::Load("silence latent: not a tensor".into()))?;
    if t.shape != [1, LATENT_DIM, SILENCE_FRAMES] {
        return Err(AceError::Load(format!(
            "silence latent shape {:?}",
            t.shape
        )));
    }
    let v = t.to_f64();
    let mut out = vec![0f32; SILENCE_FRAMES * LATENT_DIM];
    for c in 0..LATENT_DIM {
        for f in 0..SILENCE_FRAMES {
            out[f * LATENT_DIM + c] = v[c * SILENCE_FRAMES + f] as f32;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turbo_schedule_is_the_reference_one() {
        let s = schedule(8, 1.0);
        assert_eq!(s, [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125]);
        let s3 = schedule(8, 3.0);
        assert!((s3[1] - 0.954_545_45).abs() < 1e-6);
    }

    #[test]
    fn repaint_edges_ramp_like_the_reference() {
        let w = |n, s: std::ops::Range<usize>, f| {
            (0..n).map(|i| edge_weight(i, n, &s, f)).collect::<Vec<_>>()
        };
        // linspace(0, 1, 5)[1:-1] before, linspace(1, 0, 5)[1:-1] after.
        let v = w(14, 5..10, 3);
        assert_eq!(v[1], 0.0);
        assert_eq!(v[2..5], [0.25, 0.5, 0.75]);
        assert_eq!(v[5..10], [1.0; 5]);
        assert_eq!(v[10..13], [0.75, 0.5, 0.25]);
        assert_eq!(v[13], 0.0);
        // Ramps cut short by the ends shrink their own linspace.
        let v = w(20, 1..18, 3);
        assert_eq!(v[0], 0.5);
        assert!((v[18] - 2.0 / 3.0).abs() < 1e-6 && (v[19] - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn dcw_pushes_each_band_and_keeps_odd_tails() {
        let frames = 3;
        let x: Vec<f32> = (0..frames * LATENT_DIM).map(|i| (i % 7) as f32).collect();
        let den = vec![0.0; x.len()];
        let t = 0.6;
        let out = dcw(&x, &den, t);
        let (a, b) = (x[0], x[LATENT_DIM]);
        let (sl, sh) = (t * DCW_LOW, (1.0 - t) * DCW_HIGH);
        assert!((out[0] - (a + sl * (a + b) / 2.0 + sh * (a - b) / 2.0)).abs() < 1e-6);
        assert!((out[LATENT_DIM] - (b + sl * (a + b) / 2.0 - sh * (a - b) / 2.0)).abs() < 1e-6);
        let c = x[2 * LATENT_DIM];
        assert!((out[2 * LATENT_DIM] - (c + (sl + sh) * c / 2.0)).abs() < 1e-6);
        // No difference from the clean estimate: no change.
        assert_eq!(dcw(&x, &x, t), x);
    }
}
