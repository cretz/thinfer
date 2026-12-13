//! The music kind: a song from a description and lyrics (MiniMax Music 3,
//! ACE-Step 1.5), optionally styled after a reference recording (ACE-Step).
//! The description, lyrics and reference are job data: never logged, wiped
//! after use. The model loads per job (no state carries between requests).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::format::gguf::GgufSource;
use thinfer_core::format::safetensors::SafetensorsSource;
use thinfer_core::manifest::{FileRef, ModelManifest};
use thinfer_core::policy::ResidencyBudget;
use thinfer_core::residency::WeightResidency;
use thinfer_core::tokenizer::Tokenizer;
use thinfer_models::acestep;
use thinfer_models::acestep::pipeline::{
    AceModel, REPAINT_CROSSFADE, REPAINT_INJECTION, REPAINT_WAV_CROSSFADE, Repaint, SongParams,
    SongSink, silence_from_pt,
};
use thinfer_models::acestep::prompt::{
    CAPTION_TOKENS, COVER_INSTRUCTION, DIT_INSTRUCTION, LYRIC_TOKENS, Metas, Plan,
    REPAINT_INSTRUCTION, UNKNOWN_LANGUAGE, caption_prompt, codes_prompt, codes_uncond,
    lyrics_prompt, plan_prompt,
};
use thinfer_models::acestep::vae::Tiling;
use thinfer_models::minimax_music::manifest::{MANIFEST, RUNTIME_ROLES, role};
use thinfer_models::minimax_music::pipeline::{MusicError, MusicModel, MusicParams, MusicSink};
use thinfer_models::minimax_music::prompt::prompt_text;
use thinfer_models::minimax_music::source::compose;
use thinfer_models::minimax_music::{
    AUDIO_CFG, DEFAULT_GUIDANCE, DEFAULT_SECONDS, DEFAULT_STEPS, FRAME_RATE, MAX_PROMPT_TOKENS,
};
use zeroize::Zeroizing;

use crate::config::random_seed;
use crate::download::resolve_role;
use crate::minimax::open_mmap;
use crate::model::{MusicModelId, SongFormat, TextModelEngine, TextModelId};
use crate::progress::{ProgressSink, Stage};
use crate::request::{AudioStats, JobSummary, VideoInput};
use crate::tts::wav_bytes_channels;

/// Generate a song.
#[derive(Clone)]
pub struct MusicRequest {
    pub model: MusicModelId,
    /// The music's style. Never logged.
    pub description: String,
    /// What is sung. Never logged. Empty when `lyrics_prompt` is set.
    pub lyrics: String,
    /// Instead of `lyrics`: what the song should say; a text model writes
    /// the lyrics. Never logged.
    pub lyrics_prompt: Option<String>,
    /// The text model that writes them.
    pub lyrics_model: TextModelId,
    /// The longest the song may run.
    pub seconds: f32,
    /// `None` -> randomized at run time; the resolved value is reported back.
    pub seed: Option<u64>,
    pub steps: u32,
    /// MiniMax only.
    pub guidance: f32,
    /// A recording whose sound the song takes after (ACE-Step only): in RAM,
    /// or a sealed upload spill unsealed only to decode it. Never logged.
    pub reference: Option<VideoInput>,
    /// A song to cover or repaint (ACE-Step only), held like `reference`.
    /// Never logged.
    pub source: Option<VideoInput>,
    /// With `source`: regenerate this span and keep the rest; without a
    /// span, `source` is covered.
    pub repaint: Option<Span>,
    /// ACE-Step: the 5 Hz planning LM writes the song's plan (metadata, a
    /// fuller caption, audio codes) before the DiT runs (the reference's
    /// default "thinking").
    pub plan: bool,
    /// With a plan: the DiT's caption is the description as written, not the
    /// planner's rewrite (its metadata and codes still apply).
    pub keep_caption: bool,
    /// The file written to `output`.
    pub format: SongFormat,
    pub budget: ResidencyBudget,
    pub output: PathBuf,
}

impl std::fmt::Debug for MusicRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MusicRequest")
            .field("model", &self.model)
            .field("written_lyrics", &self.lyrics_prompt.is_some())
            .field("reference", &self.reference.is_some())
            .field("source", &self.source.is_some())
            .field("repaint", &self.repaint)
            .field("plan", &self.plan)
            .field("keep_caption", &self.keep_caption)
            .field("seconds", &self.seconds)
            .field("steps", &self.steps)
            .field("guidance", &self.guidance)
            .field("format", &self.format)
            .finish_non_exhaustive()
    }
}

/// Seconds of a source song to regenerate: `start` (negative pads silence
/// before the song) to `end` (`None`: the source's end; past it extends the
/// song).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub start: f32,
    pub end: Option<f32>,
}

/// The checkpoint files of `model` and the roles a song reads.
fn model_files(model: MusicModelId) -> (&'static ModelManifest, &'static [&'static str]) {
    match model {
        MusicModelId::MinimaxMusic3 => (&MANIFEST, RUNTIME_ROLES),
        MusicModelId::AceStep15Turbo => (
            &acestep::manifest::MANIFEST,
            acestep::manifest::RUNTIME_ROLES,
        ),
        MusicModelId::AceStep15XlTurbo => (
            &acestep::manifest::MANIFEST,
            acestep::manifest::XL_RUNTIME_ROLES,
        ),
    }
}

impl MusicRequest {
    /// A request from the wire's optional settings over the model's defaults.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: Option<MusicModelId>,
        description: String,
        lyrics: String,
        lyrics_prompt: Option<String>,
        lyrics_model: Option<TextModelId>,
        seconds: Option<f32>,
        seed: Option<u64>,
        steps: Option<u32>,
        guidance: Option<f32>,
        reference: Option<VideoInput>,
        source: Option<VideoInput>,
        repaint: Option<Span>,
        plan: Option<bool>,
        keep_caption: Option<bool>,
        format: Option<SongFormat>,
        budget: ResidencyBudget,
        output: PathBuf,
    ) -> Self {
        let model = model.unwrap_or(MusicModelId::DEFAULT);
        let default_steps = match model {
            MusicModelId::MinimaxMusic3 => DEFAULT_STEPS,
            MusicModelId::AceStep15Turbo | MusicModelId::AceStep15XlTurbo => acestep::DEFAULT_STEPS,
        };
        Self {
            model,
            description,
            lyrics,
            lyrics_prompt,
            lyrics_model: lyrics_model.unwrap_or(TextModelId::DEFAULT),
            seconds: seconds.unwrap_or(DEFAULT_SECONDS),
            seed,
            steps: steps.unwrap_or(default_steps),
            guidance: guidance.unwrap_or(DEFAULT_GUIDANCE),
            reference,
            // A cover or repaint conditions on its source directly: the
            // reference skips the planner for both.
            plan: plan.unwrap_or(model.takes_plan() && source.is_none()),
            source,
            repaint,
            keep_caption: keep_caption.unwrap_or(false),
            format: format.unwrap_or_default(),
            budget,
            output,
        }
    }

    pub fn required_files(&self) -> Vec<FileRef> {
        let (manifest, roles) = model_files(self.model);
        let plan_roles: &[&str] = if self.plan {
            acestep::manifest::LM_ROLES
        } else {
            &[]
        };
        let mut files: Vec<FileRef> = roles
            .iter()
            .chain(plan_roles)
            .map(|r| *manifest.get(r).expect("music role in manifest"))
            .collect();
        if self.lyrics_prompt.is_some() {
            let m = self.lyrics_model.manifest();
            files.extend(
                self.lyrics_model
                    .required_roles()
                    .iter()
                    .map(|r| *m.get(r).expect("text role in manifest")),
            );
        }
        files
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.description.trim().is_empty() {
            return Err("a music description is required".into());
        }
        match (&self.lyrics_prompt, self.lyrics.trim().is_empty()) {
            (None, true) => {
                return Err(
                    "lyrics, or a lyrics prompt, are required (an instrumental takes `[instrumental]`)"
                        .into(),
                );
            }
            (Some(_), false) => return Err("give lyrics or a lyrics prompt, not both".into()),
            (Some(p), true) if p.trim().is_empty() => {
                return Err("the lyrics prompt is empty".into());
            }
            _ => {}
        }
        let max = self.model.max_seconds();
        if !(1.0..=max).contains(&self.seconds) {
            return Err(format!("seconds must be within 1..={max}"));
        }
        // ACE-Step's schedule takes at most 20 steps (the reference clamps).
        let max_steps = match self.model {
            MusicModelId::MinimaxMusic3 => 100,
            MusicModelId::AceStep15Turbo | MusicModelId::AceStep15XlTurbo => 20,
        };
        if !(1..=max_steps).contains(&self.steps) {
            return Err(format!("steps must be within 1..={max_steps}"));
        }
        if !(self.guidance.is_finite() && (0.0..=10.0).contains(&self.guidance)) {
            return Err("guidance must be within 0..=10".into());
        }
        if self.reference.is_some() && !self.model.takes_reference() {
            return Err(format!(
                "{} does not take a reference recording (the ACE-Step models do)",
                self.model
            ));
        }
        if self.plan && !self.model.takes_plan() {
            return Err(format!(
                "{} has no planning pass (the ACE-Step models do)",
                self.model
            ));
        }
        if self.source.is_some() && !self.model.takes_source() {
            return Err(format!(
                "{} does not cover or repaint a song (the ACE-Step models do)",
                self.model
            ));
        }
        if self.source.is_some() && self.plan {
            return Err("a cover or repaint does not plan (it follows its source song)".into());
        }
        match (self.repaint, &self.source) {
            (Some(_), None) => return Err("a repaint needs the source song".into()),
            (Some(Span { start, end }), Some(_)) => {
                let max = self.model.max_seconds();
                if !start.is_finite() || start < -max || end.is_some_and(|e| !e.is_finite()) {
                    return Err("the repaint span must be finite seconds".into());
                }
                if end.is_some_and(|e| e <= start) {
                    return Err("the repaint span ends before it starts".into());
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Progress, cancellation and nothing else (the streamed audio arrives in
/// the returned song too).
struct Progress<'a> {
    sink: &'a dyn ProgressSink,
}

impl MusicSink for Progress<'_> {
    fn frame(&mut self, frames: usize, _max: usize) -> bool {
        // One report per second of audio (a frame is 40 ms); cancellation
        // is still checked every frame.
        if frames.is_multiple_of(FRAME_RATE as usize) {
            let ms = (frames as f64 * 1000.0 / FRAME_RATE) as u32;
            self.sink.stage(Stage::Audio { ms });
        }
        !self.sink.cancelled()
    }

    fn step(&mut self, window: usize, windows: usize, step: u32, steps: u32) -> bool {
        self.sink.stage(Stage::ChunkStep {
            chunk: window as u32,
            num_chunks: windows as u32,
            step,
            num_steps: steps,
        });
        !self.sink.cancelled()
    }

    fn audio(&mut self, _samples: [&[f32]; 2]) -> bool {
        !self.sink.cancelled()
    }
}

pub async fn run(
    backend: &Arc<WgpuBackend>,
    req: &MusicRequest,
    sink: &dyn ProgressSink,
) -> Result<JobSummary, String> {
    req.validate()?;
    let seed = req.seed.unwrap_or_else(random_seed);
    // Written lyrics first: the text model is gone before the music model
    // loads.
    let written = match &req.lyrics_prompt {
        Some(prompt) => Some(
            crate::lyrics::write(
                backend,
                &crate::lyrics::Ask {
                    model: req.lyrics_model,
                    description: &req.description,
                    prompt,
                    seconds: req.seconds,
                    seed,
                    budget: req.budget,
                },
                sink,
            )
            .await?,
        ),
        None => None,
    };
    let lyrics = written
        .as_deref()
        .map_or(req.lyrics.as_str(), String::as_str);
    sink.stage(Stage::Loading);
    let t0 = Instant::now();
    // Job plaintext until the artifact is sealed: wiped after.
    let (song, rate) = match req.model {
        MusicModelId::MinimaxMusic3 => (
            minimax(backend, req, lyrics, seed, sink).await?,
            thinfer_models::minimax_music::SAMPLE_RATE,
        ),
        MusicModelId::AceStep15Turbo | MusicModelId::AceStep15XlTurbo => (
            ace(backend, req, lyrics, seed, sink).await?,
            acestep::SAMPLE_RATE,
        ),
    };
    let seconds = song[0].len() as f32 / rate as f32;
    sink.note(&format!(
        "{seconds:.1} s of music in {:.1} s",
        t0.elapsed().as_secs_f64()
    ));
    let bytes = match req.format {
        SongFormat::Wav => wav_bytes_channels(&[&song[0], &song[1]], rate),
        SongFormat::M4a => {
            // The encoder takes planar [left | right]: job plaintext too.
            let planar = Zeroizing::new([&song[0][..], &song[1][..]].concat());
            crate::codec::encode_m4a(&planar, rate)?
        }
    };
    crate::progress::write_artifact(sink, &req.output, bytes)?;
    Ok(JobSummary {
        output: req.output.clone(),
        seed: Some(seed),
        audio: Some(AudioStats {
            seconds,
            sample_rate: rate,
        }),
        ..Default::default()
    })
}

type Stereo = Zeroizing<[Vec<f32>; 2]>;

/// A MiniMax Music 3 song.
async fn minimax(
    backend: &Arc<WgpuBackend>,
    req: &MusicRequest,
    lyrics: &str,
    seed: u64,
    sink: &dyn ProgressSink,
) -> Result<Stereo, String> {
    let path = |r: &str| resolve_role(&MANIFEST, r);
    let tok = thinfer_native::tokenizer::HfTokenizer::from_path(path(role::TOKENIZER)?)
        .await
        .map_err(|e| format!("tokenizer: {e:?}"))?;
    let mut files = Vec::with_capacity(5);
    for r in [role::LM, role::DEPTH, role::COND, role::DIT, role::VAE] {
        let src = GgufSource::open(open_mmap(&path(r)?).await?)
            .await
            .map_err(|e| format!("parse {r}: {e:?}"))?;
        files.push(src);
    }
    let files: [_; 5] = files.try_into().map_err(|_| "five model files")?;
    let src = compose(files).map_err(|e| format!("compose: {e:?}"))?;
    let model = MusicModel::load(backend.clone(), WeightResidency::new(src, req.budget))
        .await
        .map_err(|e| format!("{e:?}"))?;

    let text = Zeroizing::new(prompt_text(&req.description, lyrics));
    let ids = Zeroizing::new(
        tok.encode(&text, false)
            .map_err(|e| format!("tokenize: {e:?}"))?,
    );
    if ids.len() > MAX_PROMPT_TOKENS {
        return Err(format!(
            "the description and lyrics come to {} tokens; the most is {MAX_PROMPT_TOKENS}",
            ids.len()
        ));
    }
    // The CFG row: every token but the first and the last two masked.
    let mut uncond = Zeroizing::new(ids.to_vec());
    let n = uncond.len();
    if n > 3 {
        uncond[1..n - 2].iter_mut().for_each(|t| *t = AUDIO_CFG);
    }
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        model = %req.model, seconds = req.seconds, steps = req.steps, guidance = req.guidance,
        seed, prompt_tokens = ids.len(), "generate start",
    );
    let song = model
        .generate(
            &MusicParams {
                text_ids: [&ids, &uncond],
                seconds: req.seconds,
                seed,
                steps: req.steps,
                guidance: req.guidance,
            },
            &mut Progress { sink },
        )
        .await
        .map_err(|e| match e {
            MusicError::Cancelled => "cancelled".to_string(),
            e => format!("{e:?}"),
        })
        .map(Zeroizing::new)?;
    sink.stage(Stage::VaeDecode);
    Ok(song)
}

/// Steps, then VAE windows, and cancellation.
struct AceProgress<'a> {
    sink: &'a dyn ProgressSink,
    decoding: bool,
}

impl SongSink for AceProgress<'_> {
    fn step(&mut self, step: u32, steps: u32) -> bool {
        self.sink.stage(Stage::Step { i: step, n: steps });
        !self.sink.cancelled()
    }

    fn decode(&mut self, _window: usize, _windows: usize) -> bool {
        if !self.decoding {
            self.decoding = true;
            self.sink.stage(Stage::VaeDecode);
        }
        !self.sink.cancelled()
    }
}

/// A recording at 48 kHz stereo, planar `[left | right]`, and its samples
/// per channel (at most `max_seconds`). Unsealed only now, for the decode.
fn decode_stereo(
    audio: &VideoInput,
    what: &str,
    max_seconds: f32,
) -> Result<(Zeroizing<Vec<f32>>, usize), String> {
    let bytes = crate::executor::resolve_video_bytes(audio)?;
    let decoded = crate::audio_in::decode(bytes.as_ref()).map_err(|e| format!("{what}: {e}"))?;
    let (planar, n) = crate::audio_in::prepare(decoded, acestep::SAMPLE_RATE, max_seconds as f64);
    let planar = Zeroizing::new(planar);
    if n == 0 || planar.iter().all(|&v| v == 0.0) {
        return Err(format!("{what} is silent"));
    }
    Ok((planar, n))
}

/// An ACE-Step 1.5 song: text to music, a cover or a repaint.
async fn ace(
    backend: &Arc<WgpuBackend>,
    req: &MusicRequest,
    lyrics: &str,
    seed: u64,
    sink: &dyn ProgressSink,
) -> Result<Stereo, String> {
    use acestep::manifest::{MANIFEST as ACE, role as ace_role};
    let path = |r: &str| resolve_role(&ACE, r);
    let tok = thinfer_native::tokenizer::HfTokenizer::from_path(path(ace_role::TEXT_TOKENIZER)?)
        .await
        .map_err(|e| format!("tokenizer: {e:?}"))?;
    let rate = acestep::SAMPLE_RATE as f32;
    let max = req.model.max_seconds();
    // The source song decides the length of a cover (its own) and a
    // repaint (the source padded out to the span: silence before a negative
    // start, after an end past the source).
    let source = match &req.source {
        Some(audio) => Some(decode_stereo(audio, "the source song", max)?),
        None => None,
    };
    let (seconds, padded) = match (&source, req.repaint) {
        (Some((planar, n)), Some(span)) => {
            let n = *n;
            let src_s = n as f32 / rate;
            let left = (-span.start).max(0.0);
            let end = span.end.unwrap_or(src_s);
            if end <= span.start {
                return Err(format!(
                    "the repaint span starts at {:.1} s, past its end ({end:.1} s)",
                    span.start
                ));
            }
            let total = src_s.max(end) + left;
            if total > max {
                return Err(format!(
                    "the repainted song would run {total:.0} s (at most {max:.0})"
                ));
            }
            let (pl, pt) = ((left * rate) as usize, (total * rate) as usize);
            let pad = |c: &[f32]| {
                let mut v = Zeroizing::new(vec![0f32; pt]);
                let k = c.len().min(pt - pl);
                v[pl..pl + k].copy_from_slice(&c[..k]);
                v
            };
            let audio = [pad(&planar[..n]), pad(&planar[n..])];
            let hop = acestep::LATENT_HOP as f32;
            let frames = (pt / acestep::LATENT_HOP).max(1);
            let a = (((span.start + left) * rate / hop) as usize).min(frames - 1);
            let b = (((end + left) * rate / hop) as usize).clamp(a + 1, frames);
            (pt as f32 / rate, Some((audio, a..b)))
        }
        (Some((_, n)), None) => (*n as f32 / rate, None),
        _ => (req.seconds, None),
    };
    let secs = seconds.round().max(1.0) as u32;
    let tokens = |text: &str, max: usize| -> Result<Zeroizing<Vec<u32>>, String> {
        let text = Zeroizing::new(text.to_string());
        let mut ids = tok
            .encode(&text, true)
            .map_err(|e| format!("tokenize: {e:?}"))?;
        ids.truncate(max);
        Ok(Zeroizing::new(ids))
    };
    let lyric_ids = tokens(&lyrics_prompt(lyrics, UNKNOWN_LANGUAGE), LYRIC_TOKENS)?;
    // The DiT: turbo's, or XL's (the silence latent is shared).
    let dit_roles: &[&str] = match req.model {
        MusicModelId::AceStep15XlTurbo => &[ace_role::XL_DIT],
        _ => &[ace_role::DIT],
    };
    let silence =
        std::fs::read(path(ace_role::SILENCE)?).map_err(|e| format!("silence latent: {e}"))?;
    let silence = silence_from_pt(&silence).map_err(|e| e.to_string())?;
    let st = async |r: &str| -> Result<_, String> {
        SafetensorsSource::open(open_mmap(&path(r)?).await?)
            .await
            .map_err(|e| format!("parse {r}: {e:?}"))
    };
    let mut dit = Vec::with_capacity(dit_roles.len());
    for r in dit_roles {
        dit.push(st(r).await?);
    }
    let lm = match req.plan {
        true => Some(st(ace_role::LM).await?),
        false => None,
    };
    let src =
        acestep::source::compose(dit, st(ace_role::TEXT).await?, st(ace_role::VAE).await?, lm);
    let model = AceModel::load(
        backend.clone(),
        WeightResidency::new(src, req.budget),
        silence,
        req.plan,
    )
    .await
    .map_err(|e| e.to_string())?;

    // The planner's pass: its metadata and caption, then the codes.
    let planned = match req.plan {
        true => Some(
            plan_song(
                &model,
                &path(ace_role::LM_TOKENIZER)?,
                req,
                lyrics,
                secs,
                seed,
                sink,
            )
            .await?,
        ),
        false => None,
    };
    let plain = Metas {
        seconds: secs,
        ..Metas::default()
    };
    let (instruction, caption, metas) = match (&planned, &source, &padded) {
        (Some((plan, _)), _, _) => (
            COVER_INSTRUCTION,
            plan.caption
                .as_deref()
                .filter(|_| !req.keep_caption)
                .unwrap_or(&req.description),
            plan.metas(secs),
        ),
        (None, Some(_), Some(_)) => (REPAINT_INSTRUCTION, req.description.as_str(), plain),
        (None, Some(_), None) => (COVER_INSTRUCTION, req.description.as_str(), plain),
        (None, None, _) => (DIT_INSTRUCTION, req.description.as_str(), plain),
    };
    let caption_ids = tokens(
        &caption_prompt(instruction, caption, &metas),
        CAPTION_TOKENS,
    )?;
    let timbre = match &req.reference {
        Some(audio) => {
            let (planar, n) = decode_stereo(audio, "the reference recording", max)?;
            let clip = acestep::reference::segments(&planar, n, seed);
            Some(
                model
                    .encode_audio(&clip, seed)
                    .await
                    .map_err(|e| e.to_string())?,
            )
        }
        None => None,
    };
    // The source through the VAE encoder (as the song's length for a
    // repaint), then a cover's codes.
    let source_latents = match (&source, &padded) {
        (Some(_), Some((audio, _))) => {
            let planar = Zeroizing::new([&audio[0][..], &audio[1][..]].concat());
            Some(
                model
                    .encode_audio(&planar, seed)
                    .await
                    .map_err(|e| e.to_string())?,
            )
        }
        (Some((planar, _)), None) => Some(
            model
                .encode_audio(planar, seed)
                .await
                .map_err(|e| e.to_string())?,
        ),
        _ => None,
    };
    let cover_codes = match (&source_latents, &padded) {
        (Some(latents), None) => Some(model.tokenize(latents).await.map_err(|e| e.to_string())?),
        _ => None,
    };
    let codes = planned
        .as_ref()
        .map(|(_, c)| &c[..])
        .or(cover_codes.as_deref().map(|c| &c[..]));
    let repaint = match (&source_latents, &padded) {
        (Some(latents), Some((audio, span))) => Some(Repaint {
            latents,
            audio: [&audio[0][..], &audio[1][..]],
            span: span.clone(),
            injection: REPAINT_INJECTION,
            crossfade: REPAINT_CROSSFADE,
            wav_crossfade: REPAINT_WAV_CROSSFADE,
        }),
        _ => None,
    };
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        model = %req.model, seconds, steps = req.steps, seed,
        reference = req.reference.is_some(), cover = cover_codes.is_some(),
        repaint = repaint.is_some(), caption_tokens = caption_ids.len(),
        lyric_tokens = lyric_ids.len(), "generate start",
    );
    sink.stage(Stage::TextEncode);
    let song = model
        .generate(
            &SongParams {
                caption_ids: &caption_ids,
                lyric_ids: &lyric_ids,
                seconds,
                seed,
                steps: req.steps,
                shift: 1.0,
                timbre: timbre.as_deref().map(|t| &t[..]),
                noise: None,
                codes,
                repaint,
                tiling: Tiling::DEFAULT,
            },
            &mut AceProgress {
                sink,
                decoding: false,
            },
        )
        .await
        .map_err(|e| e.to_string())?;
    let [mut l, mut r] = song.audio;
    Ok(Zeroizing::new([
        std::mem::take(&mut *l),
        std::mem::take(&mut *r),
    ]))
}

/// The planning LM's two passes: its `<think>` plan (metadata and a fuller
/// caption, the duration held to the request's), then 5 codes a second.
/// Job data: the plan restates the description, so it is never logged.
async fn plan_song<S: thinfer_core::weight::WeightSource>(
    model: &AceModel<S>,
    tokenizer: &std::path::Path,
    req: &MusicRequest,
    lyrics: &str,
    secs: u32,
    seed: u64,
    sink: &dyn ProgressSink,
) -> Result<(Plan, Zeroizing<Vec<u32>>), String> {
    let lean = crate::ace_plan::lean_tokenizer(tokenizer)?;
    let tok = thinfer_native::tokenizer::HfTokenizer::from_bytes(&lean)
        .map_err(|e| format!("planner tokenizer: {e:?}"))?;
    let encode = |text: &str| -> Result<Zeroizing<Vec<u32>>, String> {
        let text = Zeroizing::new(text.to_string());
        Ok(Zeroizing::new(
            tok.encode(&text, false)
                .map_err(|e| format!("tokenize: {e:?}"))?,
        ))
    };
    sink.stage(Stage::TextEncode);
    let ids = encode(&plan_prompt(&req.description, lyrics))?;
    let t0 = Instant::now();
    let mut rule = crate::ace_plan::PlanRule::new(&lean, secs)?;
    let rule_s = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let think_ids = model
        .plan(&ids, &mut rule, seed, &mut |_| !sink.cancelled())
        .await
        .map_err(|e| e.to_string())?;
    let plan_s = t0.elapsed().as_secs_f64();
    let think = Zeroizing::new(
        tok.decode(&think_ids, false)
            .map_err(|e| format!("planner detokenize: {e:?}"))?,
    );
    let plan = Plan::parse(&think);
    let cond = encode(&codes_prompt(&req.description, lyrics, &think))?;
    let uncond = encode(&codes_uncond())?;
    let want = secs as usize * 5;
    let t0 = Instant::now();
    let codes = model
        .codes(&cond, &uncond, want, seed, &mut |n| {
            // One report per second of the song (five codes).
            if n.is_multiple_of(5) {
                sink.stage(Stage::Audio {
                    ms: (n as u32) * 200,
                });
            }
            !sink.cancelled()
        })
        .await
        .map_err(|e| e.to_string())?;
    if codes.len() != want {
        return Err(format!("the planner wrote {} of {want} codes", codes.len()));
    }
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        rule_s, plan_s, plan_tokens = think_ids.len(),
        codes_s = t0.elapsed().as_secs_f64(), codes = codes.len(), "song plan",
    );
    Ok((plan, codes))
}
