//! Text to motion on the GPU: Kimodo-SOMA-RP-v1.2, run like Kimodo's CLI.
//! The prompt splits into sentences, one segment each. The LLM2Vec encoder
//! (Llama-3-8B GGUF + both LoRAs, bidirectional, layer-streamed) embeds
//! every sentence and is released; the two-stage denoiser then samples the
//! segments in turn (DDIM, separated CFG), each later one held to the end of
//! the previous by transition constraints, and every segment gets Kimodo's
//! foot-contact correction on the host (`kimodo::timeline`).

use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::format::gguf::GgufSource;
use thinfer_core::format::safetensors::SafetensorsSource;
use thinfer_core::manifest::ModelManifest;
use thinfer_core::policy::ResidencyBudget;
use thinfer_core::residency::WeightResidency;
use thinfer_core::tokenizer::Tokenizer;
use thinfer_core::workspace::Workspace;
use thinfer_models::kimodo::denoiser::Denoiser;
use thinfer_models::kimodo::manifest::role;
use thinfer_models::kimodo::motion::{FEATS, FPS, Motion, MotionStats, Stats, parse_npy};
use thinfer_models::kimodo::source::llm2vec_source;
use thinfer_models::kimodo::text::{LLAMA3_8B, Llm2Vec, MAX_TOKENS, prompt_text, sentences};
use thinfer_models::kimodo::timeline::Timeline;
use thinfer_models::llm::kernels::LlmPipelines;
use thinfer_native::tokenizer::HfTokenizer;
use zeroize::Zeroizing;

use crate::download::resolve_role;
use crate::minimax::open_mmap;
use crate::progress::{ProgressSink, Stage};
use crate::wire::Waypoint;

/// What one motion clip takes.
#[derive(Clone, Debug, PartialEq)]
pub struct MotionParams {
    /// Seconds per sentence: one value for every sentence, or one each.
    pub seconds: Vec<f32>,
    pub steps: u32,
    /// Separated CFG weights `[text, constraint]`.
    pub guidance: [f32; 2],
    pub seed: u64,
    /// Ground points the hips pass over.
    pub waypoints: Vec<Waypoint>,
}

pub const DEFAULT_SECONDS: f32 = 5.0;
/// Longest sentence (the model's window).
pub const MAX_SECONDS: f32 = 10.0;
/// Longest clip.
pub const MAX_TOTAL_SECONDS: f32 = 60.0;
pub const DEFAULT_STEPS: u32 = 100;
pub const DEFAULT_GUIDANCE: f32 = 2.0;

/// Waypoints must fall inside the clip.
pub fn check_waypoints(waypoints: &[Waypoint], seconds: &[f32]) -> Result<(), String> {
    let total: f32 = seconds.iter().sum();
    for w in waypoints {
        if !(w.x.is_finite() && w.z.is_finite() && (0.0..=total).contains(&w.seconds)) {
            return Err(format!(
                "waypoint at {} s ({}, {}): must be finite and within the {total} s clip",
                w.seconds, w.x, w.z
            ));
        }
    }
    Ok(())
}

/// Seconds of each of `sentences` (Kimodo's CLI: one duration applies to
/// every sentence).
pub fn segment_seconds(seconds: &[f32], sentences: usize) -> Result<Vec<f32>, String> {
    let each = match seconds.len() {
        1 => vec![seconds[0]; sentences],
        n if n == sentences => seconds.to_vec(),
        n => {
            return Err(format!(
                "{n} durations for {sentences} sentences: give one, or one per sentence"
            ));
        }
    };
    if let Some(s) = each.iter().find(|s| !(0.5..=MAX_SECONDS).contains(*s)) {
        return Err(format!(
            "motion seconds must be 0.5..={MAX_SECONDS} (got {s})"
        ));
    }
    let total: f32 = each.iter().sum();
    if total > MAX_TOTAL_SECONDS {
        return Err(format!("motion is {total} s, at most {MAX_TOTAL_SECONDS}"));
    }
    Ok(each)
}

fn stats(m: &ModelManifest) -> Result<MotionStats, String> {
    let load = |r: &str| -> Result<Vec<f64>, String> {
        let p = resolve_role(m, r)?;
        let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        parse_npy(&b).map_err(|e| format!("{}: {e}", p.display()))
    };
    let s = |mean: &str, std: &str| -> Result<Stats, String> {
        Stats::new(&load(mean)?, &load(std)?).map_err(|e| e.to_string())
    };
    MotionStats::new(
        s(role::STATS_ROOT_MEAN, role::STATS_ROOT_STD)?,
        s(role::STATS_LOCAL_MEAN, role::STATS_LOCAL_STD)?,
        s(role::STATS_BODY_MEAN, role::STATS_BODY_STD)?,
    )
    .map_err(|e| e.to_string())
}

/// Generate one clip from `text` (never logged): one segment per sentence,
/// chained with Kimodo's transitions.
pub async fn generate(
    backend: &Arc<WgpuBackend>,
    m: &ModelManifest,
    text: &str,
    p: &MotionParams,
    budget: ResidencyBudget,
    sink: &dyn ProgressSink,
) -> Result<Motion, String> {
    let prompts = Zeroizing::new(sentences(text));
    if prompts.is_empty() {
        return Err("describe the motion".into());
    }
    let seconds = segment_seconds(&p.seconds, prompts.len())?;
    check_waypoints(&p.waypoints, &seconds)?;
    // 1. Prompt embeddings, one encoder load for every sentence.
    sink.stage(Stage::TextEncode);
    let tok = HfTokenizer::from_path(&resolve_role(m, role::TOKENIZER)?)
        .await
        .map_err(|e| format!("tokenizer: {e:?}"))?;
    let mut tokens = Vec::with_capacity(prompts.len());
    for s in prompts.iter() {
        let pt = prompt_text(s);
        let ids = Zeroizing::new(
            tok.encode(&pt.full, true)
                .map_err(|e| format!("tokenize: {e:?}"))?,
        );
        let pooled = tok
            .encode(&pt.pooled, false)
            .map_err(|e| format!("tokenize: {e:?}"))?
            .len();
        if ids.len() > MAX_TOKENS {
            return Err(format!(
                "a motion sentence is {} tokens, at most {MAX_TOKENS}",
                ids.len()
            ));
        }
        tokens.push((ids, pooled));
    }
    let embeds = {
        let gguf = GgufSource::open(open_mmap(&resolve_role(m, role::LLAMA)?).await?)
            .await
            .map_err(|e| format!("parse llama gguf: {e:?}"))?;
        let mntp = SafetensorsSource::open(open_mmap(&resolve_role(m, role::LORA_MNTP)?).await?)
            .await
            .map_err(|e| format!("parse mntp lora: {e:?}"))?;
        let sup =
            SafetensorsSource::open(open_mmap(&resolve_role(m, role::LORA_SUPERVISED)?).await?)
                .await
                .map_err(|e| format!("parse supervised lora: {e:?}"))?;
        let d = LLAMA3_8B;
        let src = llm2vec_source(gguf, mntp, sup, d.layers, d.heads, d.kv_heads)
            .map_err(|e| format!("llm2vec source: {e}"))?;
        let residency = WeightResidency::new(src, budget);
        let pipes = LlmPipelines::compile(backend)
            .await
            .map_err(|e| format!("{e:?}"))?;
        let enc = Llm2Vec::load(backend, &residency)
            .await
            .map_err(|e| format!("{e:?}"))?;
        let ws = Workspace::new(backend.clone(), Arc::clone(residency.arbiter()));
        let mut embeds = Vec::with_capacity(tokens.len());
        for (ids, pooled) in &tokens {
            embeds.push(Zeroizing::new(
                enc.embed(backend, &residency, &pipes, &ws, ids, *pooled)
                    .await
                    .map_err(|e| format!("encode: {e:?}"))?,
            ));
            if sink.cancelled() {
                return Err("cancelled".into());
            }
        }
        // Dropping the residency does not return its pooled VRAM: free it
        // before the denoiser loads (and before a pair's second motion).
        drop(enc);
        residency.evict_all_and_free(&**backend);
        embeds
    };
    // 2. Denoise each segment in turn.
    let stats = stats(m)?;
    let src = SafetensorsSource::open(open_mmap(&resolve_role(m, role::DENOISER)?).await?)
        .await
        .map_err(|e| format!("parse denoiser: {e:?}"))?;
    let residency = WeightResidency::new(src, budget);
    let den = Denoiser::load(backend, &residency)
        .await
        .map_err(|e| format!("denoiser: {e:?}"))?;
    let ws = Workspace::new(backend.clone(), Arc::clone(residency.arbiter()));
    let steps = p.steps as usize;
    let total = steps * embeds.len();
    let mut timeline = Timeline::new();
    let last_frame = seconds.iter().map(|s| (s * FPS) as usize).sum::<usize>() - 1;
    let mut start = 0;
    for (s, (embed, secs)) in embeds.iter().zip(&seconds).enumerate() {
        // Kimodo: `int(duration * fps)` frames.
        let frames = (secs * FPS) as usize;
        let waypoints: Vec<(usize, [f32; 2])> = p
            .waypoints
            .iter()
            .filter_map(|w| {
                let f = ((w.seconds * FPS).round() as usize).min(last_frame);
                (start..start + frames)
                    .contains(&f)
                    .then_some((f - start, [w.x, w.z]))
            })
            .collect();
        let seg = timeline.begin(frames, &stats, &waypoints);
        start += frames;
        let noise = thinfer_models::wan::pipeline::gaussian_noise(
            seg.frames * FEATS,
            p.seed.wrapping_add(s as u64),
        );
        let x = den
            .sample(
                backend,
                &residency,
                &ws,
                &stats,
                embed,
                noise,
                steps,
                p.guidance,
                seg.heading,
                seg.guide.as_ref(),
                |i, _| {
                    sink.stage(Stage::Step {
                        i: (s * steps + steps - i) as u32,
                        n: total as u32,
                    });
                },
            )
            .await
            .map_err(|e| format!("denoise: {e:?}"))?;
        timeline.commit(&stats, x);
        if sink.cancelled() {
            residency.evict_all_and_free(&**backend);
            return Err("cancelled".into());
        }
    }
    // The denoiser's VRAM back before whatever runs next (a pair's partner
    // motion loads the encoder again).
    drop(den);
    residency.evict_all_and_free(&**backend);
    Ok(timeline.motion())
}
