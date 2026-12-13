//! MiniMax Music 3 parity vs the diffusers reference over the same Q8_0 GGUF
//! (`scratch` pyref `parity_ref.py`, bf16 on the GPU). Gated on
//! `music-e2e`; needs the model files in the HF cache and the reference
//! tensors in `THINFER_MUSIC_PARITY` (skips otherwise).
//!
//! The autoregressive stage is teacher-forced with the reference's codes
//! (its sampler's draws cannot be reproduced), so every compared tensor sees
//! the same inputs: the prompt ids, the prefill's last hidden rows, the raw
//! head logits of the first steps, and every emitted frame's hidden.

#![cfg(feature = "music-e2e")]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use thinfer_core::backend::{Backend, PowerPreference, WgpuBackend, WgpuConfig};
use thinfer_core::format::gguf::GgufSource;
use thinfer_core::policy::ResidencyBudget;
use thinfer_core::residency::WeightResidency;
use thinfer_core::tokenizer::Tokenizer;
use thinfer_core::workspace::Workspace;
use thinfer_models::llm::kernels::LlmPipelines;
use thinfer_models::minimax_music::ar::{Ar, ArSpec, ArWeights, FRAME_HIDDEN, FrameSink, LM};
use thinfer_models::minimax_music::manifest::{MANIFEST, role};
use thinfer_models::minimax_music::prompt::prompt_text;
use thinfer_models::minimax_music::source::{Composed, HEAD_ROWS, compose};
use thinfer_models::minimax_music::{AUDIO_CFG, CODEBOOKS};
use thinfer_native::MmapFileOpener;

/// The reference's prompt (`parity_ref.py`).
const DESCRIPTION: &str = "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building gently into the chorus. Vocals: soft female lead, close and breathy. Arrangement: fingerpicked guitar and soft piano.";
const LYRICS: &str = "[verse]\nMorning light filtering through the pine\nEvery quiet street is yours and mine\n[chorus]\nSoftly the world begins to breathe";

type Src = Composed<GgufSource<MmapFileOpener>>;

fn parity_dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var("THINFER_MUSIC_PARITY").ok()?);
    d.join("codes_all.npy").exists().then_some(d)
}

/// A little-endian `.npy` payload (4-byte elements) and its shape.
fn npy(p: &Path) -> (Vec<u8>, Vec<usize>) {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    let hdr = std::str::from_utf8(&b[10..10 + hl]).unwrap();
    assert!(
        hdr.contains("'fortran_order': False"),
        "{}: Fortran order",
        p.display()
    );
    let shape = hdr
        .split("'shape': (")
        .nth(1)
        .unwrap()
        .split(')')
        .next()
        .unwrap()
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    (b[10 + hl..].to_vec(), shape)
}

fn f32s(p: &Path) -> Vec<f32> {
    bytemuck::pod_collect_to_vec(&npy(p).0)
}

fn i32s(p: &Path) -> (Vec<i32>, Vec<usize>) {
    let (b, s) = npy(p);
    (bytemuck::pod_collect_to_vec(&b), s)
}

/// Pearson correlation and relative L2 error of `ours` against `want`.
fn compare(ours: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(ours.len(), want.len());
    let n = ours.len() as f64;
    let (ma, mb) = (
        ours.iter().map(|&v| v as f64).sum::<f64>() / n,
        want.iter().map(|&v| v as f64).sum::<f64>() / n,
    );
    let (mut sab, mut saa, mut sbb, mut diff, mut norm) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (&a, &b) in ours.iter().zip(want) {
        let (a, b) = (a as f64, b as f64);
        sab += (a - ma) * (b - mb);
        saa += (a - ma).powi(2);
        sbb += (b - mb).powi(2);
        diff += (a - b).powi(2);
        norm += b * b;
    }
    (sab / (saa * sbb).sqrt(), (diff / norm).sqrt())
}

fn path(r: &str) -> Option<PathBuf> {
    thinfer_native::cache::resolve(MANIFEST.get(r)?)
}

async fn gguf(r: &str) -> Option<GgufSource<MmapFileOpener>> {
    let opener = MmapFileOpener::new(&path(r)?).await.expect("mmap");
    Some(GgufSource::open(opener).await.expect("parse gguf"))
}

async fn residency() -> Option<WeightResidency<Src>> {
    let files = [
        gguf(role::LM).await?,
        gguf(role::DEPTH).await?,
        gguf(role::COND).await?,
        gguf(role::DIT).await?,
        gguf(role::VAE).await?,
    ];
    Some(WeightResidency::new(
        compose(files).expect("compose"),
        ResidencyBudget {
            ram_bytes: 12 << 30,
            // THINFER_MUSIC_VRAM_MB: the VRAM budget to measure at.
            vram_bytes: std::env::var("THINFER_MUSIC_VRAM_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(9 << 29, |mb| mb << 20),
        },
    ))
}

async fn backend() -> Arc<WgpuBackend> {
    let b = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    if std::env::var("THINFER_CUDA").as_deref() != Ok("off") {
        match thinfer_cuda::install(&b) {
            Ok((name, sm)) => eprintln!("cuda: {name} sm {sm:?}"),
            Err(e) => eprintln!("cuda unavailable: {e}"),
        }
    }
    b
}

/// Collects every emitted frame's hidden.
struct Frames(Vec<f32>);

impl FrameSink for Frames {
    fn frame(&mut self, index: usize, hidden: &[f32]) -> bool {
        assert_eq!(self.0.len(), index * FRAME_HIDDEN, "frames in order");
        self.0.extend_from_slice(hidden);
        true
    }
}

/// The depth decoder's one-submit frame on the accelerator against its
/// step-by-step host path: the same seed, the same draws. Frames feed the
/// next, so once a code differs (float order in the guided row) the runs
/// part; the first frame must match, the rest is reported with the speed.
#[tokio::test(flavor = "current_thread")]
async fn minimax_music_depth_device_ab() {
    let Some(tp) = path(role::TOKENIZER) else {
        eprintln!("tokenizer not cached: skipped");
        return;
    };
    let Some(res) = residency().await else {
        eprintln!("model files not cached: skipped");
        return;
    };
    let tok = thinfer_native::tokenizer::HfTokenizer::from_path(tp)
        .await
        .unwrap();
    let ids = tok
        .encode(&prompt_text(DESCRIPTION, LYRICS), false)
        .unwrap();
    let mut uncond = ids.clone();
    let n = uncond.len();
    uncond[1..n - 2].iter_mut().for_each(|t| *t = AUDIO_CFG);
    let b = backend().await;
    if b.accelerator().is_none() {
        eprintln!("no accelerator: skipped");
        return;
    }
    let p = LlmPipelines::compile(&b).await.unwrap();
    let ws = Workspace::new(b.clone(), Arc::clone(res.arbiter()));
    let w = ArWeights::load(&b, &res).await.unwrap();
    let ar = Ar {
        w: &w,
        residency: &res,
        backend: &b,
        p: &p,
        ws: &ws,
    };
    const FRAMES: usize = 40;
    let mut runs = Vec::new();
    for host_depth in [true, false] {
        let mut frames = Frames(Vec::new());
        let out = ar
            .generate(
                &ArSpec {
                    text_ids: [&ids, &uncond],
                    max_frames: FRAMES,
                    seed: 11,
                    force: None,
                    tap_head: 0,
                    host_depth,
                },
                &mut frames,
            )
            .await
            .unwrap();
        eprintln!("host_depth {host_depth}: {}", out.times);
        runs.push(out.codes);
        ws.drain_pool();
        res.evict_all_and_free(&*b);
    }
    let same = runs[0]
        .iter()
        .zip(runs[1].iter())
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!("frames identical before the runs part: {same} of {FRAMES}");
    assert_eq!(runs[0][0], runs[1][0], "the first frame's codes");
}

#[tokio::test(flavor = "current_thread")]
async fn minimax_music_ar_parity() {
    let Some(d) = parity_dir() else {
        eprintln!("THINFER_MUSIC_PARITY not set / no tensors: skipped");
        return;
    };
    let Some(tp) = path(role::TOKENIZER) else {
        eprintln!("tokenizer not cached: skipped");
        return;
    };

    // Prompt ids: the conditional row, and its CFG copy.
    let tok = thinfer_native::tokenizer::HfTokenizer::from_path(tp)
        .await
        .unwrap();
    let ids = tok
        .encode(&prompt_text(DESCRIPTION, LYRICS), false)
        .unwrap();
    let (ref_ids, shape) = i32s(&d.join("text_ids.npy"));
    let len = shape[1];
    let want: Vec<u32> = ref_ids[..len].iter().map(|&v| v as u32).collect();
    assert_eq!(ids, want, "prompt token ids");
    let mut uncond = ids.clone();
    let n = uncond.len();
    uncond[1..n - 2].iter_mut().for_each(|t| *t = AUDIO_CFG);
    let want_u: Vec<u32> = ref_ids[len..].iter().map(|&v| v as u32).collect();
    assert_eq!(uncond, want_u, "CFG row ids");

    let Some(res) = residency().await else {
        eprintln!("model files not cached: skipped");
        return;
    };
    let b = backend().await;
    let p = LlmPipelines::compile(&b).await.unwrap();
    let ws = Workspace::new(b.clone(), Arc::clone(res.arbiter()));
    let w = ArWeights::load(&b, &res).await.unwrap();
    let ar = Ar {
        w: &w,
        residency: &res,
        backend: &b,
        p: &p,
        ws: &ws,
    };
    let (codes, cshape) = i32s(&d.join("codes_all.npy"));
    let force: Vec<[u32; CODEBOOKS]> = codes
        .chunks(cshape[1])
        .map(|c| std::array::from_fn(|i| c[i] as u32))
        .collect();
    let taps = npy(&d.join("head_logits.npy")).1[0];
    let mut frames = Frames(Vec::new());
    let t0 = std::time::Instant::now();
    let out = ar
        .generate(
            &ArSpec {
                text_ids: [&ids, &uncond],
                max_frames: force.len(),
                seed: 0,
                force: Some(&force),
                tap_head: taps,
                host_depth: false,
            },
            &mut frames,
        )
        .await
        .unwrap();
    let emitted = out.codes.len();
    eprintln!(
        "{emitted} frames in {:.1} s ({:.2} s/frame)",
        t0.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64() / (emitted + 1) as f64
    );
    eprintln!("{}", out.times);

    let (c, e) = compare(&out.prefill_last, &f32s(&d.join("prefill_last.npy")));
    eprintln!("prefill last hidden: corr {c:.6} rel {e:.4}");
    assert!(c > 0.999 && e < 0.05, "prefill last hidden");

    let ref_heads = f32s(&d.join("head_logits.npy"));
    let per = 2 * HEAD_ROWS;
    for (i, ours) in out.head_taps.iter().enumerate() {
        let want = &ref_heads[i * per..(i + 1) * per];
        let (c, e) = compare(ours, want);
        let top = |v: &[f32]| {
            v[..HEAD_ROWS]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(j, _)| j)
                .unwrap()
        };
        eprintln!(
            "head logits step {i}: corr {c:.6} rel {e:.4} argmax {} vs {}",
            top(ours),
            top(want)
        );
        assert!(c > 0.999 && e < 0.05, "head logits step {i}");
    }

    let ref_hid = f32s(&d.join("hiddens.npy"));
    assert_eq!(frames.0.len(), ref_hid.len(), "emitted frames");
    let h = LM.hidden as usize;
    let mut worst = (f64::MAX, 0.0f64, 0usize, 0usize);
    for f in 0..emitted {
        for k in 0..CODEBOOKS {
            let at = f * FRAME_HIDDEN + k * h;
            let (c, e) = compare(&frames.0[at..at + h], &ref_hid[at..at + h]);
            if c < worst.0 {
                worst = (c, e, f, k);
            }
        }
    }
    eprintln!(
        "frame hiddens: worst corr {:.6} rel {:.4} (frame {}, part {})",
        worst.0, worst.1, worst.2, worst.3
    );
    assert!(worst.0 > 0.995, "frame hiddens");
}

/// The flow-matching DiT on the reference's first window: its condition
/// (`cond`) and pinned noise, the guided pair (CFG 1.7, unconditional =
/// zero condition) and Euler steps 0 and 1 vs `latents_step{0,1}`.
#[tokio::test(flavor = "current_thread")]
async fn minimax_music_dit_parity() {
    use thinfer_core::quant::QuantKind;
    use thinfer_models::minimax_music::dit::{COND, Dit, DitPipelines, LATENT};
    let Some(d) = parity_dir() else {
        eprintln!("THINFER_MUSIC_PARITY not set / no tensors: skipped");
        return;
    };
    let Some(res) = residency().await else {
        eprintln!("model files not cached: skipped");
        return;
    };
    let b = backend().await;
    let p = DitPipelines::compile(&b, QuantKind::Q8_0).await.unwrap();
    let ws = Workspace::new(b.clone(), Arc::clone(res.arbiter()));
    let dit = Dit::new(&res).await.unwrap();
    let cond = f32s(&d.join("cond.npy"));
    let (noise_b, nshape) = npy(&d.join("noise.npy"));
    let noise: Vec<f32> = bytemuck::pod_collect_to_vec(&noise_b);
    let l = nshape[2];
    let (c, lat) = (COND as usize, LATENT as usize);
    assert_eq!(cond.len(), l * c, "cond rows");
    let ts = f32s(&d.join("timesteps.npy"));
    let sig = f32s(&d.join("sigmas.npy"));
    // Latents channel-major `[128, l]` as in the reference.
    let mut latents = noise;
    for step in 0..2 {
        let mut x = vec![0f32; 2 * l * (2 * lat + c)];
        for q in 0..2 {
            for i in 0..l {
                let row = &mut x[(q * l + i) * (2 * lat + c)..(q * l + i + 1) * (2 * lat + c)];
                for ch in 0..lat {
                    row[ch] = latents[ch * l + i];
                }
                if q == 0 {
                    row[2 * lat..].copy_from_slice(&cond[i * c..(i + 1) * c]);
                }
            }
        }
        let t0 = std::time::Instant::now();
        let v = dit
            .forward(&b, &res, &ws, &p, &x, ts[step], 2, l as u32)
            .await
            .unwrap();
        eprintln!("dit step {step}: {:.2} s", t0.elapsed().as_secs_f64());
        let dt = sig[step + 1] - sig[step];
        for ch in 0..lat {
            for i in 0..l {
                let (vc, vu) = (v[i * lat + ch], v[(l + i) * lat + ch]);
                latents[ch * l + i] += dt * (vu + (vc - vu) * 1.7);
            }
        }
        let want = f32s(&d.join(format!("latents_step{step}.npy")));
        let (corr, rel) = compare(&latents, &want);
        eprintln!("latents after step {step}: corr {corr:.6} rel {rel:.4}");
        assert!(corr > 0.999 && rel < 0.02, "latents after step {step}");
    }
}

/// A whole short song through [`MusicModel::generate`] (sampled, not forced:
/// there is no reference to match). Checks the windows stream in order and
/// tile the song, and writes `song.wav` to `THINFER_MUSIC_OUT` to listen to.
/// Gated on `THINFER_MUSIC_OUT` (minutes of GPU).
#[tokio::test(flavor = "current_thread")]
async fn minimax_music_song() {
    use thinfer_models::minimax_music::pipeline::{MusicModel, MusicParams, MusicSink};
    use thinfer_models::minimax_music::{DEFAULT_GUIDANCE, DEFAULT_STEPS, SAMPLE_RATE};
    let Some(out) = std::env::var("THINFER_MUSIC_OUT").ok().map(PathBuf::from) else {
        eprintln!("THINFER_MUSIC_OUT not set: skipped");
        return;
    };
    let seconds: f32 = std::env::var("THINFER_MUSIC_SECONDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10.0);
    let (Some(tp), Some(res)) = (path(role::TOKENIZER), residency().await) else {
        eprintln!("model files not cached: skipped");
        return;
    };
    let tok = thinfer_native::tokenizer::HfTokenizer::from_path(tp)
        .await
        .unwrap();
    let ids = tok
        .encode(&prompt_text(DESCRIPTION, LYRICS), false)
        .unwrap();
    let mut uncond = ids.clone();
    let n = uncond.len();
    uncond[1..n - 2].iter_mut().for_each(|t| *t = AUDIO_CFG);
    let model = MusicModel::load(backend().await, res).await.unwrap();

    struct Sink {
        streamed: usize,
        t0: std::time::Instant,
    }
    impl MusicSink for Sink {
        fn frame(&mut self, frames: usize, max: usize) -> bool {
            if frames.is_multiple_of(50) || frames == max {
                eprintln!(
                    "frame {frames}/{max} at {:.0} s",
                    self.t0.elapsed().as_secs_f64()
                );
            }
            true
        }
        fn step(&mut self, window: usize, windows: usize, step: u32, steps: u32) -> bool {
            if step == steps {
                eprintln!(
                    "window {}/{windows} at {:.0} s",
                    window + 1,
                    self.t0.elapsed().as_secs_f64()
                );
            }
            true
        }
        fn audio(&mut self, samples: [&[f32]; 2]) -> bool {
            assert_eq!(samples[0].len(), samples[1].len());
            self.streamed += samples[0].len();
            true
        }
    }
    let mut sink = Sink {
        streamed: 0,
        t0: std::time::Instant::now(),
    };
    let song = model
        .generate(
            &MusicParams {
                text_ids: [&ids, &uncond],
                seconds,
                seed: 7,
                steps: DEFAULT_STEPS,
                guidance: DEFAULT_GUIDANCE,
            },
            &mut sink,
        )
        .await
        .unwrap();
    let len = song[0].len();
    eprintln!(
        "{:.2} s of audio in {:.0} s",
        len as f64 / SAMPLE_RATE as f64,
        sink.t0.elapsed().as_secs_f64()
    );
    assert_eq!(sink.streamed, len, "streamed windows tile the song");
    let rms = (song[0].iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / len as f64).sqrt();
    eprintln!("left rms {rms:.4}");
    assert!(rms > 0.01, "not silence");
    std::fs::create_dir_all(&out).unwrap();
    let wav = thinfer_app_wav(&song, SAMPLE_RATE);
    std::fs::write(out.join("song.wav"), wav).unwrap();
}

/// 16-bit PCM WAV of interleaved channels.
fn thinfer_app_wav(ch: &[Vec<f32>; 2], rate: u32) -> Vec<u8> {
    let n = ch[0].len();
    let data = (n * 4) as u32;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 4).to_le_bytes());
    b.extend_from_slice(&4u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for i in 0..n {
        for c in ch {
            b.extend_from_slice(&((c[i].clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
        }
    }
    b
}

/// The condition encoder on the reference's frame hiddens (first window) vs
/// `cond`, and the Flow-VAE decoder on the reference's final latents vs `wav`.
#[tokio::test(flavor = "current_thread")]
async fn minimax_music_cond_vocoder_parity() {
    use thinfer_models::common::bigvgan::BigVganPipelines;
    use thinfer_models::minimax_music::cond::ConditionEncoder;
    use thinfer_models::minimax_music::vocoder::Vocoder;
    let Some(d) = parity_dir() else {
        eprintln!("THINFER_MUSIC_PARITY not set / no tensors: skipped");
        return;
    };
    let Some(res) = residency().await else {
        eprintln!("model files not cached: skipped");
        return;
    };
    let b = backend().await;
    let pl = BigVganPipelines::compile_with(&b, "music.conv", thinfer_core::ops::WeightDtype::F32)
        .await
        .unwrap();
    let ws = Workspace::new(b.clone(), Arc::clone(res.arbiter()));
    let hid = f32s(&d.join("hiddens.npy"));
    let frames = (hid.len() / FRAME_HIDDEN).min(200);
    let cond = ConditionEncoder::new(&res).await.unwrap();
    let got = cond
        .encode(&b, &res, &ws, &pl, &hid[..frames * FRAME_HIDDEN])
        .await
        .unwrap();
    let (c, e) = compare(&got, &f32s(&d.join("cond.npy")));
    eprintln!("condition: corr {c:.6} rel {e:.4}");
    assert!(c > 0.9999 && e < 0.01, "condition");

    let voc = Vocoder::new(&res).await.unwrap();
    let lat = f32s(&d.join("latents_step29.npy"));
    let [l, r] = voc.decode(&b, &res, &ws, &pl, &lat).await.unwrap();
    let want = f32s(&d.join("wav.npy"));
    let n = want.len() / 2;
    assert_eq!(l.len(), n, "samples");
    for (ch, (ours, w)) in [(&l, &want[..n]), (&r, &want[n..])].into_iter().enumerate() {
        let (c, e) = compare(ours, w);
        eprintln!("waveform ch {ch}: corr {c:.6} rel {e:.4}");
        assert!(c > 0.999 && e < 0.05, "waveform ch {ch}");
    }
}
