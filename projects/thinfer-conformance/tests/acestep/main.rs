//! ACE-Step 1.5 turbo parity vs the official pipeline (`scratch` pyref
//! `dump_ref.py`, bf16 on the GPU, no planning LM): the prompt ids, the
//! caption encoder, the condition encoder, every DiT step (fed the
//! reference's own inputs), the VAE, and a whole song from the reference's
//! noise. Gated on `acestep-e2e`; needs the model files in the HF cache and
//! the dump in `THINFER_ACESTEP_PARITY` (skips otherwise).

#![cfg(feature = "acestep-e2e")]

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
use thinfer_core::format::safetensors::SafetensorsSource;
use thinfer_core::policy::ResidencyBudget;
use thinfer_core::residency::WeightResidency;
use thinfer_core::tokenizer::Tokenizer;
use thinfer_core::workspace::Workspace;
use thinfer_models::acestep::codes::{AudioTokenizer, Detokenizer, FSQ_LEVELS};
use thinfer_models::acestep::cond::ConditionEncoder;
use thinfer_models::acestep::dit::{CONTEXT, Dit, DitTaps};
use thinfer_models::acestep::layer::block_cfgs;
use thinfer_models::acestep::lm::{CODE_ROWS, Planner, Sampling, TokenRule, VOCAB, token};
use thinfer_models::acestep::manifest::{MANIFEST, role};
use thinfer_models::acestep::pipeline::{AceModel, SongParams, SongSink, silence_from_pt};
use thinfer_models::acestep::prompt::{
    DIT_INSTRUCTION, Metas, UNKNOWN_LANGUAGE, caption_prompt, lyrics_prompt,
};
use thinfer_models::acestep::source::{Composed, compose};
use thinfer_models::acestep::text::TextEncoder;
use thinfer_models::acestep::vae::{Tiling, Vae};
use thinfer_models::acestep::{LATENT_DIM, LATENT_HOP};
use thinfer_models::common::bigvgan::BigVganPipelines;
use thinfer_models::common::block::BlockPipelines;
use thinfer_models::common::dac::DacEncoder;
use thinfer_models::llm::kernels::LlmPipelines;
use thinfer_native::MmapFileOpener;

/// The reference's prompt (`fx_desc.txt`, `fx_lyrics.txt`), 30 s, seed 7.
const CAPTION: &str = "upbeat indie pop, bright electric guitar, warm female vocals, punchy drums";
const LYRICS: &str = "[verse]\nMorning light across the kitchen floor\nCoffee cooling by the open door\n\n[chorus]\nWe keep on running, running into the sun\nWe keep on singing till the day is done";
const SECONDS: u32 = 30;

type Src = Composed<SafetensorsSource<MmapFileOpener>>;

/// The reference dump: name -> (shape, f32 values; integers widened).
struct Dump(HashMap<String, (Vec<usize>, Vec<f32>)>);

impl Dump {
    fn load() -> Option<Self> {
        let d = PathBuf::from(std::env::var("THINFER_ACESTEP_PARITY").ok()?);
        let bytes = std::fs::read(d.join("dump.safetensors")).ok()?;
        let st = safetensors::SafeTensors::deserialize(&bytes).expect("dump");
        let mut m = HashMap::new();
        for (name, view) in st.tensors() {
            let v: Vec<f32> = match view.dtype() {
                safetensors::Dtype::F32 => bytemuck::pod_collect_to_vec(view.data()),
                safetensors::Dtype::I64 => view
                    .data()
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as f32)
                    .collect(),
                t => panic!("{name}: dtype {t:?}"),
            };
            m.insert(name, (view.shape().to_vec(), v));
        }
        Some(Self(m))
    }

    fn get(&self, name: &str) -> &[f32] {
        &self
            .0
            .get(name)
            .unwrap_or_else(|| panic!("dump has no {name}"))
            .1
    }

    fn ids(&self, name: &str) -> Vec<u32> {
        self.get(name).iter().map(|&v| v as u32).collect()
    }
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

fn check(what: &str, ours: &[f32], want: &[f32], corr: f64, rel: f64) {
    let (c, e) = compare(ours, want);
    eprintln!("{what}: corr {c:.6} rel {e:.4}");
    assert!(c > corr && e < rel, "{what}: corr {c} rel {e}");
}

fn path(r: &str) -> Option<PathBuf> {
    thinfer_native::cache::resolve(MANIFEST.get(r)?)
}

async fn st(r: &str) -> Option<SafetensorsSource<MmapFileOpener>> {
    let opener = MmapFileOpener::new(&path(r)?).await.expect("mmap");
    Some(SafetensorsSource::open(opener).await.expect("parse"))
}

/// `THINFER_ACESTEP_XL`: the XL turbo DiT (its dump in
/// `THINFER_ACESTEP_PARITY`), else turbo's.
fn xl() -> bool {
    std::env::var("THINFER_ACESTEP_XL").is_ok()
}

async fn residency() -> Option<WeightResidency<Src>> {
    let mut dit = Vec::new();
    let roles: &[&str] = if xl() { &[role::XL_DIT] } else { &[role::DIT] };
    for r in roles {
        dit.push(st(r).await?);
    }
    let src = compose(dit, st(role::TEXT).await?, st(role::VAE).await?, None);
    Some(WeightResidency::new(
        src,
        ResidencyBudget {
            ram_bytes: if xl() { 16 << 30 } else { 12 << 30 },
            vram_bytes: std::env::var("THINFER_ACESTEP_VRAM_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(6 << 30, |mb| mb << 20),
        },
    ))
}

async fn backend() -> Arc<WgpuBackend> {
    Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    )
}

fn metas() -> Metas {
    Metas {
        seconds: SECONDS,
        ..Metas::default()
    }
}

/// Prompt ids, then each stage on the reference's own inputs.
#[tokio::test(flavor = "current_thread")]
async fn acestep_stage_parity() {
    let Some(d) = Dump::load() else {
        eprintln!("THINFER_ACESTEP_PARITY not set / no dump: skipped");
        return;
    };
    let Some(tp) = path(role::TEXT_TOKENIZER) else {
        eprintln!("tokenizer not cached: skipped");
        return;
    };
    let tok = thinfer_native::tokenizer::HfTokenizer::from_path(tp)
        .await
        .unwrap();
    let caption_ids = tok
        .encode(&caption_prompt(DIT_INSTRUCTION, CAPTION, &metas()), true)
        .unwrap();
    assert_eq!(caption_ids, d.ids("text0.ids"), "caption ids");
    let lyric_ids = tok
        .encode(&lyrics_prompt(LYRICS, UNKNOWN_LANGUAGE), true)
        .unwrap();
    assert_eq!(lyric_ids, d.ids("embed1.ids"), "lyric ids");

    let Some(res) = residency().await else {
        eprintln!("model files not cached: skipped");
        return;
    };
    let b = backend().await;
    let ws = Workspace::new(b.clone(), Arc::clone(res.arbiter()));
    let llm = LlmPipelines::compile(&b).await.unwrap();
    let bp = BlockPipelines::compile(&b, &block_cfgs()).await.unwrap();

    let text = TextEncoder::load(&b, &res).await.unwrap();
    let caption = text
        .encode(&b, &res, &llm, &ws, &caption_ids)
        .await
        .unwrap();
    check("caption hidden", &caption, d.get("text0.out"), 0.999, 0.03);
    let lyrics = text.embed(&res, &lyric_ids).await.unwrap();
    check(
        "lyric embeddings",
        &lyrics,
        d.get("embed1.out"),
        0.9999,
        0.01,
    );

    let t0 = std::time::Instant::now();
    let cond = ConditionEncoder::new(&res).unwrap();
    let packed = cond
        .encode(
            &b,
            &res,
            &ws,
            &bp,
            d.get("enc.text_hidden_states"),
            d.get("enc.lyric_hidden_states"),
            d.get("enc.refer_audio_acoustic_hidden_states_packed"),
        )
        .await
        .unwrap();
    eprintln!("condition encoder {:.2} s", t0.elapsed().as_secs_f64());
    let lyric_len = d.0["enc.lyric_out"].0[1] * 2048;
    check(
        "lyric encoder",
        &packed[..lyric_len],
        d.get("enc.lyric_out"),
        0.999,
        0.05,
    );
    // XL's reference ran in bf16 on the CPU (its DiT does not fit the GPU
    // in the reference), whose kernels round differently from the GPU run
    // turbo's bound was measured on: 0.9979 on the one-row timbre output.
    let (tc, te) = if xl() { (0.997, 0.08) } else { (0.999, 0.05) };
    check(
        "timbre encoder",
        &packed[lyric_len..lyric_len + 2048],
        d.get("enc.timbre_out"),
        tc,
        te,
    );
    check("packed condition", &packed, d.get("enc.out"), 0.999, 0.05);

    let dit = Dit::new(&res).await.unwrap();
    let c = dit
        .condition(&b, &res, &ws, &bp, d.get("enc.out"))
        .await
        .unwrap();
    let ctx = d.get("dec.context");
    assert_eq!(ctx.len() % CONTEXT, 0);
    // Step 0's intermediates, all reported before any verdict.
    {
        let emb = c.embedded(&b, &bp).await.unwrap();
        let mut taps = DitTaps::default();
        dit.forward_taps(
            &b,
            &res,
            &ws,
            &bp,
            &c,
            ctx,
            d.get("dec0.x"),
            d.get("dec0.t")[0],
            Some(&mut taps),
        )
        .await
        .unwrap();
        let mut pairs: Vec<(String, &[f32], &[f32])> = vec![
            ("condition embedder".into(), &emb, d.get("dec0.cond_emb")),
            ("temb t".into(), &taps.temb_t, d.get("dec0.temb_t")),
            (
                "timestep_proj t".into(),
                &taps.proj_t,
                d.get("dec0.tproj_t"),
            ),
            ("proj_in".into(), &taps.proj_in, d.get("dec0.proj_in")),
        ];
        for l in (0..taps.layers.len()).filter(|l| d.0.contains_key(&format!("dec0.layer{l}"))) {
            pairs.push((
                format!("layer {l}"),
                &taps.layers[l],
                d.get(&format!("dec0.layer{l}")),
            ));
        }
        // Stacked layers drift apart the way any two bf16 stacks do (each
        // layer's rounding amplified by the ones after it): reported, and
        // judged per layer on the reference's own inputs below.
        let mut bad: Vec<String> = pairs
            .iter()
            .filter_map(|(what, ours, want)| {
                let (cr, e) = compare(ours, want);
                eprintln!("step 0 {what}: corr {cr:.6} rel {e:.4}");
                (!what.starts_with("layer") && (cr < 0.999 || e > 0.05)).then(|| what.clone())
            })
            .collect();
        // Each layer on the reference's own input to it.
        for k in 1..taps.layers.len() {
            let (Some(prev), Some(want)) = (
                d.0.get(&format!("dec0.layer{}", k - 1)),
                d.0.get(&format!("dec0.layer{k}")),
            ) else {
                continue;
            };
            let mut iso = DitTaps {
                inject: Some((k, prev.1.clone())),
                ..DitTaps::default()
            };
            dit.forward_taps(
                &b,
                &res,
                &ws,
                &bp,
                &c,
                ctx,
                d.get("dec0.x"),
                d.get("dec0.t")[0],
                Some(&mut iso),
            )
            .await
            .unwrap();
            let (cr, e) = compare(&iso.layers[k], &want.1);
            // The residual carries the input: also the layer's own update.
            let ours: Vec<f32> = iso.layers[k]
                .iter()
                .zip(&prev.1)
                .map(|(a, b)| a - b)
                .collect();
            let theirs: Vec<f32> = want.1.iter().zip(&prev.1).map(|(a, b)| a - b).collect();
            let (cu, eu) = compare(&ours, &theirs);
            eprintln!(
                "isolated layer {k}: corr {cr:.6} rel {e:.4}; update corr {cu:.6} rel {eu:.4}"
            );
            // XL against its CPU-bf16 reference: 31 of 32 layers' updates at
            // 0.9990+, layer 23 0.99887 (the timbre stage's rounding gap).
            let min = if xl() { 0.998 } else { 0.999 };
            if cu < min || eu > 0.05 {
                bad.push(format!("isolated layer {k}"));
            }
            ws.drain_pool();
        }
        assert!(bad.is_empty(), "step 0 taps off: {bad:?}");
        ws.drain_pool();
    }
    for i in 0..8 {
        let t = d.get(&format!("dec{i}.t"))[0];
        let t0 = std::time::Instant::now();
        let v = dit
            .forward(&b, &res, &ws, &bp, &c, ctx, d.get(&format!("dec{i}.x")), t)
            .await
            .unwrap();
        eprintln!("step {i} (t {t}) {:.2} s", t0.elapsed().as_secs_f64());
        // The whole stack's bf16 drift (see the isolated layers above).
        check(
            &format!("velocity step {i}"),
            &v,
            d.get(&format!("dec{i}.v")),
            0.97,
            0.25,
        );
        ws.drain_pool();
    }

    // The VAE, on the reference's windows.
    let conv =
        BigVganPipelines::compile_with(&b, "acestep.vae", thinfer_core::ops::WeightDtype::F32)
            .await
            .unwrap();
    let vae = Vae::new(&res).await.unwrap();
    let lat = d.get("gen.target_latents");
    let t0 = std::time::Instant::now();
    let [l, r] = vae
        .decode(&b, &res, &ws, &conv, lat, Tiling::REFERENCE, &mut |_, _| {
            true
        })
        .await
        .unwrap();
    eprintln!("vae {:.2} s", t0.elapsed().as_secs_f64());
    // The reference's windows, trimmed to their cores the same way.
    let frames = lat.len() / LATENT_DIM;
    let (mut wl, mut wr) = (Vec::new(), Vec::new());
    let t = Tiling::REFERENCE;
    for i in 0..frames.div_ceil(t.core) {
        let (cs, ce) = (i * t.core, ((i + 1) * t.core).min(frames));
        let wsart = cs.saturating_sub(t.overlap);
        let wav = d.get(&format!("vae{i}.wav"));
        let len = wav.len() / 2;
        let keep = (cs - wsart) * LATENT_HOP..(ce - wsart) * LATENT_HOP;
        wl.extend_from_slice(&wav[..len][keep.clone()]);
        wr.extend_from_slice(&wav[len..][keep]);
    }
    check("vae left", &l, &wl, 0.999, 0.05);
    check("vae right", &r, &wr, 0.999, 0.05);
}

/// The cover tokenizer (`dump_tok.py`): the reference's 75 codes of the
/// encoder dump's posterior means. A code is six digits rounded at bin
/// edges, so rounding flips a few: the reference's own f32 run matches its
/// bf16 dump on 68/75 (`tok_drift.py`), ours 67/75, the rest a level or
/// two off.
#[tokio::test(flavor = "current_thread")]
async fn acestep_tokenizer_parity() {
    let Some(dir) = std::env::var("THINFER_ACESTEP_PARITY").ok() else {
        eprintln!("THINFER_ACESTEP_PARITY not set: skipped");
        return;
    };
    let Ok(bytes) = std::fs::read(PathBuf::from(dir).join("tok.safetensors")) else {
        eprintln!("no tok.safetensors: skipped");
        return;
    };
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let latents: Vec<f32> = bytemuck::pod_collect_to_vec(st.tensor("latents").unwrap().data());
    let want: Vec<u32> = st
        .tensor("codes")
        .unwrap()
        .data()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()) as u32)
        .collect();
    let Some(res) = residency().await else {
        eprintln!("model files not cached: skipped");
        return;
    };
    let b = backend().await;
    let ws = Workspace::new(b.clone(), Arc::clone(res.arbiter()));
    let bp = BlockPipelines::compile(&b, &block_cfgs()).await.unwrap();
    let tok = AudioTokenizer::new(&res).await.unwrap();
    let got = tok.codes(&b, &res, &ws, &bp, &latents).await.unwrap();
    assert_eq!(got.len(), want.len());
    let digits = |c: u32| -> [i32; 6] {
        let mut r = c;
        std::array::from_fn(|i| {
            let l = FSQ_LEVELS[i];
            let d = r % l;
            r /= l;
            d as i32
        })
    };
    let exact = got.iter().zip(&want).filter(|(a, b)| a == b).count();
    let worst = got
        .iter()
        .zip(&want)
        .map(|(&a, &b)| {
            let (x, y) = (digits(a), digits(b));
            (0..6).map(|i| (x[i] - y[i]).abs()).sum::<i32>()
        })
        .max()
        .unwrap();
    eprintln!(
        "codes exact {exact}/{} worst digit distance {worst}",
        want.len()
    );
    assert!(exact * 100 >= want.len() * 85, "under 85% exact");
    assert!(worst <= 2, "a code off by more than two levels");
}

/// The VAE encoder's raw posterior on a fixed 15 s clip (`dump_vae_enc.py`).
#[tokio::test(flavor = "current_thread")]
async fn acestep_vae_encoder_parity() {
    let Some(dir) = std::env::var("THINFER_ACESTEP_PARITY").ok() else {
        eprintln!("THINFER_ACESTEP_PARITY not set: skipped");
        return;
    };
    let Ok(bytes) = std::fs::read(PathBuf::from(dir).join("vae_enc.safetensors")) else {
        eprintln!("no vae_enc.safetensors: skipped");
        return;
    };
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let f = |n: &str| -> Vec<f32> { bytemuck::pod_collect_to_vec(st.tensor(n).unwrap().data()) };
    let Some(res) = residency().await else {
        eprintln!("model files not cached: skipped");
        return;
    };
    let b = backend().await;
    let ws = Workspace::new(b.clone(), Arc::clone(res.arbiter()));
    let conv =
        BigVganPipelines::compile_with(&b, "acestep.vae", thinfer_core::ops::WeightDtype::F32)
            .await
            .unwrap();
    let enc = DacEncoder::new(&res, &thinfer_models::acestep::vae::ENCODER)
        .await
        .unwrap();
    let t0 = std::time::Instant::now();
    let post = enc.encode(&b, &res, &ws, &conv, &f("clip")).await.unwrap();
    eprintln!("encoder {:.2} s", t0.elapsed().as_secs_f64());
    // Against the reference encoder in f32 (ours runs f32; the reference's
    // bf16 run is itself 0.996 / rel 0.088 off its f32 one).
    let want = f("posterior_f32");
    let half = want.len() / 2;
    check(
        "posterior means",
        &post[..half],
        &want[..half],
        0.9999,
        0.01,
    );
    check(
        "posterior scales",
        &post[half..],
        &want[half..],
        0.9999,
        0.01,
    );
}

/// Teacher forcing: allows only the next recorded token, scoring it first
/// (its log-probability, and whether it was the argmax).
struct Force {
    toks: Vec<u32>,
    at: usize,
    logp: Vec<f64>,
    top1: usize,
}

impl TokenRule for Force {
    fn mask(&mut self, base: u32, logits: &mut [f32]) -> Result<(), String> {
        let want = (self.toks[self.at] - base) as usize;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = max
            + logits
                .iter()
                .map(|&l| (l as f64 - max).exp())
                .sum::<f64>()
                .ln();
        self.logp.push(logits[want] as f64 - lse);
        if logits[want] as f64 >= max {
            self.top1 += 1;
        }
        for (i, l) in logits.iter_mut().enumerate() {
            if i != want {
                *l = f32::NEG_INFINITY;
            }
        }
        Ok(())
    }

    fn accept(&mut self, _tok: u32) -> Result<Vec<u32>, String> {
        self.at += 1;
        Ok(Vec::new())
    }

    fn finished(&self) -> bool {
        self.at == self.toks.len()
    }
}

/// The planner on the reference's recorded plan and codes (teacher forced),
/// and the detokenizer on its codes. `THINFER_ACESTEP_LM_PARITY`: the dump
/// of a run with the planner (`dump_ref.py ... lm`).
#[tokio::test(flavor = "current_thread")]
async fn acestep_planner_parity() {
    let Some(dir) = std::env::var("THINFER_ACESTEP_LM_PARITY")
        .ok()
        .map(PathBuf::from)
    else {
        eprintln!("THINFER_ACESTEP_LM_PARITY not set: skipped");
        return;
    };
    let calls: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("lm_calls.json")).unwrap()).unwrap();
    let bytes = std::fs::read(dir.join("dump.safetensors")).unwrap();
    let dump = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let hints: Vec<f32> =
        bytemuck::pod_collect_to_vec(dump.tensor("gen.precomputed_lm_hints_25Hz").unwrap().data());
    let (Some(tp), Some(lm)) = (path(role::LM_TOKENIZER), st(role::LM).await) else {
        eprintln!("planner files not cached: skipped");
        return;
    };
    let src = compose(
        vec![st(role::DIT).await.unwrap()],
        st(role::TEXT).await.unwrap(),
        st(role::VAE).await.unwrap(),
        Some(lm),
    );
    let res = WeightResidency::new(
        src,
        ResidencyBudget {
            ram_bytes: 12 << 30,
            vram_bytes: 6 << 30,
        },
    );
    let tok = thinfer_native::tokenizer::HfTokenizer::from_path(tp)
        .await
        .unwrap();
    let b = backend().await;
    let ws = Workspace::new(b.clone(), Arc::clone(res.arbiter()));
    let llm = LlmPipelines::compile(&b).await.unwrap();
    let planner = Planner::load(&b, &res).await.unwrap();
    let text = |v: &serde_json::Value| v.as_str().unwrap().to_string();

    // Pass 1: the recorded think block after the recorded prompt.
    let prompt = tok.encode(&text(&calls[0]["prompt"]), false).unwrap();
    let think = text(&calls[1]["cfg"]["cot_text"]);
    let forced = tok.encode(&think, false).unwrap();
    let mut rule = Force {
        toks: forced.clone(),
        at: 0,
        logp: Vec::new(),
        top1: 0,
    };
    let s = Sampling {
        cfg: 1.0,
        ..Sampling::reference(7)
    };
    let t0 = std::time::Instant::now();
    let out = planner
        .generate(
            &b,
            &res,
            &llm,
            &ws,
            &prompt,
            None,
            0..VOCAB,
            forced.len(),
            &mut rule,
            &s,
            &mut |_| true,
        )
        .await
        .unwrap();
    assert_eq!(&out[..], &forced[..]);
    let mean = rule.logp.iter().sum::<f64>() / rule.logp.len() as f64;
    eprintln!(
        "plan pass: {} tokens in {:.1} s, mean log-prob {mean:.3}, argmax agreement {:.3}",
        forced.len(),
        t0.elapsed().as_secs_f64(),
        rule.top1 as f64 / forced.len() as f64
    );
    // The reference model scores its own plan -0.178 (argmax 0.914;
    // `lm_logprob.py`): ours must land with it.
    assert!(
        (mean - -0.178).abs() < 0.05,
        "plan log-prob {mean} vs the reference's -0.178"
    );
    ws.drain_pool();

    // Pass 2: the recorded codes, guided.
    let cond = tok.encode(&text(&calls[1]["prompt"]), false).unwrap();
    let uncond = tok.encode(&text(&calls[1]["uncond"]), false).unwrap();
    let codes_text = text(&calls[1]["output"]);
    let mut codes_tok = tok.encode(&codes_text, false).unwrap();
    codes_tok.retain(|&t| t >= token::AUDIO_CODE_0);
    let mut rule = Force {
        toks: codes_tok.clone(),
        at: 0,
        logp: Vec::new(),
        top1: 0,
    };
    let t0 = std::time::Instant::now();
    planner
        .generate(
            &b,
            &res,
            &llm,
            &ws,
            &cond,
            Some(&uncond),
            CODE_ROWS,
            codes_tok.len(),
            &mut rule,
            &Sampling::reference(7),
            &mut |_| true,
        )
        .await
        .unwrap();
    let mean = rule.logp.iter().sum::<f64>() / rule.logp.len() as f64;
    eprintln!(
        "codes pass: {} codes in {:.1} s, mean log-prob {mean:.3}, argmax agreement {:.3}",
        codes_tok.len(),
        t0.elapsed().as_secs_f64(),
        rule.top1 as f64 / codes_tok.len() as f64
    );
    // Sampled at 0.85 under guidance 2 over 64000 codes, each is unlikely
    // even to the reference model: it scores them -7.284 (argmax 0.007;
    // chance is ln 1/64000 = -11.1). Ours must land with it.
    assert!(
        (mean - -7.284).abs() < 0.1,
        "codes log-prob {mean} vs the reference's -7.284"
    );
    ws.drain_pool();

    // The detokenizer on the recorded codes.
    let bp = BlockPipelines::compile(&b, &block_cfgs()).await.unwrap();
    let detok = Detokenizer::new(&res).await.unwrap();
    let codes: Vec<u32> = codes_tok.iter().map(|&t| t - token::AUDIO_CODE_0).collect();
    let lat = detok.latents(&b, &res, &ws, &bp, &codes).await.unwrap();
    let n = lat.len().min(hints.len());
    check("code latents", &lat[..n], &hints[..n], 0.999, 0.05);
}

struct Quiet;

impl SongSink for Quiet {
    fn step(&mut self, step: u32, steps: u32) -> bool {
        eprintln!("step {step}/{steps}");
        true
    }
    fn decode(&mut self, _: usize, _: usize) -> bool {
        true
    }
}

/// A whole song from the reference's noise: final latents and audio.
#[tokio::test(flavor = "current_thread")]
async fn acestep_song_parity() {
    let Some(d) = Dump::load() else {
        eprintln!("THINFER_ACESTEP_PARITY not set / no dump: skipped");
        return;
    };
    let (Some(tp), Some(sp)) = (path(role::TEXT_TOKENIZER), path(role::SILENCE)) else {
        eprintln!("tokenizer / silence latent not cached: skipped");
        return;
    };
    let Some(res) = residency().await else {
        eprintln!("model files not cached: skipped");
        return;
    };
    let tok = thinfer_native::tokenizer::HfTokenizer::from_path(tp)
        .await
        .unwrap();
    let caption_ids = tok
        .encode(&caption_prompt(DIT_INSTRUCTION, CAPTION, &metas()), true)
        .unwrap();
    let lyric_ids = tok
        .encode(&lyrics_prompt(LYRICS, UNKNOWN_LANGUAGE), true)
        .unwrap();
    // The reference holds it in bf16: rounding only.
    let silence = silence_from_pt(&std::fs::read(sp).unwrap()).unwrap();
    check(
        "silence latent",
        &silence[..750 * LATENT_DIM],
        &d.get("silence_latent")[..750 * LATENT_DIM],
        0.99999,
        0.005,
    );
    let b = backend().await;
    let model = AceModel::load(b, res, silence, false).await.unwrap();
    let t0 = std::time::Instant::now();
    let song = model
        .generate(
            &SongParams {
                caption_ids: &caption_ids,
                lyric_ids: &lyric_ids,
                seconds: SECONDS as f32,
                seed: 7,
                steps: 8,
                shift: 1.0,
                timbre: None,
                noise: Some(d.get("gen.noise")),
                codes: None,
                repaint: None,
                tiling: Tiling::REFERENCE,
            },
            &mut Quiet,
        )
        .await
        .unwrap();
    eprintln!("song {:.1} s", t0.elapsed().as_secs_f64());
    // Step 0's bf16 drift (corr 0.98, every layer matching on its own
    // inputs) carried along the trajectory: measured 0.977.
    check(
        "final latents",
        &song.latents,
        d.get("gen.target_latents"),
        0.96,
        0.3,
    );
    if let Ok(out) = std::env::var("THINFER_ACESTEP_WAV") {
        let mut w = Vec::new();
        for (l, r) in song.audio[0].iter().zip(song.audio[1].iter()) {
            w.extend_from_slice(&((l.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
            w.extend_from_slice(&((r.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
        }
        let mut f = Vec::new();
        let n = w.len() as u32;
        f.extend_from_slice(b"RIFF");
        f.extend_from_slice(&(36 + n).to_le_bytes());
        f.extend_from_slice(b"WAVEfmt ");
        f.extend_from_slice(&16u32.to_le_bytes());
        f.extend_from_slice(&1u16.to_le_bytes());
        f.extend_from_slice(&2u16.to_le_bytes());
        f.extend_from_slice(&48_000u32.to_le_bytes());
        f.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
        f.extend_from_slice(&4u16.to_le_bytes());
        f.extend_from_slice(&16u16.to_le_bytes());
        f.extend_from_slice(b"data");
        f.extend_from_slice(&n.to_le_bytes());
        f.extend_from_slice(&w);
        std::fs::write(out, f).unwrap();
    }
}
