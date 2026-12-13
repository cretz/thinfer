//! Kimodo (Kimodo-SOMA-RP-v1.2) parity vs the reference pipeline. Gated on
//! `kimodo-e2e`; needs the files in the HF cache and the reference tensors in
//! `THINFER_KIMODO_PARITY` (skips otherwise), one dir per case from
//! `pyref_kimodo.py` (tokens, pooled mask, text embedding, noise, every DDIM
//! step, outputs) plus `stages/` from `pyref_stages.py` (schedule, per-stage
//! outputs and the CFG output of the first step).

#![cfg(feature = "kimodo-e2e")]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
use thinfer_core::format::gguf::GgufSource;
use thinfer_core::format::safetensors::SafetensorsSource;
use thinfer_core::manifest::ModelManifest;
use thinfer_core::policy::ResidencyBudget;
use thinfer_core::residency::WeightResidency;
use thinfer_core::tokenizer::Tokenizer;
use thinfer_core::workspace::Workspace;
use thinfer_models::anny::geom::{M3, V3};
use thinfer_models::kimodo::bvh::to_bvh;
use thinfer_models::kimodo::correct::{Pin, Pins};
use thinfer_models::kimodo::denoiser::Denoiser;
use thinfer_models::kimodo::manifest::{MANIFEST_Q4, MANIFEST_Q8, role};
use thinfer_models::kimodo::motion::{
    FEATS, FPS, LOCAL_ROOT, Motion, MotionStats, ROOT, Schedule, Stats, parse_npy,
};
use thinfer_models::kimodo::skeleton::{NEUTRAL77, RELAXED_HANDS77, SLICE30};
use thinfer_models::kimodo::source::llm2vec_source;
use thinfer_models::kimodo::text::{LLAMA3_8B, Llm2Vec, prompt_text};
use thinfer_models::kimodo::timeline::{TRANSITION_FRAMES, Timeline};
use thinfer_models::llm::kernels::LlmPipelines;
use thinfer_native::MmapFileOpener;

/// The reference cases: dir, prompt.
const CASES: [(&str, &str); 2] = [
    ("walk", "A person walks forward at a relaxed pace."),
    (
        "wave_turn",
        "A person turns around and waves with their right hand.",
    ),
];

fn parity_dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var("THINFER_KIMODO_PARITY").ok()?);
    d.join("walk/stages/cfg_out.npy").exists().then_some(d)
}

fn path(r: &str) -> Option<PathBuf> {
    path_in(&MANIFEST_Q8, r)
}

fn path_in(m: &ModelManifest, r: &str) -> Option<PathBuf> {
    thinfer_native::cache::resolve(m.get(r)?)
}

fn f64s(p: &Path) -> Vec<f64> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    parse_npy(&b).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// A reference dump (f32 on disk).
fn f32s(p: &Path) -> Vec<f32> {
    f64s(p).into_iter().map(|v| v as f32).collect()
}

/// A little-endian i64 `.npy` payload (token ids).
fn i64s(p: &Path) -> Vec<i64> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    assert!(
        std::str::from_utf8(&b[10..10 + hl])
            .unwrap()
            .contains("'<i8'")
    );
    b[10 + hl..]
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn compare(label: &str, exp: &[f32], got: &[f32]) -> (f64, f64) {
    assert_eq!(exp.len(), got.len(), "{label}: length");
    let (mut se, mut ee, mut gg, mut eg) = (0f64, 0f64, 0f64, 0f64);
    for (&e, &g) in exp.iter().zip(got) {
        let (e, g) = (e as f64, g as f64);
        se += (g - e) * (g - e);
        ee += e * e;
        gg += g * g;
        eg += e * g;
    }
    let rel = (se / ee.max(1e-30)).sqrt();
    let cos = eg / (ee.sqrt() * gg.sqrt()).max(1e-30);
    eprintln!(
        "[{label}] n={} rel={:.4}% cos={cos:.6}",
        exp.len(),
        rel * 100.0
    );
    (rel, cos)
}

fn stats() -> Option<MotionStats> {
    let s = |m: &str, d: &str| Stats::new(&f64s(&path(m)?), &f64s(&path(d)?)).ok();
    MotionStats::new(
        s(role::STATS_ROOT_MEAN, role::STATS_ROOT_STD)?,
        s(role::STATS_LOCAL_MEAN, role::STATS_LOCAL_STD)?,
        s(role::STATS_BODY_MEAN, role::STATS_BODY_STD)?,
    )
    .ok()
}

/// Host math against the reference (no GPU): the DDIM timestep map, one
/// DDIM step from the recorded noise + CFG output to the recorded next
/// state, and the global -> local root conversion between the stages.
#[test]
fn kimodo_host_math() {
    let Some(d) = parity_dir() else {
        eprintln!("THINFER_KIMODO_PARITY not set / no tensors: skipped");
        return;
    };
    let Some(stats) = stats() else {
        eprintln!("kimodo stats not cached: skipped");
        return;
    };
    let sched = Schedule::new(100);
    for (case, _) in CASES {
        let c = d.join(case);
        let st = c.join("stages");
        let t_map: Vec<u32> = f32s(&st.join("t_map_f32.npy"))
            .iter()
            .map(|&v| v as u32)
            .collect();
        assert_eq!(sched.t_map, t_map, "{case}: t_map");

        let mut x = f32s(&c.join("noise.npy"));
        let x0 = f32s(&st.join("cfg_out.npy"));
        sched.step(99, &mut x, &x0);
        let steps = f32s(&c.join("steps.npy"));
        let (rel, _) = compare(&format!("{case} ddim step 99"), &steps[..x.len()], &x);
        assert!(rel < 1e-5, "{case}: ddim step");

        for pass in ["cond", "uncond"] {
            let root = f32s(&st.join(format!("{pass}.root_model.out.npy")));
            assert_eq!(root.len() % ROOT, 0);
            let local = stats.global_root_to_local_root(&root);
            let want = f32s(&st.join(format!("{pass}.local_root.npy")));
            assert_eq!(want.len(), local.len() / LOCAL_ROOT * LOCAL_ROOT);
            let (rel, _) = compare(&format!("{case} {pass} local root"), &want, &local);
            assert!(rel < 1e-4, "{case} {pass}: local root");
        }
    }
}

/// Motion correction (CPU) against the reference `MotionCorrection` C++
/// build: `THINFER_KIMODO_CORRECT` from `pyref_correct.py`. The generated
/// cases run Kimodo's full post-process (correct, re-encode, somaskel77);
/// `pins` drives every pin kind through a direct `correct_motion` call.
#[test]
fn kimodo_correction() {
    let Some(d) = std::env::var("THINFER_KIMODO_CORRECT")
        .ok()
        .map(PathBuf::from)
        .filter(|d| d.join("pins/pp_local.npy").exists())
    else {
        eprintln!("THINFER_KIMODO_CORRECT not set / no tensors: skipped");
        return;
    };
    let neutral30: Vec<f64> = SLICE30.iter().flat_map(|&j| NEUTRAL77[j]).collect();
    let want = f64s(&d.join("neutral30.npy"));
    let worst = want
        .iter()
        .zip(&neutral30)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(worst < 1e-6, "somaskel30 neutral joints differ by {worst}");

    let m3s = |p: &Path| -> Vec<M3> {
        f64s(p)
            .chunks_exact(9)
            .map(|c| [[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]])
            .collect()
    };
    let v3s = |p: &Path| -> Vec<V3> {
        f64s(p)
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect()
    };
    let input = |c: &Path| -> Motion {
        let local = m3s(&c.join("in_local.npy"));
        let contacts = f64s(&c.join("in_contacts.npy"));
        Motion {
            fps: FPS,
            local: local
                .chunks_exact(30)
                .map(|l| {
                    let mut f = RELAXED_HANDS77;
                    for (j, &s) in SLICE30.iter().enumerate() {
                        f[s] = l[j];
                    }
                    f
                })
                .collect(),
            root: v3s(&c.join("in_root.npy")),
            contacts: contacts
                .chunks_exact(4)
                .map(|c| [0, 1, 2, 3].map(|k| c[k] > 0.5))
                .collect(),
        }
    };
    let flat30 = |m: &Motion| -> Vec<f32> {
        m.local
            .iter()
            .flat_map(|f| SLICE30.iter().flat_map(|&j| f[j].concat()))
            .map(|v| v as f32)
            .collect()
    };
    let flat = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
    let root_of = |m: &Motion| -> Vec<f32> { m.root.iter().flatten().map(|&v| v as f32).collect() };

    for case in ["walk", "wave_turn"] {
        let c = d.join(case);
        let mut m = input(&c);
        m.correct(&Pins::none());
        let (rel, _) = compare(
            &format!("{case} corrected rotations"),
            &flat(&f64s(&c.join("pp_local.npy"))),
            &flat30(&m),
        );
        assert!(rel < 1e-4, "{case}: rotations");
        let (rel, _) = compare(
            &format!("{case} corrected root"),
            &flat(&f64s(&c.join("pp_root.npy"))),
            &root_of(&m),
        );
        assert!(rel < 1e-5, "{case}: root");

        let local: Vec<f32> = m
            .local
            .iter()
            .flat_map(|f| f.iter().flat_map(|r| r.concat()))
            .map(|v| v as f32)
            .collect();
        let (rel, _) = compare(
            &format!("{case} out local_rot_mats"),
            &flat(&f64s(&c.join("out_local_rot_mats.npy"))),
            &local,
        );
        assert!(rel < 1e-4, "{case}: out locals");
        let posed: Vec<f32> = m
            .fk()
            .iter()
            .flat_map(|(_, p)| p.iter().flatten().map(|&v| v as f32))
            .collect();
        let (rel, _) = compare(
            &format!("{case} out posed_joints"),
            &flat(&f64s(&c.join("out_posed_joints.npy"))),
            &posed,
        );
        assert!(rel < 1e-4, "{case}: posed joints");
        let fc = f64s(&c.join("out_foot_contacts.npy"));
        let per = fc.len() / m.frames();
        let agree = m
            .contacts
            .iter()
            .enumerate()
            .filter(|(t, g)| {
                let e = &fc[t * per..t * per + per];
                [e[0], e[1], e[3], e[4]]
                    .iter()
                    .zip(g.iter())
                    .all(|(e, &g)| (*e > 0.5) == g)
            })
            .count();
        eprintln!("[{case} contacts] {agree}/{} frames agree", m.frames());
        assert!(agree + 1 >= m.frames(), "{case}: contacts");
    }

    let c = d.join("pins");
    let mut m = input(&c);
    let n = m.frames();
    let target = m3s(&c.join("target_local.npy"));
    let mut pins = Pins {
        local: target
            .chunks_exact(30)
            .map(|l| std::array::from_fn(|j| l[j]))
            .collect(),
        root: v3s(&c.join("target_root.npy")),
        frames: Default::default(),
    };
    for (pin, name) in Pin::ALL.into_iter().zip([
        "FullBody",
        "LeftHand",
        "RightHand",
        "LeftFoot",
        "RightFoot",
        "Root",
    ]) {
        for (f, &on) in f64s(&c.join(format!("mask_{name}.npy"))).iter().enumerate() {
            if on > 0.5 {
                pins.frames.entry(f).or_default().push(pin);
            }
        }
    }
    assert!(pins.frames.len() > 20 && pins.frames.keys().all(|&f| f < n));
    m.correct(&pins);
    let (rel, _) = compare(
        "pins corrected rotations",
        &flat(&f64s(&c.join("pp_local.npy"))),
        &flat30(&m),
    );
    assert!(rel < 1e-4, "pins: rotations");
    let (rel, _) = compare(
        "pins corrected root",
        &flat(&f64s(&c.join("pp_root.npy"))),
        &root_of(&m),
    );
    assert!(rel < 1e-4, "pins: root");
}

/// BVH export (CPU) against Kimodo's `motion_to_bvh` (`pyref_bvh.py` ->
/// `THINFER_KIMODO_CORRECT/walk/out.bvh`): same hierarchy (numbers within
/// 1e-4), and per frame the same hips path and joint rotations (compared as
/// matrices rebuilt from each file's ZYX angles, so equivalent Euler
/// branches agree).
#[test]
fn kimodo_bvh() {
    let Some(d) = std::env::var("THINFER_KIMODO_CORRECT")
        .ok()
        .map(|d| PathBuf::from(d).join("walk"))
        .filter(|d| d.join("out.bvh").exists())
    else {
        eprintln!("THINFER_KIMODO_CORRECT/walk/out.bvh missing: skipped");
        return;
    };
    let local: Vec<M3> = f64s(&d.join("out_local_rot_mats.npy"))
        .chunks_exact(9)
        .map(|c| [[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]])
        .collect();
    let root: Vec<V3> = f64s(&d.join("out_root_positions.npy"))
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let motion = Motion {
        fps: FPS,
        local: local
            .chunks_exact(77)
            .map(|f| std::array::from_fn(|j| f[j]))
            .collect(),
        contacts: vec![[false; 4]; root.len()],
        root,
    };
    let got = to_bvh(&motion);
    let want = std::fs::read_to_string(d.join("out.bvh")).unwrap();
    let (gh, gm) = got.split_once("MOTION\n").unwrap();
    let (wh, wm) = want.split_once("MOTION\n").unwrap();
    let (gt, wt): (Vec<&str>, Vec<&str>) = (
        gh.split_whitespace().collect(),
        wh.split_whitespace().collect(),
    );
    assert_eq!(gt.len(), wt.len(), "hierarchy token count");
    for (g, w) in gt.iter().zip(&wt) {
        match (g.parse::<f64>(), w.parse::<f64>()) {
            (Ok(a), Ok(b)) => assert!((a - b).abs() < 1e-4, "offset {g} vs {w}"),
            _ => assert_eq!(g, w),
        }
    }
    let (gl, wl): (Vec<&str>, Vec<&str>) = (gm.lines().collect(), wm.lines().collect());
    assert_eq!(gl[..2], wl[..2], "frames / frame time");
    let euler = |z: f64, y: f64, x: f64| -> M3 {
        let r = |axis: usize, deg: f64| -> M3 {
            let (s, c) = deg.to_radians().sin_cos();
            let (a, b) = [(1, 2), (2, 0), (0, 1)][axis];
            let mut m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            m[a][a] = c;
            m[b][b] = c;
            m[a][b] = -s;
            m[b][a] = s;
            m
        };
        let m = |a: &M3, b: &M3| -> M3 {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum())
            })
        };
        m(&m(&r(2, z), &r(1, y)), &r(0, x))
    };
    let (mut worst_rot, mut worst_pos) = (0f64, 0f64);
    for (g, w) in gl[2..].iter().zip(&wl[2..]) {
        let nums =
            |l: &str| -> Vec<f64> { l.split_whitespace().map(|v| v.parse().unwrap()).collect() };
        let (g, w) = (nums(g), nums(w));
        assert_eq!(g.len(), w.len(), "channels per frame");
        // Root wrapper (6), hips position (3), then 3 angles per joint.
        for k in 6..9 {
            worst_pos = worst_pos.max((g[k] - w[k]).abs());
        }
        for (a, b) in g[9..].chunks_exact(3).zip(w[9..].chunks_exact(3)) {
            let (ma, mb) = (euler(a[0], a[1], a[2]), euler(b[0], b[1], b[2]));
            for i in 0..3 {
                for j in 0..3 {
                    worst_rot = worst_rot.max((ma[i][j] - mb[i][j]).abs());
                }
            }
        }
    }
    eprintln!("[bvh] worst hips cm {worst_pos:.2e}, worst rotation entry {worst_rot:.2e}");
    assert!(worst_pos < 1e-3 && worst_rot < 1e-4, "bvh motion");
}

/// Multi-prompt host math (CPU) against `pyref_timeline.py`
/// (`THINFER_KIMODO_TIMELINE`): the recorded walk / wave_turn samples stand
/// in for two segments. Checks the corrected re-encode of segment 1, the
/// transition guide + heading of segment 2, and the joined clip.
#[test]
fn kimodo_timeline() {
    let (Some(parity), Some(root)) = (
        parity_dir(),
        std::env::var("THINFER_KIMODO_TIMELINE")
            .ok()
            .map(PathBuf::from)
            .filter(|d| d.join("plain/final.npy").exists()),
    ) else {
        eprintln!("THINFER_KIMODO_PARITY / THINFER_KIMODO_TIMELINE not set: skipped");
        return;
    };
    let Some(stats) = stats() else {
        eprintln!("kimodo stats not cached: skipped");
        return;
    };
    // `waypoints`: Root2D at clip frames 60 (segment 1) and 190 (= segment
    // 2's new frame 40, after segment 1's 150).
    let cases: [(&str, &[(usize, [f32; 2])], &[(usize, [f32; 2])]); 2] = [
        ("plain", &[], &[]),
        ("waypoints", &[(60, [0.3, 1.2])], &[(40, [0.5, 3.0])]),
    ];
    for (case, wp1, wp2) in cases {
        timeline_case(&parity, &root.join(case), &stats, wp1, wp2);
    }
}

fn timeline_case(
    parity: &Path,
    d: &Path,
    stats: &MotionStats,
    wp1: &[(usize, [f32; 2])],
    wp2: &[(usize, [f32; 2])],
) {
    let given_cells = |v: &[f32], mask: &[f32]| -> Vec<f32> {
        v.iter()
            .zip(mask)
            .filter(|(_, m)| **m > 0.5)
            .map(|(x, _)| *x)
            .collect()
    };
    let last_step = |case: &str| -> Vec<f32> {
        let s = f32s(&parity.join(case).join("steps.npy"));
        s[99 * s.len() / 100..].to_vec()
    };
    let (x1, x2) = (last_step("walk"), last_step("wave_turn"));
    let mut tl = Timeline::new();
    let seg = tl.begin(x1.len() / FEATS, stats, wp1);
    assert_eq!(seg.heading, 0.0);
    match &seg.guide {
        None => assert!(wp1.is_empty()),
        Some(g) => {
            let mask = f32s(&d.join("guide1_mask.npy"));
            assert_eq!(g.mask, mask, "segment 1 guide mask");
            let (rel, _) = compare(
                "segment 1 guide (given cells)",
                &given_cells(&f32s(&d.join("guide1_observed.npy")), &mask),
                &given_cells(&g.observed, &mask),
            );
            assert!(rel < 1e-5, "segment 1 guide");
        }
    }
    tl.commit(stats, x1);
    let (rel, _) = compare(
        "segment 1 re-encoded",
        &f32s(&d.join("enc1.npy")),
        tl.features(),
    );
    assert!(rel < 1e-4, "segment 1 features");

    let seg = tl.begin(x2.len() / FEATS - TRANSITION_FRAMES, stats, wp2);
    assert_eq!(seg.frames * FEATS, x2.len());
    let want_heading = f64s(&d.join("heading.npy"))[0];
    eprintln!("[heading] {} vs {want_heading}", seg.heading);
    assert!((seg.heading as f64 - want_heading).abs() < 1e-4, "heading");
    let g = seg.guide.as_ref().expect("guide");
    let mask = f32s(&d.join("guide_mask.npy"));
    assert_eq!(g.mask, mask, "guide mask");
    let (rel, _) = compare(
        "guide observed (given cells)",
        &given_cells(&f32s(&d.join("guide_observed.npy")), &mask),
        &given_cells(&g.observed, &mask),
    );
    assert!(rel < 1e-4, "guide observed");

    tl.commit(stats, x2);
    let (rel, _) = compare(
        "joined features",
        &f32s(&d.join("final.npy")),
        tl.features(),
    );
    assert!(rel < 1e-4, "joined features");
    let m = tl.motion();
    let local: Vec<f32> = m
        .local
        .iter()
        .flat_map(|f| f.iter().flat_map(|r| r.concat()))
        .map(|v| v as f32)
        .collect();
    let (rel, _) = compare(
        "joined local_rot_mats",
        &f32s(&d.join("out_local_rot_mats.npy")),
        &local,
    );
    assert!(rel < 1e-4, "joined locals");
    let root: Vec<f32> = m.root.iter().flatten().map(|&v| v as f32).collect();
    let (rel, _) = compare(
        "joined root_positions",
        &f32s(&d.join("out_root_positions.npy")),
        &root,
    );
    assert!(rel < 1e-4, "joined root");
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

async fn open(p: PathBuf) -> MmapFileOpener {
    MmapFileOpener::new(&p).await.expect("mmap")
}

/// The Q4_K_M default's bound vs the bf16 reference (measured 2026-12-03:
/// cos 0.9950 / 0.9959, rel 10.0% / 9.0%).
const Q4_COS: f64 = 0.994;
const Q4_REL: f64 = 0.12;

/// Token ids, pooled count, and the LLM2Vec embedding (GGUF base + both
/// LoRAs as runtime adapters, bidirectional, streamed in layer chunks) per
/// case: the Q8_0 canary and the Q4_K_M default, each when cached.
#[tokio::test(flavor = "current_thread")]
async fn kimodo_text_encoder() {
    let Some(d) = parity_dir() else {
        eprintln!("THINFER_KIMODO_PARITY not set / no tensors: skipped");
        return;
    };
    // (manifest, min cosine, max relative error) vs the bf16 reference.
    for (m, cos_min, rel_max) in [(&MANIFEST_Q8, 0.999, 0.05), (&MANIFEST_Q4, Q4_COS, Q4_REL)] {
        text_encoder_cases(&d, m, cos_min, rel_max).await;
    }
}

async fn text_encoder_cases(d: &Path, m: &ModelManifest, cos_min: f64, rel_max: f64) {
    let (Some(llama), Some(mntp), Some(sup), Some(tokp)) = (
        path_in(m, role::LLAMA),
        path_in(m, role::LORA_MNTP),
        path_in(m, role::LORA_SUPERVISED),
        path_in(m, role::TOKENIZER),
    ) else {
        eprintln!("{} encoder files not cached: skipped", m.id);
        return;
    };
    let tok = thinfer_native::tokenizer::HfTokenizer::from_path(&tokp)
        .await
        .expect("tokenizer");
    let gguf = GgufSource::open(open(llama).await).await.expect("gguf");
    let mntp = SafetensorsSource::open(open(mntp).await)
        .await
        .expect("mntp");
    let sup = SafetensorsSource::open(open(sup).await)
        .await
        .expect("supervised");
    let d8 = LLAMA3_8B;
    let src =
        llm2vec_source(gguf, mntp, sup, d8.layers, d8.heads, d8.kv_heads).expect("llm2vec source");
    let be = backend().await;
    let residency = WeightResidency::new(
        src,
        ResidencyBudget {
            ram_bytes: 16 << 30,
            vram_bytes: 5 << 30,
        },
    );
    let p = LlmPipelines::compile(&be).await.expect("llm pipelines");
    let enc = Llm2Vec::load(&be, &residency).await.expect("encoder");
    for (case, prompt) in CASES {
        let c = d.join(case);
        let pt = prompt_text(prompt);
        let ids = tok.encode(&pt.full, true).unwrap();
        let want: Vec<u32> = i64s(&c.join("tokens.npy"))
            .iter()
            .map(|&v| v as u32)
            .collect();
        assert_eq!(ids, want, "{case}: token ids");
        let pooled = tok.encode(&pt.pooled, false).unwrap().len();
        let mask = mask_ones(&c.join("embed_mask.npy"));
        assert_eq!(pooled, mask, "{case}: pooled rows");
        let ws = Workspace::new(be.clone(), Arc::clone(residency.arbiter()));
        let got = enc
            .embed(&be, &residency, &p, &ws, &ids, pooled)
            .await
            .expect("embed");
        let (rel, cos) = compare(
            &format!("{} {case} text embed", m.id),
            &f32s(&c.join("text_embed.npy")),
            &got,
        );
        assert!(cos > cos_min && rel < rel_max, "{} {case}: embedding", m.id);
    }
}

/// The full 100-step sample from the reference embedding + noise, every
/// DDIM state compared (isolates the denoiser from the text encoder).
#[tokio::test(flavor = "current_thread")]
async fn kimodo_denoiser() {
    let Some(d) = parity_dir() else {
        eprintln!("THINFER_KIMODO_PARITY not set / no tensors: skipped");
        return;
    };
    let (Some(ckpt), Some(stats)) = (path(role::DENOISER), stats()) else {
        eprintln!("kimodo denoiser not cached: skipped");
        return;
    };
    let src = SafetensorsSource::open(open(ckpt).await)
        .await
        .expect("denoiser");
    let be = backend().await;
    let residency = WeightResidency::new(
        src,
        ResidencyBudget {
            ram_bytes: 4 << 30,
            vram_bytes: 2 << 30,
        },
    );
    let den = Denoiser::load(&be, &residency)
        .await
        .expect("denoiser load");
    for (case, _) in CASES {
        let c = d.join(case);
        let text = f32s(&c.join("text_embed.npy"));
        let noise = f32s(&c.join("noise.npy"));
        let want = f32s(&c.join("steps.npy"));
        let n = noise.len();
        let mut worst = (0f64, 0usize);
        let ws = Workspace::new(be.clone(), Arc::clone(residency.arbiter()));
        let got = den
            .sample(
                &be,
                &residency,
                &ws,
                &stats,
                &text,
                noise,
                100,
                [2.0, 2.0],
                0.0,
                None,
                |i, x| {
                    // steps.npy[k] is the state after step index 99 - k.
                    let k = 99 - i;
                    let (rel, _) =
                        compare(&format!("{case} step {i}"), &want[k * n..(k + 1) * n], x);
                    if rel > worst.0 {
                        worst = (rel, i);
                    }
                },
            )
            .await
            .expect("sample");
        eprintln!(
            "[{case}] worst step {} rel {:.4}%",
            worst.1,
            worst.0 * 100.0
        );
        let (rel, cos) = compare(&format!("{case} final"), &want[99 * n..], &got);
        assert!(cos > 0.999 && rel < 0.05, "{case}: final motion");
    }
}

/// Count of ones in an i64 `.npy` mask.
fn mask_ones(p: &Path) -> usize {
    i64s(p).iter().filter(|&&v| v != 0).count()
}
