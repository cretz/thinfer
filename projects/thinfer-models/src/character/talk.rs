//! Speech to face: LAM Audio2Expression (aigc3d `LAM_Audio2Expression`,
//! Apache-2.0) as a graph on the ONNX executor. A wav2vec 2.0 base encoder
//! (its conv features resampled from 50 to 30 per second before the
//! transformer, as the model's own `Wav2Vec2Model.forward` does), then the
//! identity-conditioned conv decoder, to the 52 ARKit face units per frame at
//! 30 fps, in [`FACIAL_ACTIONS`]'s order (Anny's face targets: the same
//! names, the same order). Then the reference's offline post-processing
//! (`blendshape_postprocess`): Savitzky-Golay smoothing, left/right averaged,
//! blinks; and its streaming path's quieting of the mouth in silences.
//!
//! Ground truth: `models/network.py` (`Audio2Expression`),
//! `models/encoder/wav2vec.py`, `engines/infer.py`, `models/utils.py`.

use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::onnx::OnnxError;
use thinfer_core::onnx::proto::{Graph, TensorData};

use super::graph::{Builder, Tensors, err, int, ints};
use crate::anny::FACIAL_ACTIONS;

/// Input sample rate.
pub const SAMPLE_RATE: u32 = 16_000;
/// Output frames per second.
pub const FPS: f32 = 30.0;
/// Face units per frame.
pub const UNITS: usize = FACIAL_ACTIONS.len();

const PRE: &str = "backbone";
const ENC: &str = "backbone.audio_encoder";
const LAYERS: usize = 12;
const HEADS: i64 = 12;
const DIM: i64 = 768;
const EPS: f32 = 1e-5;
/// wav2vec 2.0's feature convolutions: (kernel, stride).
const CONVS: [(usize, usize); 7] = [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)];
/// The speaking style (`id_idx`, one of 12 trained identities): the
/// reference's default.
const STYLE: usize = 0;

/// Frames of `samples` at 16 kHz: `ceil(seconds * 30)`.
pub fn frames(samples: usize) -> usize {
    (samples as f64 / SAMPLE_RATE as f64 * FPS as f64).ceil() as usize
}

/// The conv features' length (50 per second).
fn feature_len(samples: usize) -> usize {
    CONVS.iter().fold(samples, |n, &(k, s)| (n - k) / s + 1)
}

/// A 1D convolution of `[1, c, 1, n]` as the executor's 2D one (kernel
/// `1 x k`), weight `{pre}.weight` `[o, i, k]` (or given), bias when present.
#[allow(clippy::too_many_arguments)]
fn conv1d<T: Tensors + ?Sized>(
    g: &mut Builder<'_, T>,
    x: &str,
    pre: &str,
    weight: Option<(Vec<f32>, [usize; 3])>,
    stride: usize,
    pad: usize,
    group: usize,
) -> Result<String, OnnxError> {
    let (w, [o, i, k]) = match weight {
        Some(w) => w,
        None => {
            let key = format!("{pre}.weight");
            let s = g.w.shape(&key)?;
            (g.w.f32s(&key)?, [s[0], s[1], s[2]])
        }
    };
    let wn = g.init(vec![o as i64, i as i64, 1, k as i64], TensorData::F32(w));
    let mut inputs = vec![x.to_string(), wn];
    let bias = format!("{pre}.bias");
    if g.w.has(&bias) {
        inputs.push(g.weight(&bias, Some(vec![o as i64]))?);
    }
    let mut attrs = vec![
        ints("kernel_shape", vec![1, k as i64]),
        ints("pads", vec![0, pad as i64, 0, pad as i64]),
        ints("strides", vec![1, stride as i64]),
    ];
    if group > 1 {
        attrs.push(int("group", group as i64));
    }
    Ok(g.node("Conv", inputs, attrs))
}

/// `[n, c]` rows as a `[1, c, 1, n]` map, and back.
fn to_map<T: Tensors + ?Sized>(g: &mut Builder<'_, T>, x: &str, n: usize, c: usize) -> String {
    let t = g.transpose(x, vec![1, 0]);
    g.reshape(&t, &[1, c as i64, 1, n as i64])
}

fn to_rows<T: Tensors + ?Sized>(g: &mut Builder<'_, T>, x: &str, n: usize, c: usize) -> String {
    let m = g.reshape(x, &[c as i64, n as i64]);
    g.transpose(&m, vec![1, 0])
}

/// `ConvNormRelu` (1D, LayerNorm over channels) on `[n, c]` rows: conv
/// (kernel 3, same), norm, plus the residual (`Some(true)`: its own conv,
/// `Some(false)`: the input), ReLU.
fn conv_norm_relu<T: Tensors + ?Sized>(
    g: &mut Builder<'_, T>,
    x: &str,
    pre: &str,
    n: usize,
    c_in: usize,
    residual: Option<bool>,
) -> Result<String, OnnxError> {
    let c = g.w.shape(&format!("{pre}.conv.weight"))?[0];
    let m = to_map(g, x, n, c_in);
    let y = conv1d(g, &m, &format!("{pre}.conv"), None, 1, 1, 1)?;
    let y = to_rows(g, &y, n, c);
    let mut y = g.layer_norm(&y, &format!("{pre}.norm"), EPS)?;
    match residual {
        Some(true) => {
            let r = conv1d(g, &m, &format!("{pre}.residual_layer.0"), None, 1, 1, 1)?;
            let r = to_rows(g, &r, n, c);
            y = g.bin("Add", &y, &r);
        }
        Some(false) => y = g.bin("Add", &y, x),
        None => {}
    }
    Ok(g.node("Relu", vec![y], Vec::new()))
}

/// The weight-normalized position convolution's weight
/// (`weight_norm(dim=2)`: `g[k] v / |v[.., .., k]|`).
fn pos_conv_weight<T: Tensors + ?Sized>(w: &T) -> Result<(Vec<f32>, [usize; 3]), OnnxError> {
    let pre = format!("{ENC}.encoder.pos_conv_embed.conv");
    let s = w.shape(&format!("{pre}.weight_v"))?;
    let (o, i, k) = (s[0], s[1], s[2]);
    let v = w.f32s(&format!("{pre}.weight_v"))?;
    let gk = w.f32s(&format!("{pre}.weight_g"))?;
    if gk.len() != k {
        return Err(err(format!(
            "pos conv weight_g has {} values, not {k}",
            gk.len()
        )));
    }
    let mut norm = vec![0.0f64; k];
    for (j, x) in v.iter().enumerate() {
        norm[j % k] += (*x as f64).powi(2);
    }
    let out = v
        .iter()
        .enumerate()
        .map(|(j, x)| (gk[j % k] as f64 * *x as f64 / norm[j % k].sqrt()) as f32)
        .collect();
    Ok((out, [o, i, k]))
}

/// `F.interpolate(mode="linear", align_corners=True)` from `n_in` to `n_out`
/// rows as a `[n_out, n_in]` matrix.
fn interpolation(n_in: usize, n_out: usize) -> Vec<f32> {
    let mut m = vec![0.0f32; n_out * n_in];
    for o in 0..n_out {
        let src = if n_out > 1 {
            o as f64 * (n_in - 1) as f64 / (n_out - 1) as f64
        } else {
            0.0
        };
        let i0 = (src.floor() as usize).min(n_in - 1);
        let i1 = (i0 + 1).min(n_in - 1);
        let t = (src - i0 as f64) as f32;
        m[o * n_in + i0] += 1.0 - t;
        m[o * n_in + i1] += t;
    }
    m
}

/// The graph for `samples` samples: input `audio` `[1, 1, 1, samples]`,
/// output `units` `[frames, 52]` (sigmoid).
pub fn graph<T: Tensors + ?Sized>(w: &T, samples: usize) -> Result<Graph, OnnxError> {
    let f = frames(samples);
    if samples < 400 || f == 0 {
        return Err(err("speech: too short"));
    }
    let mut g = Builder::new(w, &[("audio", &[1, 1, 1, samples as i64])]);
    // Feature convolutions (no bias), the first group-normed per channel.
    let mut x = "audio".to_string();
    let mut n = samples;
    let mut c = 1;
    for (l, &(k, s)) in CONVS.iter().enumerate() {
        let pre = format!("{ENC}.feature_extractor.conv_layers.{l}");
        let y = conv1d(&mut g, &x, &format!("{pre}.conv"), None, s, 0, 1)?;
        n = (n - k) / s + 1;
        c = g.w.shape(&format!("{pre}.conv.weight"))?[0];
        let y = if l == 0 {
            let r = g.reshape(&y, &[c as i64, n as i64]);
            let r = g.normalize(&r, EPS);
            let wn = g.weight(&format!("{pre}.layer_norm.weight"), Some(vec![c as i64, 1]))?;
            let bn = g.weight(&format!("{pre}.layer_norm.bias"), Some(vec![c as i64, 1]))?;
            let r = g.bin("Mul", &r, &wn);
            let r = g.bin("Add", &r, &bn);
            g.reshape(&r, &[1, c as i64, 1, n as i64])
        } else {
            y
        };
        x = g.gelu(&y);
    }
    debug_assert_eq!(n, feature_len(samples));
    // 50 -> 30 per second, then the feature projection.
    let rows = to_rows(&mut g, &x, n, c);
    let interp = g.init(
        vec![f as i64, n as i64],
        TensorData::F32(interpolation(n, f)),
    );
    let rows = g.bin("MatMul", &interp, &rows);
    let rows = g.layer_norm(&rows, &format!("{ENC}.feature_projection.layer_norm"), EPS)?;
    let mut h = g.dense(&rows, &format!("{ENC}.feature_projection.projection"))?;
    // Position convolution (even kernel: the last output dropped), GELU.
    let (pw, ps) = pos_conv_weight(w)?;
    let groups = DIM as usize / ps[1];
    let m = to_map(&mut g, &h, f, DIM as usize);
    let p = conv1d(
        &mut g,
        &m,
        &format!("{ENC}.encoder.pos_conv_embed.conv"),
        Some((pw, ps)),
        1,
        ps[2] / 2,
        groups,
    )?;
    let p = g.slice(&p, 3, 0, f as i64);
    let p = to_rows(&mut g, &p, f, DIM as usize);
    let p = g.gelu(&p);
    h = g.bin("Add", &h, &p);
    h = g.layer_norm(&h, &format!("{ENC}.encoder.layer_norm"), EPS)?;
    // Post-norm transformer layers.
    let t = f as i64;
    for l in 0..LAYERS {
        let b = |s: &str| format!("{ENC}.encoder.layers.{l}.{s}");
        let q = g.dense(&h, &b("attention.q_proj"))?;
        let k = g.dense(&h, &b("attention.k_proj"))?;
        let v = g.dense(&h, &b("attention.v_proj"))?;
        let [q, k, v] = [q, k, v].map(|z| g.reshape(&z, &[1, t, DIM]));
        let a = g.sdpa(&q, &k, &v, 1, t, t, HEADS, DIM / HEADS);
        let a = g.reshape(&a, &[t, DIM]);
        let a = g.dense(&a, &b("attention.out_proj"))?;
        let y = g.bin("Add", &h, &a);
        h = g.layer_norm(&y, &b("layer_norm"), EPS)?;
        let y = g.dense(&h, &b("feed_forward.intermediate_dense"))?;
        let y = g.gelu(&y);
        let y = g.dense(&y, &b("feed_forward.output_dense"))?;
        let y = g.bin("Add", &h, &y);
        h = g.layer_norm(&y, &b("final_layer_norm"), EPS)?;
    }
    // The decoder: projection, the style's features, conv blocks.
    let h = g.dense(&h, &format!("{PRE}.feature_projection"))?;
    let hidden = g.w.shape(&format!("{PRE}.feature_projection.weight"))?[0];
    let style = style_features(w)?;
    let sdim = style.len();
    let st = g.init(vec![1, sdim as i64], TensorData::F32(style));
    let ones = g.init(vec![t, 1], TensorData::F32(vec![1.0; f]));
    let st = g.bin("MatMul", &ones, &st);
    let mut x = g.concat(vec![h, st], 1);
    let mut c_in = hidden + sdim;
    for l in 0..3 {
        let pre = format!("{PRE}.identity_encoder.first_net.conv_layers.{l}");
        let own = g.w.has(&format!("{pre}.residual_layer.0.weight"));
        x = conv_norm_relu(&mut g, &x, &pre, f, c_in, Some(own))?;
        c_in = hidden;
    }
    for l in 0..3 {
        x = conv_norm_relu(&mut g, &x, &format!("{PRE}.decoder.0.{l}"), f, c_in, None)?;
    }
    let y = g.dense(&x, &format!("{PRE}.output_proj"))?;
    let y = g.node("Sigmoid", vec![y], Vec::new());
    Ok(g.output(&y, "units", &[t, UNITS as i64]))
}

/// The style's features: `id_mlp` (a 1x1 conv) of the one-hot identity.
fn style_features<T: Tensors + ?Sized>(w: &T) -> Result<Vec<f32>, OnnxError> {
    let key = format!("{PRE}.identity_encoder.id_mlp");
    let s = w.shape(&format!("{key}.weight"))?;
    let (o, ids) = (s[0], s[1]);
    let wt = w.f32s(&format!("{key}.weight"))?;
    let b = w.f32s(&format!("{key}.bias"))?;
    (0..o)
        .map(|r| {
            let x = (STYLE < ids).then(|| wt[r * ids + STYLE]);
            x.map(|x| x + b[r])
                .ok_or_else(|| err(format!("style {STYLE} of {ids}")))
        })
        .collect()
}

/// The network's raw units, `[frames][52]`, for 16 kHz mono `audio`: built,
/// loaded, run once and dropped.
pub async fn infer<T: Tensors + ?Sized>(
    backend: &Arc<WgpuBackend>,
    w: &T,
    audio: &[f32],
) -> Result<Vec<[f32; UNITS]>, OnnxError> {
    let graph = graph(w, audio.len())?;
    let m = super::views::load(
        backend,
        graph,
        &[("audio", vec![1, 1, 1, audio.len() as i64])],
    )
    .await?;
    let out = super::views::run1(&m, vec![("audio", audio.to_vec())], "units").await?;
    Ok(out
        .chunks_exact(UNITS)
        .map(|r| std::array::from_fn(|i| r[i]))
        .collect())
}

/// The face's units for speech: [`infer`], then [`postprocess`] (blinks
/// seeded).
pub async fn speak<T: Tensors + ?Sized>(
    backend: &Arc<WgpuBackend>,
    w: &T,
    audio: &[f32],
    seed: u64,
) -> Result<Vec<[f32; UNITS]>, OnnxError> {
    let mut units = infer(backend, w, audio).await?;
    postprocess(&mut units, audio, seed);
    Ok(units)
}

fn unit(name: &str) -> usize {
    FACIAL_ACTIONS
        .iter()
        .position(|n| *n == name)
        .unwrap_or_else(|| panic!("no face unit {name}"))
}

/// Left/right pairs averaged.
const PAIRS: [(&str, &str); 20] = [
    ("jawLeft", "jawRight"),
    ("mouthLeft", "mouthRight"),
    ("mouthSmileLeft", "mouthSmileRight"),
    ("mouthFrownLeft", "mouthFrownRight"),
    ("mouthDimpleLeft", "mouthDimpleRight"),
    ("mouthStretchLeft", "mouthStretchRight"),
    ("mouthPressLeft", "mouthPressRight"),
    ("mouthLowerDownLeft", "mouthLowerDownRight"),
    ("mouthUpperUpLeft", "mouthUpperUpRight"),
    ("cheekSquintLeft", "cheekSquintRight"),
    ("noseSneerLeft", "noseSneerRight"),
    ("browDownLeft", "browDownRight"),
    ("browOuterUpLeft", "browOuterUpRight"),
    ("eyeBlinkLeft", "eyeBlinkRight"),
    ("eyeLookDownLeft", "eyeLookDownRight"),
    ("eyeLookInLeft", "eyeLookInRight"),
    ("eyeLookOutLeft", "eyeLookOutRight"),
    ("eyeLookUpLeft", "eyeLookUpRight"),
    ("eyeSquintLeft", "eyeSquintRight"),
    ("eyeWideLeft", "eyeWideRight"),
];

/// The units quieted in silence.
const MOUTH: [&str; 29] = [
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "noseSneerLeft",
    "noseSneerRight",
    "cheekPuff",
];

/// The reference's recorded blinks (eyelid closure per frame).
const BLINKS: [[f32; 7]; 4] = [
    [0.365, 0.950, 0.956, 0.917, 0.367, 0.119, 0.025],
    [0.235, 0.910, 0.945, 0.778, 0.191, 0.235, 0.089],
    [0.870, 0.950, 0.949, 0.696, 0.191, 0.073, 0.007],
    [0.000, 0.557, 0.953, 0.942, 0.426, 0.148, 0.018],
];
/// Frames between blinks (uniform, end exclusive) and blink strength.
const BLINK_GAP: (usize, usize) = (60, 120);
const BLINK_SCALE: (f32, f32) = (0.8, 1.0);
/// Silence: RMS below this for at least `SILENCE_FRAMES` frames; the mouth
/// units there scaled by `SILENCE_SCALE`, blended over `SILENCE_BLEND`
/// frames at each end.
const SILENCE_RMS: f32 = 0.001;
const SILENCE_FRAMES: usize = 7;
const SILENCE_SCALE: f32 = 0.1;
const SILENCE_BLEND: usize = 3;

/// The reference's post-processing: the mouth quieted in silences
/// (`smooth_mouth_movements`), Savitzky-Golay smoothing (window 5, order 2,
/// mirrored ends, clipped to 0..1), each left/right pair averaged, and the
/// blinks replaced by recorded ones at random gaps (seeded).
pub fn postprocess(units: &mut [[f32; UNITS]], audio: &[f32], seed: u64) {
    quiet_silences(units, &rms(audio, units.len()));
    savgol5(units);
    for (l, r) in PAIRS {
        let (l, r) = (unit(l), unit(r));
        for u in units.iter_mut() {
            let m = (u[l] + u[r]) / 2.0;
            u[l] = m;
            u[r] = m;
        }
    }
    blink(units, seed);
}

/// librosa's `feature.rms` (frame and hop 1/30 s, centered, zero-padded),
/// one per frame.
fn rms(audio: &[f32], frames: usize) -> Vec<f32> {
    let hop = (SAMPLE_RATE as f64 / FPS as f64) as usize;
    let half = hop / 2;
    (0..frames)
        .map(|t| {
            let c = (t * hop) as i64;
            let s: f64 = (c - half as i64..c - half as i64 + hop as i64)
                .map(|i| {
                    if i < 0 || i as usize >= audio.len() {
                        0.0
                    } else {
                        (audio[i as usize] as f64).powi(2)
                    }
                })
                .sum();
            (s / hop as f64).sqrt() as f32
        })
        .collect()
}

fn quiet_silences(units: &mut [[f32; UNITS]], volume: &[f32]) {
    let mouth: Vec<usize> = MOUTH.iter().map(|n| unit(n)).collect();
    let n = units.len();
    let mut t = 0;
    while t < n {
        if volume[t] >= SILENCE_RMS {
            t += 1;
            continue;
        }
        let start = t;
        while t < n && volume[t] < SILENCE_RMS {
            t += 1;
        }
        let end = t - 1;
        if end + 1 - start < SILENCE_FRAMES {
            continue;
        }
        for u in &mut units[start..=end] {
            for &m in &mouth {
                u[m] *= SILENCE_SCALE;
            }
        }
        // Into the silence from the frame before, out of it to the frame after.
        let into = SILENCE_BLEND.min(start);
        if into > 0 {
            let pre = units[start - 1];
            for i in 0..into {
                let w = (i + 1) as f32 / (into + 1) as f32;
                for (x, p) in units[start + i].iter_mut().zip(&pre) {
                    *x = p * (1.0 - w) + *x * w;
                }
            }
        }
        let out = SILENCE_BLEND.min(n - end - 1);
        if out > 0 {
            let post = units[end + 1];
            for i in 0..out {
                let w = (i + 1) as f32 / (out + 1) as f32;
                for (x, p) in units[end - i].iter_mut().zip(&post) {
                    *x = p * (1.0 - w) + *x * w;
                }
            }
        }
    }
}

/// scipy `savgol_filter(window_length=5, polyorder=2, mode="mirror")` along
/// time, clipped to 0..1.
fn savgol5(units: &mut [[f32; UNITS]]) {
    const C: [f64; 5] = [
        -3.0 / 35.0,
        12.0 / 35.0,
        17.0 / 35.0,
        12.0 / 35.0,
        -3.0 / 35.0,
    ];
    let n = units.len();
    if n < 5 {
        return;
    }
    // mode="mirror": reflect about the end samples (x[-1] = x[1]).
    let at = |i: i64| -> usize {
        let m = (n - 1) as i64;
        let i = if i < 0 { -i } else { i };
        (if i > m { 2 * m - i } else { i }) as usize
    };
    let src = units.to_vec();
    for (t, u) in units.iter_mut().enumerate() {
        for (k, x) in u.iter_mut().enumerate() {
            let v: f64 = C
                .iter()
                .enumerate()
                .map(|(j, c)| c * src[at(t as i64 + j as i64 - 2)][k] as f64)
                .sum();
            *x = v.clamp(0.0, 1.0) as f32;
        }
    }
}

/// `apply_random_eye_blinks`: the model's blinks cleared, recorded ones laid
/// in from frame 0 at random gaps (seeded SplitMix64).
fn blink(units: &mut [[f32; UNITS]], seed: u64) {
    let (l, r) = (unit("eyeBlinkLeft"), unit("eyeBlinkRight"));
    let mut state = seed ^ 0xB11_4C5E_ED00_0001;
    let mut uniform = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    };
    for u in units.iter_mut() {
        u[l] = 0.0;
        u[r] = 0.0;
    }
    let n = units.len();
    let len = BLINKS[0].len();
    let mut t = 0;
    while t + len < n {
        let s = BLINK_SCALE.0 + (BLINK_SCALE.1 - BLINK_SCALE.0) * uniform() as f32;
        let p = &BLINKS[((uniform() * BLINKS.len() as f64) as usize).min(BLINKS.len() - 1)];
        for (i, v) in p.iter().enumerate() {
            units[t + i][l] = v * s;
            units[t + i][r] = v * s;
        }
        let gap = BLINK_GAP.0 + (uniform() * (BLINK_GAP.1 - BLINK_GAP.0) as f64) as usize;
        t += len + gap;
    }
}

/// Units at 30 fps resampled (linearly) to `frames` frames at `fps`;
/// past the speech's end the face rests.
pub fn resample(units: &[[f32; UNITS]], fps: f32, frames: usize) -> Vec<[f32; UNITS]> {
    (0..frames)
        .map(|t| {
            let s = t as f64 / fps as f64 * FPS as f64;
            let i = s.floor() as usize;
            if units.is_empty() || i + 1 > units.len() {
                return [0.0; UNITS];
            }
            let j = (i + 1).min(units.len() - 1);
            let w = (s - i as f64) as f32;
            std::array::from_fn(|k| units[i][k] * (1.0 - w) + units[j][k] * w)
        })
        .collect()
}

/// A file of a POSIX tar archive held in memory, by path.
pub fn tar_entry<'a>(tar: &'a [u8], path: &str) -> Option<&'a [u8]> {
    let mut at = 0;
    while at + 512 <= tar.len() {
        let h = &tar[at..at + 512];
        if h.iter().all(|&b| b == 0) {
            return None;
        }
        let field = |r: std::ops::Range<usize>| {
            let s = &h[r];
            let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
            String::from_utf8_lossy(&s[..end]).into_owned()
        };
        let name = field(0..100);
        let prefix = field(345..500);
        let full = if prefix.is_empty() || &h[257..262] != b"ustar" {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let size = usize::from_str_radix(field(124..136).trim(), 8).ok()?;
        let body = at + 512;
        if full.trim_start_matches("./") == path {
            return tar.get(body..body + size);
        }
        at = body + size.div_ceil(512) * 512;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_match_anny_targets() {
        // The model's output order is ARKit's, and so is Anny's target list.
        assert_eq!(UNITS, 52);
        assert_eq!(FACIAL_ACTIONS[24], "jawOpen");
        for (l, r) in PAIRS {
            unit(l);
            unit(r);
        }
        for m in MOUTH {
            unit(m);
        }
    }

    #[test]
    fn savgol_keeps_quadratics() {
        // Order 2: any quadratic passes through unchanged (away from the
        // clip), mirrored ends included for a symmetric one.
        let mut u: Vec<[f32; UNITS]> = (0..20)
            .map(|t| {
                let x = (t as f32 - 9.5) / 20.0;
                [0.2 + 0.5 * x * x; UNITS]
            })
            .collect();
        let want = u.clone();
        savgol5(&mut u);
        for (a, b) in u.iter().zip(&want).skip(2).take(16) {
            assert!((a[0] - b[0]).abs() < 1e-6, "{} vs {}", a[0], b[0]);
        }
    }

    #[test]
    fn feature_rate() {
        // 1 s of 16 kHz audio: 49 conv features (50 per second), 30 frames.
        assert_eq!(feature_len(16_000), 49);
        assert_eq!(frames(16_000), 30);
        let m = interpolation(49, 30);
        // Rows sum to one; the ends land on the ends.
        for r in m.chunks(49) {
            assert!((r.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
        assert_eq!(m[0], 1.0);
        assert_eq!(m[29 * 49 + 48], 1.0);
    }

    #[test]
    fn blinks_are_seeded_and_spaced() {
        let mut a = vec![[0.5f32; UNITS]; 400];
        let mut b = a.clone();
        blink(&mut a, 7);
        blink(&mut b, 7);
        assert_eq!(a, b);
        let l = unit("eyeBlinkLeft");
        let closed = a.iter().filter(|u| u[l] > 0.5).count();
        assert!(closed > 0 && closed < 60, "{closed}");
    }
}
