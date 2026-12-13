//! DiffLocks (Rosu et al., "DiffLocks: Generating 3D Hair from a Single
//! Image using Diffusion Models", CVPR 2025; weights for non-commercial
//! research): a scalp texture of strand latents (64 channels plus density,
//! 256 x 256 over the scalp's UV) diffused from noise, conditioned on a
//! photo's DINOv2-L features, then decoded strand by strand.
//!
//! Ground truth: `summ2020/difflocks` (`ImageTransformerDenoiserModelV2Conditional`,
//! k-diffusion's `Denoiser` with v-parametrization, `sample_dpmpp_2m_sde_cfg`
//! with `eta = 0`). The denoiser runs as one graph on the ONNX executor, its
//! 2D neighborhood attention as the executor's `NeighborhoodAttention2D`; the
//! time embedding and mapping networks are small and run on the host.

use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::onnx::OnnxError;
use thinfer_core::onnx::proto::{Graph, TensorData};

use super::graph::{Builder, Tensors, err, int};

/// The scalp texture: side, channels (latents plus density).
pub const SIZE: usize = 256;
pub const CH: usize = 65;
/// The untied bias channels concatenated to the input.
const BIAS_CH: usize = 16;
const PATCH: usize = 2;
const D_HEAD: usize = 64;
/// RoPE rotates this many dims of each head (two halves of `ROPE / 2`).
const ROPE: usize = 32;
const EPS: f32 = 1e-6;
/// The hierarchy: width, feed-forward width, layers, neighborhood kernel
/// (0: global attention); and whether its cross-attention also attends to
/// the level's own tokens.
const LEVELS: [(usize, usize, usize, usize, bool); 3] = [
    (1024, 1024, 2, 7, false),
    (2048, 2048, 2, 7, true),
    (3072, 3072, 2, 0, true),
];
/// The mapping networks' width.
pub const MAP: usize = 768;
/// DINOv2-L features: width, grid side, the cross-attention's projection.
pub const FEAT: usize = 1024;
pub const FEAT_GRID: usize = 55;
const CTX: usize = 512;
/// v-parametrization's data scale, the schedule's ends, steps.
const SIGMA_DATA: f64 = 0.3;
const SIGMA_MIN: f64 = 1e-2;
const SIGMA_MAX: f64 = 160.0;
const RHO: f64 = 7.0;
pub const STEPS: usize = 100;

type G<'a, T> = Builder<'a, T>;

/// `make_axial_pos`: cell centres in [-1, 1], (row, column) per token.
fn axial_pos(h: usize, w: usize) -> Vec<[f64; 2]> {
    let c = |i: usize, n: usize| -1.0 + (2.0 * i as f64 + 1.0) / n as f64;
    (0..h)
        .flat_map(|y| (0..w).map(move |x| [c(y, h), c(x, w)]))
        .collect()
}

/// RoPE angles per token and head (`AxialRoPE`): the row times each
/// frequency, then the column. `[T][H][ROPE / 2]`, as cos and sin tables.
fn rope_tables(pos: &[[f64; 2]], freqs: &[f32], heads: usize) -> (Vec<f32>, Vec<f32>) {
    let q = ROPE / 4;
    let mut cos = Vec::with_capacity(pos.len() * heads * 2 * q);
    let mut sin = Vec::with_capacity(pos.len() * heads * 2 * q);
    for p in pos {
        for h in 0..heads {
            for coord in p {
                for f in &freqs[h * q..(h + 1) * q] {
                    let th = coord * *f as f64;
                    cos.push(th.cos() as f32);
                    sin.push(th.sin() as f32);
                }
            }
        }
    }
    (cos, sin)
}

/// `rms_norm` with a per-channel scale tensor (broadcast).
fn rms<T: Tensors + ?Sized>(g: &mut G<T>, x: &str, scale: &str) -> String {
    let y = g.rms_norm(x, EPS);
    g.bin("Mul", &y, scale)
}

/// `AdaRMSNorm`: the scale is `linear(cond) + 1`.
fn ada<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    pre: &str,
    cond: &str,
) -> Result<String, OnnxError> {
    let s = g.linear(cond, &format!("{pre}.linear.weight"), None)?;
    let one = g.scalar(1.0);
    let s = g.bin("Add", &s, &one);
    Ok(rms(g, x, &s))
}

/// `FeedForwardBlock`: AdaRMSNorm, GEGLU up, down, residual.
fn ff<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    pre: &str,
    cond: &str,
    d_ff: usize,
) -> Result<String, OnnxError> {
    let y = ada(g, x, &format!("{pre}.norm"), cond)?;
    let y = geglu(g, &y, &format!("{pre}.up_proj.weight"), d_ff)?;
    let y = g.linear(&y, &format!("{pre}.down_proj.weight"), None)?;
    Ok(g.bin("Add", x, &y))
}

fn geglu<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    w: &str,
    d_ff: usize,
) -> Result<String, OnnxError> {
    let a = g.linear_rows(x, w, 0..d_ff)?;
    let gate = g.linear_rows(x, w, d_ff..2 * d_ff)?;
    let gate = g.gelu(&gate);
    Ok(g.bin("Mul", &a, &gate))
}

/// `scale_for_cosine_sim` of `[T, H, D]` heads: unit length times
/// `sqrt(scale)` per head.
fn cosine<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    key: &str,
    heads: usize,
) -> Result<String, OnnxError> {
    // x / sqrt(sum x^2 + eps) = rms_norm(x, eps / D) / sqrt(D): the 1 / sqrt(D)
    // folds into the scale.
    let inv = 1.0 / (D_HEAD as f32).sqrt();
    let s: Vec<f32> = g.w.f32s(key)?.iter().map(|v| v.sqrt() * inv).collect();
    let s = g.init(vec![heads as i64, 1], TensorData::F32(s));
    let y = g.rms_norm(x, EPS / D_HEAD as f32);
    Ok(g.bin("Mul", &y, &s))
}

/// Rotary embedding of `[T, H, D]` heads: the first `ROPE` dims as two
/// halves rotated by the tables, the rest untouched.
fn rope<T: Tensors + ?Sized>(g: &mut G<T>, x: &str, cos: &str, sin: &str) -> String {
    g.node(
        "Rotary",
        vec![x.to_string(), cos.to_string(), sin.to_string()],
        vec![int("rotary_dim", ROPE as i64)],
    )
}

/// The tables for `t` tokens at `pos`, under `pre.freqs`, as graph constants.
fn rope_inits<T: Tensors + ?Sized>(
    g: &mut G<T>,
    pos: &[[f64; 2]],
    key: &str,
    heads: usize,
) -> Result<(String, String), OnnxError> {
    let f = g.w.f32s(key)?;
    let (c, s) = rope_tables(pos, &f, heads);
    let dims = vec![pos.len() as i64, heads as i64, (ROPE / 2) as i64];
    Ok((
        g.init(dims.clone(), TensorData::F32(c)),
        g.init(dims, TensorData::F32(s)),
    ))
}

/// Attention with scale 1 (the heads are cosine-scaled): `[T, H, D]` q and
/// `[Tk, H, D]` k, v to `[T, H * D]`. `sdpa` divides by `sqrt(D)`, so q
/// carries it.
fn attend<T: Tensors + ?Sized>(
    g: &mut G<T>,
    q: &str,
    k: &str,
    v: &str,
    t: usize,
    tk: usize,
    heads: usize,
) -> String {
    let c = g.scalar((D_HEAD as f32).sqrt());
    let q = g.bin("Mul", q, &c);
    let hd = (heads * D_HEAD) as i64;
    let q = g.reshape(&q, &[1, t as i64, hd]);
    let k = g.reshape(k, &[1, tk as i64, hd]);
    let v = g.reshape(v, &[1, tk as i64, hd]);
    let o = g.sdpa(
        &q,
        &k,
        &v,
        1,
        t as i64,
        tk as i64,
        heads as i64,
        D_HEAD as i64,
    );
    g.reshape(&o, &[t as i64, hd])
}

/// One transformer layer of a level: self-attention (neighborhood or
/// global), then the feed-forward block.
#[allow(clippy::too_many_arguments)]
fn layer<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    pre: &str,
    cond: &str,
    side: usize,
    width: usize,
    d_ff: usize,
    kernel: usize,
    rope_t: &(String, String),
) -> Result<String, OnnxError> {
    let heads = width / D_HEAD;
    let t = side * side;
    let a = format!("{pre}.self_attn");
    let y = ada(g, x, &format!("{a}.norm"), cond)?;
    let w = format!("{a}.qkv_proj.weight");
    let mut part = |i: usize| -> Result<String, OnnxError> {
        let p = g.linear_rows(&y, &w, i * width..(i + 1) * width)?;
        Ok(g.reshape(&p, &[t as i64, heads as i64, D_HEAD as i64]))
    };
    let (q, k, v) = (part(0)?, part(1)?, part(2)?);
    let q = cosine(g, &q, &format!("{a}.scale"), heads)?;
    let k = cosine(g, &k, &format!("{a}.scale"), heads)?;
    let q = rope(g, &q, &rope_t.0, &rope_t.1);
    let k = rope(g, &k, &rope_t.0, &rope_t.1);
    let o = if kernel > 0 {
        let grid = [side as i64, side as i64, heads as i64, D_HEAD as i64];
        let (q, k, v) = (
            g.reshape(&q, &grid),
            g.reshape(&k, &grid),
            g.reshape(&v, &grid),
        );
        let o = g.node(
            "NeighborhoodAttention2D",
            vec![q, k, v],
            vec![int("kernel_size", kernel as i64)],
        );
        g.reshape(&o, &[t as i64, width as i64])
    } else {
        attend(g, &q, &k, &v, t, t, heads)
    };
    let o = g.linear(&o, &format!("{a}.out_proj.weight"), None)?;
    let x = g.bin("Add", x, &o);
    ff(g, &x, &format!("{pre}.ff"), cond, d_ff)
}

/// `SpatialTransformerSimpleV2`: the level's tokens attend to the photo's
/// projected features (and, with `own`, to themselves too), then a
/// feed-forward block twice as wide.
#[allow(clippy::too_many_arguments)]
fn cross<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    pre: &str,
    cond: &str,
    ctx: &str,
    side: usize,
    width: usize,
    own: bool,
    rope_x: &(String, String),
    rope_c: &(String, String),
) -> Result<String, OnnxError> {
    let heads = width / D_HEAD;
    let t = side * side;
    let tc = FEAT_GRID * FEAT_GRID;
    let p = |s: &str| format!("{pre}.{s}");
    let y = ada(g, x, &p("x_in_norm"), cond)?;
    let shape = |n: usize| [n as i64, heads as i64, D_HEAD as i64];
    let (q, own_kv) = if own {
        let w = p("x_qkv_proj.weight");
        let mut part = |i: usize| -> Result<String, OnnxError> {
            let r = g.linear_rows(&y, &w, i * width..(i + 1) * width)?;
            Ok(g.reshape(&r, &shape(t)))
        };
        let (q, k, v) = (part(0)?, part(1)?, part(2)?);
        let k = cosine(g, &k, &p("x_scale"), heads)?;
        let k = rope(g, &k, &rope_x.0, &rope_x.1);
        (q, Some((k, v)))
    } else {
        let q = g.linear(&y, &p("x_q_proj.weight"), None)?;
        (g.reshape(&q, &shape(t)), None)
    };
    let q = cosine(g, &q, &p("x_scale"), heads)?;
    let q = rope(g, &q, &rope_x.0, &rope_x.1);
    let w = p("cond_kv_proj.weight");
    let kc = g.linear_rows(ctx, &w, 0..width)?;
    let kc = g.reshape(&kc, &shape(tc));
    let vc = g.linear_rows(ctx, &w, width..2 * width)?;
    let vc = g.reshape(&vc, &shape(tc));
    let kc = cosine(g, &kc, &p("cond_scale"), heads)?;
    let kc = rope(g, &kc, &rope_c.0, &rope_c.1);
    let (k, v, tk) = match own_kv {
        Some((k, v)) => (g.concat(vec![k, kc], 0), g.concat(vec![v, vc], 0), t + tc),
        None => (kc, vc, tc),
    };
    let o = attend(g, &q, &k, &v, t, tk, heads);
    let o = g.dense(&o, &p("proj_out"))?;
    let x = g.bin("Add", x, &o);
    ff(g, &x, &p("ff"), cond, 2 * width)
}

/// `TokenMerge`: each 2 x 2 block of an `side x side` token grid joined
/// (row-major within the block, then channels) and projected. The block's
/// column and the channels stay together, so the regrouping is a rank-4
/// transpose.
fn merge<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    side: usize,
    ch: usize,
    w: &str,
) -> Result<String, OnnxError> {
    let h = (side / PATCH) as i64;
    let p = PATCH as i64;
    let x = g.reshape(x, &[h, p, h, p * ch as i64]);
    let x = g.transpose(&x, vec![0, 2, 1, 3]);
    let x = g.reshape(&x, &[h * h, p * p * ch as i64]);
    g.linear(&x, w, None)
}

/// `TokenSplit`'s projection and unfold: `side x side` tokens to
/// `2 side x 2 side` of `ch`.
fn split<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    side: usize,
    ch: usize,
    w: &str,
) -> Result<String, OnnxError> {
    let y = g.linear(x, w, None)?;
    let (s, p) = (side as i64, PATCH as i64);
    let y = g.reshape(&y, &[s, s, p, p * ch as i64]);
    let y = g.transpose(&y, vec![0, 2, 1, 3]);
    Ok(g.reshape(&y, &[s * p * s * p, ch as i64]))
}

/// The denoiser's network: inputs `x` `[SIZE * SIZE, CH]` (the scaled
/// noisy texture, row-major cells), `cond` and `noise_cond` `[1, MAP]`
/// (the mapping networks' outputs), `feats` `[FEAT_GRID^2, FEAT]` (the
/// photo's DINOv2 patches); output `out` `[SIZE * SIZE, CH]`.
pub fn graph<T: Tensors + ?Sized>(w: &T) -> Result<Graph, OnnxError> {
    let n = (SIZE * SIZE) as i64;
    let tc = (FEAT_GRID * FEAT_GRID) as i64;
    let mut g = Builder::new(
        w,
        &[
            ("x", &[n, CH as i64]),
            ("cond", &[1, MAP as i64]),
            ("noise_cond", &[1, MAP as i64]),
            ("feats", &[tc, FEAT as i64]),
        ],
    );
    // The photo's features, projected for the cross-attention.
    let ctx = g.linear("feats", "local_proj.proj_in.weight", None)?;
    let ctx = ff(&mut g, &ctx, "local_proj.ff", "noise_cond", CTX)?;
    let ctx_pos = axial_pos(FEAT_GRID, FEAT_GRID);
    // The input with the untied bias, merged into the first level's tokens.
    let bias = g.w.f32s("untied_bias")?;
    let hw = SIZE * SIZE;
    let bias_t: Vec<f32> = (0..hw)
        .flat_map(|i| (0..BIAS_CH).map(move |c| (c, i)))
        .map(|(c, i)| bias[c * hw + i])
        .collect();
    let bias = g.init(vec![n, BIAS_CH as i64], TensorData::F32(bias_t));
    let x = g.concat(vec!["x".into(), bias], 1);
    let mut x = merge(&mut g, &x, SIZE, CH + BIAS_CH, "patch_in.proj.weight")?;
    let mut side = SIZE / PATCH;
    let mut skips = Vec::new();
    let last = LEVELS.len() - 1;
    for (i, &(width, d_ff, depth, kernel, own)) in LEVELS.iter().enumerate() {
        let pos = axial_pos(side, side);
        let heads = width / D_HEAD;
        let (lv, layer0) = if i < last {
            (format!("down_levels.{i}"), 0)
        } else {
            ("mid_level".to_string(), 0)
        };
        let rope_t = rope_inits(
            &mut g,
            &pos,
            &format!("{lv}.{layer0}.self_attn.pos_emb.freqs"),
            heads,
        )?;
        for l in 0..depth {
            x = layer(
                &mut g,
                &x,
                &format!("{lv}.{l}"),
                "cond",
                side,
                width,
                d_ff,
                kernel,
                &rope_t,
            )?;
        }
        let cp = if i < last {
            format!("cross_down_layer.{i}")
        } else {
            "cross_mid_layer.0".to_string()
        };
        let rx = rope_inits(&mut g, &pos, &format!("{cp}.x_pos_emb.freqs"), heads)?;
        let rc = rope_inits(&mut g, &ctx_pos, &format!("{cp}.cond_pos_emb.freqs"), heads)?;
        x = cross(&mut g, &x, &cp, "cond", &ctx, side, width, own, &rx, &rc)?;
        if i < last {
            skips.push((x.clone(), side, width));
            x = merge(&mut g, &x, side, width, &format!("merges.{i}.proj.weight"))?;
            side /= PATCH;
        }
    }
    for i in (0..last).rev() {
        let (skip, s, width) = skips.pop().ok_or_else(|| err("difflocks: skips"))?;
        let (_, d_ff, depth, kernel, own) = LEVELS[i];
        let up = split(&mut g, &x, side, width, &format!("splits.{i}.proj.weight"))?;
        side = s;
        // lerp(skip, up, fac).
        let fac = g.weight(&format!("splits.{i}.fac"), Some(vec![1]))?;
        let d = g.bin("Sub", &up, &skip);
        let d = g.bin("Mul", &d, &fac);
        x = g.bin("Add", &skip, &d);
        let heads = width / D_HEAD;
        let pos = axial_pos(side, side);
        let lv = format!("up_levels.{i}");
        let rope_t = rope_inits(
            &mut g,
            &pos,
            &format!("{lv}.0.self_attn.pos_emb.freqs"),
            heads,
        )?;
        for l in 0..depth {
            x = layer(
                &mut g,
                &x,
                &format!("{lv}.{l}"),
                "cond",
                side,
                width,
                d_ff,
                kernel,
                &rope_t,
            )?;
        }
        let cp = format!("cross_up_layer.{i}");
        let rx = rope_inits(&mut g, &pos, &format!("{cp}.x_pos_emb.freqs"), heads)?;
        let rc = rope_inits(&mut g, &ctx_pos, &format!("{cp}.cond_pos_emb.freqs"), heads)?;
        x = cross(&mut g, &x, &cp, "cond", &ctx, side, width, own, &rx, &rc)?;
    }
    let s = g.weight("out_norm.scale", Some(vec![LEVELS[0].0 as i64]))?;
    let x = rms(&mut g, &x, &s);
    let out = split(&mut g, &x, side, CH, "patch_out.proj.weight")?;
    Ok(g.output(&out, "out", &[n, CH as i64]))
}

/// The denoiser's network loaded on the executor.
pub struct Denoiser {
    m: thinfer_core::onnx::OnnxModel,
}

impl Denoiser {
    pub async fn load<T: Tensors + ?Sized>(
        backend: &Arc<WgpuBackend>,
        w: &T,
    ) -> Result<Self, OnnxError> {
        let (hw, tc) = ((SIZE * SIZE) as i64, (FEAT_GRID * FEAT_GRID) as i64);
        let m = super::views::load(
            backend,
            graph(w)?,
            &[
                ("x", vec![hw, CH as i64]),
                ("cond", vec![1, MAP as i64]),
                ("noise_cond", vec![1, MAP as i64]),
                ("feats", vec![tc, FEAT as i64]),
            ],
        )
        .await?;
        Ok(Self { m })
    }

    /// One evaluation: `x` `[cell][CH]` (already scaled by `c_in`).
    pub async fn run(
        &self,
        x: Vec<f32>,
        cond: Vec<f32>,
        noise_cond: Vec<f32>,
        feats: &[f32],
    ) -> Result<Vec<f32>, OnnxError> {
        super::views::run1(
            &self.m,
            vec![
                ("x", x),
                ("cond", cond),
                ("noise_cond", noise_cond),
                ("feats", feats.to_vec()),
            ],
            "out",
        )
        .await
    }
}

/// The host-side conditioning: the time embedding and the two mapping
/// networks.
pub struct Mapping {
    time_w: Vec<f32>,
    time_in: Vec<f32>,
    time_in_t: Vec<f32>,
    global_w: Vec<f32>,
    global_b: Vec<f32>,
    nets: [MapNet; 2],
}

struct MapNet {
    in_norm: Vec<f32>,
    out_norm: Vec<f32>,
    blocks: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

fn mat(w: &[f32], x: &[f32], out: usize) -> Vec<f32> {
    let i = x.len();
    (0..out)
        .map(|o| {
            w[o * i..(o + 1) * i]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

fn rms_host(x: &[f32], s: &[f32]) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + EPS).sqrt();
    x.iter().zip(s).map(|(v, s)| v * r * s).collect()
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm_erf(x / std::f32::consts::SQRT_2))
}

/// erf (Abramowitz-Stegun 7.1.26 refined to f32 precision by the
/// complementary series' rational fit).
fn libm_erf(x: f32) -> f32 {
    let x = x as f64;
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let y = 1.0
        - t * (-x * x - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    (if x >= 0.0 { y } else { -y }) as f32
}

impl MapNet {
    fn load<T: Tensors + ?Sized>(w: &T, pre: &str) -> Result<Self, OnnxError> {
        let mut blocks = Vec::new();
        while w.has(&format!("{pre}.blocks.{}.norm.scale", blocks.len())) {
            let b = format!("{pre}.blocks.{}", blocks.len());
            blocks.push((
                w.f32s(&format!("{b}.norm.scale"))?,
                w.f32s(&format!("{b}.up_proj.weight"))?,
                w.f32s(&format!("{b}.down_proj.weight"))?,
            ));
        }
        Ok(Self {
            in_norm: w.f32s(&format!("{pre}.in_norm.scale"))?,
            out_norm: w.f32s(&format!("{pre}.out_norm.scale"))?,
            blocks,
        })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut x = rms_host(x, &self.in_norm);
        for (norm, up, down) in &self.blocks {
            let y = rms_host(&x, norm);
            let d_ff = up.len() / y.len() / 2;
            let u = mat(up, &y, 2 * d_ff);
            let h: Vec<f32> = (0..d_ff).map(|i| u[i] * gelu(u[d_ff + i])).collect();
            let y = mat(down, &h, x.len());
            x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        }
        rms_host(&x, &self.out_norm)
    }
}

impl Mapping {
    pub fn load<T: Tensors + ?Sized>(w: &T) -> Result<Self, OnnxError> {
        Ok(Self {
            time_w: w.f32s("time_emb.weight")?,
            time_in: w.f32s("time_in_proj.weight")?,
            time_in_t: w.f32s("time_in_proj_only_t.weight")?,
            global_w: w.f32s("global_latent_encoder.0.weight")?,
            global_b: w.f32s("global_latent_encoder.0.bias")?,
            nets: [
                MapNet::load(w, "mapping")?,
                MapNet::load(w, "mapping_only_t")?,
            ],
        })
    }

    /// (`cond`, `noise_cond`) at noise level `sigma` for the photo's
    /// global feature (patch mean, then class token).
    pub fn at(&self, sigma: f64, global: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let c_noise = (sigma.ln() / 4.0) as f32;
        let f: Vec<f32> = self
            .time_w
            .iter()
            .map(|w| std::f32::consts::TAU * c_noise * w)
            .collect();
        let temb: Vec<f32> = f
            .iter()
            .map(|v| v.cos())
            .chain(f.iter().map(|v| v.sin()))
            .collect();
        let t = mat(&self.time_in, &temb, MAP);
        let gl: Vec<f32> = mat(&self.global_w, global, MAP)
            .iter()
            .zip(&self.global_b)
            .map(|(a, b)| a + b)
            .collect();
        let sum: Vec<f32> = t.iter().zip(&gl).map(|(a, b)| a + b).collect();
        let cond = self.nets[0].run(&sum);
        let noise = self.nets[1].run(&mat(&self.time_in_t, &temb, MAP));
        (cond, noise)
    }
}

/// `get_sigmas_karras(STEPS, ..., rho=7)` with the final zero.
pub fn sigmas() -> Vec<f64> {
    let (a, b) = (SIGMA_MAX.powf(1.0 / RHO), SIGMA_MIN.powf(1.0 / RHO));
    let mut s: Vec<f64> = (0..STEPS)
        .map(|i| (a + i as f64 / (STEPS - 1) as f64 * (b - a)).powf(RHO))
        .collect();
    s.push(0.0);
    s
}

/// The scalp texture for a photo's DINOv2 features (`[grid^2, FEAT]`
/// patches, class token): DPM-Solver++(2M) (`eta = 0`, Heun's correction)
/// from `noise` (`[CH][SIZE][SIZE]`, unit) over the Karras schedule.
/// Returns `[CH][SIZE][SIZE]`.
pub async fn sample<T: Tensors + ?Sized>(
    backend: &Arc<WgpuBackend>,
    w: &T,
    patches: &[f32],
    cls: &[f32],
    noise: &[f32],
    mut on_step: impl FnMut(usize),
) -> Result<Vec<f32>, OnnxError> {
    let map = Mapping::load(w)?;
    let hw = SIZE * SIZE;
    let tc = FEAT_GRID * FEAT_GRID;
    let mean: Vec<f32> = (0..FEAT)
        .map(|c| (0..tc).map(|i| patches[i * FEAT + c]).sum::<f32>() / tc as f32)
        .collect();
    let global: Vec<f32> = mean.iter().chain(cls).copied().collect();
    let m = Denoiser::load(backend, w).await?;
    let sig = sigmas();
    let mut x: Vec<f64> = noise.iter().map(|v| *v as f64 * sig[0]).collect();
    let mut old: Option<Vec<f64>> = None;
    let mut h_last = 0.0;
    for i in 0..STEPS {
        let s = sig[i];
        let (c_skip, c_out, c_in) = (
            SIGMA_DATA * SIGMA_DATA / (s * s + SIGMA_DATA * SIGMA_DATA),
            s * SIGMA_DATA / (s * s + SIGMA_DATA * SIGMA_DATA).sqrt(),
            1.0 / (s * s + SIGMA_DATA * SIGMA_DATA).sqrt(),
        );
        // [CH][cell] to the graph's [cell][CH].
        let xin: Vec<f32> = (0..hw)
            .flat_map(|p| (0..CH).map(move |c| (c, p)))
            .map(|(c, p)| (x[c * hw + p] * c_in) as f32)
            .collect();
        let (cond, noise_cond) = map.at(s, &global);
        let out = m.run(xin, cond, noise_cond, patches).await?;
        let den: Vec<f64> = (0..CH * hw)
            .map(|k| {
                let (c, p) = (k / hw, k % hw);
                out[p * CH + c] as f64 * c_out + x[k] * c_skip
            })
            .collect();
        let s1 = sig[i + 1];
        if s1 == 0.0 {
            x = den;
        } else {
            let h = s.ln() - s1.ln();
            let a = s1 / s;
            let b = -(-h).exp_m1();
            for (xk, dk) in x.iter_mut().zip(&den) {
                *xk = a * *xk + b * dk;
            }
            if let Some(o) = &old {
                let r = h_last / h;
                let k = (b / -h + 1.0) / r;
                for ((xk, dk), ok) in x.iter_mut().zip(&den).zip(o) {
                    *xk += k * (dk - ok);
                }
            }
            old = Some(den);
            h_last = h;
        }
        on_step(i);
    }
    Ok(x.iter().map(|v| *v as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn karras_schedule_runs_from_max_to_min_then_zero() {
        let s = sigmas();
        assert_eq!(s.len(), STEPS + 1);
        assert!((s[0] - SIGMA_MAX).abs() < 1e-9 && (s[STEPS - 1] - SIGMA_MIN).abs() < 1e-12);
        assert_eq!(s[STEPS], 0.0);
    }

    #[test]
    fn erf_matches_known_values() {
        for (x, e) in [
            (0.0f32, 0.0f32),
            (0.5, 0.520_499_9),
            (1.0, 0.842_700_8),
            (-2.0, -0.995_322_3),
        ] {
            assert!((libm_erf(x) - e).abs() < 2e-7, "{x}: {}", libm_erf(x));
        }
    }
}

/// A binary little-endian PLY's vertices (every float/uchar property by
/// name) and triangles (first three corners of each face).
pub struct Ply {
    pub props: Vec<String>,
    /// `[vertex][prop]`.
    pub verts: Vec<Vec<f32>>,
    pub faces: Vec<[u32; 3]>,
}

impl Ply {
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        let end = b
            .windows(11)
            .position(|w| w == b"end_header\n")
            .ok_or("ply: no end_header")?;
        let header = std::str::from_utf8(&b[..end]).map_err(|e| e.to_string())?;
        if !header.contains("binary_little_endian") {
            return Err("ply: not binary little-endian".into());
        }
        let (mut nv, mut nf) = (0usize, 0usize);
        let mut props: Vec<(String, usize)> = Vec::new();
        let mut face_list = (1usize, 4usize);
        let mut in_vertex = false;
        for line in header.lines() {
            let w: Vec<&str> = line.split_whitespace().collect();
            match w.as_slice() {
                ["element", "vertex", n] => {
                    nv = n.parse().map_err(|_| "ply: vertex count")?;
                    in_vertex = true;
                }
                ["element", "face", n] => {
                    nf = n.parse().map_err(|_| "ply: face count")?;
                    in_vertex = false;
                }
                ["property", "list", c, i, _] => {
                    let size = |t: &str| match t {
                        "uchar" | "uint8" | "char" => 1,
                        "ushort" | "short" => 2,
                        _ => 4,
                    };
                    face_list = (size(c), size(i));
                }
                ["property", t, name] if in_vertex => {
                    let size = match *t {
                        "float" | "float32" | "int" | "uint" => 4,
                        "double" => 8,
                        "uchar" | "uint8" | "char" => 1,
                        "ushort" | "short" => 2,
                        _ => return Err(format!("ply: property type {t}")),
                    };
                    props.push((format!("{t}:{name}"), size));
                }
                _ => {}
            }
        }
        let mut p = end + 11;
        let rd = |p: usize, n: usize| -> Result<&[u8], String> {
            b.get(p..p + n).ok_or_else(|| "ply: truncated".to_string())
        };
        let mut verts = Vec::with_capacity(nv);
        for _ in 0..nv {
            let mut row = Vec::with_capacity(props.len());
            for (name, size) in &props {
                let s = rd(p, *size)?;
                p += size;
                row.push(match (name.split(':').next(), size) {
                    (Some("float" | "float32"), 4) => f32::from_le_bytes(s.try_into().unwrap()),
                    (Some("double"), 8) => f64::from_le_bytes(s.try_into().unwrap()) as f32,
                    (_, 1) => s[0] as f32,
                    (_, 2) => u16::from_le_bytes([s[0], s[1]]) as f32,
                    _ => u32::from_le_bytes(s.try_into().unwrap()) as f32,
                });
            }
            verts.push(row);
        }
        let mut faces = Vec::with_capacity(nf);
        for _ in 0..nf {
            let c = rd(p, face_list.0)?;
            let count = match face_list.0 {
                1 => c[0] as usize,
                2 => u16::from_le_bytes([c[0], c[1]]) as usize,
                _ => u32::from_le_bytes(c.try_into().unwrap()) as usize,
            };
            p += face_list.0;
            let mut idx = Vec::with_capacity(count);
            for _ in 0..count {
                let s = rd(p, face_list.1)?;
                p += face_list.1;
                idx.push(match face_list.1 {
                    1 => s[0] as u32,
                    2 => u16::from_le_bytes([s[0], s[1]]) as u32,
                    _ => u32::from_le_bytes(s.try_into().unwrap()),
                });
            }
            for k in 1..count.saturating_sub(1) {
                faces.push([idx[0], idx[k], idx[k + 1]]);
            }
        }
        Ok(Self {
            props: props
                .into_iter()
                .map(|(n, _)| n.split(':').nth(1).unwrap_or("").to_string())
                .collect(),
            verts,
            faces,
        })
    }

    pub fn column(&self, name: &str) -> Option<Vec<f32>> {
        let i = self.props.iter().position(|p| p == name)?;
        Some(self.verts.iter().map(|v| v[i]).collect())
    }

    pub fn positions(&self) -> Option<Vec<[f64; 3]>> {
        let (x, y, z) = (self.column("x")?, self.column("y")?, self.column("z")?);
        Some(
            (0..x.len())
                .map(|i| [x[i] as f64, y[i] as f64, z[i] as f64])
                .collect(),
        )
    }
}

/// The scalp's UV space (`compute_scalp_data`): per vertex its tangent and
/// normal (face frames from the UV mapping, averaged), and a
/// `UV_MAP` lookup from a texel to its nearest UV triangle and barycentrics.
pub struct Scalp {
    verts: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
    /// Per vertex: tangent, normal.
    frames: Vec<[[f64; 3]; 2]>,
    /// Per texel (row = v flipped, column = u): face and barycentrics.
    map: Vec<(u32, [f64; 3])>,
}

/// The scalp lookup's side (`scalp_uv_maps_size`).
const UV_MAP: usize = 512;

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit3(a: [f64; 3], eps: f64) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(eps);
    [a[0] / n, a[1] / n, a[2] / n]
}

impl Scalp {
    pub fn build(ply: &Ply) -> Result<Self, String> {
        let verts = ply.positions().ok_or("scalp: no positions")?;
        let (s, t) = (
            ply.column("s").ok_or("scalp: no uv")?,
            ply.column("t").ok_or("scalp: no uv")?,
        );
        let uv: Vec<[f64; 2]> = (0..verts.len())
            .map(|i| [s[i] as f64, t[i] as f64])
            .collect();
        let faces = ply.faces.clone();
        // Face frames from positions and UVs, averaged at the vertices.
        let eps = 1e-5;
        let mut acc = vec![[[0.0; 3]; 2]; verts.len()];
        let mut cnt = vec![0usize; verts.len()];
        for f in &faces {
            let [a, b, c] = f.map(|i| verts[i as usize]);
            let [ua, ub, uc] = f.map(|i| uv[i as usize]);
            let (v01, v02) = (sub3(b, a), sub3(c, a));
            let n = unit3(cross3(v01, v02), eps);
            let (t01, t02) = (
                [ub[0] - ua[0], ub[1] - ua[1]],
                [uc[0] - ua[0], uc[1] - ua[1]],
            );
            let k = 1.0 / (t01[0] * t02[1] - t01[1] * t02[0]);
            let tg = unit3(
                std::array::from_fn(|i| k * (v01[i] * t02[1] - v02[i] * t01[1])),
                eps,
            );
            for &i in f {
                let i = i as usize;
                for (row, v) in acc[i].iter_mut().zip([tg, n]) {
                    for d in 0..3 {
                        row[d] += v[d];
                    }
                }
                cnt[i] += 1;
            }
        }
        let frames = acc
            .iter()
            .zip(&cnt)
            .map(|(a, &c)| a.map(|v| unit3(v.map(|x| x / c.max(1) as f64), 1e-12)))
            .collect();
        // The texel lookup: each texel's nearest UV triangle (v flipped).
        let fuv: Vec<[[f64; 2]; 3]> = faces
            .iter()
            .map(|f| f.map(|i| [uv[i as usize][0], 1.0 - uv[i as usize][1]]))
            .collect();
        let map = (0..UV_MAP * UV_MAP)
            .map(|i| {
                let (row, col) = (i / UV_MAP, i % UV_MAP);
                let p = [
                    (col as f64 + 0.5) / UV_MAP as f64,
                    (row as f64 + 0.5) / UV_MAP as f64,
                ];
                let mut best = (f64::INFINITY, 0u32, [1.0, 0.0, 0.0]);
                for (fi, t) in fuv.iter().enumerate() {
                    let q = [p[0], p[1], 0.0];
                    let tri = t.map(|v| [v[0], v[1], 0.0]);
                    let (bary, d2) =
                        crate::anny::geom::closest_on_triangle(q, tri[0], tri[1], tri[2]);
                    if d2 < best.0 {
                        best = (d2, fi as u32, bary);
                    }
                }
                (best.1, best.2)
            })
            .collect();
        Ok(Self {
            verts,
            faces,
            frames,
            map,
        })
    }

    /// A strand in its root's frame (`[T][3]`, root at the origin) placed at
    /// `root_uv` (row, column in [0, 1]) on the scalp (`tbn_space_to_world`).
    fn place(&self, root_uv: [f64; 2], pts: &[[f32; 3]]) -> Vec<[f64; 3]> {
        let px = |u: f64| ((u * UV_MAP as f64).floor() as usize).min(UV_MAP - 1);
        let (fi, bary) = self.map[px(root_uv[0]) * UV_MAP + px(root_uv[1])];
        let f = self.faces[fi as usize];
        let mix = |k: usize| -> [f64; 3] {
            unit3(
                std::array::from_fn(|d| {
                    (0..3)
                        .map(|c| bary[c] * self.frames[f[c] as usize][k][d])
                        .sum()
                }),
                1e-12,
            )
        };
        // The root's frame made orthonormal from the interpolated tangent and
        // normal (`interpolate_tbn`; its vertex bitangents go unused).
        let (t, n) = (mix(0), mix(1));
        let b = unit3(cross3(n, t), 1e-12);
        let t = unit3(cross3(b, n), 1e-12);
        let root: [f64; 3] =
            std::array::from_fn(|d| (0..3).map(|c| bary[c] * self.verts[f[c] as usize][d]).sum());
        pts.iter()
            .map(|p| {
                let (a, c, e) = (p[0] as f64, p[1] as f64, p[2] as f64);
                std::array::from_fn(|d| root[d] - t[d] * a + n[d] * c + b[d] * e)
            })
            .collect()
    }
}

/// Strand points per decoded strand, the steps between them, the SIREN's
/// frequency scale.
pub const VERTS: usize = 256;
const SEGS: usize = VERTS - 1;
const SIREN_SCALE: f32 = 30.0;
/// The direction normalization (`get_normalization_data`).
const DIR_MEAN: [f32; 3] = [-8.7517e-07, -9.2789e-05, -4.3253e-04];
const DIR_STD: [f32; 3] = [0.0005, 0.0005, 0.0004];
/// Strands decoded per graph run.
pub const DECODE_CHUNK: usize = 512;
const MOD_LAYERS: usize = 3;
const LATENT: usize = 64;

/// A weight-normalized linear (`LinearWN_v2`: each output row scaled to
/// `g`) folded on the host.
fn wn_linear<T: Tensors + ?Sized>(g: &mut G<T>, x: &str, pre: &str) -> Result<String, OnnxError> {
    let shape = g.w.shape(&format!("{pre}.weight"))?;
    let (o, i) = (shape[0], shape[1]);
    let v = g.w.f32s(&format!("{pre}.weight"))?;
    let gg = g.w.f32s(&format!("{pre}.g"))?;
    let mut wt = vec![0.0f32; i * o];
    for r in 0..o {
        let row = &v[r * i..(r + 1) * i];
        let n = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        for c in 0..i {
            wt[c * o + r] = gg[r] * row[c] / n;
        }
    }
    let w = g.init(vec![i as i64, o as i64], TensorData::F32(wt));
    let y = g.bin("MatMul", x, &w);
    let b = g.weight(&format!("{pre}.bias"), Some(vec![o as i64]))?;
    Ok(g.bin("Add", &y, &b))
}

/// The strand decoder (`StrandGeneratorSiren`, `decode_type="dir"`) over
/// `n` strands: input `z` `[n, 64]`, output `dirs` `[n * 255, 3]` (the
/// normalized steps between points).
pub fn decoder_graph<T: Tensors + ?Sized>(w: &T, n: usize) -> Result<Graph, OnnxError> {
    let rows = (n * SEGS) as i64;
    let mut g = Builder::new(w, &[("z", &[n as i64, LATENT as i64])]);
    let zs = g.w.f32s("decoder.z_scaling")?[0];
    let k = g.scalar(zs);
    let z = g.bin("Mul", "z", &k);
    let z = g.reshape(&z, &[n as i64, 1, LATENT as i64]);
    let zeros = g.init(
        vec![1, SEGS as i64, LATENT as i64],
        TensorData::F32(vec![0.0; SEGS * LATENT]),
    );
    let z = g.bin("Add", &z, &zeros);
    let z0 = g.reshape(&z, &[rows, LATENT as i64]);
    let t: Vec<f32> = (0..n)
        .flat_map(|_| (0..SEGS).map(|j| -1.0 + 2.0 * j as f32 / (SEGS - 1) as f32))
        .collect();
    let t = g.init(vec![rows, 1], TensorData::F32(t));
    let mut z = g.concat(vec![z0.clone(), t.clone()], 1);
    let mut h = t.clone();
    let s30 = g.scalar(SIREN_SCALE);
    for i in 0..MOD_LAYERS {
        let m = wn_linear(&mut g, &z, &format!("decoder.modulation_layers.{i}"))?;
        let m = g.silu(&m);
        let s = g.dense(&h, &format!("decoder.siren_layers.{i}.conv"))?;
        let s = g.bin("Mul", &s, &s30);
        let s = g.node("Sin", vec![s], Vec::new());
        let gain = g.w.f32s(&format!("decoder.gain_per_layer.{i}"))?[0];
        let inv = g.scalar(1.0 / (zs * gain));
        let ms = g.bin("Mul", &m, &s);
        h = g.bin("Mul", &ms, &inv);
        z = g.concat(vec![z0.clone(), m, t.clone()], 1);
    }
    let out = wn_linear(&mut g, &h, "decoder.decode_val")?;
    Ok(g.output(&out, "dirs", &[rows, 3]))
}

/// The roots to grow (`sample_strands_from_scalp_with_density`): every cell
/// kept at its density, then `UPSAMPLE` times as many random points kept at
/// theirs (bilinear); `max` of them at random. Returns (row, column) in
/// [0, 1] and each root's latent (nearest cell).
pub fn roots(texture: &[f32], max: usize, seed: u64) -> Vec<([f64; 2], Vec<f32>)> {
    const UPSAMPLE: usize = 3;
    let hw = SIZE * SIZE;
    let mut rng = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut uniform = move || {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let density: Vec<f64> = texture[LATENT * hw..(LATENT + 1) * hw]
        .iter()
        .map(|&v| {
            let d = (v as f64 * (0.5 / SIGMA_DATA) + 0.5).clamp(0.0, 1.0);
            if d < 0.02 { 0.0 } else { d }
        })
        .collect();
    let mut out: Vec<[f64; 2]> = Vec::new();
    for (i, &d) in density.iter().enumerate() {
        if uniform() <= d {
            out.push([
                (i / SIZE) as f64 / SIZE as f64 + 0.5 / SIZE as f64,
                (i % SIZE) as f64 / SIZE as f64 + 0.5 / SIZE as f64,
            ]);
        }
    }
    let n = out.len() * UPSAMPLE;
    for _ in 0..n {
        let uv = [uniform().clamp(1e-5, 0.9999), uniform().clamp(1e-5, 0.9999)];
        // grid_sample (bilinear, align_corners=False, zeros outside).
        let (fy, fx) = (uv[0] * SIZE as f64 - 0.5, uv[1] * SIZE as f64 - 0.5);
        let (y0, x0) = (fy.floor() as i64, fx.floor() as i64);
        let (ay, ax) = (fy - y0 as f64, fx - x0 as f64);
        let mut d = 0.0;
        for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
            for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
                let (y, x) = (y0 + dy, x0 + dx);
                if y >= 0 && x >= 0 && y < SIZE as i64 && x < SIZE as i64 {
                    d += wy * wx * density[y as usize * SIZE + x as usize];
                }
            }
        }
        if uniform() < d {
            out.push(uv);
        }
    }
    // A random `max` of them (partial Fisher-Yates).
    let keep = out.len().min(max);
    for i in 0..keep {
        let j = i + ((uniform() * (out.len() - i) as f64) as usize).min(out.len() - i - 1);
        out.swap(i, j);
    }
    out.truncate(keep);
    out.into_iter()
        .map(|uv| {
            // grid_sample nearest (align_corners=False): the cell under it.
            let cell = |u: f64| ((u * SIZE as f64 - 0.5).round().max(0.0) as usize).min(SIZE - 1);
            let i = cell(uv[0]) * SIZE + cell(uv[1]);
            (uv, (0..LATENT).map(|c| texture[c * hw + i]).collect())
        })
        .collect()
}

/// The strands for `roots` in their roots' frames (`[VERTS]` points from
/// the origin, metres): decoded in chunks on the executor, the steps
/// de-normalized and summed.
pub async fn decode_local<T: Tensors + ?Sized>(
    backend: &Arc<WgpuBackend>,
    codec: &T,
    roots: &[([f64; 2], Vec<f32>)],
) -> Result<Vec<Vec<[f32; 3]>>, OnnxError> {
    let n = DECODE_CHUNK;
    let m = super::views::load(
        backend,
        decoder_graph(codec, n)?,
        &[("z", vec![n as i64, LATENT as i64])],
    )
    .await?;
    let mut out = Vec::with_capacity(roots.len());
    for chunk in roots.chunks(n) {
        let mut z = vec![0.0f32; n * LATENT];
        for (i, (_, l)) in chunk.iter().enumerate() {
            z[i * LATENT..(i + 1) * LATENT].copy_from_slice(l);
        }
        let dirs = super::views::run1(&m, vec![("z", z)], "dirs").await?;
        for i in 0..chunk.len() {
            let mut p = [0.0f32; 3];
            let mut pts = Vec::with_capacity(VERTS);
            pts.push(p);
            for s in 0..SEGS {
                for (d, pd) in p.iter_mut().enumerate() {
                    *pd += dirs[(i * SEGS + s) * 3 + d] * DIR_STD[d] + DIR_MEAN[d];
                }
                pts.push(p);
            }
            out.push(pts);
        }
    }
    Ok(out)
}

/// The strands for `roots` placed on the scalp: metres, DiffLocks' body
/// frame (y up, z front).
pub async fn decode<T: Tensors + ?Sized>(
    backend: &Arc<WgpuBackend>,
    codec: &T,
    scalp: &Scalp,
    roots: &[([f64; 2], Vec<f32>)],
) -> Result<Vec<Vec<[f64; 3]>>, OnnxError> {
    let local = decode_local(backend, codec, roots).await?;
    Ok(local
        .iter()
        .zip(roots)
        .map(|(pts, (uv, _))| scalp.place(*uv, pts))
        .collect())
}
