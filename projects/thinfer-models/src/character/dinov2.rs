//! DINOv2 (Oquab et al., "DINOv2: Learning Robust Visual Features without
//! Supervision", TMLR 2024; Darcet et al., "Vision Transformers Need
//! Registers", ICLR 2024) as a graph on the ONNX executor: the image
//! backbone of the strand hair models (SAFE-Hair's ViT-B/14, DiffLocks'
//! ViT-L/14 with registers). Ground truth: `facebookresearch/dinov2`'s
//! `forward_features` (torch hub key names): patches (im2col'd on the host),
//! class token plus the position embedding (bicubic-resized to the grid the
//! way `interpolate_pos_encoding` does), register tokens, pre-norm blocks
//! with layer scale, the final norm.

use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::onnx::OnnxError;
use thinfer_core::onnx::proto::{Graph, TensorData};

use super::graph::{Builder, Tensors, err};
use crate::faceswap::image::Image;

pub const PATCH: usize = 14;
const EPS: f32 = 1e-6;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// A DINOv2 backbone under `prefix` in a checkpoint.
#[derive(Clone, Debug)]
pub struct Config {
    pub prefix: String,
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    /// Image side (pixels, a multiple of [`PATCH`]).
    pub size: usize,
    /// How the position embedding is resized to the grid.
    pub pos: PosResize,
}

/// `interpolate_pos_encoding`'s two settings.
#[derive(Clone, Copy, Debug)]
pub enum PosResize {
    /// Bicubic (a = -0.75, no antialias) at the scale factor
    /// `(grid + offset) / m` (the original models: offset 0.1).
    Bicubic { offset: f64 },
    /// Antialiased bicubic (a = -0.5, PIL's taps) to exactly the grid (the
    /// models with registers).
    Antialiased,
}

impl Config {
    pub fn grid(&self) -> usize {
        self.size / PATCH
    }

    pub fn patches(&self) -> usize {
        self.grid() * self.grid()
    }
}

/// The backbone's outputs, normalized (`x_norm_*`).
pub struct Features {
    pub cls: Vec<f32>,
    /// `[grid * grid, dim]`, row-major over the grid.
    pub patches: Vec<f32>,
}

/// The graph: input `patches` `[grid^2, 3 * 14 * 14]`, output `tokens`
/// `[1 + registers + grid^2, dim]` (class, registers, patches).
pub fn graph<T: Tensors + ?Sized>(w: &T, c: &Config) -> Result<Graph, OnnxError> {
    let (n, k) = (c.patches(), 3 * PATCH * PATCH);
    let mut g = Builder::new(w, &[("patches", &[n as i64, k as i64])]);
    // Keys under the prefix (none for a bare torch-hub checkpoint).
    let p = |s: &str| {
        if c.prefix.is_empty() {
            s.to_string()
        } else {
            format!("{}.{s}", c.prefix)
        }
    };
    let dim = c.dim as i64;
    let x = g.dense("patches", &p("patch_embed.proj"))?;
    // Class token and the position embedding (its class row unchanged, its
    // grid resized), then the registers, which take no position.
    let pos_raw = g.w.f32s(&p("pos_embed"))?;
    let pos = position_embedding(&pos_raw, c.dim, c.grid(), c.pos)?;
    let cls = g.weight(&p("cls_token"), Some(vec![1, dim]))?;
    let x = g.concat(vec![cls, x], 0);
    let pos = g.init(vec![(1 + n) as i64, dim], TensorData::F32(pos));
    let mut x = g.bin("Add", &x, &pos);
    let registers = if g.w.has(&p("register_tokens")) {
        g.w.shape(&p("register_tokens"))?.iter().product::<usize>() / c.dim
    } else {
        0
    };
    if registers > 0 {
        let r = g.weight(&p("register_tokens"), Some(vec![registers as i64, dim]))?;
        let head = g.slice(&x, 0, 0, 1);
        let rest = g.slice(&x, 0, 1, (1 + n) as i64);
        x = g.concat(vec![head, r, rest], 0);
    }
    let t = (1 + registers + n) as i64;
    let (h, d) = (c.heads as i64, (c.dim / c.heads) as i64);
    for l in 0..c.depth {
        let b = |s: &str| p(&format!("blocks.{l}.{s}"));
        let y = g.layer_norm(&x, &b("norm1"), EPS)?;
        let qkv = g.dense(&y, &b("attn.qkv"))?;
        let qkv = g.reshape(&qkv, &[t, 3, dim]);
        let [q, k, v] = [0, 1, 2].map(|i| {
            let s = g.slice(&qkv, 1, i, i + 1);
            g.reshape(&s, &[1, t, dim])
        });
        let a = g.sdpa(&q, &k, &v, 1, t, t, h, d);
        let a = g.reshape(&a, &[t, dim]);
        let a = g.dense(&a, &b("attn.proj"))?;
        let a = scale_by(&mut g, &a, &b("ls1.gamma"), c.dim)?;
        x = g.bin("Add", &x, &a);
        let y = g.layer_norm(&x, &b("norm2"), EPS)?;
        let y = g.dense(&y, &b("mlp.fc1"))?;
        let y = g.gelu(&y);
        let y = g.dense(&y, &b("mlp.fc2"))?;
        let y = scale_by(&mut g, &y, &b("ls2.gamma"), c.dim)?;
        x = g.bin("Add", &x, &y);
    }
    let x = g.layer_norm(&x, &p("norm"), EPS)?;
    Ok(g.output(&x, "tokens", &[t, dim]))
}

/// `x * gamma` (layer scale), or `x` when the checkpoint has none.
fn scale_by<T: Tensors + ?Sized>(
    g: &mut Builder<'_, T>,
    x: &str,
    key: &str,
    dim: usize,
) -> Result<String, OnnxError> {
    if !g.w.has(key) {
        return Ok(x.to_string());
    }
    let s = g.weight(key, Some(vec![dim as i64]))?;
    Ok(g.bin("Mul", x, &s))
}

/// The position embedding for a `grid x grid` patch grid: the class row,
/// then the trained `m x m` grid resized as `interpolate_pos_encoding` does
/// (unchanged at its own size; else bicubic, a = -0.75, no antialias, at the
/// scale factor `(grid + 0.1) / m`, half-pixel centers). `[1 + grid^2, dim]`.
pub fn position_embedding(
    pos: &[f32],
    dim: usize,
    grid: usize,
    how: PosResize,
) -> Result<Vec<f32>, OnnxError> {
    let m2 = pos.len() / dim - 1;
    let m = (m2 as f64).sqrt().round() as usize;
    if m * m != m2 {
        return Err(err(format!("pos_embed has {m2} patch rows, not a square")));
    }
    if m == grid {
        return Ok(pos.to_vec());
    }
    let w: Vec<Vec<(usize, f64)>> = match how {
        PosResize::Bicubic { offset } => {
            bicubic_weights(m, grid, (grid as f64 + offset) / m as f64)
        }
        PosResize::Antialiased => super::views::resample_weights(m, grid, 2.0, super::views::cubic)
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .enumerate()
                    .filter(|(_, w)| *w != 0.0)
                    .collect()
            })
            .collect(),
    };
    let mut out = pos[..dim].to_vec();
    let src = &pos[dim..];
    let mut row = vec![0.0f64; dim];
    for oy in 0..grid {
        for ox in 0..grid {
            row.iter_mut().for_each(|v| *v = 0.0);
            for &(iy, wy) in &w[oy] {
                for &(ix, wx) in &w[ox] {
                    for (r, s) in row.iter_mut().zip(&src[(iy * m + ix) * dim..][..dim]) {
                        *r += wy * wx * *s as f64;
                    }
                }
            }
            out.extend(row.iter().map(|&v| v as f32));
        }
    }
    Ok(out)
}

/// torch's bicubic `interpolate` taps (a = -0.75, `align_corners=False`,
/// no antialias) at an explicit scale factor: per output index, the input
/// indices (clamped at the borders) and their weights.
fn bicubic_weights(n_in: usize, n_out: usize, scale: f64) -> Vec<Vec<(usize, f64)>> {
    const A: f64 = -0.75;
    let cubic = |x: f64| {
        let x = x.abs();
        if x <= 1.0 {
            ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
        } else {
            0.0
        }
    };
    (0..n_out)
        .map(|o| {
            let src = (o as f64 + 0.5) / scale - 0.5;
            let i0 = src.floor();
            let t = src - i0;
            (-1..=2)
                .map(|k| {
                    let i = (i0 as i64 + k).clamp(0, n_in as i64 - 1) as usize;
                    (i, cubic(t - k as f64))
                })
                .collect()
        })
        .collect()
}

/// An RGB image (0..255, already `size x size`) as ImageNet-normalized
/// patch rows: token `(gy, gx)` = `[c][ky][kx]`, the patch conv's layout.
pub fn im2col(img: &Image, c: &Config) -> Vec<f32> {
    let (grid, k) = (c.grid(), 3 * PATCH * PATCH);
    let mut out = vec![0.0f32; grid * grid * k];
    for gy in 0..grid {
        for gx in 0..grid {
            let row = &mut out[(gy * grid + gx) * k..][..k];
            for ch in 0..3 {
                for ky in 0..PATCH {
                    for kx in 0..PATCH {
                        let (y, x) = (gy * PATCH + ky, gx * PATCH + kx);
                        let v = img.data[(y * img.w + x) * 3 + ch] / 255.0;
                        row[(ch * PATCH + ky) * PATCH + kx] = (v - MEAN[ch]) / STD[ch];
                    }
                }
            }
        }
    }
    out
}

/// Run the backbone on `img` (already `size x size`, RGB 0..255): built,
/// loaded, run once and dropped.
pub async fn run<T: Tensors + ?Sized>(
    backend: &Arc<WgpuBackend>,
    w: &T,
    c: &Config,
    img: &Image,
) -> Result<Features, OnnxError> {
    let (n, k) = (c.patches() as i64, (3 * PATCH * PATCH) as i64);
    let m = super::views::load(backend, graph(w, c)?, &[("patches", vec![n, k])]).await?;
    let t = super::views::run1(&m, vec![("patches", im2col(img, c))], "tokens").await?;
    Ok(split(&t, c))
}

/// The normalized class token and patch tokens of a run's `tokens` output.
pub fn split(tokens: &[f32], c: &Config) -> Features {
    let n = c.patches();
    let skip = tokens.len() / c.dim - n;
    Features {
        cls: tokens[..c.dim].to_vec(),
        patches: tokens[skip * c.dim..].to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bicubic_weights_interpolate() {
        // At scale 1 every output is its own input.
        for (o, taps) in bicubic_weights(37, 37, 1.0).iter().enumerate() {
            let v: f64 = taps.iter().map(|&(i, w)| w * i as f64).sum();
            assert!((v - o as f64).abs() < 1e-12, "{o}: {v}");
        }
        // Resampled, the weights sum to one and a ramp stays close to a ramp
        // away from the borders: with PyTorch's A = -0.75 (kept for parity)
        // cubic convolution does not reproduce it exactly (only A = -0.5
        // does), off by up to ~5% of a step ((A + 0.5) t (1 - t) (2t - 1) scaled).
        let w = bicubic_weights(37, 55, 55.1 / 37.0);
        for (o, taps) in w.iter().enumerate().skip(4).take(40) {
            let v: f64 = taps.iter().map(|&(i, w)| w * i as f64).sum();
            let src = (o as f64 + 0.5) * 37.0 / 55.1 - 0.5;
            assert!((v - src).abs() < 0.06, "{o}: {v} vs {src}");
            assert!((taps.iter().map(|t| t.1).sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }
}
