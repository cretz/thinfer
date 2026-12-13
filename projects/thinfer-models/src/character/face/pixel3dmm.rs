//! Pixel3DMM (Giebenhain et al., "Pixel3DMM: Versatile Screen-Space Priors
//! for Single-Image 3D Face Reconstruction"): a DINO ViT-B/16 fine-tuned to
//! predict, per pixel of a face crop, which point of FLAME's UV atlas it
//! shows. Every FLAME vertex then finds the pixel showing its UV: a dense 2D
//! correspondence per photo, far richer than 68 landmarks.
//!
//! The whole network runs as one graph on the ONNX executor, built from the
//! Lightning checkpoint (`uv.ckpt`): the ViT (patches im2col'd on the host,
//! position embedding resampled 14 -> 32 on the host like timm), six
//! two-attention transformer blocks, three 2x transposed convolutions
//! (32 -> 256) and a linear head unpatchified on the host to 512 x 512.

use std::collections::HashMap;
use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::format::pytorch::{PtValue, load_tree};
use thinfer_core::onnx::proto::{Graph, TensorData};
use thinfer_core::onnx::{LoadOptions, OnnxError, OnnxModel};

use crate::character::graph::{Builder, Tensors, ints};
use crate::faceswap::image::{Image, warp_affine};

/// Crop side (pixels).
pub const SIZE: usize = 512;
const PATCH: usize = 16;
const GRID: usize = SIZE / PATCH;
const TOKENS: usize = GRID * GRID;
/// The checkpoint's DINO position embedding grid (224 / 16).
const POS_GRID: usize = 14;
const DIM: usize = 768;
const VIT_LAYERS: usize = 12;
const VIT_HEADS: usize = 12;
const VIT_EPS: f32 = 1e-6;
const DEC_LAYERS: usize = 6;
const DEC_HEADS: usize = 8;
const DEC_EPS: f32 = 1e-5;
/// The decoder's output resolution; each feature predicts a 2 x 2 patch.
const DEC_GRID: usize = 256;
/// Pixel3DMM's crop: the detector box made square about its center, grown by this.
const CROP_SCALE: f32 = 1.42;
/// The UV atlas is symmetric about `u = MIRROR_U`, not 0 (in the network's
/// `[-1, 1]` output): a mirrored crop's prediction mirrors about it.
const MIRROR_U: f32 = 0.0075;
const OUT: &str = "out";

/// Output channels: FLAME (u, v).
const CHANNELS: usize = 2;

/// One photo's prediction.
pub struct UvMap {
    /// The crop's top-left corner and side, source pixels.
    pub origin: [f32; 2],
    pub side: f32,
    /// Per crop pixel (row-major, `SIZE * SIZE`), FLAME UV in the convention
    /// of [`super::flame_uv::UV`].
    pub uv: Vec<[f32; 2]>,
}

impl UvMap {
    /// A crop pixel's center in source pixels.
    pub fn source(&self, pixel: usize) -> [f32; 2] {
        let s = self.side / SIZE as f32;
        [
            self.origin[0] + ((pixel % SIZE) as f32 + 0.5) * s,
            self.origin[1] + ((pixel / SIZE) as f32 + 0.5) * s,
        ]
    }
}

pub struct Pixel3dmm {
    model: OnnxModel,
}

fn err(e: impl std::fmt::Display) -> OnnxError {
    OnnxError::Io(format!("pixel3dmm: {e}"))
}

type G<'a> = Builder<'a, PtValue>;

/// Multi-head self-attention over `[tokens, dim]` with a packed q/k/v
/// projection (timm's `qkv` or torch's `in_proj`: q, k, v rows, heads
/// contiguous within each).
#[allow(clippy::too_many_arguments)]
fn attention(
    g: &mut G,
    x: &str,
    tokens: usize,
    heads: usize,
    qkv: &str,
    qkv_bias: Option<&str>,
    proj: &str,
    proj_bias: Option<&str>,
) -> Result<String, OnnxError> {
    let (t, h, d) = (tokens as i64, heads as i64, (DIM / heads) as i64);
    let p = g.linear(x, qkv, qkv_bias)?;
    let p = g.reshape(&p, &[t, 3, h * d]);
    let [q, k, v] = [0, 1, 2].map(|i| {
        let s = g.slice(&p, 1, i, i + 1);
        g.reshape(&s, &[1, t, h * d])
    });
    let o = g.sdpa(&q, &k, &v, 1, t, t, h, d);
    let o = g.reshape(&o, &[t, h * d]);
    g.linear(&o, proj, proj_bias)
}

fn mlp(g: &mut G, x: &str, fc1: &str, fc2: &str) -> Result<String, OnnxError> {
    let y = g.dense(x, fc1)?;
    let y = g.gelu(&y);
    g.dense(&y, fc2)
}

fn conv_t(g: &mut G, x: &str, pre: &str) -> Result<String, OnnxError> {
    let w = g.weight(&format!("{pre}.weight"), None)?;
    let b = g.weight(&format!("{pre}.bias"), None)?;
    Ok(g.node(
        "ConvTranspose",
        vec![x.into(), w, b],
        vec![
            ints("kernel_shape", vec![2, 2]),
            ints("strides", vec![2, 2]),
        ],
    ))
}

/// Bicubic resampling weights of torch's antialiased `interpolate` (cubic
/// a = -0.5, taps renormalized at the borders): `[out][in]`.
fn aa_bicubic(n_in: usize, n_out: usize) -> Vec<Vec<f64>> {
    crate::character::views::resample_weights(n_in, n_out, 2.0, crate::character::views::cubic)
}

/// timm's dynamic-size position embedding: the class token's row, then the
/// patch grid resampled to `GRID x GRID`. `[1 + TOKENS, DIM]`.
fn position_embedding(pos: &[f32]) -> Vec<f32> {
    let w = aa_bicubic(POS_GRID, GRID);
    let mut out = pos[..DIM].to_vec();
    out.reserve(TOKENS * DIM);
    let grid = &pos[DIM..];
    let mut row = vec![0.0f64; DIM];
    for oy in 0..GRID {
        for ox in 0..GRID {
            row.iter_mut().for_each(|v| *v = 0.0);
            for (iy, wy) in w[oy].iter().enumerate().filter(|(_, w)| **w != 0.0) {
                for (ix, wx) in w[ox].iter().enumerate().filter(|(_, w)| **w != 0.0) {
                    let src = &grid[(iy * POS_GRID + ix) * DIM..][..DIM];
                    for (r, s) in row.iter_mut().zip(src) {
                        *r += wy * wx * *s as f64;
                    }
                }
            }
            out.extend(row.iter().map(|&v| v as f32));
        }
    }
    out
}

fn graph(sd: &PtValue, channels: usize) -> Result<Graph, OnnxError> {
    let mut g = Builder::new(
        sd,
        &[("patches", &[TOKENS as i64, (3 * PATCH * PATCH) as i64])],
    );
    let vit = "net.img_encoder.model";
    // Patch embedding (the conv as a linear over im2col'd patches), class
    // token, position embedding.
    let x = g.dense("patches", &format!("{vit}.patch_embed.proj"))?;
    let cls = g.weight(&format!("{vit}.cls_token"), Some(vec![1, DIM as i64]))?;
    let mut x = g.concat(vec![cls, x], 0);
    let pos = position_embedding(&g.w.f32s(&format!("{vit}.pos_embed"))?);
    let pos = g.init(vec![(1 + TOKENS) as i64, DIM as i64], TensorData::F32(pos));
    x = g.bin("Add", &x, &pos);
    for l in 0..VIT_LAYERS {
        let b = format!("{vit}.blocks.{l}");
        let h = g.layer_norm(&x, &format!("{b}.norm1"), VIT_EPS)?;
        let a = attention(
            &mut g,
            &h,
            1 + TOKENS,
            VIT_HEADS,
            &format!("{b}.attn.qkv.weight"),
            Some(&format!("{b}.attn.qkv.bias")),
            &format!("{b}.attn.proj.weight"),
            Some(&format!("{b}.attn.proj.bias")),
        )?;
        x = g.bin("Add", &x, &a);
        let h = g.layer_norm(&x, &format!("{b}.norm2"), VIT_EPS)?;
        let m = mlp(&mut g, &h, &format!("{b}.mlp.fc1"), &format!("{b}.mlp.fc2"))?;
        x = g.bin("Add", &x, &m);
    }
    x = g.layer_norm(&x, &format!("{vit}.norm"), VIT_EPS)?;
    x = g.slice(&x, 0, 1, (1 + TOKENS) as i64);
    // Decoder: residuals start from each block's normalized input.
    let dec = "net.vol_decoder";
    x = g.dense(&x, &format!("{dec}.down_proj"))?;
    for l in 0..DEC_LAYERS {
        let b = format!("{dec}.layers.{l}");
        for (norm_a, attn, norm_m, mlp_pre) in [
            ("norm1", "self_attn", "norm2", "mlp"),
            ("norm3", "self_attn2", "norm4", "mlp2"),
        ] {
            let p = g.layer_norm(&x, &format!("{b}.{norm_a}"), DEC_EPS)?;
            let a = attention(
                &mut g,
                &p,
                TOKENS,
                DEC_HEADS,
                &format!("{b}.{attn}.in_proj_weight"),
                None,
                &format!("{b}.{attn}.out_proj.weight"),
                None,
            )?;
            let p = g.bin("Add", &p, &a);
            let h = g.layer_norm(&p, &format!("{b}.{norm_m}"), DEC_EPS)?;
            let m = mlp(
                &mut g,
                &h,
                &format!("{b}.{mlp_pre}.0"),
                &format!("{b}.{mlp_pre}.3"),
            )?;
            x = g.bin("Add", &p, &m);
        }
    }
    // Tokens to a feature map, three 2x upsamplings, the per-feature 2 x 2 patch head.
    x = g.transpose(&x, vec![1, 0]);
    x = g.reshape(&x, &[1, DIM as i64, GRID as i64, GRID as i64]);
    for k in 1..=3 {
        let y = conv_t(&mut g, &x, &format!("net.t_conv{k}"))?;
        x = g.gelu(&y);
    }
    x = g.reshape(&x, &[DIM as i64, (DEC_GRID * DEC_GRID) as i64]);
    x = g.transpose(&x, vec![1, 0]);
    let y = g.dense(&x, "net.token_2_patch_content")?;
    Ok(g.output(
        &y,
        OUT,
        &[(DEC_GRID * DEC_GRID) as i64, (4 * channels) as i64],
    ))
}

/// ImageNet-normalized crop (`SIZE x SIZE`, RGB 0..255) as ViT patch rows:
/// token `(gy, gx)` = `[c][ky][kx]`, the conv weight's flattening.
fn im2col(crop: &Image, mirror: bool) -> Vec<f32> {
    let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
    let k = 3 * PATCH * PATCH;
    let mut out = vec![0.0f32; TOKENS * k];
    for gy in 0..GRID {
        for gx in 0..GRID {
            let row = &mut out[(gy * GRID + gx) * k..][..k];
            for c in 0..3 {
                for ky in 0..PATCH {
                    for kx in 0..PATCH {
                        let (y, x) = (gy * PATCH + ky, gx * PATCH + kx);
                        let x = if mirror { SIZE - 1 - x } else { x };
                        let v = crop.data[(y * SIZE + x) * 3 + c] / 255.0;
                        row[(c * PATCH + ky) * PATCH + kx] = (v - mean[c]) / std[c];
                    }
                }
            }
        }
    }
    out
}

impl Pixel3dmm {
    /// From Pixel3DMM's UV checkpoint (`uv.ckpt`).
    pub async fn load(backend: Arc<WgpuBackend>, checkpoint: &[u8]) -> Result<Self, OnnxError> {
        let tree = load_tree(checkpoint).map_err(err)?;
        let sd = tree.get("state_dict").ok_or_else(|| err("no state_dict"))?;
        let graph = graph(sd, CHANNELS)?;
        let shapes = HashMap::from([(
            "patches".to_string(),
            vec![TOKENS as i64, (3 * PATCH * PATCH) as i64],
        )]);
        let model = OnnxModel::load_graph(backend, graph, &shapes, LoadOptions::default()).await?;
        Ok(Self { model })
    }

    /// The network's raw output for a `SIZE x SIZE` crop, `[channel][SIZE *
    /// SIZE]`, averaged with the mirrored crop's (Pixel3DMM's inference).
    pub async fn raw(&self, crop: &Image) -> Result<Vec<Vec<f32>>, OnnxError> {
        let ch = CHANNELS;
        let mut acc = vec![vec![0.0f32; SIZE * SIZE]; ch];
        for mirror in [false, true] {
            let out = self
                .model
                .run(&HashMap::from([(
                    "patches".to_string(),
                    im2col(crop, mirror),
                )]))
                .await?;
            let (_, y) = out.get(OUT).ok_or_else(|| err("no output"))?;
            // Feature (h, w) holds its 2 x 2 patch as [p][q][channel].
            for (t, f) in y.chunks_exact(4 * ch).enumerate() {
                let (h, w) = (t / DEC_GRID, t % DEC_GRID);
                for p in 0..2 {
                    for q in 0..2 {
                        let (py, px) = (2 * h + p, 2 * w + q);
                        let px = if mirror { SIZE - 1 - px } else { px };
                        for (c, a) in acc.iter_mut().enumerate() {
                            let v = f[(p * 2 + q) * ch + c];
                            let v = if mirror && c == 0 {
                                2.0 * MIRROR_U - v
                            } else {
                                v
                            };
                            a[py * SIZE + px] += 0.5 * v;
                        }
                    }
                }
            }
        }
        Ok(acc)
    }

    /// Pixel3DMM's crop of the face in `bbox` (detector box, source pixels).
    pub fn crop(img: &Image, bbox: [f32; 4]) -> (Image, [f32; 2], f32) {
        let side = (bbox[2] - bbox[0]).max(bbox[3] - bbox[1]) * CROP_SCALE;
        let c = [(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5];
        // Shifted inside the photo where it fits (as Pixel3DMM crops).
        let fit = |c: f32, n: usize| {
            let lo = c - side * 0.5;
            if side >= n as f32 {
                lo
            } else {
                lo.clamp(0.0, n as f32 - side)
            }
        };
        let origin = [fit(c[0], img.w), fit(c[1], img.h)];
        let s = SIZE as f32 / side;
        let m = [s, 0.0, -origin[0] * s, 0.0, s, -origin[1] * s];
        (warp_affine(img, &m, SIZE, SIZE), origin, side)
    }

    /// The UV map of the face in `bbox`.
    pub async fn predict_uv(&self, img: &Image, bbox: [f32; 4]) -> Result<UvMap, OnnxError> {
        let (crop, origin, side) = Self::crop(img, bbox);
        let r = self.raw(&crop).await?;
        let uv = r[0]
            .iter()
            .zip(&r[1])
            .map(|(u, v)| [(u + 1.0) * 0.5, (v + 1.0) * 0.5])
            .collect();
        Ok(UvMap { origin, side, uv })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aa_bicubic_rows_sum_to_one_and_interpolate_linear_ramps() {
        let w = aa_bicubic(POS_GRID, GRID);
        for row in &w {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        // Away from the borders a cubic kernel reproduces a ramp exactly.
        for (o, row) in w.iter().enumerate().skip(4).take(GRID - 8) {
            let got: f64 = row.iter().enumerate().map(|(i, w)| w * i as f64).sum();
            let want = (o as f64 + 0.5) * POS_GRID as f64 / GRID as f64 - 0.5;
            assert!((got - want).abs() < 1e-9, "{o}: {got} vs {want}");
        }
    }
}
