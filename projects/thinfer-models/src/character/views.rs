//! Six views of a head from one photo: SOAP's multi-view head diffusion
//! (Luffuly/head-mvimage-diffuser, MIT; Liao et al., "SOAP: Style-Omniscient
//! Animatable Portraits", SIGGRAPH 2025). The model sees one framed photo
//! (the head and shoulders on white) and draws the same head from six yaws
//! ([`VIEWS`]) as orthographic views about the vertical axis, jointly, so the
//! views agree with each other: the back and sides of the hair, the profile.
//!
//! Ground truth: diffusers `StableDiffusionImageVariationPipeline` as SOAP
//! drives it (`MVDiffusionImagePipeline`): a CLIP ViT-L/14 image embedding
//! (one cross-attention token), the photo's SD-VAE latent concatenated to the
//! noise (8 input channels), an SD-1.5 UNet whose self-attention runs over the
//! six views jointly and whose class embedding names each view, 50 DDIM steps
//! (eta 1) with guidance 1.5 against a zero embedding and zero latent.
//!
//! Every network runs as a graph on the ONNX executor, built from the
//! checkpoint's safetensors (see [`super::graph`]), one at a time: the CLIP
//! tower, the VAE encoder, the UNet for every step, the VAE decoder.

use std::collections::HashMap;
use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::onnx::proto::{Graph, TensorData};
use thinfer_core::onnx::{LoadOptions, OnnxError, OnnxModel};

use super::face::{Photo, class};
use super::graph::{Builder, Safetensors, Tensors, err};
use crate::faceswap::image::Image;

/// The views' yaws (degrees), in the model's class-label order.
pub const VIEWS: [f64; 6] = [0.0, -90.0, 180.0, 90.0, -45.0, 45.0];
/// Generated view side (pixels).
pub const SIZE: usize = 256;
const N_VIEWS: usize = VIEWS.len();
/// Classifier-free guidance doubles the batch: unconditional views first.
const BATCH: usize = 2 * N_VIEWS;
const LATENT: usize = SIZE / 8;
const LATENT_CH: usize = 4;
const STEPS: usize = 50;
const GUIDANCE: f32 = 1.5;
const ETA: f64 = 1.0;
/// DDPM training schedule (`scaled_linear`).
const TRAIN_STEPS: usize = 1000;
const BETAS: (f64, f64) = (0.00085, 0.012);
const VAE_SCALE: f32 = 0.18215;
const GROUPS: i64 = 32;
const VAE_EPS: f32 = 1e-6;
const VAE_BLOCKS: [i64; 4] = [128, 256, 512, 512];
const VAE_LAYERS: usize = 2;
const UNET_BLOCKS: [i64; 4] = [320, 640, 1280, 1280];
const UNET_LAYERS: usize = 2;
const UNET_HEADS: i64 = 8;
const RES_EPS: f32 = 1e-5;
const TRANSFORMER_NORM_EPS: f32 = 1e-6;
const LN_EPS: f32 = 1e-5;
const TIME_DIM: usize = 320;
const TIME_EMBED: usize = 1280;
const CLIP_SIZE: usize = 224;
const CLIP_PATCH: usize = 14;
const CLIP_GRID: usize = CLIP_SIZE / CLIP_PATCH;
const CLIP_TOKENS: usize = CLIP_GRID * CLIP_GRID + 1;
const CLIP_DIM: i64 = 1024;
const CLIP_LAYERS: usize = 24;
const CLIP_HEADS: i64 = 16;
const CLIP_EPS: f32 = 1e-5;
const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];
const EMBED: usize = 768;

/// The checkpoint's three safetensors files, each read when its stage runs
/// (its bytes gone once the stage's graph holds its weights).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    ImageEncoder,
    Vae,
    Unet,
}

/// Reads a [`Part`]'s file.
pub type ReadPart<'a> = &'a dyn Fn(Part) -> Result<Vec<u8>, OnnxError>;

/// A stage's graph from its part's file.
fn build(
    read: ReadPart,
    part: Part,
    graph: fn(&Safetensors) -> Result<Graph, OnnxError>,
) -> Result<Graph, OnnxError> {
    let bytes = read(part)?;
    graph(&Safetensors::new(&bytes)?)
}

/// Antialiased separable resampling weights (`[out][in]`), PIL's scheme: the
/// filter `kernel` of half-width `support` stretched by the downscale, taps
/// renormalized at the borders.
pub(crate) fn resample_weights(
    n_in: usize,
    n_out: usize,
    support: f64,
    kernel: impl Fn(f64) -> f64,
) -> Vec<Vec<f64>> {
    let scale = n_in as f64 / n_out as f64;
    let stretch = scale.max(1.0);
    let reach = support * stretch;
    (0..n_out)
        .map(|o| {
            let c = scale * (o as f64 + 0.5);
            let lo = ((c - reach + 0.5) as isize).max(0) as usize;
            let hi = ((c + reach + 0.5) as usize).min(n_in);
            let mut w = vec![0.0; n_in];
            for (j, wj) in w.iter_mut().enumerate().take(hi).skip(lo) {
                *wj = kernel((j as f64 - c + 0.5) / stretch);
            }
            let s: f64 = w.iter().sum();
            w.iter_mut().for_each(|v| *v /= s);
            w
        })
        .collect()
}

/// Keys' cubic (a = -0.5): PIL's `BICUBIC`, torch's antialiased bicubic.
pub(crate) fn cubic(x: f64) -> f64 {
    let (x, a) = (x.abs(), -0.5);
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// PIL's `LANCZOS` (a = 3).
fn lanczos(x: f64) -> f64 {
    let sinc = |x: f64| {
        if x.abs() < 1e-12 {
            1.0
        } else {
            let p = std::f64::consts::PI * x;
            p.sin() / p
        }
    };
    if x.abs() < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// `img` resampled to `w x h` (RGB, 0..255).
fn resize(img: &Image, w: usize, h: usize, support: f64, kernel: impl Fn(f64) -> f64) -> Image {
    let wx = resample_weights(img.w, w, support, &kernel);
    let wy = resample_weights(img.h, h, support, &kernel);
    let mut rows = vec![0.0f64; img.h * w * 3];
    for y in 0..img.h {
        for (x, wr) in wx.iter().enumerate() {
            for (i, &k) in wr.iter().enumerate().filter(|(_, k)| **k != 0.0) {
                for c in 0..3 {
                    rows[(y * w + x) * 3 + c] += k * img.data[(y * img.w + i) * 3 + c] as f64;
                }
            }
        }
    }
    let mut out = Image::new(w, h);
    for (y, wc) in wy.iter().enumerate() {
        for (i, &k) in wc.iter().enumerate().filter(|(_, k)| **k != 0.0) {
            for x in 0..w {
                for c in 0..3 {
                    out.data[(y * w + x) * 3 + c] += (k * rows[(i * w + x) * 3 + c]) as f32;
                }
            }
        }
    }
    out.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 255.0));
    out
}

/// SOAP's framing below the chin: the landmark box's bottom plus this share
/// of its height.
const FRAME_CUT: f64 = 0.2;
/// SOAP's margin around the person, a share of the square's side.
const FRAME_MARGIN: f64 = 0.1;

/// The model's input from an analyzed photo, framed as SOAP frames it: the
/// person (the wide parse's foreground) matted onto white, cut below the
/// chin, cropped to their bounds and squared with a margin.
pub fn frame(p: &Photo) -> Image {
    let (top, bottom) =
        p.lm.iter()
            .fold((f64::MAX, f64::MIN), |(t, b), l| (t.min(l[1]), b.max(l[1])));
    let cut = bottom + FRAME_CUT * (bottom - top);
    let (w, h) = (p.img.w, p.img.h);
    let fg = |x: usize, y: usize| {
        let c = p.wide[y * w + x];
        (y as f64) < cut && c != 0 && c != class::NONE
    };
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for y in 0..h {
        for x in 0..w {
            if fg(x, y) {
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return p.img.clone();
    }
    let s = (x1 - x0).max(y1 - y0);
    let pad = (s as f64 * FRAME_MARGIN) as usize;
    let side = s + 2 * pad;
    let (ox, oy) = (pad + (s - (x1 - x0)) / 2, pad + (s - (y1 - y0)) / 2);
    let mut out = Image::new(side, side);
    out.data.iter_mut().for_each(|v| *v = 255.0);
    for y in y0..y1 {
        for x in x0..x1 {
            if fg(x, y) {
                let d = ((oy + y - y0) * side + ox + x - x0) * 3;
                out.data[d..d + 3].copy_from_slice(&p.img.data[(y * w + x) * 3..][..3]);
            }
        }
    }
    out
}

/// A view enlarged `factor` times (Lanczos) for the face networks, which
/// expect photo-sized faces.
pub fn enlarge(img: &Image, factor: usize) -> Image {
    resize(img, img.w * factor, img.h * factor, 3.0, lanczos)
}

/// Fractional bits of PIL's 8-bit resampling coefficients.
const PIL_PRECISION: u32 = 22;

/// One pass of PIL's 8-bit resampling over `n` lines of `len_in` samples
/// (`stride` apart within a line, `step` between lines): fixed-point
/// coefficients, each output rounded and clipped to 0..255.
#[allow(clippy::too_many_arguments)]
fn pil_pass(
    src: &[f32],
    weights: &[Vec<f64>],
    lines: usize,
    line_step: usize,
    sample_step: usize,
    out_line_step: usize,
    out_sample_step: usize,
    out_len: usize,
) -> Vec<f32> {
    let fixed: Vec<Vec<(usize, i64)>> = weights
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .filter(|(_, w)| **w != 0.0)
                .map(|(i, &w)| {
                    let k = w * (1u64 << PIL_PRECISION) as f64;
                    (
                        i,
                        if k < 0.0 {
                            (k - 0.5) as i64
                        } else {
                            (k + 0.5) as i64
                        },
                    )
                })
                .collect()
        })
        .collect();
    let mut out = vec![0.0f32; out_len];
    for line in 0..lines {
        for (o, taps) in fixed.iter().enumerate() {
            for c in 0..3 {
                let mut acc: i64 = 1 << (PIL_PRECISION - 1);
                for &(i, k) in taps {
                    acc += src[line * line_step + i * sample_step + c] as i64 * k;
                }
                out[line * out_line_step + o * out_sample_step + c] =
                    (acc >> PIL_PRECISION).clamp(0, 255) as f32;
            }
        }
    }
    out
}

/// PIL's `Image.resize` of an 8-bit RGB image (what the reference's
/// preprocessing runs): horizontal pass, rounded to 8 bits, then vertical.
fn resize_pil(img: &Image, w: usize, h: usize, support: f64, kernel: impl Fn(f64) -> f64) -> Image {
    let px: Vec<f32> = img
        .data
        .iter()
        .map(|v| v.round().clamp(0.0, 255.0))
        .collect();
    let rows = if w == img.w {
        px
    } else {
        let wx = resample_weights(img.w, w, support, &kernel);
        pil_pass(&px, &wx, img.h, img.w * 3, 3, w * 3, 3, img.h * w * 3)
    };
    let data = if h == img.h {
        rows
    } else {
        let wy = resample_weights(img.h, h, support, &kernel);
        pil_pass(&rows, &wy, w, 3, w * 3, 3, w * 3, h * w * 3)
    };
    Image { w, h, data }
}

/// CLIP's input: shortest side to 224 (bicubic), center crop, normalized,
/// as patch rows `[c][ky][kx]` (the patch conv's flattening).
fn clip_patches(img: &Image) -> Vec<f32> {
    let s = CLIP_SIZE as f64 / img.w.min(img.h) as f64;
    let (w, h) = (
        ((img.w as f64 * s).round() as usize).max(CLIP_SIZE),
        ((img.h as f64 * s).round() as usize).max(CLIP_SIZE),
    );
    let r = resize_pil(img, w, h, 2.0, cubic);
    let (x0, y0) = ((w - CLIP_SIZE) / 2, (h - CLIP_SIZE) / 2);
    let k = 3 * CLIP_PATCH * CLIP_PATCH;
    let mut out = vec![0.0f32; (CLIP_TOKENS - 1) * k];
    for gy in 0..CLIP_GRID {
        for gx in 0..CLIP_GRID {
            let row = &mut out[(gy * CLIP_GRID + gx) * k..][..k];
            for c in 0..3 {
                for ky in 0..CLIP_PATCH {
                    for kx in 0..CLIP_PATCH {
                        let (y, x) = (y0 + gy * CLIP_PATCH + ky, x0 + gx * CLIP_PATCH + kx);
                        let v = r.data[(y * w + x) * 3 + c] / 255.0;
                        row[(c * CLIP_PATCH + ky) * CLIP_PATCH + kx] =
                            (v - CLIP_MEAN[c]) / CLIP_STD[c];
                    }
                }
            }
        }
    }
    out
}

/// The VAE's input: `SIZE x SIZE` (Lanczos), `[1, 3, SIZE, SIZE]` in [-1, 1].
fn vae_pixels(img: &Image) -> Vec<f32> {
    let r = resize_pil(img, SIZE, SIZE, 3.0, lanczos);
    let mut out = vec![0.0f32; 3 * SIZE * SIZE];
    for (p, px) in r.data.chunks_exact(3).enumerate() {
        for c in 0..3 {
            out[c * SIZE * SIZE + p] = px[c] / 127.5 - 1.0;
        }
    }
    out
}

fn clip_graph(w: &Safetensors) -> Result<Graph, OnnxError> {
    let patches = (CLIP_TOKENS - 1) as i64;
    let k = (3 * CLIP_PATCH * CLIP_PATCH) as i64;
    let t = CLIP_TOKENS as i64;
    let mut g = Builder::new(w, &[("patches", &[1, patches, k])]);
    let x = g.linear(
        "patches",
        "vision_model.embeddings.patch_embedding.weight",
        None,
    )?;
    let cls = g.weight(
        "vision_model.embeddings.class_embedding",
        Some(vec![1, 1, CLIP_DIM]),
    )?;
    let x = g.concat(vec![cls, x], 1);
    let pos = g.weight("vision_model.embeddings.position_embedding.weight", None)?;
    let x = g.bin("Add", &x, &pos);
    let mut x = g.layer_norm(&x, "vision_model.pre_layrnorm", CLIP_EPS)?;
    let d = CLIP_DIM / CLIP_HEADS;
    for l in 0..CLIP_LAYERS {
        let p = format!("vision_model.encoder.layers.{l}");
        let h = g.layer_norm(&x, &format!("{p}.layer_norm1"), CLIP_EPS)?;
        let q = g.dense(&h, &format!("{p}.self_attn.q_proj"))?;
        let kk = g.dense(&h, &format!("{p}.self_attn.k_proj"))?;
        let v = g.dense(&h, &format!("{p}.self_attn.v_proj"))?;
        let a = g.sdpa(&q, &kk, &v, 1, t, t, CLIP_HEADS, d);
        let a = g.dense(&a, &format!("{p}.self_attn.out_proj"))?;
        x = g.bin("Add", &x, &a);
        let h = g.layer_norm(&x, &format!("{p}.layer_norm2"), CLIP_EPS)?;
        let m = g.dense(&h, &format!("{p}.mlp.fc1"))?;
        let m = g.quick_gelu(&m);
        let m = g.dense(&m, &format!("{p}.mlp.fc2"))?;
        x = g.bin("Add", &x, &m);
    }
    let pooled = g.slice(&x, 1, 0, 1);
    let pooled = g.layer_norm(&pooled, "vision_model.post_layernorm", CLIP_EPS)?;
    let e = g.linear(&pooled, "visual_projection.weight", None)?;
    let e = g.reshape(&e, &[1, EMBED as i64]);
    Ok(g.output(&e, "embeds", &[1, EMBED as i64]))
}

/// A ResNet block over an `[n, c, h, w]` map (`dims`) to `cout` channels;
/// `temb`: the block's `silu(time embedding)` when it takes one.
fn resnet<T: Tensors + ?Sized>(
    g: &mut Builder<T>,
    x: &str,
    pre: &str,
    dims: [i64; 4],
    eps: f32,
    temb: Option<&str>,
) -> Result<(String, i64), OnnxError> {
    let [n, _, h, w] = dims;
    let cout = g.w.shape(&format!("{pre}.conv1.weight"))?[0] as i64;
    let y = g.group_norm(x, &format!("{pre}.norm1"), dims, GROUPS, eps)?;
    let y = g.silu(&y);
    let mut y = g.conv_same(&y, &format!("{pre}.conv1"))?;
    if let Some(t) = temb {
        let p = g.dense(t, &format!("{pre}.time_emb_proj"))?;
        let p = g.reshape(&p, &[n, cout, 1, 1]);
        y = g.bin("Add", &y, &p);
    }
    let out = [n, cout, h, w];
    let y = g.group_norm(&y, &format!("{pre}.norm2"), out, GROUPS, eps)?;
    let y = g.silu(&y);
    let y = g.conv_same(&y, &format!("{pre}.conv2"))?;
    let skip = if g.w.has(&format!("{pre}.conv_shortcut.weight")) {
        g.conv_same(x, &format!("{pre}.conv_shortcut"))?
    } else {
        x.to_string()
    };
    Ok((g.bin("Add", &skip, &y), cout))
}

/// `[n, c, h, w]` to tokens `[n, h * w, c]` and back.
fn to_tokens<T: Tensors + ?Sized>(g: &mut Builder<T>, x: &str, dims: [i64; 4]) -> String {
    let [n, c, h, w] = dims;
    let t = g.reshape(x, &[n, c, h * w]);
    g.transpose(&t, vec![0, 2, 1])
}

fn to_map<T: Tensors + ?Sized>(g: &mut Builder<T>, x: &str, dims: [i64; 4]) -> String {
    let [n, c, h, w] = dims;
    let t = g.transpose(x, vec![0, 2, 1]);
    g.reshape(&t, &[n, c, h, w])
}

/// The VAE's single-head mid-block attention (residual included).
fn vae_attention<T: Tensors + ?Sized>(
    g: &mut Builder<T>,
    x: &str,
    pre: &str,
    dims: [i64; 4],
) -> Result<String, OnnxError> {
    let [n, c, h, w] = dims;
    let t = h * w;
    let y = g.group_norm(x, &format!("{pre}.group_norm"), dims, GROUPS, VAE_EPS)?;
    let y = to_tokens(g, &y, dims);
    let q = g.dense(&y, &format!("{pre}.to_q"))?;
    let k = g.dense(&y, &format!("{pre}.to_k"))?;
    let v = g.dense(&y, &format!("{pre}.to_v"))?;
    let a = g.sdpa(&q, &k, &v, n, t, t, 1, c);
    let a = g.dense(&a, &format!("{pre}.to_out.0"))?;
    let a = to_map(g, &a, dims);
    Ok(g.bin("Add", x, &a))
}

fn vae_mid<T: Tensors + ?Sized>(
    g: &mut Builder<T>,
    x: &str,
    pre: &str,
    dims: [i64; 4],
) -> Result<String, OnnxError> {
    let (x, _) = resnet(g, x, &format!("{pre}.resnets.0"), dims, VAE_EPS, None)?;
    let x = vae_attention(g, &x, &format!("{pre}.attentions.0"), dims)?;
    Ok(resnet(g, &x, &format!("{pre}.resnets.1"), dims, VAE_EPS, None)?.0)
}

/// Nearest 2x upsampling of an `[n, c, h, w]` map.
pub(crate) fn upsample<T: Tensors + ?Sized>(g: &mut Builder<T>, x: &str, dims: [i64; 4]) -> String {
    let [n, c, h, w] = dims;
    let sizes = g.shape(&[n, c, 2 * h, 2 * w]);
    g.node(
        "Resize",
        vec![x.into(), String::new(), String::new(), sizes],
        Vec::new(),
    )
}

/// Image `[1, 3, SIZE, SIZE]` in [-1, 1] to its scaled latent mean `[1, 4,
/// LATENT, LATENT]`.
fn vae_encoder_graph(w: &Safetensors) -> Result<Graph, OnnxError> {
    let s = SIZE as i64;
    let mut g = Builder::new(w, &[("image", &[1, 3, s, s])]);
    let mut x = g.conv_same("image", "encoder.conv_in")?;
    let mut dims = [1, VAE_BLOCKS[0], s, s];
    for (i, _) in VAE_BLOCKS.iter().enumerate() {
        for j in 0..VAE_LAYERS {
            let (y, c) = resnet(
                &mut g,
                &x,
                &format!("encoder.down_blocks.{i}.resnets.{j}"),
                dims,
                VAE_EPS,
                None,
            )?;
            (x, dims[1]) = (y, c);
        }
        if i + 1 < VAE_BLOCKS.len() {
            // Stride-2 conv over the map padded by one on the bottom/right.
            x = g.conv(
                &x,
                &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
                2,
                [0, 0, 1, 1],
                true,
            )?;
            dims[2] /= 2;
            dims[3] /= 2;
        }
    }
    x = vae_mid(&mut g, &x, "encoder.mid_block", dims)?;
    x = g.group_norm(&x, "encoder.conv_norm_out", dims, GROUPS, VAE_EPS)?;
    x = g.silu(&x);
    x = g.conv_same(&x, "encoder.conv_out")?;
    x = g.conv_same(&x, "quant_conv")?;
    // The posterior's mode: its mean, the first half of the moments.
    let mean = g.slice(&x, 1, 0, LATENT_CH as i64);
    let scale = g.scalar(VAE_SCALE);
    let z = g.bin("Mul", &mean, &scale);
    let l = LATENT as i64;
    Ok(g.output(&z, "latent", &[1, LATENT_CH as i64, l, l]))
}

/// Unscaled latent `[1, 4, LATENT, LATENT]` to an image `[1, 3, SIZE, SIZE]`
/// in [-1, 1].
fn vae_decoder_graph(w: &Safetensors) -> Result<Graph, OnnxError> {
    let l = LATENT as i64;
    let mut g = Builder::new(w, &[("latent", &[1, LATENT_CH as i64, l, l])]);
    let x = g.conv_same("latent", "post_quant_conv")?;
    let mut x = g.conv_same(&x, "decoder.conv_in")?;
    let top = *VAE_BLOCKS.last().unwrap_or(&0);
    let mut dims = [1, top, l, l];
    x = vae_mid(&mut g, &x, "decoder.mid_block", dims)?;
    for i in 0..VAE_BLOCKS.len() {
        for j in 0..=VAE_LAYERS {
            let (y, c) = resnet(
                &mut g,
                &x,
                &format!("decoder.up_blocks.{i}.resnets.{j}"),
                dims,
                VAE_EPS,
                None,
            )?;
            (x, dims[1]) = (y, c);
        }
        if i + 1 < VAE_BLOCKS.len() {
            x = upsample(&mut g, &x, dims);
            dims[2] *= 2;
            dims[3] *= 2;
            x = g.conv_same(&x, &format!("decoder.up_blocks.{i}.upsamplers.0.conv"))?;
        }
    }
    x = g.group_norm(&x, "decoder.conv_norm_out", dims, GROUPS, VAE_EPS)?;
    x = g.silu(&x);
    x = g.conv_same(&x, "decoder.conv_out")?;
    let s = SIZE as i64;
    Ok(g.output(&x, "image", &[1, 3, s, s]))
}

/// A UNet transformer (`Transformer2DModel`, one block) over `[BATCH, c, h,
/// w]`: self-attention joint across each sample's six views, cross-attention
/// to its single image token (`ctx`, `[BATCH, 1, EMBED]`), GEGLU MLP.
fn transformer<T: Tensors + ?Sized>(
    g: &mut Builder<T>,
    x: &str,
    pre: &str,
    dims: [i64; 4],
    ctx: &str,
) -> Result<String, OnnxError> {
    let [n, c, h, w] = dims;
    let t = h * w;
    let d = c / UNET_HEADS;
    let y = g.group_norm(
        x,
        &format!("{pre}.norm"),
        dims,
        GROUPS,
        TRANSFORMER_NORM_EPS,
    )?;
    let y = g.conv_same(&y, &format!("{pre}.proj_in"))?;
    let mut y = to_tokens(g, &y, dims);
    let b = format!("{pre}.transformer_blocks.0");
    // Self-attention over all six views' tokens at once.
    let s = g.layer_norm(&y, &format!("{b}.norm1"), LN_EPS)?;
    let [q, k, v] = ["to_q", "to_k", "to_v"].map(|p| {
        g.linear(&s, &format!("{b}.attn1.{p}.weight"), None)
            .map(|z| g.reshape(&z, &[n / N_VIEWS as i64, N_VIEWS as i64 * t, c]))
    });
    let (q, k, v) = (q?, k?, v?);
    let (groups, joint) = (n / N_VIEWS as i64, N_VIEWS as i64 * t);
    let a = g.sdpa(&q, &k, &v, groups, joint, joint, UNET_HEADS, d);
    let a = g.reshape(&a, &[n, t, c]);
    let a = g.dense(&a, &format!("{b}.attn1.to_out.0"))?;
    y = g.bin("Add", &y, &a);
    // Cross-attention to one token: its softmax is 1, so every query reads
    // that token's value (and the query side, `norm2` and `to_q`, drops out).
    let v = g.linear(ctx, &format!("{b}.attn2.to_v.weight"), None)?;
    let a = g.dense(&v, &format!("{b}.attn2.to_out.0"))?;
    y = g.bin("Add", &y, &a);
    // GEGLU feed-forward.
    let s = g.layer_norm(&y, &format!("{b}.norm3"), LN_EPS)?;
    let p = g.dense(&s, &format!("{b}.ff.net.0.proj"))?;
    let inner = 4 * c;
    let hidden = g.slice(&p, 2, 0, inner);
    let gate = g.slice(&p, 2, inner, 2 * inner);
    let gate = g.gelu(&gate);
    let f = g.bin("Mul", &hidden, &gate);
    let f = g.dense(&f, &format!("{b}.ff.net.2"))?;
    y = g.bin("Add", &y, &f);
    let y = to_map(g, &y, dims);
    let y = g.conv_same(&y, &format!("{pre}.proj_out"))?;
    Ok(g.bin("Add", x, &y))
}

/// The UNet's noise prediction for the whole guidance batch. Inputs: `sample`
/// and `cond` (`[BATCH, 4, LATENT, LATENT]`), the timestep's sinusoid `temb`
/// (`[BATCH, TIME_DIM]`), the image token `ctx` (`[BATCH, 1, EMBED]`).
pub fn unet_graph(w: &Safetensors) -> Result<Graph, OnnxError> {
    let (b, l, ch) = (BATCH as i64, LATENT as i64, LATENT_CH as i64);
    let mut g = Builder::new(
        w,
        &[
            ("sample", &[b, ch, l, l]),
            ("cond", &[b, ch, l, l]),
            ("temb", &[b, TIME_DIM as i64]),
            ("ctx", &[b, 1, EMBED as i64]),
        ],
    );
    // Time embedding plus each view's class embedding.
    let e = g.dense("temb", "time_embedding.linear_1")?;
    let e = g.silu(&e);
    let e = g.dense(&e, "time_embedding.linear_2")?;
    let table = g.w.f32s("class_embedding.weight")?;
    let labels: Vec<f32> = (0..BATCH)
        .flat_map(|i| {
            let v = i % N_VIEWS;
            table[v * TIME_EMBED..(v + 1) * TIME_EMBED].to_vec()
        })
        .collect();
    let labels = g.init(vec![b, TIME_EMBED as i64], TensorData::F32(labels));
    let e = g.bin("Add", &e, &labels);
    let temb = g.silu(&e);

    let x = g.concat(vec!["sample".into(), "cond".into()], 1);
    let mut x = g.conv_same(&x, "conv_in")?;
    let mut dims = [b, UNET_BLOCKS[0], l, l];
    let mut skips = vec![(x.clone(), dims)];
    for i in 0..UNET_BLOCKS.len() {
        let pre = format!("down_blocks.{i}");
        for j in 0..UNET_LAYERS {
            let (y, c) = resnet(
                &mut g,
                &x,
                &format!("{pre}.resnets.{j}"),
                dims,
                RES_EPS,
                Some(&temb),
            )?;
            (x, dims[1]) = (y, c);
            if g.w.has(&format!("{pre}.attentions.{j}.proj_in.weight")) {
                x = transformer(&mut g, &x, &format!("{pre}.attentions.{j}"), dims, "ctx")?;
            }
            skips.push((x.clone(), dims));
        }
        if i + 1 < UNET_BLOCKS.len() {
            x = g.conv(
                &x,
                &format!("{pre}.downsamplers.0.conv"),
                2,
                [1, 1, 1, 1],
                true,
            )?;
            dims[2] /= 2;
            dims[3] /= 2;
            skips.push((x.clone(), dims));
        }
    }
    (x, _) = resnet(
        &mut g,
        &x,
        "mid_block.resnets.0",
        dims,
        RES_EPS,
        Some(&temb),
    )?;
    x = transformer(&mut g, &x, "mid_block.attentions.0", dims, "ctx")?;
    (x, _) = resnet(
        &mut g,
        &x,
        "mid_block.resnets.1",
        dims,
        RES_EPS,
        Some(&temb),
    )?;
    for i in 0..UNET_BLOCKS.len() {
        let pre = format!("up_blocks.{i}");
        for j in 0..=UNET_LAYERS {
            let (skip, sd) = skips.pop().ok_or_else(|| err("unet: skips ran out"))?;
            x = g.concat(vec![x, skip], 1);
            dims[1] += sd[1];
            let (y, c) = resnet(
                &mut g,
                &x,
                &format!("{pre}.resnets.{j}"),
                dims,
                RES_EPS,
                Some(&temb),
            )?;
            (x, dims[1]) = (y, c);
            if g.w.has(&format!("{pre}.attentions.{j}.proj_in.weight")) {
                x = transformer(&mut g, &x, &format!("{pre}.attentions.{j}"), dims, "ctx")?;
            }
        }
        if i + 1 < UNET_BLOCKS.len() {
            x = upsample(&mut g, &x, dims);
            dims[2] *= 2;
            dims[3] *= 2;
            x = g.conv_same(&x, &format!("{pre}.upsamplers.0.conv"))?;
        }
    }
    x = g.group_norm(&x, "conv_norm_out", dims, GROUPS, RES_EPS)?;
    x = g.silu(&x);
    x = g.conv_same(&x, "conv_out")?;
    Ok(g.output(&x, "eps", &[b, ch, l, l]))
}

/// diffusers' `Timesteps(320, flip_sin_to_cos=True, freq_shift=0)`: `[cos,
/// sin]` of `t` at geometric frequencies.
fn time_sinusoid(t: f64) -> Vec<f32> {
    let half = TIME_DIM / 2;
    let freqs: Vec<f64> = (0..half)
        .map(|i| (-(10000f64.ln()) * i as f64 / half as f64).exp() * t)
        .collect();
    freqs
        .iter()
        .map(|a| a.cos() as f32)
        .chain(freqs.iter().map(|a| a.sin() as f32))
        .collect()
}

/// DDIM (`leading` spacing, `steps_offset` 1, final alpha = `alphas_cumprod[0]`).
pub(crate) struct Ddim {
    alphas_cumprod: Vec<f64>,
    pub timesteps: Vec<usize>,
}

impl Ddim {
    pub fn new(steps: usize) -> Self {
        let (a, b) = (BETAS.0.sqrt(), BETAS.1.sqrt());
        let mut acc = 1.0;
        let alphas_cumprod = (0..TRAIN_STEPS)
            .map(|i| {
                let beta = (a + (b - a) * i as f64 / (TRAIN_STEPS - 1) as f64).powi(2);
                acc *= 1.0 - beta;
                acc
            })
            .collect();
        let ratio = TRAIN_STEPS / steps;
        let timesteps = (0..steps).rev().map(|i| i * ratio + 1).collect();
        Self {
            alphas_cumprod,
            timesteps,
        }
    }

    /// One step from `t` (index `i` in `timesteps`): `x` updated in place from
    /// the noise prediction `eps`, with fresh `noise` scaled by `eta`.
    pub fn step(&self, i: usize, eps: &[f32], x: &mut [f32], noise: &[f32], eta: f64) {
        let t = self.timesteps[i];
        let a_t = self.alphas_cumprod[t];
        let a_prev = match self.timesteps.get(i + 1) {
            Some(&p) => self.alphas_cumprod[p],
            None => self.alphas_cumprod[0],
        };
        let var = (1.0 - a_prev) / (1.0 - a_t) * (1.0 - a_t / a_prev);
        let std = eta * var.sqrt();
        let dir = (1.0 - a_prev - std * std).max(0.0).sqrt();
        for ((xv, &e), &z) in x.iter_mut().zip(eps).zip(noise) {
            let (xd, ed) = (*xv as f64, e as f64);
            let x0 = (xd - (1.0 - a_t).sqrt() * ed) / a_t.sqrt();
            *xv = (a_prev.sqrt() * x0 + dir * ed + std * z as f64) as f32;
        }
    }
}

pub(crate) async fn load(
    backend: &Arc<WgpuBackend>,
    graph: Graph,
    shapes: &[(&str, Vec<i64>)],
) -> Result<OnnxModel, OnnxError> {
    let shapes = shapes
        .iter()
        .map(|(n, s)| (n.to_string(), s.clone()))
        .collect::<HashMap<_, _>>();
    OnnxModel::load_graph(Arc::clone(backend), graph, &shapes, LoadOptions::default()).await
}

pub(crate) async fn run1(
    model: &OnnxModel,
    inputs: Vec<(&str, Vec<f32>)>,
    out: &str,
) -> Result<Vec<f32>, OnnxError> {
    let inputs = inputs
        .into_iter()
        .map(|(n, v)| (n.to_string(), v))
        .collect::<HashMap<_, _>>();
    let mut r = model.run(&inputs).await?;
    r.remove(out)
        .map(|(_, v)| v)
        .ok_or_else(|| err(format!("no output {out}")))
}

/// The stages' intermediate values (parity checks against the reference).
#[derive(Default)]
pub struct Trace {
    pub embeds: Vec<f32>,
    pub cond: Vec<f32>,
    /// The first step's noise prediction for the guidance batch.
    pub eps0: Vec<f32>,
    pub latents: Vec<f32>,
}

/// Where the noise comes from: the seed's generator, or given per draw
/// (the initial latents, then one draw per step).
pub enum Noise {
    Seed(u64),
    Given(Vec<Vec<f32>>),
}

/// Six views ([`VIEWS`] order, `SIZE x SIZE` RGB 0..255) of the head in
/// `photo` (framed: head and shoulders centered on white, square).
pub async fn generate(
    backend: &Arc<WgpuBackend>,
    read: ReadPart<'_>,
    photo: &Image,
    noise: Noise,
    trace: Option<&mut Trace>,
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<Image>, OnnxError> {
    let n_lat = N_VIEWS * LATENT_CH * LATENT * LATENT;
    let mut draws = 0usize;
    let mut draw = |n: usize| -> Result<Vec<f32>, OnnxError> {
        let d = draws;
        draws += 1;
        match &noise {
            Noise::Seed(s) => Ok(crate::ltx::sampler::gaussian_noise(
                n,
                s.wrapping_add(d as u64),
            )),
            Noise::Given(v) => v
                .get(d)
                .filter(|v| v.len() == n)
                .cloned()
                .ok_or_else(|| err(format!("noise draw {d} missing or not {n} long"))),
        }
    };

    let t0 = std::time::Instant::now();
    let stage = |name: &str| {
        tracing::info!(target: thinfer_core::trace::DIAG, stage = name, secs = format!("{:.1}", t0.elapsed().as_secs_f64()), "head views");
    };
    let embeds = {
        let k = (3 * CLIP_PATCH * CLIP_PATCH) as i64;
        let m = load(
            backend,
            build(read, Part::ImageEncoder, clip_graph)?,
            &[("patches", vec![1, (CLIP_TOKENS - 1) as i64, k])],
        )
        .await?;
        run1(&m, vec![("patches", clip_patches(photo))], "embeds").await?
    };
    stage("image token");
    let cond = {
        let s = SIZE as i64;
        let m = load(
            backend,
            build(read, Part::Vae, vae_encoder_graph)?,
            &[("image", vec![1, 3, s, s])],
        )
        .await?;
        run1(&m, vec![("image", vae_pixels(photo))], "latent").await?
    };

    // Guidance batch: six unconditional views (zero token, zero latent), then
    // six conditioned on the photo.
    let per = LATENT_CH * LATENT * LATENT;
    let mut cond_b = vec![0.0f32; BATCH * per];
    let mut ctx = vec![0.0f32; BATCH * EMBED];
    for v in N_VIEWS..BATCH {
        cond_b[v * per..(v + 1) * per].copy_from_slice(&cond);
        ctx[v * EMBED..(v + 1) * EMBED].copy_from_slice(&embeds);
    }

    stage("photo latent");
    let ddim = Ddim::new(STEPS);
    let mut x = draw(n_lat)?;
    let mut eps0 = Vec::new();
    {
        let (b, l, ch) = (BATCH as i64, LATENT as i64, LATENT_CH as i64);
        let m = load(
            backend,
            build(read, Part::Unet, unet_graph)?,
            &[
                ("sample", vec![b, ch, l, l]),
                ("cond", vec![b, ch, l, l]),
                ("temb", vec![b, TIME_DIM as i64]),
                ("ctx", vec![b, 1, EMBED as i64]),
            ],
        )
        .await?;
        for i in 0..STEPS {
            if cancelled() {
                return Err(OnnxError::Cancelled);
            }
            let temb = time_sinusoid(ddim.timesteps[i] as f64).repeat(BATCH);
            let sample = [x.as_slice(), x.as_slice()].concat();
            let eps = run1(
                &m,
                vec![
                    ("sample", sample),
                    ("cond", cond_b.clone()),
                    ("temb", temb),
                    ("ctx", ctx.clone()),
                ],
                "eps",
            )
            .await?;
            let (un, co) = eps.split_at(n_lat);
            let guided: Vec<f32> = un
                .iter()
                .zip(co)
                .map(|(u, c)| u + GUIDANCE * (c - u))
                .collect();
            if i == 0 {
                eps0 = eps.clone();
            }
            let z = draw(n_lat)?;
            ddim.step(i, &guided, &mut x, &z, ETA);
            if i == 0 {
                stage("first step");
            }
        }
    }

    let l = LATENT as i64;
    let m = load(
        backend,
        build(read, Part::Vae, vae_decoder_graph)?,
        &[("latent", vec![1, LATENT_CH as i64, l, l])],
    )
    .await?;
    let mut views = Vec::with_capacity(N_VIEWS);
    for v in 0..N_VIEWS {
        let z: Vec<f32> = x[v * per..(v + 1) * per]
            .iter()
            .map(|z| z / VAE_SCALE)
            .collect();
        let px = run1(&m, vec![("latent", z)], "image").await?;
        let mut img = Image::new(SIZE, SIZE);
        for p in 0..SIZE * SIZE {
            for c in 0..3 {
                let u = (px[c * SIZE * SIZE + p] / 2.0 + 0.5).clamp(0.0, 1.0);
                img.data[p * 3 + c] = (u * 255.0).round();
            }
        }
        views.push(img);
    }
    if let Some(t) = trace {
        *t = Trace {
            embeds,
            cond,
            eps0,
            latents: x,
        };
    }
    Ok(views)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PIL's own `Image.resize` output for a 9 x 6 pattern (bicubic down,
    /// Lanczos down): the reference's preprocessing, bit for bit.
    #[test]
    fn resize_pil_matches_pil() {
        let mut img = Image::new(9, 6);
        for y in 0..6 {
            for x in 0..9 {
                for c in 0..3 {
                    img.data[(y * 9 + x) * 3 + c] = (((x * 37 + y * 91 + c * 53) * 7) % 256) as f32;
                }
            }
        }
        let cubic_pil: [u8; 36] = [
            78, 170, 176, 59, 179, 182, 69, 143, 190, 75, 72, 196, 180, 174, 161, 89, 180, 167, 71,
            180, 175, 79, 121, 181, 176, 177, 145, 160, 183, 151, 74, 193, 159, 82, 188, 165,
        ];
        let lanczos_pil: [u8; 60] = [
            36, 166, 180, 59, 170, 186, 63, 178, 191, 66, 108, 196, 73, 80, 202, 204, 179, 158, 68,
            183, 164, 66, 190, 169, 81, 125, 174, 85, 80, 180, 182, 166, 161, 166, 173, 167, 84,
            175, 172, 66, 200, 177, 75, 126, 183, 164, 179, 139, 179, 185, 145, 99, 191, 150, 78,
            192, 155, 88, 207, 161,
        ];
        let got = resize_pil(&img, 4, 3, 2.0, cubic);
        assert_eq!(got.data, cubic_pil.map(f32::from).to_vec());
        let got = resize_pil(&img, 5, 4, 3.0, lanczos);
        assert_eq!(got.data, lanczos_pil.map(f32::from).to_vec());
    }

    #[test]
    fn ddim_leading_timesteps_end_at_one() {
        let d = Ddim::new(50);
        assert_eq!(d.timesteps[0], 981);
        assert_eq!(d.timesteps[49], 1);
    }

    #[test]
    fn resample_weights_rows_sum_to_one_and_keep_constants() {
        for (n_in, n_out) in [(1000, 224), (300, 256), (100, 256)] {
            for row in resample_weights(n_in, n_out, 3.0, lanczos) {
                let s: f64 = row.iter().sum();
                assert!((s - 1.0).abs() < 1e-9);
            }
        }
    }
}
