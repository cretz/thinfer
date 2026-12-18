//! SAFE-Hair (Wang et al., "SAFE-Hair: Scalp-Anchored Fields for Exportable
//! Single-View Hair Reconstruction", NeurIPS 2026; Apache-2.0 code, weights
//! CC-BY-NC-4.0): one photo to strands rooted on a fixed set of follicles of
//! a template head's scalp. DINOv2-B features of the photo are warped onto the
//! scalp's UV grid through the photo's camera; a rectified-flow UNet maps
//! noise to a latent scalp field in one step (`t_start = 1`); a per-follicle
//! MLP reads the field at each follicle and grows its strand from the root.
//!
//! Ground truth: the official `safe_hair` package (`SafeHair.reconstruct`):
//! `ScalpConditioner`, `FlowUNet.forward`, `FollicleDecoder.forward`,
//! `integrate_strand`. Every network runs as a graph on the ONNX executor from
//! the checkpoint (`safehair_hair20k.pt`), one at a time.
//!
//! Units and frame: the template's canonical frame, millimetres, x right, y
//! up, z toward the face.

use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::onnx::OnnxError;
use thinfer_core::onnx::proto::{Graph, TensorData};

use super::dinov2;
use super::graph::{Builder, Safetensors, Tensors, err};
use crate::anny::geom::{TriBvh, V3, add, inverse, mat_vec, norm, scale, sub};
use crate::faceswap::image::Image;

/// Scalp UV grid side.
pub const GRID: usize = 128;
/// Latent field channels.
const LATENT: usize = 64;
/// DINOv2-B feature width and the conditioner's other channels (visibility,
/// the positional encoding).
const FEAT: usize = 768;
const PE_CH: usize = 24;
const COND_CH: usize = FEAT + 1 + PE_CH;
/// The network's input image side and DINOv2's.
pub const SIZE: usize = 512;
const DINO_SIZE: usize = 518;
/// Strand points from the decoder (root included) and the segment count.
pub const T: usize = 32;
const SEG: usize = T - 1;
/// The decoder's outputs per follicle: occupancy, length, segment shares,
/// segment directions, the descriptor (length / 100, curl).
const DEC_OUT: usize = 2 + SEG + 3 * SEG + 2;
const DEC_LAYERS: usize = 5;
const DEC_PE_FREQS: usize = 6;
const DEC_IN: usize = LATENT + 2 + 4 * DEC_PE_FREQS + 6;
/// `LENGTH_SCALE`: the decoder's length unit (mm).
const LENGTH_SCALE: f32 = 100.0;
/// Follicles grow a strand where occupancy passes this (`infer.tau_occ`).
pub const TAU_OCC: f32 = 0.5;
const UNET_BASE: i64 = 128;
const UNET_MULT: [i64; 4] = [1, 2, 3, 4];
const UNET_ATTN: [usize; 2] = [2, 3];
const UNET_RES: usize = 2;
const ATTN_HEADS: i64 = 4;
const XATTN_HEADS: i64 = 8;
const CTX: i64 = 512;
const CAM_DIM: usize = 16;
const GN_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-5;
/// Visibility (`HeadTemplate.visibility`): sphere tracing toward the camera
/// from twice the margin (mm) off the point; hidden where the path runs more
/// than the margin inside the head; at most this many steps.
const VIS_MARGIN: f64 = 1.0;
const VIS_STEPS: usize = 64;

/// The template head: its scalp's UV grid (positions, mask, encoding), the
/// follicles, the mesh and its signed distance field. Built once from the
/// USC-HairSalon head by SAFE-Hair's own `build_template.py` and exported.
pub struct Template {
    pub grid_pos: Vec<V3>,
    pub uv_mask: Vec<bool>,
    /// `[PE_CH, GRID, GRID]`, already masked.
    pub pe: Vec<f32>,
    pub fol_uv: Vec<[f64; 2]>,
    pub fol_pos: Vec<V3>,
    pub fol_normal: Vec<V3>,
    /// Rows: the follicle's local frame (tangent, bitangent, normal).
    pub fol_frame: Vec<[V3; 3]>,
    pub head: Vec<V3>,
    pub head_tris: Vec<[u32; 3]>,
}

impl Template {
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, OnnxError> {
        let st = Safetensors::new(bytes)?;
        let v3s = |k: &str| -> Result<Vec<V3>, OnnxError> {
            Ok(st
                .f32s(k)?
                .chunks_exact(3)
                .map(|c| [c[0] as f64, c[1] as f64, c[2] as f64])
                .collect())
        };
        Ok(Self {
            grid_pos: v3s("grid_pos")?,
            uv_mask: st.f32s("uv_mask")?.iter().map(|&m| m > 0.5).collect(),
            pe: st.f32s("pe")?,
            fol_uv: st
                .f32s("fol_uv")?
                .chunks_exact(2)
                .map(|c| [c[0] as f64, c[1] as f64])
                .collect(),
            fol_pos: v3s("fol_pos")?,
            fol_normal: v3s("fol_normal")?,
            fol_frame: v3s("fol_frame")?
                .chunks_exact(3)
                .map(|r| [r[0], r[1], r[2]])
                .collect(),
            head: v3s("head_vertices")?,
            head_tris: st
                .f32s("head_faces")?
                .chunks_exact(3)
                .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
                .collect(),
        })
    }
}

/// A pinhole camera on the template's canonical frame: `x_cam = R x + t`,
/// pixels `K` over a `size` square.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub r: [[f64; 3]; 3],
    pub t: V3,
    pub k: [[f64; 3]; 3],
    pub size: usize,
}

impl Camera {
    /// This camera on another frame, one whose points `x` are `a x` in
    /// this camera's (`r` then carries `a`'s scale: only `project` holds).
    pub fn on_frame(&self, a: [[f64; 3]; 3]) -> Self {
        let r = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| self.r[i][k] * a[k][j]).sum())
        });
        Self { r, ..*self }
    }

    /// This camera's pixels scaled to a `size` square.
    pub fn resized(&self, size: usize) -> Self {
        let mut c = *self;
        let k = size as f64 / self.size as f64;
        for r in 0..2 {
            for col in 0..3 {
                c.k[r][col] *= k;
            }
        }
        c.size = size;
        c
    }

    pub fn project(&self, x: V3) -> ([f64; 2], f64) {
        let c: V3 = std::array::from_fn(|i| {
            self.r[i][0] * x[0] + self.r[i][1] * x[1] + self.r[i][2] * x[2] + self.t[i]
        });
        let z = c[2].max(1e-6);
        (
            [
                c[0] / z * self.k[0][0] + self.k[0][2],
                c[1] / z * self.k[1][1] + self.k[1][2],
            ],
            c[2],
        )
    }

    /// The camera's position: `-R^-1 t` (`r` may carry a scale, so not
    /// its transpose).
    pub fn position(&self) -> V3 {
        scale(mat_vec(&inverse(&self.r), self.t), -1.0)
    }

    /// The (unit) direction from [`Self::position`] through pixel `px`.
    pub fn ray(&self, px: [f64; 2]) -> V3 {
        let c = [
            (px[0] - self.k[0][2]) / self.k[0][0],
            (px[1] - self.k[1][2]) / self.k[1][1],
            1.0,
        ];
        let d = mat_vec(&inverse(&self.r), c);
        scale(d, 1.0 / norm(d))
    }

    /// `ScalpConditioner.camera_vector`: R, t / 1000, the intrinsics over the size.
    fn vector(&self) -> Vec<f32> {
        let s = self.size as f64;
        let mut v: Vec<f32> = self.r.iter().flatten().map(|&x| x as f32).collect();
        v.extend(self.t.iter().map(|&x| (x / 1000.0) as f32));
        v.extend(
            [self.k[0][0], self.k[1][1], self.k[0][2], self.k[1][2]]
                .iter()
                .map(|&x| (x / s) as f32),
        );
        v
    }
}

/// The conditioner's outputs: `[COND_CH, GRID, GRID]`, the visibility mask
/// inside it, the class token, the patch tokens, the camera vector.
pub struct Cond {
    pub cond: Vec<f32>,
    pub vis: Vec<bool>,
    pub cls: Vec<f32>,
    pub tokens: Vec<f32>,
    pub cam: Vec<f32>,
}

/// `ScalpConditioner.forward` after the backbone: the patch features warped
/// onto the scalp grid through `cam` where the camera sees the cell, holes
/// filled from the nearest seen cell, then visibility and the encoding.
pub fn condition(t: &Template, feats: &dinov2::Features, cam: &Camera) -> Cond {
    let g = DINO_SIZE / dinov2::PATCH;
    let hw = GRID * GRID;
    let eye = cam.position();
    let bvh = TriBvh::new(&t.head, &t.head_tris);
    let vn = vertex_normals(&t.head, &t.head_tris);
    let head = Head {
        bvh: &bvh,
        tris: &t.head_tris,
        normals: &vn,
    };
    let mut vis = vec![false; hw];
    let mut feat = vec![0.0f32; FEAT * hw];
    for cell in 0..hw {
        let (px, z) = cam.project(t.grid_pos[cell]);
        let gx = px[0] / cam.size as f64 * 2.0 - 1.0;
        let gy = px[1] / cam.size as f64 * 2.0 - 1.0;
        let inb = gx.abs() <= 1.0 && gy.abs() <= 1.0 && z > 0.0;
        vis[cell] = inb && t.uv_mask[cell] && head.visible(t.grid_pos[cell], eye);
        if !vis[cell] {
            continue;
        }
        // grid_sample, bilinear, align_corners=False, zeros outside.
        let (fx, fy) = (
            ((gx + 1.0) * g as f64 - 1.0) / 2.0,
            ((gy + 1.0) * g as f64 - 1.0) / 2.0,
        );
        let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
        let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
        for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
            for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
                let (x, y) = (x0 + dx, y0 + dy);
                if x < 0 || y < 0 || x >= g as i64 || y >= g as i64 {
                    continue;
                }
                let w = (wx * wy) as f32;
                let src = &feats.patches[(y as usize * g + x as usize) * FEAT..][..FEAT];
                for (c, s) in src.iter().enumerate() {
                    feat[c * hw + cell] += w * s;
                }
            }
        }
    }
    let feat = nearest_fill(&feat, &vis, FEAT);
    let mut cond = Vec::with_capacity(COND_CH * hw);
    for c in 0..FEAT {
        cond.extend((0..hw).map(|i| if t.uv_mask[i] { feat[c * hw + i] } else { 0.0 }));
    }
    cond.extend(vis.iter().map(|&v| v as u8 as f32));
    cond.extend_from_slice(&t.pe);
    Cond {
        cond,
        vis,
        cls: feats.cls.clone(),
        tokens: feats.patches.clone(),
        cam: cam.vector(),
    }
}

/// The head as a signed distance: the nearest surface point's distance,
/// negative behind its (interpolated) normal.
struct Head<'a> {
    bvh: &'a TriBvh<'a>,
    tris: &'a [[u32; 3]],
    normals: &'a [V3],
}

impl Head<'_> {
    fn sdf(&self, p: V3, verts: &[V3]) -> f64 {
        let h = self.bvh.nearest(p);
        let t = self.tris[h.tri as usize];
        let (mut q, mut n) = ([0.0; 3], [0.0; 3]);
        for k in 0..3 {
            q = add(q, scale(verts[t[k] as usize], h.bary[k]));
            n = add(n, scale(self.normals[t[k] as usize], h.bary[k]));
        }
        if crate::anny::geom::dot(sub(p, q), n) < 0.0 {
            -h.dist
        } else {
            h.dist
        }
    }

    /// The surface normal at the point nearest `p`.
    fn normal(&self, p: V3) -> V3 {
        let h = self.bvh.nearest(p);
        let t = self.tris[h.tri as usize];
        let n = t.iter().zip(h.bary).fold([0.0; 3], |n, (&v, b)| {
            add(n, scale(self.normals[v as usize], b))
        });
        scale(n, 1.0 / (norm(n) + 1e-12))
    }

    /// Whether `eye` sees `x` past the head.
    fn visible(&self, x: V3, eye: V3) -> bool {
        let verts = self.bvh.verts();
        let d = sub(eye, x);
        let dist = norm(d);
        let d = scale(d, 1.0 / (dist + 1e-9));
        let mut t = 2.0 * VIS_MARGIN;
        for _ in 0..VIS_STEPS {
            if t >= dist {
                break;
            }
            let s = self.sdf(add(x, scale(d, t)), verts);
            if s < -VIS_MARGIN {
                return false;
            }
            t += s.abs().max(1.0);
        }
        true
    }
}

/// `nearest_fill`: every cell takes the features of its nearest valid cell,
/// found by jump flooding (steps `side/2 .. 1`, the 8 neighbours at each, in
/// the reference's order, a strictly nearer seed replacing the held one).
fn nearest_fill(feat: &[f32], valid: &[bool], ch: usize) -> Vec<f32> {
    let n = GRID as i64;
    let hw = GRID * GRID;
    let mut seed: Vec<Option<(i64, i64)>> = (0..hw)
        .map(|i| valid[i].then(|| (i as i64 / n, i as i64 % n)))
        .collect();
    let mut best: Vec<f64> = (0..hw)
        .map(|i| if valid[i] { 0.0 } else { f64::INFINITY })
        .collect();
    let mut step = n / 2;
    while step >= 1 {
        for dy in [-step, 0, step] {
            for dx in [-step, 0, step] {
                if dy == 0 && dx == 0 {
                    continue;
                }
                // `_shift(seed, dy, dx)`: cell (y, x) sees the seed held at
                // (y - dy, x - dx). Snapshot: every cell reads the same pass.
                let prev = seed.clone();
                for y in 0..n {
                    for x in 0..n {
                        let (sy, sx) = (y - dy, x - dx);
                        if sy < 0 || sx < 0 || sy >= n || sx >= n {
                            continue;
                        }
                        let Some(c) = prev[(sy * n + sx) as usize] else {
                            continue;
                        };
                        let d = ((c.0 - y).pow(2) + (c.1 - x).pow(2)) as f64;
                        let i = (y * n + x) as usize;
                        if d < best[i] {
                            best[i] = d;
                            seed[i] = Some(c);
                        }
                    }
                }
            }
        }
        step /= 2;
    }
    let mut out = vec![0.0f32; ch * hw];
    for i in 0..hw {
        if let Some((y, x)) = seed[i] {
            let j = (y * n + x) as usize;
            for c in 0..ch {
                out[c * hw + i] = feat[c * hw + j];
            }
        }
    }
    out
}

type G<'a, T> = Builder<'a, T>;

fn gn_groups(ch: i64) -> i64 {
    if ch >= 8 { (ch / 4).min(32) } else { 1 }
}

fn group_norm<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    pre: &str,
    dims: [i64; 4],
) -> Result<String, OnnxError> {
    g.group_norm(x, pre, dims, gn_groups(dims[1]), GN_EPS)
}

/// `ResBlock`: norm, SiLU, conv; norm, the embedding's scale and shift,
/// SiLU, conv; plus the (projected) input.
fn res_block<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    emb: Option<&str>,
    pre: &str,
    dims: [i64; 4],
    out: i64,
) -> Result<String, OnnxError> {
    let [n, c, h, w] = dims;
    let p = |s: &str| format!("{pre}.{s}");
    let y = group_norm(g, x, &p("n1"), dims)?;
    let y = g.silu(&y);
    let y = g.conv(&y, &p("c1"), 1, [1, 1, 1, 1], true)?;
    let mut y = group_norm(g, &y, &p("n2"), [n, out, h, w])?;
    if let Some(e) = emb.filter(|_| g.w.has(&p("emb.weight"))) {
        let e = g.silu(e);
        let ss = g.dense(&e, &p("emb"))?;
        let ss = g.reshape(&ss, &[n, 2 * out, 1, 1]);
        let scale = g.slice(&ss, 1, 0, out);
        let shift = g.slice(&ss, 1, out, 2 * out);
        let one = g.scalar(1.0);
        let s1 = g.bin("Add", &scale, &one);
        y = g.bin("Mul", &y, &s1);
        y = g.bin("Add", &y, &shift);
    }
    let y = g.silu(&y);
    let y = g.conv(&y, &p("c2"), 1, [1, 1, 1, 1], true)?;
    let skip = if c != out {
        g.conv(x, &p("skip"), 1, [0, 0, 0, 0], true)?
    } else {
        x.to_string()
    };
    Ok(g.bin("Add", &skip, &y))
}

/// `[1, c, h, w]` to `[1, h * w, c]` and back.
fn to_tokens<T: Tensors + ?Sized>(g: &mut G<T>, x: &str, c: i64, hw: i64) -> String {
    let x = g.reshape(x, &[1, c, hw]);
    g.transpose(&x, vec![0, 2, 1])
}

fn from_tokens<T: Tensors + ?Sized>(g: &mut G<T>, x: &str, dims: [i64; 4]) -> String {
    let [n, c, h, w] = dims;
    let x = g.transpose(x, vec![0, 2, 1]);
    g.reshape(&x, &[n, c, h, w])
}

/// `AttnBlock`: self-attention over the map's cells (1x1 conv q/k/v).
fn attn_block<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    pre: &str,
    dims: [i64; 4],
) -> Result<String, OnnxError> {
    let [_, c, h, w] = dims;
    let hw = h * w;
    let y = group_norm(g, x, &format!("{pre}.norm"), dims)?;
    let qkv = g.conv(&y, &format!("{pre}.qkv"), 1, [0, 0, 0, 0], true)?;
    let qkv = g.reshape(&qkv, &[1, 3 * c, hw]);
    let [q, k, v] = [0, 1, 2].map(|i| {
        let s = g.slice(&qkv, 1, i * c, (i + 1) * c);
        g.transpose(&s, vec![0, 2, 1])
    });
    let o = g.sdpa(&q, &k, &v, 1, hw, hw, ATTN_HEADS, c / ATTN_HEADS);
    let o = from_tokens(g, &o, dims);
    let o = g.conv(&o, &format!("{pre}.proj"), 1, [0, 0, 0, 0], true)?;
    Ok(g.bin("Add", x, &o))
}

/// `CrossAttnBlock`: the map's cells attend to the context tokens.
fn cross_block<T: Tensors + ?Sized>(
    g: &mut G<T>,
    x: &str,
    ctx: &str,
    n_ctx: i64,
    pre: &str,
    dims: [i64; 4],
) -> Result<String, OnnxError> {
    let [_, c, h, w] = dims;
    let hw = h * w;
    let y = group_norm(g, x, &format!("{pre}.norm"), dims)?;
    let q = g.conv(&y, &format!("{pre}.q"), 1, [0, 0, 0, 0], true)?;
    let q = to_tokens(g, &q, c, hw);
    let kv = g.dense(ctx, &format!("{pre}.kv"))?;
    let kv = g.reshape(&kv, &[1, n_ctx, 2 * c]);
    let k = g.slice(&kv, 2, 0, c);
    let v = g.slice(&kv, 2, c, 2 * c);
    let o = g.sdpa(&q, &k, &v, 1, hw, n_ctx, XATTN_HEADS, c / XATTN_HEADS);
    let o = from_tokens(g, &o, dims);
    let o = g.conv(&o, &format!("{pre}.proj"), 1, [0, 0, 0, 0], true)?;
    Ok(g.bin("Add", x, &o))
}

/// `FlowUNet._pos2d`'s pi, as the reference writes it (5 digits).
#[allow(clippy::approx_constant)]
const POS_PI: f64 = 3.14159;

/// `FlowUNet._pos2d`: the context grid's sinusoidal positions, `[n * n, dim]`.
fn pos2d(n: usize, dim: usize) -> Vec<f32> {
    let q = dim / 4;
    let lin = |i: usize, m: usize| -1.0 + 2.0 * i as f64 / (m - 1) as f64;
    let f: Vec<f64> = (0..q)
        .map(|i| (5.0 * lin(i, q).mul_add(0.5, 0.5)).exp())
        .collect();
    let mut out = Vec::with_capacity(n * n * dim);
    for y in 0..n {
        for x in 0..n {
            let a: Vec<f64> = f
                .iter()
                .map(|fi| lin(y, n) * fi * POS_PI)
                .chain(f.iter().map(|fi| lin(x, n) * fi * POS_PI))
                .collect();
            out.extend(a.iter().map(|v| v.sin() as f32));
            out.extend(a.iter().map(|v| v.cos() as f32));
        }
    }
    out
}

/// The flow UNet's velocity at `t = 0` (`FlowUNet.forward`): inputs `z`
/// `[1, 64, G, G]`, `cond` `[1, 793, G, G]`, `temb` `[1, 128]`, `cls`
/// `[1, 768]`, `tokens` `[n, 768]`, `cam` `[1, 16]`; output `v`.
pub fn unet_graph<T: Tensors + ?Sized>(w: &T, n_tok: usize) -> Result<Graph, OnnxError> {
    let gr = GRID as i64;
    let mut g = Builder::new(
        w,
        &[
            ("z", &[1, LATENT as i64, gr, gr]),
            ("cond", &[1, COND_CH as i64, gr, gr]),
            ("temb", &[1, UNET_BASE]),
            ("cls", &[1, FEAT as i64]),
            ("tokens", &[n_tok as i64, FEAT as i64]),
            ("cam", &[1, CAM_DIM as i64]),
        ],
    );
    let f = |s: &str| format!("flow.{s}");
    // The step embedding: time, class token, camera.
    let e = g.dense("temb", &f("t_emb.0"))?;
    let e = g.silu(&e);
    let mut emb = g.dense(&e, &f("t_emb.2"))?;
    let c = g.layer_norm("cls", &f("cls_emb.0"), LN_EPS)?;
    let c = g.dense(&c, &f("cls_emb.1"))?;
    emb = g.bin("Add", &emb, &c);
    let ce = g.dense("cam", &f("cam_emb.0"))?;
    let ce = g.silu(&ce);
    let ce = g.dense(&ce, &f("cam_emb.2"))?;
    emb = g.bin("Add", &emb, &ce);
    // The context: projected patch tokens at their grid positions, then the
    // camera's token.
    let side = (n_tok as f64).sqrt().round() as usize;
    let ctx = g.layer_norm("tokens", &f("ctx_proj.0"), LN_EPS)?;
    let ctx = g.dense(&ctx, &f("ctx_proj.1"))?;
    let pos = g.init(
        vec![n_tok as i64, CTX],
        TensorData::F32(pos2d(side, CTX as usize)),
    );
    let ctx = g.bin("Add", &ctx, &pos);
    let ct = g.dense("cam", &f("cam_tok.0"))?;
    let ct = g.silu(&ct);
    let ct = g.dense(&ct, &f("cam_tok.2"))?;
    let ctx = g.concat(vec![ctx, ct], 0);
    let n_ctx = n_tok as i64 + 1;
    // Stem over the latent and the projected condition.
    let cp = g.conv("cond", &f("cond_proj.0"), 1, [0, 0, 0, 0], true)?;
    let cp = g.silu(&cp);
    let cp = g.conv(&cp, &f("cond_proj.2"), 1, [1, 1, 1, 1], true)?;
    let x = g.concat(vec!["z".into(), cp], 1);
    let mut h = g.conv(&x, &f("stem"), 1, [1, 1, 1, 1], true)?;
    let mut dims = [1, UNET_BASE, gr, gr];
    let mut skips = vec![(h.clone(), dims)];
    for (lvl, m) in UNET_MULT.iter().enumerate() {
        let out = UNET_BASE * m;
        let attn = UNET_ATTN.contains(&lvl);
        let mut i = 0;
        for _ in 0..UNET_RES {
            let pre = f(&format!("down.{lvl}.blocks.{i}"));
            h = res_block(&mut g, &h, Some(&emb), &pre, dims, out)?;
            dims[1] = out;
            skips.push((h.clone(), dims));
            i += 1;
            if attn {
                h = attn_block(&mut g, &h, &f(&format!("down.{lvl}.blocks.{i}")), dims)?;
                h = cross_block(
                    &mut g,
                    &h,
                    &ctx,
                    n_ctx,
                    &f(&format!("xattn.d{lvl}_{i}")),
                    dims,
                )?;
                i += 1;
            }
        }
        if lvl < UNET_MULT.len() - 1 {
            h = g.conv(
                &h,
                &f(&format!("down.{lvl}.down.conv")),
                2,
                [1, 1, 1, 1],
                true,
            )?;
            dims[2] /= 2;
            dims[3] /= 2;
            skips.push((h.clone(), dims));
        }
    }
    h = res_block(&mut g, &h, Some(&emb), &f("mid.0"), dims, dims[1])?;
    h = attn_block(&mut g, &h, &f("mid.1"), dims)?;
    h = cross_block(&mut g, &h, &ctx, n_ctx, &f("xattn.mid"), dims)?;
    h = res_block(&mut g, &h, Some(&emb), &f("mid.2"), dims, dims[1])?;
    for (k, lvl) in (0..UNET_MULT.len()).rev().enumerate() {
        let out = UNET_BASE * UNET_MULT[lvl];
        let attn = UNET_ATTN.contains(&lvl);
        let mut i = 0;
        for _ in 0..=UNET_RES {
            let (s, sd) = skips.pop().ok_or_else(|| err("unet: skips ran out"))?;
            let cat = g.concat(vec![h, s], 1);
            let cd = [1, dims[1] + sd[1], dims[2], dims[3]];
            h = res_block(
                &mut g,
                &cat,
                Some(&emb),
                &f(&format!("up.{k}.blocks.{i}")),
                cd,
                out,
            )?;
            dims[1] = out;
            i += 1;
            if attn {
                h = attn_block(&mut g, &h, &f(&format!("up.{k}.blocks.{i}")), dims)?;
                h = cross_block(
                    &mut g,
                    &h,
                    &ctx,
                    n_ctx,
                    &f(&format!("xattn.u{lvl}_{i}")),
                    dims,
                )?;
                i += 1;
            }
        }
        if lvl > 0 {
            h = super::views::upsample(&mut g, &h, dims);
            dims[2] *= 2;
            dims[3] *= 2;
            h = g.conv(&h, &f(&format!("up.{k}.up.conv")), 1, [1, 1, 1, 1], true)?;
        }
    }
    let y = group_norm(&mut g, &h, &f("out.0"), dims)?;
    let y = g.silu(&y);
    let y = g.conv(&y, &f("out.2"), 1, [1, 1, 1, 1], true)?;
    Ok(g.output(&y, "v", &[1, LATENT as i64, gr, gr]))
}

/// The decoder's field aggregation (`Za = Z + agg(Z)`): input `z`, output `za`.
fn agg_graph<T: Tensors + ?Sized>(w: &T) -> Result<Graph, OnnxError> {
    let gr = GRID as i64;
    let mut g = Builder::new(w, &[("z", &[1, LATENT as i64, gr, gr])]);
    let y = g.conv("z", "decoder.agg.0", 1, [1, 1, 1, 1], true)?;
    let y = g.silu(&y);
    let y = g.conv(&y, "decoder.agg.2", 1, [1, 1, 1, 1], true)?;
    let y = g.bin("Add", "z", &y);
    Ok(g.output(&y, "za", &[1, LATENT as i64, gr, gr]))
}

/// The decoder's MLP over `n` follicles' inputs `[n, DEC_IN]`.
fn mlp_graph<T: Tensors + ?Sized>(w: &T, n: usize) -> Result<Graph, OnnxError> {
    let mut g = Builder::new(w, &[("x", &[n as i64, DEC_IN as i64])]);
    let mut y = "x".to_string();
    for l in 0..DEC_LAYERS {
        y = g.dense(&y, &format!("decoder.mlp.net.{}", 2 * l))?;
        if l + 1 < DEC_LAYERS {
            y = g.silu(&y);
        }
    }
    Ok(g.output(&y, "out", &[n as i64, DEC_OUT as i64]))
}

/// Every follicle's decoded strand.
pub struct Decoded {
    pub occ: Vec<f32>,
    /// `[n][T]` points (mm, canonical frame).
    pub pts: Vec<[V3; T]>,
    /// Length / 100 and curl, per follicle.
    pub desc: Vec<[f32; 2]>,
}

/// The per-follicle decoder input: the aggregated field read at the
/// follicle's UV (bilinear, `align_corners=False`, zeros outside), the UV's
/// Fourier encoding, its position / 100 and normal.
fn decoder_inputs(t: &Template, za: &[f32]) -> Vec<f32> {
    let hw = GRID * GRID;
    let n = t.fol_uv.len();
    let mut x = vec![0.0f32; n * DEC_IN];
    for (i, uv) in t.fol_uv.iter().enumerate() {
        let row = &mut x[i * DEC_IN..][..DEC_IN];
        let (fx, fy) = (uv[0] * GRID as f64 - 0.5, uv[1] * GRID as f64 - 0.5);
        let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
        let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
        for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
            for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
                let (xx, yy) = (x0 + dx, y0 + dy);
                if xx < 0 || yy < 0 || xx >= GRID as i64 || yy >= GRID as i64 {
                    continue;
                }
                let w = (wx * wy) as f32;
                let cell = yy as usize * GRID + xx as usize;
                for (c, r) in row[..LATENT].iter_mut().enumerate() {
                    *r += w * za[c * hw + cell];
                }
            }
        }
        // fourier_encode(uv, 6): uv, then sin of each coordinate's
        // frequencies, then cos (per coordinate, frequencies innermost).
        let mut k = LATENT;
        row[k] = uv[0] as f32;
        row[k + 1] = uv[1] as f32;
        k += 2;
        let mut enc = Vec::with_capacity(4 * DEC_PE_FREQS);
        for &u in uv {
            let xb: Vec<f64> = (0..DEC_PE_FREQS)
                .map(|f| u * 2f64.powi(f as i32) * std::f64::consts::PI)
                .collect();
            enc.extend(xb.iter().map(|v| v.sin()));
            enc.extend(xb.iter().map(|v| v.cos()));
        }
        for (r, e) in row[k..k + enc.len()].iter_mut().zip(&enc) {
            *r = *e as f32;
        }
        k += enc.len();
        for a in 0..3 {
            row[k + a] = (t.fol_pos[i][a] / 100.0) as f32;
            row[k + 3 + a] = t.fol_normal[i][a] as f32;
        }
    }
    x
}

/// The decoder MLP's raw outputs to strands: occupancy, length, segment
/// shares (softmax) and unit directions in the follicle's frame, integrated
/// from the root (`integrate_strand`).
fn strands(t: &Template, out: &[f32]) -> Decoded {
    let n = t.fol_uv.len();
    let mut d = Decoded {
        occ: Vec::with_capacity(n),
        pts: Vec::with_capacity(n),
        desc: Vec::with_capacity(n),
    };
    for i in 0..n {
        let o = &out[i * DEC_OUT..][..DEC_OUT];
        d.occ.push(1.0 / (1.0 + (-o[0]).exp()));
        let len = (softplus(o[1]) * LENGTH_SCALE) as f64;
        let qs = &o[2..2 + SEG];
        let m = qs.iter().copied().fold(f32::MIN, f32::max);
        let e: Vec<f64> = qs.iter().map(|&v| ((v - m) as f64).exp()).collect();
        let sum: f64 = e.iter().sum();
        let frame = &t.fol_frame[i];
        let mut p = [[0.0f64; 3]; T];
        p[0] = t.fol_pos[i];
        for s in 0..SEG {
            let v = &o[2 + SEG + 3 * s..][..3];
            let nv = ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() + 1e-6) as f64;
            let dl = [v[0] as f64 / nv, v[1] as f64 / nv, v[2] as f64 / nv];
            let dw: V3 = std::array::from_fn(|j| (0..3).map(|k| dl[k] * frame[k][j]).sum());
            let step = len * e[s] / sum;
            p[s + 1] = std::array::from_fn(|j| p[s][j] + step * dw[j]);
        }
        d.pts.push(p);
        d.desc.push([o[DEC_OUT - 2], o[DEC_OUT - 1]]);
    }
    d
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// `timestep_embedding(t, 128)`: cos then sin of `1000 t` at the
/// geometric frequencies.
fn timestep_embedding(t: f32) -> Vec<f32> {
    let half = UNET_BASE as usize / 2;
    let f = |i: usize| (-(10000f64.ln()) * i as f64 / half as f64).exp();
    let a: Vec<f64> = (0..half).map(|i| t as f64 * 1000.0 * f(i)).collect();
    a.iter()
        .map(|v| v.cos() as f32)
        .chain(a.iter().map(|v| v.sin() as f32))
        .collect()
}

/// The run's intermediate values, for parity checks against the reference.
#[derive(Default)]
pub struct Trace {
    pub cond: Vec<f32>,
    pub v: Vec<f32>,
}

/// One photo (the network's input: `SIZE x SIZE`, RGB 0..255, framed as
/// SAFE-Hair frames it) and its camera to every follicle's strand: DINOv2,
/// the conditioner, one flow step from `z0` (`[64, G, G]`), the decoder.
pub async fn reconstruct<T: Tensors + ?Sized>(
    backend: &Arc<WgpuBackend>,
    w: &T,
    t: &Template,
    img: &Image,
    cam: &Camera,
    z0: &[f32],
    trace: Option<&mut Trace>,
) -> Result<Decoded, OnnxError> {
    let dino = dinov2::Config {
        prefix: "conditioner.backbone".into(),
        dim: FEAT,
        depth: 12,
        heads: 12,
        size: DINO_SIZE,
        pos: dinov2::PosResize::Bicubic { offset: 0.1 },
    };
    let feats = dinov2::run(backend, w, &dino, &bilinear(img, DINO_SIZE)).await?;
    let c = condition(t, &feats, cam);
    let gr = GRID as i64;
    let n_tok = dino.patches();
    let v = {
        let m = super::views::load(
            backend,
            unet_graph(w, n_tok)?,
            &[
                ("z", vec![1, LATENT as i64, gr, gr]),
                ("cond", vec![1, COND_CH as i64, gr, gr]),
                ("temb", vec![1, UNET_BASE]),
                ("cls", vec![1, FEAT as i64]),
                ("tokens", vec![n_tok as i64, FEAT as i64]),
                ("cam", vec![1, CAM_DIM as i64]),
            ],
        )
        .await?;
        super::views::run1(
            &m,
            vec![
                ("z", z0.to_vec()),
                ("cond", c.cond.clone()),
                ("temb", timestep_embedding(0.0)),
                ("cls", c.cls.clone()),
                ("tokens", c.tokens.clone()),
                ("cam", c.cam.clone()),
            ],
            "v",
        )
        .await?
    };
    // One step from noise to the field, denormalized.
    let mean = w.f32s("latent_mean")?;
    let std = w.f32s("latent_std")?;
    let hw = GRID * GRID;
    let z: Vec<f32> = (0..LATENT * hw)
        .map(|i| (z0[i] + v[i]) * std[i / hw] + mean[i / hw])
        .collect();
    if let Some(tr) = trace {
        tr.cond = c.cond;
        tr.v = v;
    }
    let za = {
        let m = super::views::load(
            backend,
            agg_graph(w)?,
            &[("z", vec![1, LATENT as i64, gr, gr])],
        )
        .await?;
        super::views::run1(&m, vec![("z", z)], "za").await?
    };
    let x = decoder_inputs(t, &za);
    let n = t.fol_uv.len();
    let out = {
        let m = super::views::load(
            backend,
            mlp_graph(w, n)?,
            &[("x", vec![n as i64, DEC_IN as i64])],
        )
        .await?;
        super::views::run1(&m, vec![("x", x)], "out").await?
    };
    Ok(strands(t, &out))
}

/// `img` resized to `side x side`, bilinear with half-pixel centers and no
/// antialias (torch `interpolate(mode="bilinear", align_corners=False)`).
pub fn bilinear(img: &Image, side: usize) -> Image {
    let (sx, sy) = (img.w as f64 / side as f64, img.h as f64 / side as f64);
    let mut data = vec![0.0f32; side * side * 3];
    // Source coordinates left of the first pixel clamp to it (torch's rule).
    let tap = |s: f64, n: usize| {
        let c = s.max(0.0);
        let i0 = (c.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        (i0, i1, (c - i0 as f64) as f32)
    };
    for y in 0..side {
        let (y0, y1, fy) = tap((y as f64 + 0.5) * sy - 0.5, img.h);
        for x in 0..side {
            let (x0, x1, fx) = tap((x as f64 + 0.5) * sx - 0.5, img.w);
            for c in 0..3 {
                let at = |yy: usize, xx: usize| img.data[(yy * img.w + xx) * 3 + c];
                let top = at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx;
                let bot = at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx;
                data[(y * side + x) * 3 + c] = top * (1.0 - fy) + bot * fy;
            }
        }
    }
    Image {
        w: side,
        h: side,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_fill_copies_the_nearest_valid_cell() {
        let hw = GRID * GRID;
        let mut valid = vec![false; hw];
        let mut feat = vec![0.0f32; hw];
        for (y, x, v) in [(10usize, 10usize, 1.0f32), (100, 90, 2.0)] {
            valid[y * GRID + x] = true;
            feat[y * GRID + x] = v;
        }
        let out = nearest_fill(&feat, &valid, 1);
        assert_eq!(out[12 * GRID + 9], 1.0);
        assert_eq!(out[97 * GRID + 95], 2.0);
    }
}

/// The photo side the camera is fitted at and the network sees.
const SQUARE: usize = SIZE;
/// Field-of-view candidates (degrees) for the camera fit (`fit_camera`).
const FOVS: [f64; 7] = [8.0, 10.0, 12.0, 15.0, 18.0, 22.0, 28.0];
/// A wider field of view must beat the best so far by this much (px).
const FOV_MARGIN: f64 = 0.05;
/// The fit's head-scale bound (log) and prior weight, Adam schedule.
const HEAD_SCALE_LOG: f64 = 0.15;
const HEAD_SCALE_PRIOR: f64 = 2.0;
const REFINE_ITERS: usize = 600;
const REFINE_LR: (f64, f64) = (1e-2, 2e-3);
/// `reframe`: the head's height (mm) fills this share of the frame.
const HEAD_HEIGHT: f64 = 230.0;
const FILL: f64 = 0.5;
/// The iBUG-68 landmarks the camera trusts: brows, nose, eyes (the face's
/// rigid part, as SAFE-Hair's `STABLE`; the jaw contour slides with the view
/// and the mouth with expression).
pub const STABLE68: std::ops::Range<usize> = 17..48;

/// The photo as SAFE-Hair squares it (`load_square`): centred on a square of
/// the border's median colour, scaled to `SQUARE`. Returns the square and the
/// map from photo pixels to its pixels (scale, offset).
pub fn square(photo: &Image) -> (Image, f64, [f64; 2]) {
    let s = photo.w.max(photo.h);
    let mut border = Vec::new();
    for x in 0..photo.w {
        for y in [0, photo.h - 1] {
            border.push(&photo.data[(y * photo.w + x) * 3..][..3]);
        }
    }
    for y in 0..photo.h {
        for x in [0, photo.w - 1] {
            border.push(&photo.data[(y * photo.w + x) * 3..][..3]);
        }
    }
    let bg: [f32; 3] = std::array::from_fn(|c| {
        let mut v: Vec<f32> = border.iter().map(|p| p[c]).collect();
        let mid = v.len() / 2;
        *v.select_nth_unstable_by(mid, f32::total_cmp).1
    });
    let (y0, x0) = ((s - photo.h) / 2, (s - photo.w) / 2);
    let mut canvas = Image {
        w: s,
        h: s,
        data: bg.repeat(s * s),
    };
    for y in 0..photo.h {
        let src = &photo.data[y * photo.w * 3..][..photo.w * 3];
        canvas.data[((y + y0) * s + x0) * 3..][..photo.w * 3].copy_from_slice(src);
    }
    let k = SQUARE as f64 / s as f64;
    (area(&canvas, SQUARE), k, [x0 as f64 * k, y0 as f64 * k])
}

/// `img` resized to `side x side` by area averaging (OpenCV's `INTER_AREA`
/// for a downscale; bilinear when enlarging).
fn area(img: &Image, side: usize) -> Image {
    if side >= img.w {
        return bilinear(img, side);
    }
    let w =
        super::views::resample_weights(img.w, side, 0.5, |x| if x.abs() < 0.5 { 1.0 } else { 0.0 });
    let h =
        super::views::resample_weights(img.h, side, 0.5, |x| if x.abs() < 0.5 { 1.0 } else { 0.0 });
    let mut tmp = vec![0.0f32; img.h * side * 3];
    for y in 0..img.h {
        for (ox, ws) in w.iter().enumerate() {
            for (ix, &wt) in ws.iter().enumerate().filter(|(_, w)| **w != 0.0) {
                for c in 0..3 {
                    tmp[(y * side + ox) * 3 + c] += wt as f32 * img.data[(y * img.w + ix) * 3 + c];
                }
            }
        }
    }
    let mut data = vec![0.0f32; side * side * 3];
    for (oy, ws) in h.iter().enumerate() {
        for (iy, &wt) in ws.iter().enumerate().filter(|(_, w)| **w != 0.0) {
            for i in 0..side * 3 {
                data[oy * side * 3 + i] += wt as f32 * tmp[iy * side * 3 + i];
            }
        }
    }
    Image {
        w: side,
        h: side,
        data,
    }
}

fn rodrigues(r: V3) -> [[f64; 3]; 3] {
    let th = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt() + 1e-12;
    let k = r.map(|v| v / th);
    let kx = [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]];
    let (s, c) = th.sin_cos();
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let kk: f64 = (0..3).map(|m| kx[i][m] * kx[m][j]).sum();
            (i == j) as u8 as f64 + s * kx[i][j] + (1.0 - c) * kk
        })
    })
}

fn rotation_vector(r: &[[f64; 3]; 3]) -> V3 {
    let c = ((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0);
    let th = c.acos();
    if th < 1e-9 {
        return [0.0; 3];
    }
    let s = 2.0 * th.sin();
    [
        (r[2][1] - r[1][2]) / s * th,
        (r[0][2] - r[2][0]) / s * th,
        (r[1][0] - r[0][1]) / s * th,
    ]
}

/// Mean reprojection error (px) of `x` (scaled per axis by `scale`) through
/// rotation vector `rv`, translation `t`, focal `f` about the centre `c`.
fn reproject(p: &[f64; 9], x: &[V3], px: &[[f64; 2]], f: f64, c: f64) -> f64 {
    let r = rodrigues([p[0], p[1], p[2]]);
    let s = [p[6], p[7], p[8]].map(|l| l.clamp(-HEAD_SCALE_LOG, HEAD_SCALE_LOG).exp());
    let mut e = 0.0;
    for (xi, q) in x.iter().zip(px) {
        let xs = [xi[0] * s[0], xi[1] * s[1], xi[2] * s[2]];
        let xc: V3 =
            std::array::from_fn(|i| r[i][0] * xs[0] + r[i][1] * xs[1] + r[i][2] * xs[2] + p[3 + i]);
        let u = [xc[0] / xc[2] * f + c, xc[1] / xc[2] * f + c];
        e += ((u[0] - q[0]).powi(2) + (u[1] - q[1]).powi(2)).sqrt();
    }
    e / x.len() as f64
}

/// The camera seeing landmarks `x` (template frame, mm) at pixels `px` of
/// the `SQUARE` photo (`fit_camera`): per field of view, a pose from the
/// scaled-orthographic solution refined by descent on the error; the best
/// field of view; then pose and a per-axis head scale (bounded, with a prior)
/// refined by Adam on the mean reprojection error, as the reference does.
/// Returns the camera with the scale folded into its rotation.
pub fn fit_camera(x: &[V3], px: &[[f64; 2]]) -> Camera {
    let c = SQUARE as f64 / 2.0;
    let ortho = super::face::fit::camera(x, px, &vec![1.0; x.len()]);
    let r3 = crate::anny::geom::cross(ortho.r[0], ortho.r[1]);
    let r0 = [ortho.r[0], ortho.r[1], r3];
    let mid = x
        .iter()
        .fold([0.0; 3], |a, p| [a[0] + p[0], a[1] + p[1], a[2] + p[2]])
        .map(|v| v / x.len() as f64);
    let mut best: Option<(f64, [f64; 9], f64)> = None;
    for fov in FOVS {
        let f = c / (fov.to_radians() / 2.0).tan();
        // The orthographic pose at the depth giving its scale.
        let tz = f / ortho.s;
        let rm: V3 = std::array::from_fn(|i| (0..3).map(|j| r0[i][j] * mid[j]).sum());
        let pm = ortho.project(mid);
        let rv = rotation_vector(&r0);
        let mut p = [
            rv[0],
            rv[1],
            rv[2],
            (pm[0] - c) * tz / f - rm[0],
            (pm[1] - c) * tz / f - rm[1],
            tz - rm[2],
            0.0,
            0.0,
            0.0,
        ];
        descend(&mut p, 6, |q| reproject(q, x, px, f, c));
        let e = reproject(&p, x, px, f, c);
        if best.as_ref().is_none_or(|b| e < b.0 - FOV_MARGIN) {
            best = Some((e, p, f));
        }
    }
    let (_, mut p, f) = best.expect("field-of-view candidates");
    // Adam on pose and head scale: the mean error plus the scale's prior.
    let loss = |q: &[f64; 9]| {
        reproject(q, x, px, f, c) + HEAD_SCALE_PRIOR * q[6..].iter().map(|l| l * l).sum::<f64>()
    };
    let (mut m, mut v) = ([0.0f64; 9], [0.0f64; 9]);
    let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8);
    for it in 0..REFINE_ITERS {
        let lr = if it <= 300 { REFINE_LR.0 } else { REFINE_LR.1 };
        let g: [f64; 9] = std::array::from_fn(|i| {
            let h = 1e-6;
            let (mut a, mut b) = (p, p);
            a[i] += h;
            b[i] -= h;
            (loss(&a) - loss(&b)) / (2.0 * h)
        });
        let n = (it + 1) as i32;
        for i in 0..9 {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            let mh = m[i] / (1.0 - b1.powi(n));
            let vh = v[i] / (1.0 - b2.powi(n));
            p[i] -= lr * mh / (vh.sqrt() + eps);
        }
    }
    let r = rodrigues([p[0], p[1], p[2]]);
    let s = [p[6], p[7], p[8]].map(|l| l.clamp(-HEAD_SCALE_LOG, HEAD_SCALE_LOG).exp());
    Camera {
        r: std::array::from_fn(|i| std::array::from_fn(|j| r[i][j] * s[j])),
        t: [p[3], p[4], p[5]],
        k: [[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]],
        size: SQUARE,
    }
}

/// Descent on the first `n` parameters of `p` minimizing `cost`: numerical
/// gradient steps, each scaled by its parameter's magnitude, the step size
/// growing on success and shrinking on failure.
fn descend(p: &mut [f64; 9], n: usize, cost: impl Fn(&[f64; 9]) -> f64) {
    let mut lambda = 1e-3;
    let mut e = cost(p);
    for _ in 0..400 {
        let g: Vec<f64> = (0..n)
            .map(|i| {
                let h = 1e-6 * p[i].abs().max(1.0);
                let (mut a, mut b) = (*p, *p);
                a[i] += h;
                b[i] -= h;
                (cost(&a) - cost(&b)) / (2.0 * h)
            })
            .collect();
        let gn = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        if gn < 1e-10 {
            break;
        }
        let mut q = *p;
        for i in 0..n {
            q[i] -= lambda * g[i] / gn * p[i].abs().max(1.0);
        }
        let eq = cost(&q);
        if eq < e {
            *p = q;
            e = eq;
            lambda *= 1.5;
        } else {
            lambda *= 0.5;
            if lambda < 1e-12 {
                break;
            }
        }
    }
}

/// `reframe`: the photo zoomed out (never in) about its centre until the
/// head fills `FILL` of the frame, on the border's colour, and the camera to
/// match.
pub fn reframe(img: &Image, cam: &Camera) -> (Image, Camera) {
    let s = img.w as f64;
    let cur = cam.k[0][0] * HEAD_HEIGHT / cam.t[2] / s;
    let p = (cur / FILL).max(1.0);
    let k = (s / p).round() as usize;
    let o = (img.w - k) / 2;
    let mut border = Vec::new();
    for i in 0..img.w {
        for (y, x) in [(0, i), (img.h - 1, i), (i, 0), (i, img.w - 1)] {
            border.push(&img.data[(y * img.w + x) * 3..][..3]);
        }
    }
    let bg: [f32; 3] = std::array::from_fn(|c| {
        let mut v: Vec<f32> = border.iter().map(|p| p[c]).collect();
        let mid = v.len() / 2;
        *v.select_nth_unstable_by(mid, f32::total_cmp).1
    });
    let mut out = Image {
        w: img.w,
        h: img.h,
        data: bg.repeat(img.w * img.h),
    };
    let small = area(img, k);
    for y in 0..k {
        out.data[((y + o) * img.w + o) * 3..][..k * 3]
            .copy_from_slice(&small.data[y * k * 3..][..k * 3]);
    }
    let z = k as f64 / s;
    let mut c2 = *cam;
    c2.k[0][0] = cam.k[0][0] * z;
    c2.k[1][1] = cam.k[1][1] * z;
    c2.k[0][2] = o as f64 + cam.k[0][2] * z;
    c2.k[1][2] = o as f64 + cam.k[1][2] * z;
    (out, c2)
}

/// A curled point inside the head is put back this far (mm) outside it.
const CURL_CLEAR: f64 = 0.2;

/// One photo to strands (template frame, mm, root first): squared, the
/// camera fitted from its landmarks `lm2d` (photo pixels, iBUG-68) against
/// the same landmarks on the head `lm3d` (template frame), reframed, then
/// [`reconstruct`] from seeded noise; the follicles that grow hair, curled
/// from `bank` to the network's curl, then refined to the photo's hair
/// (`parse`: the photo's face-parse classes per pixel). `curl_gain` scales
/// the network's curl (0: the hair is known straight, no curls added);
/// `min_curl` (radians) is the least any strand gets (the photo measured
/// curls the network did not draw).
#[allow(clippy::too_many_arguments)]
pub async fn from_photo<T: Tensors + ?Sized>(
    backend: &Arc<WgpuBackend>,
    w: &T,
    t: &Template,
    bank: &super::strand_curl::Bank,
    photo: &Image,
    parse: &[u8],
    lm2d: &[[f64; 2]; 68],
    lm3d: &[V3; 68],
    seed: u64,
    curl_gain: f32,
    min_curl: f32,
) -> Result<super::safehair_refine::Refined, OnnxError> {
    let view = PhotoView::new(photo, lm2d, lm3d);
    let (img, cam) = reframe(&view.sq, &view.cam);
    tracing::info!(target: thinfer_core::trace::DIAG, r = ?cam.r, t = ?cam.t, k = ?cam.k, "safe-hair camera");
    let z0 = crate::ltx::sampler::gaussian_noise(LATENT * GRID * GRID, seed);
    let tn = std::time::Instant::now();
    let d = reconstruct(backend, w, t, &img, &cam, &z0, None).await?;
    let net = tn.elapsed().as_secs_f64();
    let (pts, curl): (Vec<Vec<V3>>, Vec<f32>) = d
        .pts
        .iter()
        .zip(&d.occ)
        .zip(&d.desc)
        .filter(|((_, o), _)| **o > TAU_OCC)
        .map(|((p, _), desc)| (p.to_vec(), (desc[1] * curl_gain).max(min_curl)))
        .unzip();
    let bvh = TriBvh::new(&t.head, &t.head_tris);
    let vn = vertex_normals(&t.head, &t.head_tris);
    let head = Head {
        bvh: &bvh,
        tris: &t.head_tris,
        normals: &vn,
    };
    let curled = super::strand_curl::curl_strands(&pts, &curl, bank, seed, |p| {
        let s = head.sdf(p, &t.head);
        if s >= 0.0 {
            return p;
        }
        add(p, scale(head.normal(p), CURL_CLEAR - s))
    });
    tracing::info!(target: thinfer_core::trace::DIAG, network = format!("{net:.1}"), curls = format!("{:.1}", tn.elapsed().as_secs_f64() - net), "safe-hair stages");
    Ok(view.refine(&curled, &t.head, &head, photo, parse, seed))
}

/// SAFE-Hair's photo refinement for strands from elsewhere (template frame,
/// mm, root first) against a head (`verts`, `tris`, in the same frame):
/// each strand moved so its root sits on that head (heads differ in shape;
/// a buried root's strand is pushed out whole by the collision term), then
/// cut or grown to the length the photo shows and fitted to its hair, at
/// their own resolution.
#[allow(clippy::too_many_arguments)]
pub fn fit_to_photo(
    strands: &[Vec<V3>],
    verts: &[V3],
    tris: &[[u32; 3]],
    photo: &Image,
    parse: &[u8],
    lm2d: &[[f64; 2]; 68],
    lm3d: &[V3; 68],
    seed: u64,
) -> super::safehair_refine::Refined {
    let view = PhotoView::new(photo, lm2d, lm3d);
    let bvh = TriBvh::new(verts, tris);
    let vn = vertex_normals(verts, tris);
    let head = Head {
        bvh: &bvh,
        tris,
        normals: &vn,
    };
    let rooted: Vec<Vec<V3>> = strands
        .iter()
        .map(|s| {
            let h = bvh.nearest(s[0]);
            let t = tris[h.tri as usize];
            let q = (0..3).fold([0.0; 3], |q, k| {
                add(q, scale(verts[t[k] as usize], h.bary[k]))
            });
            let shift = sub(q, s[0]);
            s.iter().map(|&p| add(p, shift)).collect()
        })
        .collect();
    view.refine(&rooted, verts, &head, photo, parse, seed)
}

/// The photo squared and the camera fitted from its landmarks `lm2d` (photo
/// pixels, iBUG-68) against the same landmarks on the head `lm3d` (template
/// frame).
struct PhotoView<'a> {
    sq: Image,
    k: f64,
    off: [f64; 2],
    cam: Camera,
    lm3d: &'a [V3; 68],
}

impl<'a> PhotoView<'a> {
    fn new(photo: &Image, lm2d: &[[f64; 2]; 68], lm3d: &'a [V3; 68]) -> Self {
        let (sq, k, off) = square(photo);
        let px: Vec<[f64; 2]> = lm2d[STABLE68]
            .iter()
            .map(|p| [p[0] * k + off[0], p[1] * k + off[1]])
            .collect();
        let cam = fit_camera(&lm3d[STABLE68], &px);
        let err = lm3d[STABLE68]
            .iter()
            .zip(&px)
            .map(|(x, p)| {
                let (q, _) = cam.project(*x);
                ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt()
            })
            .sum::<f64>()
            / px.len() as f64;
        tracing::info!(target: thinfer_core::trace::DIAG, err_px = format!("{err:.2}"), "safe-hair photo camera");
        Self {
            sq,
            k,
            off,
            cam,
            lm3d,
        }
    }

    fn refine(
        &self,
        strands: &[Vec<V3>],
        verts: &[V3],
        head: &Head,
        photo: &Image,
        parse: &[u8],
        seed: u64,
    ) -> super::safehair_refine::Refined {
        let t0 = std::time::Instant::now();
        let out = refine_to_photo(
            strands, verts, head, photo, parse, &self.sq, self.k, self.off, &self.cam, self.lm3d,
            seed,
        );
        tracing::info!(target: thinfer_core::trace::DIAG, strands = out.strands.len(), secs = format!("{:.1}", t0.elapsed().as_secs_f64()), "safe-hair refine");
        out
    }
}

/// The face-parse classes the refinement reads as the face (skin, brows,
/// eyes, glasses, nose, mouth, lips).
const FACE_CLASSES: [u8; 10] = [1, 2, 3, 4, 5, 6, 10, 11, 12, 13];
/// The head's voxel distance field: its spacing and margin (mm).
const SDF_STEP: f64 = 4.0;
const SDF_MARGIN: f64 = 40.0;

/// [`super::safehair_refine::refine`] against the photo's cues.
#[allow(clippy::too_many_arguments)]
fn refine_to_photo(
    strands: &[Vec<V3>],
    verts: &[V3],
    head: &Head,
    photo: &Image,
    parse: &[u8],
    sq: &Image,
    k: f64,
    off: [f64; 2],
    cam: &Camera,
    lm3d: &[V3; 68],
    seed: u64,
) -> super::safehair_refine::Refined {
    use super::face::class;
    use super::safehair_refine as rf;
    let side = SQUARE;
    // The parse carried onto the square like the photo (majority per pixel).
    let mask = |want: &dyn Fn(u8) -> bool| -> Vec<bool> {
        let mut m = vec![0.0f32; side * side];
        let mut n = vec![0.0f32; side * side];
        for y in 0..photo.h {
            for x in 0..photo.w {
                let (ix, iy) = (
                    (x as f64 * k + off[0]) as usize,
                    (y as f64 * k + off[1]) as usize,
                );
                if ix < side && iy < side {
                    m[iy * side + ix] += want(parse[y * photo.w + x]) as u8 as f32;
                    n[iy * side + ix] += 1.0;
                }
            }
        }
        m.iter()
            .zip(&n)
            .map(|(a, b)| *b > 0.0 && a / b > 0.5)
            .collect()
    };
    let hair = mask(&|c| c == class::HAIR);
    let face = mask(&|c| FACE_CLASSES.contains(&c));
    // Where the parse never looked (outside its crop) counts as the body:
    // nothing pushes strands out of it (as outside the hair) nor counts them
    // there against the fit.
    let body = mask(&|c| c != 0 && c != class::HAIR);
    let bare = mask(&|c| c != 0 && c != class::HAIR && c != class::NONE);
    let empty = mask(&|c| c == 0);
    let gray: Vec<f32> = sq
        .data
        .chunks_exact(3)
        .map(|p| (0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]) / 255.0)
        .collect();
    let t0 = std::time::Instant::now();
    let (theta, conf) = rf::gabor(&gray, side, side, &hair);
    let cues = rf::cues(side, &hair, &face, &body, &bare, &empty, &theta, &conf);
    let t1 = std::time::Instant::now();
    let depth = rf::depth(cam, head.bvh);
    let tg = rf::Target::new(&cues, cam, depth);
    let t2 = std::time::Instant::now();
    let (lo, hi) = verts
        .iter()
        .fold(([f64::MAX; 3], [f64::MIN; 3]), |(lo, hi), v| {
            (
                std::array::from_fn(|a| lo[a].min(v[a])),
                std::array::from_fn(|a| hi[a].max(v[a])),
            )
        });
    let sdf = rf::VoxelSdf::new(
        lo.map(|v| v - SDF_MARGIN),
        hi.map(|v| v + SDF_MARGIN),
        SDF_STEP,
        |p| head.sdf(p, verts),
    );
    let t3 = std::time::Instant::now();
    tracing::info!(target: thinfer_core::trace::DIAG, gabor = format!("{:.1}", (t1 - t0).as_secs_f64()), depth = format!("{:.1}", (t2 - t1).as_secs_f64()), sdf = format!("{:.1}", (t3 - t2).as_secs_f64()), "safe-hair refine setup");
    // iBUG 8 is the chin.
    rf::refine(strands, &tg, &sdf, &rf::Torso, lm3d[8][1], seed)
}

/// The scalp's spherical-UV lookup tables' side (`build_template --lut_res`).
const LUT: usize = 512;
/// The spherical UV box's margin past the roots (`--uv_margin`).
const UV_MARGIN: f64 = 0.02;
/// The scalp mask's dilation radius, in mean root spacings (`--mask_dilate`).
const MASK_DILATE: f64 = 1.5;
/// Follicles over the scalp (`template.num_follicles`).
pub const FOLLICLES: usize = 32768;
/// The source meshes' units to the canonical frame's (metres to mm).
const SRC_SCALE: f64 = 1000.0;

/// `sphere_dir_to_uv`: a direction from the head's centre to spherical UV.
fn sphere_dir_to_uv(p: V3) -> [f64; 2] {
    let a = |x: f64| {
        (x / (x * x + (p[1] + 1.0).powi(2)).sqrt().max(1e-9))
            .clamp(-1.0, 1.0)
            .acos()
            / std::f64::consts::PI
    };
    [a(p[0]), a(p[2])]
}

/// `sphere_uv_to_dir`, its inverse.
fn sphere_uv_to_dir(uv: [f64; 2]) -> V3 {
    let a = uv.map(|u| u.clamp(1e-4, 1.0 - 1e-4) * std::f64::consts::PI);
    let (cu, cv) = (1.0 / a[0].tan(), 1.0 / a[1].tan());
    let h = 2.0 / (cu * cu + cv * cv + 1.0);
    [h * cu, h - 1.0, h * cv]
}

/// Lookup tables over the scalp's spherical UV box: position, normal, mask
/// (`[LUT * LUT]`, row = v).
struct Luts {
    pos: Vec<V3>,
    nrm: Vec<V3>,
    mask: Vec<bool>,
}

impl Luts {
    /// `grid_sample` of a table at `uv` (bilinear, `align_corners=False`,
    /// border padding).
    fn sample(&self, lut: &[V3], uv: [f64; 2]) -> V3 {
        let n = LUT as f64;
        let c = |u: f64| (u * n - 0.5).clamp(0.0, n - 1.0);
        let (fx, fy) = (c(uv[0]), c(uv[1]));
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(LUT - 1), (y0 + 1).min(LUT - 1));
        let (ax, ay) = (fx - x0 as f64, fy - y0 as f64);
        let at = |x: usize, y: usize| lut[y * LUT + x];
        std::array::from_fn(|k| {
            (at(x0, y0)[k] * (1.0 - ax) + at(x1, y0)[k] * ax) * (1.0 - ay)
                + (at(x0, y1)[k] * (1.0 - ax) + at(x1, y1)[k] * ax) * ay
        })
    }

    fn psi(&self, uv: [f64; 2]) -> V3 {
        self.sample(&self.pos, uv)
    }

    fn normal(&self, uv: [f64; 2]) -> V3 {
        let n = self.sample(&self.nrm, uv);
        scale(n, 1.0 / (norm(n) + 1e-9))
    }

    /// `uv_in_scalp`: inside the box and on the mask (nearest sample).
    fn in_scalp(&self, uv: [f64; 2]) -> bool {
        if !(0.0..=1.0).contains(&uv[0]) || !(0.0..=1.0).contains(&uv[1]) {
            return false;
        }
        let i = |u: f64| ((u * LUT as f64 - 0.5).round().max(0.0) as usize).min(LUT - 1);
        self.mask[i(uv[1]) * LUT + i(uv[0])]
    }

    /// `HeadTemplate.frame`: tangent along u, bitangent, normal (rows).
    fn frame(&self, uv: [f64; 2]) -> [V3; 3] {
        let n = self.normal(uv);
        let e = 1e-3;
        let tu = sub(self.psi([uv[0] + e, uv[1]]), self.psi([uv[0] - e, uv[1]]));
        let tu = sub(tu, scale(n, crate::anny::geom::dot(tu, n)));
        let tu = scale(tu, 1.0 / (norm(tu) + 1e-9));
        [tu, crate::anny::geom::cross(n, tu), n]
    }
}

/// A binary image dilated (`grow`) or eroded by a disk of radius `r`.
fn morph(m: &[bool], r: i64, grow: bool) -> Vec<bool> {
    let n = LUT as i64;
    let disk: Vec<(i64, i64)> = (-r..=r)
        .flat_map(|y| (-r..=r).map(move |x| (y, x)))
        .filter(|(y, x)| x * x + y * y <= r * r)
        .collect();
    (0..n * n)
        .map(|i| {
            let (y, x) = (i / n, i % n);
            let mut hits = disk.iter().map(|(dy, dx)| {
                let (yy, xx) = (y + dy, x + dx);
                // Outside counts as background (scipy's border value 0).
                yy >= 0 && xx >= 0 && yy < n && xx < n && m[(yy * n + xx) as usize]
            });
            if grow {
                hits.any(|h| h)
            } else {
                hits.all(|h| h)
            }
        })
        .collect()
}

/// `binary_fill_holes`: background not reachable from the border is filled.
fn fill_holes(m: &[bool]) -> Vec<bool> {
    let n = LUT;
    let mut outside = vec![false; n * n];
    let mut stack: Vec<usize> = (0..n)
        .flat_map(|i| [i, (n - 1) * n + i, i * n, i * n + n - 1])
        .filter(|&i| !m[i])
        .collect();
    while let Some(i) = stack.pop() {
        if outside[i] || m[i] {
            continue;
        }
        outside[i] = true;
        let (y, x) = (i / n, i % n);
        if y > 0 {
            stack.push(i - n);
        }
        if y + 1 < n {
            stack.push(i + n);
        }
        if x > 0 {
            stack.push(i - 1);
        }
        if x + 1 < n {
            stack.push(i + 1);
        }
    }
    outside.iter().map(|o| !o).collect()
}

/// A small deterministic generator for the follicles' jitter.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Template {
    /// The template as SAFE-Hair's `build_template.py` and `HeadTemplate`
    /// make it, from the USC-HairSalon head (`head_model.obj`, metres) and its
    /// root layout (`roots10k.obj`, every root growing hair): the canonical
    /// frame (mm about the head's box centre), the spherical UV box around
    /// the roots, the scalp's lookup tables by ray casting from the centre,
    /// the mask grown over the roots, the 128 grid, the follicles (one per
    /// scalp cell plus the rest by area, jittered).
    pub fn build(head_obj: &str, roots_obj: &str) -> Result<Self, OnnxError> {
        use crate::anny::mesh::parse_obj;
        let head = parse_obj(head_obj).map_err(err)?;
        let roots = parse_obj(roots_obj).map_err(err)?;
        // Merge coincident vertices (the file repeats them along seams).
        let mut index = std::collections::HashMap::new();
        let mut verts: Vec<V3> = Vec::new();
        let remap: Vec<u32> = head
            .verts
            .iter()
            .map(|v| {
                let key = v.map(|x| (x * 1e7).round() as i64);
                *index.entry(key).or_insert_with(|| {
                    verts.push(*v);
                    (verts.len() - 1) as u32
                })
            })
            .collect();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        for name in &head.order {
            for f in &head.groups[name].faces {
                for k in 1..f.len().saturating_sub(1) {
                    let t = [f[0], f[k], f[k + 1]].map(|i| remap[i as usize]);
                    if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                        tris.push(t);
                    }
                }
            }
        }
        let (lo, hi) = verts
            .iter()
            .fold(([f64::MAX; 3], [f64::MIN; 3]), |(lo, hi), v| {
                (
                    std::array::from_fn(|k| lo[k].min(v[k])),
                    std::array::from_fn(|k| hi[k].max(v[k])),
                )
            });
        let offset: V3 = std::array::from_fn(|k| (lo[k] + hi[k]) / 2.0);
        let canon = |v: &V3| -> V3 { std::array::from_fn(|k| SRC_SCALE * (v[k] - offset[k])) };
        let verts: Vec<V3> = verts.iter().map(canon).collect();
        let roots: Vec<V3> = roots.verts.iter().map(canon).collect();
        // The UV box around the roots' directions.
        let raw: Vec<[f64; 2]> = roots
            .iter()
            .map(|r| sphere_dir_to_uv(scale(*r, 1.0 / norm(*r))))
            .collect();
        let (b0, b1) = raw
            .iter()
            .fold(([f64::MAX; 2], [f64::MIN; 2]), |(lo, hi), u| {
                (
                    [lo[0].min(u[0]), lo[1].min(u[1])],
                    [hi[0].max(u[0]), hi[1].max(u[1])],
                )
            });
        let span = [b1[0] - b0[0], b1[1] - b0[1]];
        let bounds = [
            b0[0] - UV_MARGIN * span[0],
            b1[0] + UV_MARGIN * span[0],
            b0[1] - UV_MARGIN * span[1],
            b1[1] + UV_MARGIN * span[1],
        ];
        // Lookup tables: the first hit from the centre along each texel's
        // direction, its interpolated normal facing out.
        let vn = vertex_normals(&verts, &tris);
        let bvh = TriBvh::new(&verts, &tris);
        let mut pos = vec![[0.0; 3]; LUT * LUT];
        let mut nrm = vec![[0.0; 3]; LUT * LUT];
        let mut hit = vec![false; LUT * LUT];
        for y in 0..LUT {
            for x in 0..LUT {
                let (u, v) = ((x as f64 + 0.5) / LUT as f64, (y as f64 + 0.5) / LUT as f64);
                let d = sphere_uv_to_dir([
                    bounds[0] + u * (bounds[1] - bounds[0]),
                    bounds[2] + v * (bounds[3] - bounds[2]),
                ]);
                let d = scale(d, 1.0 / norm(d));
                let Some(t) = bvh.ray([0.0; 3], d, f64::INFINITY) else {
                    continue;
                };
                let p = scale(d, t);
                let h = bvh.nearest(p);
                let tri = tris[h.tri as usize];
                let mut n = [0.0; 3];
                for k in 0..3 {
                    n = add(n, scale(vn[tri[k] as usize], h.bary[k]));
                }
                let n = scale(n, 1.0 / (norm(n) + 1e-12));
                let i = y * LUT + x;
                pos[i] = p;
                nrm[i] = if crate::anny::geom::dot(n, d) < 0.0 {
                    scale(n, -1.0)
                } else {
                    n
                };
                hit[i] = true;
            }
        }
        fill_misses(&mut pos, &mut nrm, &hit);
        // The mask: the roots' texels, dilated, closed, holes filled, eroded
        // back (keeping the roots).
        let pix: Vec<(usize, usize)> = raw
            .iter()
            .map(|u| {
                let f = |a: f64, lo: f64, hi: f64| {
                    (((a - lo) / (hi - lo) * LUT as f64) as i64).clamp(0, LUT as i64 - 1) as usize
                };
                (f(u[0], bounds[0], bounds[1]), f(u[1], bounds[2], bounds[3]))
            })
            .collect();
        let mut foot = vec![false; LUT * LUT];
        for &(x, y) in &pix {
            foot[y * LUT + x] = true;
        }
        let spacing = pix
            .iter()
            .enumerate()
            .map(|(i, a)| {
                pix.iter()
                    .enumerate()
                    .filter(|&(j, _)| j != i)
                    .map(|(_, b)| {
                        ((a.0 as f64 - b.0 as f64).powi(2) + (a.1 as f64 - b.1 as f64).powi(2))
                            .sqrt()
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .sum::<f64>()
            / pix.len() as f64;
        let rad = ((MASK_DILATE * spacing).round() as i64).max(1);
        let m = morph(&foot, rad, true);
        let m = morph(&morph(&m, rad, true), rad, true);
        let m = morph(&morph(&m, rad, false), rad, false);
        let m = fill_holes(&m);
        let m: Vec<bool> = morph(&m, rad, false)
            .iter()
            .zip(&foot)
            .map(|(a, b)| *a || *b)
            .collect();
        let luts = Luts {
            pos,
            nrm,
            mask: fill_holes(&m),
        };
        Ok(Self::from_luts(&luts, verts, tris))
    }

    fn from_luts(l: &Luts, head: Vec<V3>, head_tris: Vec<[u32; 3]>) -> Self {
        let g = GRID as f64;
        let cell_uv = |i: usize| [((i % GRID) as f64 + 0.5) / g, ((i / GRID) as f64 + 0.5) / g];
        let uv_mask: Vec<bool> = (0..GRID * GRID).map(|i| l.in_scalp(cell_uv(i))).collect();
        let grid_pos: Vec<V3> = (0..GRID * GRID)
            .map(|i| {
                if uv_mask[i] {
                    l.psi(cell_uv(i))
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let grid_nrm: Vec<V3> = (0..GRID * GRID)
            .map(|i| {
                if uv_mask[i] {
                    l.normal(cell_uv(i))
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        // The conditioner's encoding: fourier(uv, 4), position / 100, normal.
        let hw = GRID * GRID;
        let mut pe = vec![0.0f32; PE_CH * hw];
        for i in 0..hw {
            if !uv_mask[i] {
                continue;
            }
            let uv = cell_uv(i);
            let mut row = vec![uv[0], uv[1]];
            for u in uv {
                let xb: Vec<f64> = (0..4)
                    .map(|f| u * 2f64.powi(f) * std::f64::consts::PI)
                    .collect();
                row.extend(xb.iter().map(|v| v.sin()));
                row.extend(xb.iter().map(|v| v.cos()));
            }
            row.extend(grid_pos[i].map(|v| v / 100.0));
            row.extend(grid_nrm[i]);
            for (c, v) in row.iter().enumerate() {
                pe[c * hw + i] = *v as f32;
            }
        }
        // Follicles: one per scalp cell, the rest by the cells' areas
        // (largest remainders first), jittered inside the cell (its centre
        // when the jitter leaves the scalp), ordered by cell.
        let cells: Vec<usize> = (0..hw).filter(|&i| uv_mask[i]).collect();
        let area: Vec<f64> = cells
            .iter()
            .map(|&i| {
                let uv = cell_uv(i);
                let (du, dv) = (0.5 / g, 0.5 / g);
                let tu = sub(l.psi([uv[0] + du, uv[1]]), l.psi([uv[0] - du, uv[1]]));
                let tv = sub(l.psi([uv[0], uv[1] + dv]), l.psi([uv[0], uv[1] - dv]));
                norm(crate::anny::geom::cross(tu, tv))
            })
            .collect();
        let total: f64 = area.iter().sum();
        let extra = FOLLICLES.saturating_sub(cells.len()) as f64;
        let quota: Vec<f64> = area.iter().map(|a| a / total * extra).collect();
        let mut counts: Vec<usize> = quota.iter().map(|q| 1 + q.floor() as usize).collect();
        let rem = FOLLICLES.saturating_sub(counts.iter().sum());
        let mut by_frac: Vec<usize> = (0..cells.len()).collect();
        by_frac.sort_by(|&a, &b| {
            (quota[b] - quota[b].floor()).total_cmp(&(quota[a] - quota[a].floor()))
        });
        for &k in by_frac.iter().take(rem) {
            counts[k] += 1;
        }
        let mut rng = Rng(0);
        let mut fol: Vec<(f64, [f64; 2])> = Vec::with_capacity(FOLLICLES);
        for (k, &c) in cells.iter().enumerate() {
            for _ in 0..counts[k] {
                let j = [rng.next(), rng.next()];
                let (cu, cv) = ((c % GRID) as f64, (c / GRID) as f64);
                let uv = [(cu + j[0]) / g, (cv + j[1]) / g];
                let uv = if l.in_scalp(uv) {
                    uv
                } else {
                    [(cu + 0.5) / g, (cv + 0.5) / g]
                };
                fol.push((c as f64 * 4.0 + j[0], uv));
            }
        }
        fol.sort_by(|a, b| a.0.total_cmp(&b.0));
        let fol_uv: Vec<[f64; 2]> = fol.iter().map(|f| f.1).collect();
        Self {
            fol_pos: fol_uv.iter().map(|&u| l.psi(u)).collect(),
            fol_normal: fol_uv.iter().map(|&u| l.normal(u)).collect(),
            fol_frame: fol_uv.iter().map(|&u| l.frame(u)).collect(),
            fol_uv,
            grid_pos,
            uv_mask,
            pe,
            head,
            head_tris,
        }
    }
}

/// Area-weighted vertex normals.
fn vertex_normals(v: &[V3], tris: &[[u32; 3]]) -> Vec<V3> {
    let mut n = vec![[0.0; 3]; v.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| v[i as usize]);
        let f = crate::anny::geom::cross(sub(b, a), sub(c, a));
        for &i in t {
            n[i as usize] = add(n[i as usize], f);
        }
    }
    n.iter()
        .map(|x| scale(*x, 1.0 / (norm(*x) + 1e-12)))
        .collect()
}

/// Texels whose ray missed take their nearest hit texel's values.
fn fill_misses(pos: &mut [V3], nrm: &mut [V3], hit: &[bool]) {
    if hit.iter().all(|h| *h) {
        return;
    }
    let hits: Vec<usize> = (0..hit.len()).filter(|&i| hit[i]).collect();
    for i in 0..hit.len() {
        if hit[i] {
            continue;
        }
        let (y, x) = ((i / LUT) as i64, (i % LUT) as i64);
        if let Some(&j) = hits.iter().min_by_key(|&&j| {
            let (yy, xx) = ((j / LUT) as i64, (j % LUT) as i64);
            (yy - y).pow(2) + (xx - x).pow(2)
        }) {
            pos[i] = pos[j];
            nrm[i] = nrm[j];
        }
    }
}
