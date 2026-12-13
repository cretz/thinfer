//! Refine MICA's FLAME identity against Pixel3DMM's dense correspondences:
//! every fitted FLAME vertex finds the photo pixel predicted to show its UV
//! (within the parsed face), then per-photo scaled-orthographic cameras and
//! FLAME's linear shape (shared) and expression (per photo) coefficients
//! alternate with closed-form solves, the shape ridged toward MICA's. Seen
//! from several views, thousands of correspondences pin down the 3D shape
//! (depth included) that one identity embedding only guesses.

use super::fit::{Camera, Dense, camera, dot3};
use super::flame_corr::FLAME_CORR;
use super::flame_uv::{FITTED, UV};
use super::mica::{EXPR_COEFFS, Mica, SHAPE_COEFFS};
use super::pixel3dmm::{SIZE, UvMap};
use super::{Photo, class};
use crate::anny::geom::{V3, add, sub};

/// Squared UV distance under which a pixel shows a vertex (Pixel3DMM's `delta_uv`).
const MATCH_UV2: f32 = 5e-5;
/// UV bucket grid for the nearest-pixel search; a cell (1/128) is wider than
/// the match radius, so the 3 x 3 cells around a vertex's UV hold every match.
const CELLS: usize = 128;
/// Correspondences farther than this from their vertex's projection are
/// outliers (crop pixels; Pixel3DMM's `dist_uv`), looser while the first
/// camera is a guess.
const OUTLIER_PX: f64 = 20.0;
const FIRST_OUTLIER_PX: f64 = 60.0;
/// A vertex is seen when its normal faces the camera at least this much (cosine).
const FACING: f64 = 0.2;
/// Leading shape coefficients refined (all of FLAME's).
pub const REFINED: usize = SHAPE_COEFFS;
/// Ridge weights (metres of mean correspondence residual a unit coefficient
/// is worth): shape toward MICA's, expressions toward neutral.
/// Measured by held-out residual (each real photo predicted by the shape
/// refined on the others, crop px, sD and sO, three photos each): 100
/// coefficients at 1e-4 2.165 3.054 2.864 | 2.998 2.733 2.355; all 300 at
/// 3e-5 1.951 2.777 2.564 | 2.897 2.394 2.141, best of {100, 300} x {3e-4,
/// 1e-4, 3e-5} on every photo. (Holding out the drawn views as well, nine
/// subjects, had put 1e-4 first.)
pub const LAMBDA_SHAPE: f64 = 3e-5;
/// A shape ridge that holds the shape (a unit coefficient costs a metre):
/// cameras and expressions alone, for scoring a shape on a held-out photo.
pub const FROZEN: f64 = 1.0;
const LAMBDA_EXPR: f64 = 1e-3;
const ITERS: usize = 8;

/// The parse classes Pixel3DMM's correspondences come from: skin, ears,
/// brows, eyes, nose and lips (no mouth interior, hair or neck).
fn on_face(c: u8) -> bool {
    use class::*;
    matches!(
        c,
        SKIN | L_BROW | R_BROW | L_EYE | R_EYE | L_EAR | R_EAR | NOSE | U_LIP | L_LIP
    )
}

fn cell(uv: [f32; 2]) -> [isize; 2] {
    uv.map(|t| (t * CELLS as f32).floor() as isize)
}

/// The masked pixels of a UV map bucketed by their UV, for nearest-UV lookups.
struct UvIndex<'a> {
    map: &'a UvMap,
    grid: Vec<Vec<u32>>,
}

impl<'a> UvIndex<'a> {
    fn new(map: &'a UvMap, photo: &Photo) -> Self {
        let (w, h) = (photo.img.w, photo.img.h);
        let mut grid: Vec<Vec<u32>> = vec![Vec::new(); CELLS * CELLS];
        for (i, uv) in map.uv.iter().enumerate() {
            let p = map.source(i);
            if p[0] < 0.0 || p[1] < 0.0 || p[0] >= w as f32 || p[1] >= h as f32 {
                continue;
            }
            if !on_face(photo.classes[p[1] as usize * w + p[0] as usize]) {
                continue;
            }
            let [cx, cy] = cell(*uv);
            if (0..CELLS as isize).contains(&cx) && (0..CELLS as isize).contains(&cy) {
                grid[cy as usize * CELLS + cx as usize].push(i as u32);
            }
        }
        Self { map, grid }
    }

    /// The source pixel whose predicted UV is nearest `t`, if near enough.
    fn nearest(&self, t: [f32; 2]) -> Option<[f64; 2]> {
        let [cx, cy] = cell(t);
        let mut best = (MATCH_UV2, None);
        for y in (cy - 1).max(0)..=(cy + 1).min(CELLS as isize - 1) {
            for x in (cx - 1).max(0)..=(cx + 1).min(CELLS as isize - 1) {
                for &i in &self.grid[y as usize * CELLS + x as usize] {
                    let q = self.map.uv[i as usize];
                    let d = (q[0] - t[0]).powi(2) + (q[1] - t[1]).powi(2);
                    if d < best.0 {
                        best = (d, Some(i as usize));
                    }
                }
            }
        }
        best.1.map(|i| self.map.source(i).map(f64::from))
    }
}

/// Per [`FITTED`] vertex, the photo pixel (source pixels) whose predicted UV
/// is nearest its own, if near enough.
pub fn correspond(map: &UvMap, photo: &Photo) -> Vec<Option<[f64; 2]>> {
    let index = UvIndex::new(map, photo);
    FITTED
        .iter()
        .map(|&v| index.nearest(UV[v as usize]))
        .collect()
}

/// The Anny face vertices corresponded to FLAME ([`FLAME_CORR`], on fitted
/// FLAME triangles) and the photo pixels showing their UV: dense targets for
/// the Anny face fit. `faces`: FLAME's triangles.
pub fn anny_correspond(map: &UvMap, photo: &Photo, faces: &[[u32; 3]]) -> Dense {
    let index = UvIndex::new(map, photo);
    let mut fitted = vec![false; UV.len()];
    for &v in &FITTED {
        fitted[v as usize] = true;
    }
    FLAME_CORR
        .iter()
        .filter(|&&(_, t, _, _)| faces[t as usize].iter().all(|&v| fitted[v as usize]))
        .filter_map(|&(v, t, b, _)| {
            let f = faces[t as usize];
            let uv: [f32; 2] =
                std::array::from_fn(|a| (0..3).map(|k| b[k] * UV[f[k] as usize][a]).sum());
            index.nearest(uv).map(|q| (v, q))
        })
        .collect()
}

pub struct Refined {
    /// All of FLAME's shape coefficients.
    pub shape: Vec<f32>,
    pub cameras: Vec<Camera>,
    /// Per photo: correspondences kept, and their residual (crop pixels, RMS).
    pub inliers: Vec<usize>,
    pub rms_px: Vec<f64>,
}

/// Refine `shape0` (MICA's) so FLAME meets every photo's correspondences
/// (`corr[photo]`, from [`correspond`]; `side[photo]`: its crop side in
/// source pixels, for the pixel thresholds), the shape ridged by `lambda_shape`.
/// `refined`: the leading shape coefficients solved ([`REFINED`]).
/// `dist`: the photos' camera distance from the face (m); infinite for the
/// scaled-orthographic camera. A camera at `dist` from the fitted points'
/// centroid scales each point's offset from the centroid's image by
/// `dist / (dist + depth)`: each iteration undoes that on the observations
/// with the last camera, so the orthographic solve stays as it is.
pub fn refine(
    mica: &Mica,
    shape0: &[f32],
    corr: &[Vec<Option<[f64; 2]>>],
    side: &[f32],
    lambda_shape: f64,
    refined: usize,
    dist: f64,
) -> Refined {
    let n = corr.len();
    let dim = refined + n * EXPR_COEFFS;
    let base = mica.vertices(shape0);
    let mut z = vec![0.0f64; dim];
    // The full mesh at the current coefficients, for photo `i`.
    let mesh = |z: &[f64], i: usize| -> Vec<V3> {
        let ex = &z[refined + i * EXPR_COEFFS..refined + (i + 1) * EXPR_COEFFS];
        base.iter()
            .enumerate()
            .map(|(v, p)| {
                std::array::from_fn(|a| {
                    let o = v * 3 + a;
                    let s = &mica.shapedirs[o * SHAPE_COEFFS..][..refined];
                    let e = &mica.exprdirs[o * EXPR_COEFFS..][..EXPR_COEFFS];
                    p[a] + s
                        .iter()
                        .zip(&z[..refined])
                        .map(|(d, c)| *d as f64 * c)
                        .sum::<f64>()
                        + e.iter().zip(ex).map(|(d, c)| *d as f64 * c).sum::<f64>()
                })
            })
            .collect()
    };
    let crop_px = |i: usize| side[i] as f64 / SIZE as f64;
    let mut inl: Vec<Vec<bool>> = corr
        .iter()
        .map(|c| c.iter().map(Option::is_some).collect())
        .collect();
    let mut cams: Vec<Camera> = Vec::new();
    let mut rms = vec![0.0; n];
    for it in 0..ITERS {
        let last = std::mem::take(&mut cams);
        let mut g = vec![0.0f64; dim * dim];
        let mut hv = vec![0.0f64; dim];
        let mut rows = 0usize;
        for i in 0..n {
            let verts = mesh(&z, i);
            let normals = crate::character::vertex_normals(&verts, &mica.faces);
            // Each correspondence's perspective factor at the last camera,
            // and the observations as the orthographic camera would see them.
            let (k, obs): (Vec<f64>, Vec<Option<[f64; 2]>>) =
                match last.get(i).filter(|_| dist.is_finite()) {
                    Some(c) => {
                        let m = FITTED
                            .iter()
                            .fold([0.0; 3], |a, &v| add(a, verts[v as usize]))
                            .map(|x| x / FITTED.len() as f64);
                        let (f, q) = (c.forward(), c.project(m));
                        FITTED
                            .iter()
                            .zip(&corr[i])
                            .map(|(&v, o)| {
                                let kv = dist / (dist + dot3(f, sub(verts[v as usize], m)));
                                (kv, o.map(|o| [0, 1].map(|a| q[a] + (o[a] - q[a]) / kv)))
                            })
                            .unzip()
                    }
                    None => (vec![1.0; FITTED.len()], corr[i].clone()),
                };
            let fit_cam = |inl: &[bool]| {
                let (mut x, mut px) = (Vec::new(), Vec::new());
                for (f, c) in obs.iter().enumerate() {
                    if let (true, Some(c)) = (inl[f], c) {
                        x.push(verts[FITTED[f] as usize]);
                        px.push(*c);
                    }
                }
                camera(&x, &px, &vec![1.0; x.len()])
            };
            let mut cam = fit_cam(&inl[i]);
            let limit = if it == 0 {
                FIRST_OUTLIER_PX
            } else {
                OUTLIER_PX
            } * crop_px(i);
            for (f, c) in obs.iter().enumerate() {
                let v = FITTED[f] as usize;
                inl[i][f] = c.is_some_and(|c| {
                    let p = cam.project(verts[v]);
                    -dot3(normals[v], cam.forward()) >= FACING
                        && ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt() * k[f] < limit
                });
            }
            if inl[i].iter().filter(|&&b| b).count() < 16 {
                inl[i] = obs.iter().map(Option::is_some).collect();
            }
            cam = fit_cam(&inl[i]);
            // Rows: r . (S dz_shape + E z_expr) = (px - t) / s - r . p(z).
            let cols: Vec<usize> = (0..refined)
                .chain(refined + i * EXPR_COEFFS..refined + (i + 1) * EXPR_COEFFS)
                .collect();
            let mut row = vec![0.0f64; cols.len()];
            let (mut se, mut cnt) = (0.0, 0usize);
            for (f, c) in obs.iter().enumerate() {
                let (true, Some(c)) = (inl[i][f], c) else {
                    continue;
                };
                let v = FITTED[f] as usize;
                for (axis, r) in cam.r.iter().enumerate() {
                    for (k, out) in row.iter_mut().enumerate() {
                        *out = (0..3)
                            .map(|a| {
                                let o = v * 3 + a;
                                let d = if k < refined {
                                    mica.shapedirs[o * SHAPE_COEFFS + k]
                                } else {
                                    mica.exprdirs[o * EXPR_COEFFS + k - refined]
                                };
                                r[a] * d as f64
                            })
                            .sum();
                    }
                    let y = (c[axis] - cam.t[axis]) / cam.s - dot3(*r, verts[v]);
                    se += (y * cam.s * k[f] / crop_px(i)).powi(2);
                    // Unknowns are the coefficients' change: y is the residual
                    // at the current z, so add back row . z.
                    let y = y + cols.iter().zip(&row).map(|(&c, r)| r * z[c]).sum::<f64>();
                    for (a, &ca) in cols.iter().enumerate() {
                        hv[ca] += row[a] * y;
                        for (b, &cb) in cols.iter().enumerate().skip(a) {
                            g[ca * dim + cb] += row[a] * row[b];
                        }
                    }
                    rows += 1;
                }
                cnt += 1;
            }
            rms[i] = (se / (2 * cnt).max(1) as f64).sqrt();
            cams.push(cam);
        }
        for a in 0..dim {
            for b in 0..a {
                g[a * dim + b] = g[b * dim + a];
            }
            let lam = if a < refined {
                lambda_shape
            } else {
                LAMBDA_EXPR
            };
            g[a * dim + a] += lam * lam * rows as f64;
        }
        z = cholesky_solve(g, hv, dim);
    }
    let mut shape = shape0.to_vec();
    for (s, d) in shape.iter_mut().zip(&z[..refined]) {
        *s += *d as f32;
    }
    Refined {
        shape,
        cameras: cams,
        inliers: inl
            .iter()
            .map(|v| v.iter().filter(|&&b| b).count())
            .collect(),
        rms_px: rms,
    }
}

/// Solve the symmetric positive definite `g x = h` (`n x n`, row-major).
fn cholesky_solve(mut g: Vec<f64>, mut h: Vec<f64>, n: usize) -> Vec<f64> {
    for j in 0..n {
        let d = (g[j * n + j] - (0..j).map(|k| g[j * n + k].powi(2)).sum::<f64>())
            .max(1e-300)
            .sqrt();
        g[j * n + j] = d;
        for i in j + 1..n {
            let s: f64 = (0..j).map(|k| g[i * n + k] * g[j * n + k]).sum();
            g[i * n + j] = (g[i * n + j] - s) / d;
        }
    }
    for i in 0..n {
        let s: f64 = (0..i).map(|k| g[i * n + k] * h[k]).sum();
        h[i] = (h[i] - s) / g[i * n + i];
    }
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|k| g[k * n + i] * h[k]).sum();
        h[i] = (h[i] - s) / g[i * n + i];
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves_spd() {
        let g = vec![4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0];
        let x = [1.0, -2.0, 0.5];
        let h: Vec<f64> = (0..3)
            .map(|i| (0..3).map(|j| g[i * 3 + j] * x[j]).sum())
            .collect();
        let got = cholesky_solve(g, h, 3);
        for (a, b) in got.iter().zip(x) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
