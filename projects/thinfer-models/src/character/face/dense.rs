//! Dense face shape: move the Anny head onto a FLAME head (MICA's
//! reconstruction) through a fixed correspondence ([`FLAME_CORR`]). The
//! corresponded vertices are pulled to their FLAME surface points (FLAME
//! aligned by a similarity on the forehead and nose); a Laplacian term keeps
//! Anny's own surface detail and carries the change smoothly into the scalp,
//! ears and neck, which are anchored progressively below the chin. The rest
//! of the head (eyes, teeth, lash and hair shells) follows the nearest skin. Anny's face sliders cannot express most
//! of a real face (about 4 mm RMS left on MICA heads), so the face is a
//! displacement field, not slider values.

use super::fit::{Camera, Dense};
use super::flame_corr::FLAME_CORR;
use super::lm68::LM68;
use crate::anny::AnnyData;
use crate::anny::geom::{M3, V3, add, dot, norm, scale, special_procrustes, sub};
use crate::anny::model::Body;

/// How far below the chin the head may move (m); below, the body is fixed.
const NECK_REACH: f64 = 0.08;
/// The neck's anchor ramps up from this far below the chin, over `NECK_RAMP`.
const NECK_START: f64 = 0.01;
const NECK_RAMP: f64 = 0.04;
const NECK_ANCHOR: f64 = 20.0;
/// A faint pull back to the base everywhere (unmatched parts stay put).
const ANCHOR: f64 = 0.02;
/// Laplacian stiffness against the data term. Measured by identity
/// similarity of renders: 0.3 beats 1.0 (Anny's own face kept too much)
/// and 0.1 (the surface follows FLAME's coarser detail).
const STIFF: f64 = 0.3;
/// A non-skin vertex follows this many nearest skin vertices.
const FOLLOW_K: usize = 6;
/// Reconstructed skin within this distance (m) of a solid part's center
/// moves it.
const RIGID_REACH: f64 = 0.03;
/// Parts that move as a whole, and whether they follow the skin's change
/// of size and turn too (the teeth in a narrower mouth) or only its shift
/// (an eyeball keeps its size).
const RIGID_GROUPS: [(&str, bool); 5] = [
    ("helper-l-eye", false),
    ("helper-r-eye", false),
    ("helper-upper-teeth", true),
    ("helper-lower-teeth", true),
    ("helper-tongue", true),
];
const EYE_GROUPS: [(&str, &str); 2] = [("helper-l-eye", "LeftEye"), ("helper-r-eye", "RightEye")];

/// Per-vertex offsets (m) that put `base`'s face onto the FLAME head
/// `flame` (`faces` its triangles). Zero away from the head.
///
/// The same transfer of the mirrored head, mirrored back, averaged in
/// (`flame_mirror`: each FLAME vertex's mirror twin): the correspondence
/// is not exactly symmetric, and FLAME's symmetric mean head came over with
/// its nose 0.7 mm to one side. The person's own asymmetry is kept; only
/// the transfer's is cancelled.
pub fn deform(
    data: &AnnyData,
    base: &[V3],
    flame: &[V3],
    faces: &[[u32; 3]],
    flame_mirror: &[usize],
) -> Vec<V3> {
    let mirror = |p: V3| [-p[0], p[1], p[2]];
    let ahead = deform_once(data, base, flame, faces);
    let flipped: Vec<V3> = flame_mirror.iter().map(|&j| mirror(flame[j])).collect();
    let back = deform_once(data, base, &flipped, faces);
    let base_mirror = mirror_map(base);
    ahead
        .iter()
        .zip(&base_mirror)
        .map(|(a, &j)| scale(add(*a, mirror(back[j])), 0.5))
        .collect()
}

/// Each point's mirror twin across x = 0: the point nearest its mirror
/// image (`pts` symmetric about x = 0, as Anny's and FLAME's heads are).
pub fn mirror_map(pts: &[V3]) -> Vec<usize> {
    let n = pts.len();
    if n == 0 {
        return Vec::new();
    }
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    // Cells holding about one point each, x symmetric about 0.
    let ext: f64 = (0..3).map(|k| (hi[k] - lo[k]).max(1e-9)).product();
    let cell = (ext / n as f64).cbrt();
    let xr = lo[0].abs().max(hi[0].abs());
    let org = [-xr, lo[1], lo[2]];
    let key =
        |p: V3| -> [i64; 3] { std::array::from_fn(|k| ((p[k] - org[k]) / cell).floor() as i64) };
    let mut grid: std::collections::HashMap<[i64; 3], Vec<usize>> =
        std::collections::HashMap::new();
    for (i, p) in pts.iter().enumerate() {
        grid.entry(key(*p)).or_default().push(i);
    }
    pts.iter()
        .map(|p| {
            let q = [-p[0], p[1], p[2]];
            let c = key(q);
            let mut best = (f64::INFINITY, 0usize);
            // Rings of cells outward until one holds a point and no
            // nearer cell is left unsearched.
            for r in 0i64.. {
                for dx in -r..=r {
                    for dy in -r..=r {
                        for dz in -r..=r {
                            if dx.abs().max(dy.abs()).max(dz.abs()) != r {
                                continue;
                            }
                            if let Some(vs) = grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) {
                                for &v in vs {
                                    let d = norm(sub(pts[v], q));
                                    if d < best.0 {
                                        best = (d, v);
                                    }
                                }
                            }
                        }
                    }
                }
                if best.0 <= r as f64 * cell {
                    break;
                }
            }
            best.1
        })
        .collect()
}

fn deform_once(data: &AnnyData, base: &[V3], flame: &[V3], faces: &[[u32; 3]]) -> Vec<V3> {
    let nv = base.len();
    let at = |t: u32, b: [f32; 3]| -> V3 {
        faces[t as usize]
            .iter()
            .zip(b)
            .fold([0.0; 3], |p, (&v, w)| {
                add(p, scale(flame[v as usize], w as f64))
            })
    };
    let targets: Vec<V3> = FLAME_CORR.iter().map(|&(_, t, b, _)| at(t, b)).collect();
    // Similarity FLAME -> base on the stable points, and their mirror
    // images: both heads are symmetric about x = 0, so the placement keeps
    // the face square to the head (no turn about the vertical or forward
    // axis; the person's own asymmetry is still pulled in below). On the
    // points alone, the forehead and nose barely held the turn: the
    // transferred nose and mouth went 1.1 and 1.3 mm opposite ways against
    // the jaw, and the renders' noses sat 2-3% of the face's width aside.
    let mirror = |p: V3| [-p[0], p[1], p[2]];
    let (src, dst): (Vec<V3>, Vec<V3>) = FLAME_CORR
        .iter()
        .zip(&targets)
        .filter(|(c, _)| c.3)
        .flat_map(|(c, p)| {
            let q = base[c.0 as usize];
            [(*p, q), (mirror(*p), mirror(q))]
        })
        .unzip();
    let (s, r, t) = similarity(&src, &dst);
    let place = |p: V3| add(scale(mat_vec(&r, p), s), t);
    let r = region(data, base);
    let (free, loc, m) = (&r.free, &r.loc, r.free.len());
    let mut w = vec![0.0; m];
    let mut pull = vec![[0.0; 3]; m];
    for (c, p) in FLAME_CORR.iter().zip(&targets) {
        let i = loc[c.0 as usize];
        if i == usize::MAX {
            continue;
        }
        w[i] += 1.0;
        pull[i] = add(pull[i], sub(place(*p), base[c.0 as usize]));
    }
    let u = solve(&r.nbr, &r.anchor, &w, &pull);
    let mut out = vec![[0.0; 3]; nv];
    for (i, &v) in free.iter().enumerate() {
        out[v] = u[i];
    }
    carry(data, base, &r, &mut out);
    out
}

/// The skin that moves: the body mesh's head down to the neck (`free`, and
/// each vertex's index in it, `loc`), its neighbors on the mesh and each
/// vertex's anchor (a faint pull everywhere, strong below the chin).
struct Region {
    free: Vec<usize>,
    loc: Vec<usize>,
    nbr: Vec<Vec<usize>>,
    anchor: Vec<f64>,
    body: Vec<bool>,
    chin: f64,
}

fn region(data: &AnnyData, base: &[V3]) -> Region {
    let nv = base.len();
    // The free region: the body mesh's head down to the neck.
    let lm8 = LM68[8];
    let chin = (0..3)
        .map(|k| lm8.1[k] * base[lm8.0[k] as usize][2])
        .sum::<f64>();
    let mut body = vec![false; nv];
    for (tri, &g) in data.tris.iter().zip(&data.tri_group) {
        if g == 0 {
            tri.iter().for_each(|&v| body[v as usize] = true);
        }
    }
    let free: Vec<usize> = (0..nv)
        .filter(|&v| body[v] && base[v][2] > chin - NECK_REACH)
        .collect();
    let mut loc = vec![usize::MAX; nv];
    for (i, &v) in free.iter().enumerate() {
        loc[v] = i;
    }
    let m = free.len();
    let mut nbr: Vec<Vec<usize>> = vec![Vec::new(); m];
    for tri in &data.tris {
        for k in 0..3 {
            let (a, b) = (loc[tri[k] as usize], loc[tri[(k + 1) % 3] as usize]);
            if a != usize::MAX && b != usize::MAX {
                if !nbr[a].contains(&b) {
                    nbr[a].push(b);
                }
                if !nbr[b].contains(&a) {
                    nbr[b].push(a);
                }
            }
        }
    }
    let anchor: Vec<f64> = free
        .iter()
        .map(|&v| {
            let below = ((chin - NECK_START - base[v][2]) / NECK_RAMP).clamp(0.0, 1.0);
            ANCHOR + NECK_ANCHOR * below * below
        })
        .collect();
    Region {
        free,
        loc,
        nbr,
        anchor,
        body,
        chin,
    }
}

/// The rest of the head carried by the skin's offsets `out` (set on
/// `r.free`).
fn carry(data: &AnnyData, base: &[V3], r: &Region, out: &mut [V3]) {
    let (nv, chin, body, free) = (base.len(), r.chin, &r.body, &r.free);
    // Everything else on the head (eyes, teeth, tongue, the lash and hair
    // fitting shells) follows the skin nearest it; the solid parts move
    // rigidly, keeping their shape.
    let head: Vec<usize> = (0..nv)
        .filter(|&v| !body[v] && base[v][2] > chin - NECK_REACH)
        .collect();
    for &v in &head {
        out[v] = follow(base[v], free, base, out);
    }
    // Solid parts ride with the reconstructed skin around them (the lips
    // and chin for the teeth, the lids for the eyes), not with the inner
    // mouth or socket, which FLAME does not model.
    for (group, similar) in RIGID_GROUPS {
        let vs = group_vertices(data, group);
        if vs.is_empty() {
            continue;
        }
        let ctr = scale(
            vs.iter().fold([0.0; 3], |a, &v| add(a, base[v])),
            1.0 / vs.len() as f64,
        );
        let around: Vec<usize> = FLAME_CORR
            .iter()
            .map(|c| c.0 as usize)
            .filter(|&v| norm(sub(base[v], ctr)) < RIGID_REACH)
            .collect();
        let from = if around.is_empty() { &vs } else { &around };
        if similar && from.len() >= 3 {
            let src: Vec<V3> = from.iter().map(|&v| base[v]).collect();
            let dst: Vec<V3> = from.iter().map(|&v| add(base[v], out[v])).collect();
            let (s, r, t) = similarity(&src, &dst);
            for &v in &vs {
                out[v] = sub(add(scale(mat_vec(&r, base[v]), s), t), base[v]);
            }
        } else {
            let d = scale(
                from.iter().fold([0.0; 3], |a, &v| add(a, out[v])),
                1.0 / from.len() as f64,
            );
            for &v in &vs {
                out[v] = d;
            }
        }
    }
}

/// Per-vertex refinement of the shaped face against the photos' dense
/// correspondences (`dense[photo]`: vertex and pixel), where FLAME's shape
/// space cannot follow them: per free skin vertex, the offset that brings
/// it onto its pixels in every photo at that photo's camera and expression
/// (`posed[photo]`, `cameras[photo]`), smoothed by the same bending energy
/// as [`deform`] at `stiff`, keeping the correspondences `trust` keeps.
/// Offsets per vertex, the rest of the head carried along.
pub fn refine(
    data: &AnnyData,
    base: &[V3],
    posed: &[Vec<V3>],
    cameras: &[Camera],
    dense: &[Dense],
    stiff: f64,
    trust: Trust,
) -> Vec<V3> {
    let r = region(data, base);
    let m = r.free.len();
    let mut h = vec![[0.0f64; 9]; m];
    let mut g = vec![[0.0f64; 3]; m];
    for (((verts, cam), d), keep) in posed
        .iter()
        .zip(cameras)
        .zip(dense)
        .zip(inliers(posed, cameras, dense, trust))
    {
        for (&(v, px), ok) in d.iter().zip(keep) {
            let i = r.loc[v as usize];
            if i == usize::MAX || !ok {
                continue;
            }
            for (a, rr) in cam.r.iter().enumerate() {
                let b = (px[a] - cam.t[a]) / cam.s - dot(*rr, verts[v as usize]);
                for p in 0..3 {
                    g[i][p] += rr[p] * b;
                    for q in 0..3 {
                        h[i][p * 3 + q] += rr[p] * rr[q];
                    }
                }
            }
        }
    }
    let lap = |x: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; 3 * m];
        for i in 0..m {
            for a in 0..3 {
                out[i * 3 + a] = r.nbr[i].len() as f64 * x[i * 3 + a]
                    - r.nbr[i].iter().map(|&j| x[j * 3 + a]).sum::<f64>();
            }
        }
        out
    };
    let apply = |x: &[f64]| -> Vec<f64> {
        let ll = lap(&lap(x));
        let mut out = vec![0.0; 3 * m];
        for i in 0..m {
            for p in 0..3 {
                let hx: f64 = (0..3).map(|q| h[i][p * 3 + q] * x[i * 3 + q]).sum();
                out[i * 3 + p] = hx + r.anchor[i] * x[i * 3 + p] + stiff * ll[i * 3 + p];
            }
        }
        out
    };
    let diag: Vec<f64> = (0..3 * m)
        .map(|k| {
            let (i, p) = (k / 3, k % 3);
            let deg = r.nbr[i].len() as f64;
            h[i][p * 4] + r.anchor[i] + stiff * (deg * deg + deg)
        })
        .collect();
    let rhs: Vec<f64> = g.iter().flatten().copied().collect();
    let x = conjugate_gradient(&apply, &diag, &rhs);
    let mut out = vec![[0.0; 3]; base.len()];
    for (i, &v) in r.free.iter().enumerate() {
        out[v] = [x[i * 3], x[i * 3 + 1], x[i * 3 + 2]];
    }
    carry(data, base, &r, &mut out);
    out
}

/// Which correspondences a refinement keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Trust {
    /// Matched features, some wrong: those missing their vertex by more
    /// than three times the median miss are dropped.
    Inliers,
    /// Measured outlines: every one is kept (the largest misses are the
    /// shape that most needs moving: a jaw outline's 3x-median cut dropped
    /// the narrow chin, and the fit stalled with it unchanged).
    All,
}

/// Per photo, which correspondences `trust` keeps.
fn inliers(posed: &[Vec<V3>], cameras: &[Camera], dense: &[Dense], trust: Trust) -> Vec<Vec<bool>> {
    posed
        .iter()
        .zip(cameras)
        .zip(dense)
        .map(|((verts, cam), d)| {
            if trust == Trust::All {
                return vec![true; d.len()];
            }
            let miss: Vec<f64> = d
                .iter()
                .map(|&(v, px)| {
                    let q = cam.project(verts[v as usize]);
                    (q[0] - px[0]).hypot(q[1] - px[1])
                })
                .collect();
            let mut sorted = miss.clone();
            sorted.sort_by(f64::total_cmp);
            let med = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
            miss.iter().map(|&e| e <= 3.0 * med).collect()
        })
        .collect()
}

/// Per photo, the kept correspondences' miss (pixels, RMS) with the
/// vertices moved by `offsets` (kept as at no offset).
pub fn residual_px(
    posed: &[Vec<V3>],
    cameras: &[Camera],
    dense: &[Dense],
    offsets: &[V3],
    trust: Trust,
) -> Vec<f64> {
    posed
        .iter()
        .zip(cameras)
        .zip(dense)
        .zip(inliers(posed, cameras, dense, trust))
        .map(|(((verts, cam), d), keep)| {
            let (mut se, mut n) = (0.0, 0usize);
            for (&(v, px), ok) in d.iter().zip(keep) {
                if ok {
                    let q = cam.project(add(verts[v as usize], offsets[v as usize]));
                    se += (q[0] - px[0]).powi(2) + (q[1] - px[1]).powi(2);
                    n += 1;
                }
            }
            (se / n.max(1) as f64).sqrt()
        })
        .collect()
}

/// Laplacian-regularized pull: per free vertex, the offset minimizing
/// `w |x - pull / w|^2 + anchor |x|^2 + STIFF |L^2 x|` (per axis).
fn solve(nbr: &[Vec<usize>], anchor: &[f64], w: &[f64], pull: &[V3]) -> Vec<V3> {
    let m = nbr.len();
    let lap = |x: &[f64]| -> Vec<f64> {
        (0..m)
            .map(|i| nbr[i].len() as f64 * x[i] - nbr[i].iter().map(|&j| x[j]).sum::<f64>())
            .collect()
    };
    let apply = |x: &[f64]| -> Vec<f64> {
        let ll = lap(&lap(x));
        (0..m)
            .map(|i| (w[i] + anchor[i]) * x[i] + STIFF * ll[i])
            .collect()
    };
    let diag: Vec<f64> = (0..m)
        .map(|i| {
            let d = nbr[i].len() as f64;
            w[i] + anchor[i] + STIFF * (d * d + d)
        })
        .collect();
    let mut out = vec![[0.0; 3]; m];
    for a in 0..3 {
        let rhs: Vec<f64> = pull.iter().map(|p| p[a]).collect();
        let u = conjugate_gradient(&apply, &diag, &rhs);
        for (o, x) in out.iter_mut().zip(u) {
            o[a] = x;
        }
    }
    out
}

/// Face regions by 68-landmark ranges, for [`miss_by_region`].
pub const REGIONS: [(&str, std::ops::Range<usize>); 5] = [
    ("jaw", 0..17),
    ("brows", 17..27),
    ("nose", 27..36),
    ("eyes", 36..48),
    ("mouth", 48..68),
];

/// How far (mm RMS, per [`REGIONS`] entry) the face `verts` misses the FLAME
/// head `flame` at the corresponded points, FLAME placed by the best
/// similarity over all of them; each point counts in the region of its
/// nearest landmark. Diagnosis: what a stage of the fit keeps of the shape.
pub fn miss_by_region(verts: &[V3], flame: &[V3], faces: &[[u32; 3]]) -> [f64; 5] {
    let at = |t: u32, b: [f32; 3]| -> V3 {
        faces[t as usize]
            .iter()
            .zip(b)
            .fold([0.0; 3], |p, (&v, w)| {
                add(p, scale(flame[v as usize], w as f64))
            })
    };
    let (src, dst): (Vec<V3>, Vec<V3>) = FLAME_CORR
        .iter()
        .map(|&(v, t, b, _)| (at(t, b), verts[v as usize]))
        .unzip();
    let (s, r, t) = similarity(&src, &dst);
    let lms: Vec<V3> = LM68
        .iter()
        .map(|(tv, b)| (0..3).fold([0.0; 3], |p, k| add(p, scale(verts[tv[k] as usize], b[k]))))
        .collect();
    let (mut se, mut n) = ([0.0; 5], [0usize; 5]);
    for (p, q) in src.iter().zip(&dst) {
        let l = (0..68)
            .min_by(|&a, &b| norm(sub(lms[a], *q)).total_cmp(&norm(sub(lms[b], *q))))
            .unwrap_or(0);
        let g = REGIONS
            .iter()
            .position(|(_, r)| r.contains(&l))
            .unwrap_or(0);
        se[g] += norm(sub(add(scale(mat_vec(&r, *p), s), t), *q)).powi(2);
        n[g] += 1;
    }
    std::array::from_fn(|g| (se[g] / n[g].max(1) as f64).sqrt() * 1000.0)
}

/// Add `offsets` (per vertex) to `body`, moving the eye bones with their
/// eyeballs.
pub fn apply(data: &AnnyData, body: &mut Body, offsets: &[(u32, V3)]) {
    for &(v, d) in offsets {
        let p = &mut body.vertices[v as usize];
        *p = add(*p, d);
    }
    let dense: std::collections::HashMap<u32, V3> = offsets.iter().copied().collect();
    for (group, bone) in EYE_GROUPS {
        let eye = group_vertices(data, group);
        let Some(b) = data.bone_labels.iter().position(|l| l == bone) else {
            continue;
        };
        if eye.is_empty() {
            continue;
        }
        let d = scale(
            eye.iter().fold([0.0; 3], |a, &v| {
                add(a, dense.get(&(v as u32)).copied().unwrap_or([0.0; 3]))
            }),
            1.0 / eye.len() as f64,
        );
        body.heads[b] = add(body.heads[b], d);
        body.rest[b].t = add(body.rest[b].t, d);
    }
}

/// Inverse-distance blend of the offsets of the `FOLLOW_K` skin vertices
/// (`skin`) nearest `p`.
fn follow(p: V3, skin: &[usize], base: &[V3], out: &[V3]) -> V3 {
    let mut near: Vec<(f64, usize)> = Vec::with_capacity(FOLLOW_K + 1);
    for &s in skin {
        let d = norm(sub(base[s], p));
        if near.len() < FOLLOW_K || d < near[near.len() - 1].0 {
            let at = near.partition_point(|n| n.0 < d);
            near.insert(at, (d, s));
            near.truncate(FOLLOW_K);
        }
    }
    let (mut acc, mut ws) = ([0.0; 3], 0.0);
    for (d, s) in near {
        let w = 1.0 / (d + 1e-4);
        acc = add(acc, scale(out[s], w));
        ws += w;
    }
    if ws > 0.0 {
        scale(acc, 1.0 / ws)
    } else {
        [0.0; 3]
    }
}

/// Each eyeball's vertices.
pub fn eye_vertices(data: &AnnyData) -> Vec<Vec<usize>> {
    EYE_GROUPS
        .iter()
        .map(|(g, _)| group_vertices(data, g))
        .filter(|v| !v.is_empty())
        .collect()
}

fn group_vertices(data: &AnnyData, group: &str) -> Vec<usize> {
    let mut vs: Vec<usize> = data
        .base
        .group(group)
        .map(|g| g.faces.iter().flatten().map(|&v| v as usize).collect())
        .unwrap_or_default();
    vs.sort_unstable();
    vs.dedup();
    vs
}

/// Jacobi-preconditioned conjugate gradient for the SPD operator `apply`.
fn conjugate_gradient(apply: &dyn Fn(&[f64]) -> Vec<f64>, diag: &[f64], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let bn = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    if bn == 0.0 {
        return x;
    }
    let mut z: Vec<f64> = r.iter().zip(diag).map(|(r, d)| r / d).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    for _ in 0..4 * n {
        let ap = apply(&p);
        let alpha = rz / p.iter().zip(&ap).map(|(a, b)| a * b).sum::<f64>();
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if r.iter().map(|v| v * v).sum::<f64>().sqrt() < 1e-9 * bn {
            break;
        }
        z = r.iter().zip(diag).map(|(r, d)| r / d).collect();
        let rz2: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz2 / rz;
        rz = rz2;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    x
}

fn mat_vec(m: &M3, v: V3) -> V3 {
    std::array::from_fn(|i| dot(m[i], v))
}

/// Umeyama: `s`, `R`, `t` minimizing `|s R src + t - dst|^2`.
fn similarity(src: &[V3], dst: &[V3]) -> (f64, M3, V3) {
    let n = src.len().max(1) as f64;
    let mean = |p: &[V3]| scale(p.iter().fold([0.0; 3], |a, &q| add(a, q)), 1.0 / n);
    let (ms, md) = (mean(src), mean(dst));
    let mut cov = [[0.0; 3]; 3];
    let mut var = 0.0;
    for (a, b) in src.iter().zip(dst) {
        let (a, b) = (sub(*a, ms), sub(*b, md));
        var += dot(a, a);
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += b[i] * a[j];
            }
        }
    }
    let r = special_procrustes(&cov);
    let tr: f64 = (0..3)
        .map(|i| (0..3).map(|j| r[i][j] * cov[i][j]).sum::<f64>())
        .sum();
    let s = if var > 0.0 { tr / var } else { 1.0 };
    let t = sub(md, scale(mat_vec(&r, ms), s));
    (s, r, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_recovers_transform() {
        let src: Vec<V3> = (0..20)
            .map(|i| {
                let f = i as f64;
                [f.sin(), (1.7 * f).cos(), 0.3 * f - 2.0]
            })
            .collect();
        let (c, s) = (0.6f64.cos(), 0.6f64.sin());
        let r = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let dst: Vec<V3> = src
            .iter()
            .map(|&p| add(scale(mat_vec(&r, p), 1.3), [0.1, -0.2, 0.5]))
            .collect();
        let (s2, r2, t2) = similarity(&src, &dst);
        assert!((s2 - 1.3).abs() < 1e-9);
        for i in 0..3 {
            for j in 0..3 {
                assert!((r2[i][j] - r[i][j]).abs() < 1e-9);
            }
        }
        assert!(norm(sub(t2, [0.1, -0.2, 0.5])) < 1e-9);
    }

    #[test]
    fn cg_solves_spd_system() {
        // Tridiagonal SPD: 2 on the diagonal, -1 off.
        let n = 50;
        let apply = |x: &[f64]| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    2.0 * x[i]
                        - if i > 0 { x[i - 1] } else { 0.0 }
                        - if i + 1 < n { x[i + 1] } else { 0.0 }
                })
                .collect()
        };
        let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin()).collect();
        let x = conjugate_gradient(&apply, &vec![2.0; n], &b);
        let ax = apply(&x);
        for (a, b) in ax.iter().zip(&b) {
            assert!((a - b).abs() < 1e-7);
        }
    }
}
