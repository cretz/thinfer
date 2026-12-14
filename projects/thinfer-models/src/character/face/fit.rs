//! Fit Anny to face landmarks: a shared identity (the face local changes,
//! incr and decr each a coefficient in `[0, 1]`) and per-photo expressions
//! (ARKit facial actions in `[0, 1]`, eye gaze excluded) under per-photo
//! scaled-orthographic cameras. Alternates closed-form cameras with a
//! box-constrained ridge least squares on the coefficients (both linear in
//! the blendshapes), in metres so the ridge weights are scale free.

use super::lm68::LM68;
use crate::anny::geom::{M3, V3, special_procrustes};
use crate::anny::{AnnyData, FACIAL_ACTIONS};

/// Local-change label prefixes that shape the face.
pub const FACE_PREFIXES: [&str; 10] = [
    "l-cheek", "r-cheek", "chin", "eyebrows", "l-eye", "r-eye", "forehead", "head-", "mouth",
    "nose",
];
/// Identity prior (per unit slider, in metres of landmark residual): the
/// landmarks alone shape the face.
pub const LAMBDA_ID: f64 = 2e-3;
/// With a reconstructed face shape the sliders only fine-tune it. Measured
/// by identity similarity of renders (ArcFace, nine subjects, with landmark
/// marching), frontal and from a held-out photo's view: 7.5e-3 0.333/0.289,
/// 1.5e-2 0.369/0.307, 3e-2 0.385/0.323, 6e-2 0.375 frontal. Weaker lets the
/// landmarks pull the face off the reconstruction.
pub const LAMBDA_ID_SHAPED: f64 = 3e-2;
/// A full facial action costs about a centimetre of landmark residual: a
/// real smile (many landmarks moving millimetres) still pays for itself,
/// while contradictory actions explaining identity (brows down and up at
/// once, squints on a neutral face) do not. Weaker priors let expressions
/// absorb the face's shape, and the photos then project through distorted
/// meshes.
const LAMBDA_EXPR: f64 = 1e-2;
/// Jaw-contour landmarks, marched onto each view's silhouette, are still
/// rougher correspondences than the features: measured on the nine-subject
/// identity score, 0.5 beats 1.0 (0.367 vs 0.343).
const CONTOUR_WEIGHT: f64 = 0.5;
const ITERS: usize = 12;
/// A gap of the face at rest, measured on the front photo (see `Fit::rest`):
/// its upper and lower landmarks (iBUG 68) and the actions that close it.
struct RestGap {
    /// Paired points on the upper and lower edge, each a weighted mix of
    /// landmarks.
    upper: &'static [&'static [(usize, f64)]],
    lower: &'static [&'static [(usize, f64)]],
    actions: &'static [&'static str],
}

/// A point as a weighted mix of landmarks (`at` gives each landmark).
fn mixed<const D: usize>(w: &[(usize, f64)], at: &dyn Fn(usize) -> [f64; D]) -> [f64; D] {
    let mut p = [0.0; D];
    for &(l, k) in w {
        for (pi, v) in p.iter_mut().zip(at(l)) {
            *pi += k * v;
        }
    }
    p
}
/// The lips only. Lids: renders' eye apertures already match the photos'
/// without a rest (2d106 eye contours, 18 subjects, median 1.03), and
/// solving blinks from the iBUG lid landmarks closed them to 0.90. Brows:
/// the fit leaves the model's brow landmarks ~4 mm under the detector's,
/// an offset of the landmarks' placement that a brow action would turn into
/// a raise (renders' brows over the eyes 1.07 of the photos' without one,
/// 1.21 with).
/// Toward each corner too (between the corner and its next inner-lip
/// points): the inner pairs alone closed the middle and left a dark wedge
/// open at each corner, which `mouthPress` (the lips pressed at a corner)
/// closes.
const REST_GAPS: [RestGap; 1] = [RestGap {
    upper: &[
        &[(61, 1.0)],
        &[(62, 1.0)],
        &[(63, 1.0)],
        &[(60, 0.6), (61, 0.4)],
        &[(64, 0.6), (63, 0.4)],
    ],
    lower: &[
        &[(67, 1.0)],
        &[(66, 1.0)],
        &[(65, 1.0)],
        &[(60, 0.6), (67, 0.4)],
        &[(64, 0.6), (65, 0.4)],
    ],
    actions: &["mouthClose", "mouthPress"],
}];
/// A photo's inner-lip gap (m) under this reads as closed lips: the
/// detector's inner-lip points sit on each lip's inner edge, a couple of
/// millimeters apart on a closed mouth (sD: 2.2 mm).
const CLOSED_GAP: f64 = 0.004;
/// How far past touching closed lips are drawn together (m).
const LIP_SEAL: f64 = 0.0015;
/// Dense correspondences' total weight against the 68 landmarks'.
const DENSE_SHARE: f64 = 2.0;
/// Dense correspondences missing their vertex by more than this (m, at the
/// fitted camera) are outliers; looser while the first camera is a guess.
const DENSE_OUTLIER: f64 = 0.006;
const FIRST_DENSE_OUTLIER: f64 = 0.015;
/// A dense point counts when its normal faces the camera at least this much.
const DENSE_FACING: f64 = 0.2;

/// One photo's dense correspondences: Anny vertices and the pixels showing them.
pub type Dense = Vec<(u32, [f64; 2])>;

/// Scaled orthographic camera: pixel = `s * R * p + t` (`R`: two rows of a rotation).
#[derive(Clone, Debug)]
pub struct Camera {
    pub s: f64,
    pub r: [V3; 2],
    pub t: [f64; 2],
}

impl Camera {
    pub fn project(&self, p: V3) -> [f64; 2] {
        let d = |r: &V3| r[0] * p[0] + r[1] * p[1] + r[2] * p[2];
        [
            self.s * d(&self.r[0]) + self.t[0],
            self.s * d(&self.r[1]) + self.t[1],
        ]
    }

    /// The viewing direction (into the scene).
    pub fn forward(&self) -> V3 {
        crate::anny::geom::cross(self.r[0], self.r[1])
    }
}

/// `min |A w - b|^2` over `0 <= w <= 1` (projected gradient; a handful of
/// unknowns).
fn bounded_lsq(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let k = a.first().map_or(0, Vec::len);
    // Step under 1 / the largest eigenvalue of A^T A (its trace bounds it).
    let trace: f64 = a.iter().flatten().map(|v| v * v).sum();
    if k == 0 || trace <= 0.0 {
        return vec![0.0; k];
    }
    let step = 1.0 / trace;
    let mut w = vec![0.0; k];
    for _ in 0..5000 {
        let r: Vec<f64> = a
            .iter()
            .zip(b)
            .map(|(row, bi)| row.iter().zip(&w).map(|(x, y)| x * y).sum::<f64>() - bi)
            .collect();
        for j in 0..k {
            let g: f64 = a.iter().zip(&r).map(|(row, ri)| row[j] * ri).sum();
            w[j] = (w[j] - step * g).clamp(0.0, 1.0);
        }
    }
    w
}

pub struct Fit {
    /// Signed local changes (`-1..1`) by label.
    pub identity: Vec<(String, f64)>,
    /// Per photo, every facial action's weight ([`FACIAL_ACTIONS`] order).
    pub expressions: Vec<[f64; 52]>,
    pub cameras: Vec<Camera>,
    /// Landmark residual (mm, RMS).
    pub rms_mm: f64,
    /// Actions' weights at rest (lids, lips), measured on the most frontal
    /// photo.
    pub rest: [f64; 52],
    /// Per photo, its weight in the fit (its own landmark noise against the
    /// best photo's, 1 / sigma^2 relative): how far its pixels are trusted.
    pub photo_weights: Vec<f64>,
    /// The drawn views' ring, when they were fitted as one.
    pub ring: Option<Ring>,
}

/// Landmark positions of a per-vertex field (positions or a blendshape).
fn landmarks(field: impl Fn(usize) -> V3) -> [V3; 68] {
    LM68.map(|(t, b)| {
        let mut p = [0.0; 3];
        for k in 0..3 {
            let v = field(t[k] as usize);
            for (pi, vi) in p.iter_mut().zip(v) {
                *pi += b[k] * vi;
            }
        }
        p
    })
}

fn blendshape(data: &AnnyData, c: usize) -> impl Fn(usize) -> V3 + '_ {
    let nv = data.vertex_count();
    move |v| {
        let o = (c * nv + v) * 3;
        [0, 1, 2].map(|k| data.blendshapes[o + k] as f64)
    }
}

/// Blendshape indices of the face local changes (label, incr, decr).
pub fn identity_columns(data: &AnnyData) -> Vec<(String, usize, usize)> {
    let base = data.phenotype_blendshapes() + FACIAL_ACTIONS.len();
    data.local_change_labels
        .iter()
        .enumerate()
        .filter(|(_, l)| FACE_PREFIXES.iter().any(|p| l.starts_with(p)))
        .map(|(i, l)| (l.clone(), base + 2 * i, base + 2 * i + 1))
        .collect()
}

/// Facial actions fitted per photo (gaze moves the eyeballs, not the face).
fn expression_columns() -> Vec<usize> {
    (0..FACIAL_ACTIONS.len())
        .filter(|&j| !FACIAL_ACTIONS[j].starts_with("eyeLook"))
        .collect()
}

/// Fit `base` (the shaped rest vertices, without face local changes) to
/// each photo's 68 landmarks (pixels) and its dense correspondences, if any
/// (`dense[photo]`; empty: landmarks alone). `ring[photo]`: the yaw (degrees)
/// of a view drawn in one orthographic ring with the others so marked (see
/// [`fit_ring`]); `None` for a photo.
pub fn fit(
    data: &AnnyData,
    base: &[V3],
    photos: &[[[f64; 2]; 68]],
    dense: &[Dense],
    ring: &[Option<f64>],
    lambda_id: f64,
) -> Fit {
    let ids = identity_columns(data);
    let id_cols: Vec<usize> = ids.iter().flat_map(|(_, a, b)| [*a, *b]).collect();
    let ex_idx = expression_columns();
    let fa0 = data.phenotype_blendshapes();
    let l0 = landmarks(|v| base[v]);
    let bid: Vec<[V3; 68]> = id_cols
        .iter()
        .map(|&c| landmarks(blendshape(data, c)))
        .collect();
    let bex: Vec<[V3; 68]> = ex_idx
        .iter()
        .map(|&j| landmarks(blendshape(data, fa0 + j)))
        .collect();
    let (n, j, k) = (photos.len(), bid.len(), bex.len());
    let dim = j + n * k;
    let w: [f64; 68] = std::array::from_fn(|l| if l < 17 { CONTOUR_WEIGHT } else { 1.0 });
    let mut z = vec![0.0; dim];
    let mut cams = Vec::new();
    let mut rms = 0.0;
    // Per photo, its model points: the 68 landmarks, the jaw's contour
    // marched onto that view's silhouette.
    let fixed = Model { l0, bid, bex };
    let mut models: Vec<Model> = vec![fixed.clone(); n];
    let lines = march_lines(data, base, &fixed.l0);
    let normals = crate::character::vertex_normals(base, &data.tris);
    let shape_of = |models: &[Model], z: &[f64], i: usize| -> [V3; 68] {
        let m = &models[i];
        let mut x = m.l0;
        for (c, b) in z[..j].iter().zip(&m.bid) {
            if *c != 0.0 {
                add_scaled(&mut x, b, *c);
            }
        }
        for (c, b) in z[j + i * k..j + (i + 1) * k].iter().zip(&m.bex) {
            if *c != 0.0 {
                add_scaled(&mut x, b, *c);
            }
        }
        x
    };
    // A vertex at the current coefficients, for photo `i`.
    let vert_at = |z: &[f64], i: usize, v: usize| -> V3 {
        let mut p = base[v];
        for (c, &col) in id_cols.iter().enumerate() {
            if z[c] != 0.0 {
                p = crate::anny::geom::add(
                    p,
                    crate::anny::geom::scale(blendshape(data, col)(v), z[c]),
                );
            }
        }
        for (c, &e) in ex_idx.iter().enumerate() {
            let zc = z[j + i * k + c];
            if zc != 0.0 {
                p = crate::anny::geom::add(
                    p,
                    crate::anny::geom::scale(blendshape(data, fa0 + e)(v), zc),
                );
            }
        }
        p
    };
    let mut inliers: Vec<Vec<(usize, [f64; 2])>> = vec![Vec::new(); n];
    // Each photo's weight in the shape: its landmarks' own noise measured
    // against the last solve (1 / sigma^2, the best photo 1). A view whose
    // landmarks disagree with the others (a generated or blurred one) counts
    // for less, by its own residual.
    let mut pw = vec![1.0f64; n];
    let mut ring_frame = None;
    for it in 0..ITERS {
        let sets: Vec<Points> = (0..n)
            .map(|i| {
                let mut x = shape_of(&models, &z, i).to_vec();
                let mut px = photos[i].to_vec();
                let mut wt = w.to_vec();
                let wd = DENSE_SHARE * 68.0 / inliers[i].len().max(1) as f64;
                for &(v, q) in &inliers[i] {
                    x.push(vert_at(&z, i, v));
                    px.push(q);
                    wt.push(wd);
                }
                Points { x, px, w: wt }
            })
            .collect();
        cams = sets.iter().map(|p| camera(&p.x, &p.px, &p.w)).collect();
        // Views of one ring share their camera's frame: placed together.
        let members: Vec<usize> = (0..n)
            .filter(|&i| ring.get(i).is_some_and(|y| y.is_some()))
            .collect();
        if members.len() >= 2 {
            let scaled: Vec<Vec<f64>> = members
                .iter()
                .map(|&i| sets[i].w.iter().map(|v| v * pw[i]).collect())
                .collect();
            let views: Vec<RingView> = members
                .iter()
                .zip(&scaled)
                .map(|(&i, wt)| RingView {
                    yaw: ring[i].unwrap_or(0.0).to_radians(),
                    x: &sets[i].x,
                    px: &sets[i].px,
                    w: wt,
                })
                .collect();
            let r = fit_ring(&views);
            for &i in &members {
                cams[i] = r.camera(ring[i].unwrap_or(0.0));
            }
            ring_frame = Some(r);
        }
        let limit = if it == 0 {
            FIRST_DENSE_OUTLIER
        } else {
            DENSE_OUTLIER
        };
        for (i, cam) in cams.iter().enumerate() {
            let fwd = cam.forward();
            inliers[i] = dense
                .get(i)
                .into_iter()
                .flatten()
                .map(|&(v, q)| (v as usize, q))
                .filter(|&(v, q)| {
                    let p = cam.project(vert_at(&z, i, v));
                    -dot3(normals[v], fwd) >= DENSE_FACING
                        && ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() / cam.s < limit
                })
                .collect();
        }
        for (m, cam) in models.iter_mut().zip(&cams) {
            let fwd = cam.forward();
            for (l, line) in &lines {
                // The silhouette is the first point, front to back, that turns
                // from the camera while facing out to its side: a hollow in
                // front of the outline (the mouth corner's) turns away facing
                // in, and the ear stands out behind the cheek's rim. A line
                // the camera sees all of (a turned view's near side) keeps the
                // landmark.
                let out = (cam.r[0][0] * fixed.l0[*l][0]).signum();
                let rim = line.iter().find(|&&v| {
                    -dot3(normals[v], fwd) <= 0.0 && out * dot3(cam.r[0], normals[v]) > 0.0
                });
                match rim {
                    Some(&v) => {
                        m.l0[*l] = base[v];
                        for (a, &c) in m.bid.iter_mut().zip(&id_cols) {
                            a[*l] = blendshape(data, c)(v);
                        }
                        for (a, &e) in m.bex.iter_mut().zip(&ex_idx) {
                            a[*l] = blendshape(data, fa0 + e)(v);
                        }
                    }
                    None => m.set(*l, &fixed),
                }
            }
        }
        // Normal equations of the stacked rows: [R B_id | R B_ex(i)] z = (x - t)/s - R l0.
        let mut g = vec![0.0; dim * dim];
        let mut h = vec![0.0; dim];
        for (i, cam) in cams.iter().enumerate() {
            let cols: Vec<usize> = (0..j).chain(j + i * k..j + (i + 1) * k).collect();
            let m = &models[i];
            for l in 0..68 {
                for (axis, &r) in cam.r.iter().enumerate() {
                    let dot = |p: &V3| r[0] * p[0] + r[1] * p[1] + r[2] * p[2];
                    let row: Vec<f64> = (0..j)
                        .map(|c| dot(&m.bid[c][l]))
                        .chain((0..k).map(|c| dot(&m.bex[c][l])))
                        .collect();
                    let y = (photos[i][l][axis] - cam.t[axis]) / cam.s - dot(&m.l0[l]);
                    accumulate(&mut g, &mut h, dim, &cols, &row, y, w[l] * pw[i]);
                }
            }
            // Dense correspondences: rows like the landmarks', at vertices.
            let wd = DENSE_SHARE * 68.0 / inliers[i].len().max(1) as f64;
            for &(v, q) in &inliers[i] {
                for (axis, &r) in cam.r.iter().enumerate() {
                    let dot = |p: &V3| r[0] * p[0] + r[1] * p[1] + r[2] * p[2];
                    let row: Vec<f64> = id_cols
                        .iter()
                        .map(|&c| dot(&blendshape(data, c)(v)))
                        .chain(ex_idx.iter().map(|&e| dot(&blendshape(data, fa0 + e)(v))))
                        .collect();
                    let y = (q[axis] - cam.t[axis]) / cam.s - dot(&base[v]);
                    accumulate(&mut g, &mut h, dim, &cols, &row, y, wd * pw[i]);
                }
            }
        }
        let lid = lambda_id * (n as f64).sqrt();
        let lam = |c: usize| if c < j { lid } else { LAMBDA_EXPR };
        for c in 0..dim {
            g[c * dim + c] += lam(c) * lam(c);
        }
        box_ridge(&g, &h, &mut z);
        // Weighted landmark residual (m) at the solved coefficients, overall
        // and per photo (its next weight).
        let (mut se, mut ws) = (0.0, 0.0);
        let mut sigma = vec![0.0f64; n];
        for (i, cam) in cams.iter().enumerate() {
            let x = shape_of(&models, &z, i);
            let (mut sei, mut wsi) = (0.0, 0.0);
            for l in 0..68 {
                let p = cam.project(x[l]);
                let e = w[l]
                    * ((p[0] - photos[i][l][0]).powi(2) + (p[1] - photos[i][l][1]).powi(2))
                    / (cam.s * cam.s);
                sei += e;
                wsi += 2.0 * w[l];
            }
            se += sei;
            ws += wsi;
            sigma[i] = (sei / wsi.max(1e-12)).sqrt();
        }
        rms = (se / ws.max(1e-12)).sqrt() * 1000.0;
        let best = sigma
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .max(1e-9);
        pw = sigma.iter().map(|s| (best / s.max(1e-9)).powi(2)).collect();
    }
    for (i, d) in inliers.iter().enumerate() {
        tracing::info!(
            target: "thinfer::diag",
            photo = i, dense = d.len(), weight = format!("{:.3}", pw[i]),
            "face fit dense points"
        );
    }
    // Diagnosis: where the neutral face (identity, no expression) misses each
    // photo's landmarks, mean (x, y) in mm per region (image y down).
    for (i, cam) in cams.iter().enumerate() {
        let mut zn = z.clone();
        zn[j..].iter_mut().for_each(|c| *c = 0.0);
        let (xn, xf) = (shape_of(&models, &zn, i), shape_of(&models, &z, i));
        let off = |x: &[V3; 68], r: std::ops::Range<usize>| -> [f64; 2] {
            let n = r.len() as f64;
            r.fold([0.0; 2], |a, l| {
                let p = cam.project(x[l]);
                [
                    a[0] + (p[0] - photos[i][l][0]) / cam.s / n * 1000.0,
                    a[1] + (p[1] - photos[i][l][1]) / cam.s / n * 1000.0,
                ]
            })
        };
        let f = |v: [f64; 2]| format!("({:.1},{:.1})", v[0], v[1]);
        // The camera's view direction (Anny: the face looks along -Y, Z up):
        // yaw about Z, pitch above the horizontal (positive: looking down).
        let fw = cam.forward();
        let yaw = fw[0].atan2(fw[1]).to_degrees();
        let pitch = (-fw[2]).asin().to_degrees();
        tracing::info!(
            target: "thinfer::diag",
            photo = i,
            yaw = format!("{yaw:.1}"),
            pitch = format!("{pitch:.1}"),
            neutral_mouth = %f(off(&xn, 48..68)),
            fitted_mouth = %f(off(&xf, 48..68)),
            neutral_nose = %f(off(&xn, 31..36)),
            neutral_brows = %f(off(&xn, 17..27)),
            neutral_chin = %f(off(&xn, 6..11)),
            "face fit residual mm"
        );
        // The outline's width at three heights (contour pairs, cheek to jaw):
        // the neutral model's against the photo's, in mm.
        let width = |l: usize, r: usize, p: &dyn Fn(usize) -> [f64; 2]| {
            (p(r)[0] - p(l)[0]).abs() / cam.s * 1000.0
        };
        let widths: Vec<String> = [(1, 15), (3, 13), (5, 11)]
            .iter()
            .map(|&(l, r)| {
                format!(
                    "{:.0}/{:.0}",
                    width(l, r, &|k| cam.project(xn[k])),
                    width(l, r, &|k| photos[i][k])
                )
            })
            .collect();
        tracing::info!(target: "thinfer::diag", photo = i, model_photo_mm = ?widths, "face fit outline width");
    }
    // The face at rest, measured: on the identity face (no expression) in
    // the most frontal photo, each gap (upper landmarks to lower, along the
    // camera's vertical) is linear in an action's weight, so the weight
    // reproducing the photo's gap is solved directly. The regularized fit
    // above shrinks such small actions toward none, leaving the lips parted
    // (renders' mouth height over width 1.15 of the photos').
    let mut rest = [0.0f64; 52];
    if let Some(front) =
        (0..cams.len()).max_by(|&a, &b| cams[a].forward()[1].total_cmp(&cams[b].forward()[1]))
    {
        let cam = &cams[front];
        let mut zn = z.clone();
        zn[j..].iter_mut().for_each(|c| *c = 0.0);
        let x = shape_of(&models, &zn, front);
        let m = &models[front];
        for g in &REST_GAPS {
            // The actions that move these gaps, each its change per unit
            // weight at every pair (center and toward each corner: a mean gap
            // closed at the center can leave the corners open).
            let acts: Vec<(usize, usize)> = ex_idx
                .iter()
                .enumerate()
                .filter(|&(_, &jj)| g.actions.iter().any(|p| FACIAL_ACTIONS[jj].starts_with(p)))
                .map(|(c, &jj)| (c, jj))
                .collect();
            let mut rows: Vec<Vec<f64>> = Vec::new();
            let mut wants: Vec<f64> = Vec::new();
            for (&up, &lo) in g.upper.iter().zip(g.lower) {
                let gap = |pts: &dyn Fn(usize) -> V3| {
                    dot3(cam.r[1], mixed(lo, pts)) - dot3(cam.r[1], mixed(up, pts))
                };
                let px = |l: usize| photos[front][l];
                let seen = (mixed(lo, &px)[1] - mixed(up, &px)[1]) / cam.s;
                // Lips the photo shows closed are in contact: the model's inner
                // lips go a little past touching (their landmark gap below
                // zero), so the edges overlap to the corners and the mouth's
                // inside never shows between them.
                let target = if seen < CLOSED_GAP { -LIP_SEAL } else { seen };
                let want = target - gap(&|l| x[l]);
                tracing::info!(target: "thinfer::diag", pair = ?(up, lo), seen_mm = format!("{:.2}", seen * 1e3), model_mm = format!("{:.2}", gap(&|l| x[l]) * 1e3), want_mm = format!("{:.2}", want * 1e3), "face fit rest gap");
                // Opening a gap that the photo shows open is an expression's
                // (a smile's lips), not the face at rest.
                if want > 0.0 {
                    continue;
                }
                rows.push(acts.iter().map(|&(c, _)| gap(&|l| m.bex[c][l])).collect());
                wants.push(want);
            }
            // All pairs at once: the weights (0..1) that best give every
            // pair its gap. Each pair alone picked its strongest action:
            // `mouthClose` won at the corners too and, raised for them,
            // pushed the middle past closed while the corners stayed open.
            if !rows.is_empty() {
                for (w, &(_, jj)) in bounded_lsq(&rows, &wants).iter().zip(&acts) {
                    rest[jj] = rest[jj].max(*w);
                }
            }
        }
        tracing::info!(
            target: "thinfer::diag",
            rest = ?FACIAL_ACTIONS.iter().zip(&rest).filter(|(_, w)| **w > 0.0).map(|(n, w)| format!("{n} {w:.2}")).collect::<Vec<_>>(),
            "face fit rest"
        );
    }
    let identity = ids
        .iter()
        .enumerate()
        .map(|(i, (label, _, _))| (label.clone(), z[2 * i] - z[2 * i + 1]))
        .filter(|(_, v)| v.abs() > 1e-3)
        .collect();
    let expressions = (0..n)
        .map(|i| {
            let mut e = [0.0; 52];
            for (c, &jj) in ex_idx.iter().enumerate() {
                e[jj] = z[j + i * k + c];
            }
            e
        })
        .collect();
    Fit {
        identity,
        expressions,
        cameras: cams,
        rms_mm: rms,
        rest,
        photo_weights: pw,
        ring: ring_frame,
    }
}

/// Add one weighted row (`row` over `cols`, target `y`) to the normal equations.
fn accumulate(
    g: &mut [f64],
    h: &mut [f64],
    dim: usize,
    cols: &[usize],
    row: &[f64],
    y: f64,
    w: f64,
) {
    for (a, &ca) in cols.iter().enumerate() {
        let ra = row[a] * w;
        if ra == 0.0 {
            continue;
        }
        h[ca] += ra * y;
        for (b, &cb) in cols.iter().enumerate() {
            g[ca * dim + cb] += ra * row[b];
        }
    }
}

/// Model points of the 68 landmarks: rest positions and each fitted
/// column's blendshape there.
#[derive(Clone)]
struct Model {
    l0: [V3; 68],
    bid: Vec<[V3; 68]>,
    bex: Vec<[V3; 68]>,
}

impl Model {
    /// Landmark `l` takes `src`'s point `l`.
    fn set(&mut self, l: usize, src: &Model) {
        self.l0[l] = src.l0[l];
        for (a, b) in self.bid.iter_mut().zip(&src.bid) {
            a[l] = b[l];
        }
        for (a, b) in self.bex.iter_mut().zip(&src.bex) {
            a[l] = b[l];
        }
    }
}

/// Jaw-contour landmarks that march along the face to the silhouette (the
/// chin's, 7..=9, face the camera in any view we fit).
const MARCHING: [usize; 14] = [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16];
/// A march line: the skin at the landmark's height (within this, m) ...
const MARCH_BAND: f64 = 0.003;
/// ... reaching this far (m) in front of and behind it ...
const MARCH_REACH: f64 = 0.04;

/// Per marching landmark, its line of skin vertices (on its side of the
/// face, the outer half: the nose's flanks are not the face's outline),
/// front to back (Anny's front is -y).
fn march_lines(data: &AnnyData, base: &[V3], l0: &[V3; 68]) -> Vec<(usize, Vec<usize>)> {
    let skin = crate::character::skin_vertices(data);
    MARCHING
        .iter()
        .map(|&l| {
            let p = l0[l];
            let mut line: Vec<usize> = skin
                .iter()
                .map(|&v| v as usize)
                .filter(|&v| {
                    let q = base[v];
                    (q[2] - p[2]).abs() < MARCH_BAND
                        && q[0] * p[0] > 0.0
                        && q[0].abs() >= 0.5 * p[0].abs()
                        && (q[1] - p[1]).abs() < MARCH_REACH
                })
                .collect();
            line.sort_by(|&a, &b| base[a][1].total_cmp(&base[b][1]));
            (l, line)
        })
        .collect()
}

fn add_scaled(x: &mut [V3; 68], b: &[V3; 68], c: f64) {
    for (p, q) in x.iter_mut().zip(b) {
        for a in 0..3 {
            p[a] += c * q[a];
        }
    }
}

/// Weighted scaled-orthographic camera: least-squares affine, then the
/// nearest scaled rotation (polar decomposition of its 2x3 part).
pub(crate) fn camera(x: &[V3], px: &[[f64; 2]], w: &[f64]) -> Camera {
    // Normal equations of [X 1] a = u, per image axis.
    let mut g = [[0.0; 4]; 4];
    let mut h = [[0.0; 4]; 2];
    for l in 0..x.len() {
        let row = [x[l][0], x[l][1], x[l][2], 1.0];
        for a in 0..4 {
            for b in 0..4 {
                g[a][b] += w[l] * row[a] * row[b];
            }
            for (axis, ha) in h.iter_mut().enumerate() {
                ha[a] += w[l] * row[a] * px[l][axis];
            }
        }
    }
    let m = h.map(|hh| solve4(g, hh));
    let a = [[m[0][0], m[0][1], m[0][2]], [m[1][0], m[1][1], m[1][2]]];
    // A A^T = U S^2 U^T; R = (A A^T)^(-1/2) A, s = mean singular value.
    let p = [
        [dot3(a[0], a[0]), dot3(a[0], a[1])],
        [dot3(a[1], a[0]), dot3(a[1], a[1])],
    ];
    let tr = p[0][0] + p[1][1];
    let det = (p[0][0] * p[1][1] - p[0][1] * p[1][0]).max(1e-30);
    let disc = ((tr * tr / 4.0) - det).max(0.0).sqrt();
    let (l1, l2) = (tr / 2.0 + disc, (tr / 2.0 - disc).max(1e-30));
    let (s1, s2) = (l1.sqrt(), l2.sqrt());
    // (A A^T)^(-1/2) via the 2x2 identity: (P + sqrt(det) I) / (s1 + s2) is sqrt(P).
    let sq = [[p[0][0] + s1 * s2, p[0][1]], [p[1][0], p[1][1] + s1 * s2]]
        .map(|r| r.map(|v| v / (s1 + s2)));
    let sdet = sq[0][0] * sq[1][1] - sq[0][1] * sq[1][0];
    let inv = [
        [sq[1][1] / sdet, -sq[0][1] / sdet],
        [-sq[1][0] / sdet, sq[0][0] / sdet],
    ];
    let r = [0, 1].map(|i| [0, 1, 2].map(|c| inv[i][0] * a[0][c] + inv[i][1] * a[1][c]));
    let s = 0.5 * (s1 + s2);
    let mut t = [0.0; 2];
    let wsum: f64 = w.iter().sum();
    for l in 0..x.len() {
        for axis in 0..2 {
            t[axis] += w[l] * (px[l][axis] - s * dot3(r[axis], x[l]));
        }
    }
    Camera {
        s,
        r,
        t: t.map(|v| v / wsum),
    }
}

/// A photo's model points, the pixels showing them, their weights.
struct Points {
    x: Vec<V3>,
    px: Vec<[f64; 2]>,
    w: Vec<f64>,
}

/// One view of a ring: its yaw (radians), model points, their pixels and weights.
pub(super) struct RingView<'a> {
    pub yaw: f64,
    pub x: &'a [V3],
    pub px: &'a [[f64; 2]],
    pub w: &'a [f64],
}

/// Cameras of views drawn as one orthographic ring: the same scale, image
/// center and up axis, each turned about that axis by its own yaw. With `A
/// = s R` (one scaled rotation) the views' pixels are linear in `A` and `t`:
/// `x = (cos y A0 + sin y A2) p + t0`, `y = A1 p + t1`, so one least squares
/// over every view's points places them all, the profiles (whose landmarks
/// alone pin a camera poorly) by the three-quarter views. The ring turns
/// about its own axis, not the model's origin: a pivot `c` adds
/// `-(cos y A0 + sin y A2) c` to `x`, two more unknowns (`A0 c`, `A2 c`),
/// still linear.
/// The yaw's sign convention is whichever fits; `A` is then made the nearest
/// scaled rotation.
pub(super) fn fit_ring(views: &[RingView]) -> Ring {
    let fit_sign = |sign: f64| -> (Ring, f64) {
        // x rows: [A0 (3), A2 (3), pivot (cos, sin), t0]; y rows: [A1 (3), t1].
        const NX: usize = 9;
        let (mut gx, mut hx) = (vec![0.0; NX * NX], vec![0.0; NX]);
        let (mut gy, mut hy) = (vec![0.0; 16], vec![0.0; 4]);
        for v in views {
            let (s, c) = (sign * v.yaw).sin_cos();
            for ((p, q), &w) in v.x.iter().zip(v.px).zip(v.w) {
                let rx = [
                    c * p[0],
                    c * p[1],
                    c * p[2],
                    s * p[0],
                    s * p[1],
                    s * p[2],
                    c,
                    s,
                    1.0,
                ];
                let ry = [p[0], p[1], p[2], 1.0];
                for a in 0..NX {
                    for b in 0..NX {
                        gx[a * NX + b] += w * rx[a] * rx[b];
                    }
                    hx[a] += w * rx[a] * q[0];
                }
                for a in 0..4 {
                    for b in 0..4 {
                        gy[a * 4 + b] += w * ry[a] * ry[b];
                    }
                    hy[a] += w * ry[a] * q[1];
                }
            }
        }
        let ux = solve_n(gx, hx, NX);
        let uy = solve_n(gy, hy, 4);
        let a: M3 = [
            [ux[0], ux[1], ux[2]],
            [uy[0], uy[1], uy[2]],
            [ux[3], ux[4], ux[5]],
        ];
        let r = special_procrustes(&a);
        let scale = (0..3).map(|i| dot3(r[i], a[i])).sum::<f64>() / 3.0;
        let rows = |yaw: f64| Ring::rows(&r, sign, yaw);
        // The translation at the rotation, by least squares on the
        // residuals: x's [constant, cos, sin] (the pivot), y's constant.
        let (mut g, mut h) = (vec![0.0; 9], vec![0.0; 3]);
        let (mut ty, mut wsum) = (0.0, 0.0);
        for v in views {
            let rr = rows(v.yaw);
            let (s, c) = (sign * v.yaw).sin_cos();
            let basis = [1.0, c, s];
            for ((p, q), &w) in v.x.iter().zip(v.px).zip(v.w) {
                let e = q[0] - scale * dot3(rr[0], *p);
                for a in 0..3 {
                    for b in 0..3 {
                        g[a * 3 + b] += w * basis[a] * basis[b];
                    }
                    h[a] += w * basis[a] * e;
                }
                ty += w * (q[1] - scale * dot3(rr[1], *p));
                wsum += w;
            }
        }
        let tx = solve_n(g, h, 3);
        let ring = Ring {
            sign,
            r,
            s: scale,
            tx: [tx[0], tx[1], tx[2]],
            ty: ty / wsum.max(1e-12),
        };
        let mut err = 0.0;
        for v in views {
            let cam = ring.camera_rad(v.yaw);
            for ((p, q), &w) in v.x.iter().zip(v.px).zip(v.w) {
                let o = cam.project(*p);
                err += w * ((o[0] - q[0]).powi(2) + (o[1] - q[1]).powi(2));
            }
        }
        (ring, err)
    };
    let (a, ea) = fit_sign(1.0);
    let (b, eb) = fit_sign(-1.0);
    if ea <= eb { a } else { b }
}

/// A fitted ring of orthographic views (see [`fit_ring`]): any yaw's camera,
/// the views without a face to place them by (the back) included.
#[derive(Clone, Debug)]
pub struct Ring {
    /// The yaw convention's sign.
    sign: f64,
    r: M3,
    s: f64,
    /// Image x of the model's origin: constant, cos and sin of the yaw (the
    /// ring's pivot off that origin).
    tx: [f64; 3],
    ty: f64,
}

impl Ring {
    fn rows(r: &M3, sign: f64, yaw: f64) -> [V3; 2] {
        let (s, c) = (sign * yaw).sin_cos();
        [[0, 1, 2].map(|k| c * r[0][k] + s * r[2][k]), r[1]]
    }

    fn camera_rad(&self, yaw: f64) -> Camera {
        let (s, c) = (self.sign * yaw).sin_cos();
        Camera {
            s: self.s,
            r: Ring::rows(&self.r, self.sign, yaw),
            t: [self.tx[0] + c * self.tx[1] + s * self.tx[2], self.ty],
        }
    }

    /// The view at `yaw` degrees.
    pub fn camera(&self, yaw: f64) -> Camera {
        self.camera_rad(yaw.to_radians())
    }
}

/// `n x n` solve (row-major `g`), Gaussian elimination with partial pivoting.
fn solve_n(mut g: Vec<f64>, mut h: Vec<f64>, n: usize) -> Vec<f64> {
    for c in 0..n {
        let p = (c..n)
            .max_by(|&a, &b| g[a * n + c].abs().total_cmp(&g[b * n + c].abs()))
            .unwrap_or(c);
        for k in 0..n {
            g.swap(c * n + k, p * n + k);
        }
        h.swap(c, p);
        let d = if g[c * n + c].abs() < 1e-30 {
            1e-30
        } else {
            g[c * n + c]
        };
        for r in c + 1..n {
            let f = g[r * n + c] / d;
            for k in c..n {
                g[r * n + k] -= f * g[c * n + k];
            }
            h[r] -= f * h[c];
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| g[c * n + k] * x[k]).sum();
        let d = if g[c * n + c].abs() < 1e-30 {
            1e-30
        } else {
            g[c * n + c]
        };
        x[c] = (h[c] - s) / d;
    }
    x
}

pub(super) fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 4x4 solve (Gaussian elimination with partial pivoting).
fn solve4(mut g: [[f64; 4]; 4], mut h: [f64; 4]) -> [f64; 4] {
    for c in 0..4 {
        let p = (c..4)
            .max_by(|&a, &b| g[a][c].abs().total_cmp(&g[b][c].abs()))
            .unwrap_or(c);
        g.swap(c, p);
        h.swap(c, p);
        let d = if g[c][c].abs() < 1e-30 {
            1e-30
        } else {
            g[c][c]
        };
        for r in c + 1..4 {
            let f = g[r][c] / d;
            let gc = g[c];
            for (k, v) in g[r].iter_mut().enumerate().skip(c) {
                *v -= f * gc[k];
            }
            h[r] -= f * h[c];
        }
    }
    let mut x = [0.0; 4];
    for c in (0..4).rev() {
        let s: f64 = (c + 1..4).map(|k| g[c][k] * x[k]).sum();
        let d = if g[c][c].abs() < 1e-30 {
            1e-30
        } else {
            g[c][c]
        };
        x[c] = (h[c] - s) / d;
    }
    x
}

/// Minimize `z'Gz/2 - h'z` over the box `[0, 1]^n` (G positive definite):
/// projected coordinate descent, warm-started from `z`.
fn box_ridge(g: &[f64], h: &[f64], z: &mut [f64]) {
    let n = z.len();
    let mut gz: Vec<f64> = (0..n)
        .map(|a| (0..n).map(|b| g[a * n + b] * z[b]).sum())
        .collect();
    for _ in 0..2000 {
        let mut moved = 0.0f64;
        for a in 0..n {
            let gaa = g[a * n + a];
            let target = ((h[a] - gz[a] + gaa * z[a]) / gaa).clamp(0.0, 1.0);
            let d = target - z[a];
            if d != 0.0 {
                z[a] = target;
                for b in 0..n {
                    gz[b] += g[b * n + a] * d;
                }
                moved = moved.max(d.abs());
            }
        }
        if moved < 1e-9 {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_lsq_solves_and_respects_bounds() {
        let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        let w = bounded_lsq(&a, &[0.3, 0.4, 0.7]);
        assert!(
            (w[0] - 0.3).abs() < 1e-6 && (w[1] - 0.4).abs() < 1e-6,
            "{w:?}"
        );
        let w = bounded_lsq(&[vec![1.0]], &[2.0]);
        assert!((w[0] - 1.0).abs() < 1e-9, "{w:?}");
        let w = bounded_lsq(&[vec![1.0]], &[-2.0]);
        assert!(w[0].abs() < 1e-9, "{w:?}");
    }

    /// Points seen by a ring (one scaled rotation, shared center, yaws with
    /// the opposite sign convention) are placed exactly from their pixels.
    #[test]
    fn ring_cameras_recover_a_ring() {
        let (yaw0, tilt): (f64, f64) = (0.3, 0.1);
        let (sy, cy) = yaw0.sin_cos();
        let (st, ct) = tilt.sin_cos();
        let rz: M3 = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];
        let rx: M3 = [[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]];
        let r0 = crate::anny::geom::mat_mul(&rx, &rz);
        let (s, t) = (900.0, [512.0, 480.0]);
        let pts: Vec<V3> = (0..40)
            .map(|i| {
                let f = i as f64;
                [
                    0.08 * (f * 1.3).sin(),
                    0.07 * (f * 0.7).cos(),
                    0.1 * (f * 0.37).sin(),
                ]
            })
            .collect();
        let yaws = [-90.0f64, 90.0, -45.0, 45.0];
        let truth: Vec<Camera> = yaws
            .iter()
            .map(|y| {
                let (sn, c) = (-y.to_radians()).sin_cos();
                Camera {
                    s,
                    r: [[0, 1, 2].map(|k| c * r0[0][k] + sn * r0[2][k]), r0[1]],
                    t,
                }
            })
            .collect();
        // The ring turns about its own pivot, off the model's origin.
        let pivot = [0.012, -0.02, 0.035];
        let px: Vec<Vec<[f64; 2]>> = truth
            .iter()
            .map(|c| {
                pts.iter()
                    .map(|&p| c.project([p[0] - pivot[0], p[1] - pivot[1], p[2] - pivot[2]]))
                    .collect()
            })
            .collect();
        let w = vec![1.0; pts.len()];
        let views: Vec<RingView> = yaws
            .iter()
            .zip(&px)
            .map(|(y, q)| RingView {
                yaw: y.to_radians(),
                x: &pts,
                px: q,
                w: &w,
            })
            .collect();
        let ring = fit_ring(&views);
        for (y, q) in yaws.iter().zip(&px) {
            let cam = ring.camera(*y);
            for (&p, e) in pts.iter().zip(q) {
                let o = cam.project(p);
                assert!((o[0] - e[0]).abs() < 1e-6 && (o[1] - e[1]).abs() < 1e-6);
            }
        }
    }
}
