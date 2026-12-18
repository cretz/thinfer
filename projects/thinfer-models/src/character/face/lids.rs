//! The lids at rest, measured as the photo shows them: how far each lid
//! stands above or below the iris's center, in iris radii, on the front
//! photo (Face Mesh V2's lid contours and iris) against the model (its
//! eyeball seen past its skin, by rays from the photo's camera, from its
//! pupil) as a blink or squint closes it. In iris radii, each eye is its
//! own scale and its own center: where the fit places the eye in the photo
//! does not move the lids.
//!
//! The face parse does not measure this: it counts the lash line's shadow
//! as lid (sE's upper lid read below the iris's center, where the photo
//! shows it half a radius above), nor do 68-point lid landmarks (solving
//! their gap closed the renders' eyes past the photos').

use super::eyeball::IRIS_RADIUS;
use super::fit::Camera;
use crate::anny::geom::{TriBvh, V3, add, dot, norm, scale, sub};
use crate::character::surface::Eye;

/// Blink weights tried, `0..STEPS` in tenths (a lid closes unevenly: the
/// opening is interpolated between them).
const STEPS: usize = 11;
/// Skin within this of an eye's center (m) may cover it.
const NEAR: f64 = 0.04;
/// Rays per pixel down the column.
const RAYS_PER_PX: f64 = 4.0;

/// One eye's measurement: the action closing it and the weight matching the
/// photo, with the openings (px) seen.
#[derive(Debug)]
pub struct LidRest {
    pub action: usize,
    pub weight: f64,
    pub photo_px: f64,
    pub model_px: f64,
    /// The eye's center in the photo (px).
    pub center_px: [f64; 2],
    /// The model's opening (px) at each tried weight.
    pub openings: Vec<f64>,
}

/// MediaPipe's eyes (Face Mesh V2 topology): the upper and lower lid
/// contours, corner to corner, and the iris (center, then its edge).
pub const MESH_EYES: [([usize; 9], [usize; 9], [usize; 5]); 2] = [
    (
        [33, 246, 161, 160, 159, 158, 157, 173, 133],
        [33, 7, 163, 144, 145, 153, 154, 155, 133],
        [468, 469, 470, 471, 472],
    ),
    (
        [263, 466, 388, 387, 386, 385, 384, 398, 362],
        [263, 249, 390, 373, 374, 380, 381, 382, 362],
        [473, 474, 475, 476, 477],
    ),
];

/// One eye as the front photo shows it (image pixels).
#[derive(Clone, Debug)]
pub struct PhotoEye {
    pub iris: [f64; 2],
    pub radius: f64,
    /// The lids' contours, corner to corner.
    pub upper: Vec<[f64; 2]>,
    pub lower: Vec<[f64; 2]>,
}

impl PhotoEye {
    /// Both eyes from Face Mesh V2's points.
    pub fn from_mesh(mesh: &[[f64; 2]]) -> Vec<Self> {
        if mesh.len() < super::MESH_POINTS {
            return Vec::new();
        }
        MESH_EYES
            .iter()
            .map(|(up, lo, iris)| {
                let c = mesh[iris[0]];
                let radius = iris[1..]
                    .iter()
                    .map(|&i| (mesh[i][0] - c[0]).hypot(mesh[i][1] - c[1]))
                    .sum::<f64>()
                    / 4.0;
                Self {
                    iris: c,
                    radius,
                    upper: up.iter().map(|&i| mesh[i]).collect(),
                    lower: lo.iter().map(|&i| mesh[i]).collect(),
                }
            })
            .collect()
    }

    /// How far (px) the upper lid stands above and the lower below the
    /// iris's center on image column `x`.
    fn opening(&self, x: f64) -> Option<(f64, f64)> {
        let up = along(&self.upper, x)?;
        let lo = along(&self.lower, x)?;
        Some((self.iris[1] - up, lo - self.iris[1]))
    }
}

/// A contour's height at column `x` (linear between its points), or `None`
/// past its ends.
fn along(contour: &[[f64; 2]], x: f64) -> Option<f64> {
    contour.windows(2).find_map(|w| {
        let (a, b) = if w[0][0] <= w[1][0] {
            (w[0], w[1])
        } else {
            (w[1], w[0])
        };
        (a[0] <= x && x <= b[0]).then(|| {
            let t = (x - a[0]) / (b[0] - a[0]).max(1e-9);
            a[1] + (b[1] - a[1]) * t
        })
    })
}

/// A model eye's pupil in the photo (px), its iris radius there (px), and
/// the photo's eye it is: the one whose iris lies nearest, within two of
/// its radii.
pub(super) fn matched<'a>(
    e: &Eye,
    cam: &Camera,
    photo: &'a [PhotoEye],
) -> Option<([f64; 2], f64, &'a PhotoEye)> {
    // The face looks along -Y at rest. (Aimed into the lens instead it
    // lands on the photo's iris, but the lower lid's ray opening then read
    // 1.4 iris radii where renders show 0.8: squints at full weight.)
    let p = cam.project(add(e.center, [0.0, -e.radius, 0.0]));
    let dist = |q: &PhotoEye| (q.iris[0] - p[0]).hypot(q.iris[1] - p[1]);
    let q = photo.iter().min_by(|a, b| dist(a).total_cmp(&dist(b)))?;
    (dist(q) < 2.0 * q.radius).then_some((p, IRIS_RADIUS * cam.s, q))
}

/// For each eye: `verts` the face at rest (no expression), `skin` its skin
/// triangles, `blinks` and `squints` each candidate action with its
/// per-vertex change, `cam` the front photo's camera and `photo` its eyes.
/// Each lid is placed on its own: the lower by the squint (it raises the
/// lower lid), then the upper by the blink, each to the photo's height on
/// the iris's column (one opening for both left the iris centered between
/// them where the photo's lids cover its top and bottom, the white showing
/// under it).
pub fn rest(
    verts: &[V3],
    skin: &[[u32; 3]],
    eyes: &[Eye],
    blinks: &[(usize, Vec<V3>)],
    squints: &[(usize, Vec<V3>)],
    cam: &Camera,
    photo: &[PhotoEye],
) -> Vec<LidRest> {
    let mut out = Vec::new();
    for e in eyes {
        let Some((p, radius, q)) = matched(e, cam, photo) else {
            continue;
        };
        let Some(seen) = q.opening(q.iris[0]) else {
            continue;
        };
        tracing::info!(target: "thinfer::diag", iris = ?q.iris, radius = q.radius,
            up_r = seen.0 / q.radius, lo_r = seen.1 / q.radius, "face lid photo eye");
        // The photo's heights in this eye's iris radii.
        let k = radius / q.radius;
        let tris = near_eye(verts, skin, e);
        let mut cur = verts.to_vec();
        // Lower lid (squint), then upper (blink): `side` 1 = below, 0 = above.
        for (acts, side) in [(squints, 1usize), (blinks, 0usize)] {
            let Some((action, delta)) = own(acts, &tris) else {
                continue;
            };
            let moved = |wt: f64| -> Vec<V3> {
                cur.iter()
                    .zip(delta)
                    .map(|(v, d)| add(*v, scale(*d, wt)))
                    .collect()
            };
            let openings: Vec<f64> = (0..STEPS)
                .map(|k| {
                    let o = model_opening(&moved(k as f64 / 10.0), &tris, e, cam, p);
                    [o.0, o.1][side]
                })
                .collect();
            let target = [seen.0, seen.1][side] * k;
            let weight = closing_weight(&openings, target);
            let next = moved(weight);
            out.push(LidRest {
                action: *action,
                weight,
                photo_px: target,
                model_px: openings[0],
                openings,
                center_px: p,
            });
            cur = next;
        }
    }
    out
}

/// The skin triangles that may cover eye `e`.
fn near_eye(verts: &[V3], skin: &[[u32; 3]], e: &Eye) -> Vec<[u32; 3]> {
    let near = |v: u32| norm(sub(verts[v as usize], e.center)) < NEAR;
    skin.iter()
        .filter(|t| t.iter().any(|&v| near(v)))
        .copied()
        .collect()
}

/// Columns the lids' contour is measured on, across each eye's iris.
const COLUMNS: usize = 7;

/// The lids' contour as the front photo shows it: the rest fit sets each
/// lid's closing (blink, squint) from the eye's center column only, and a
/// lid's curve across the eye is the person's (flatter, covering more iris,
/// or more arched). On COLUMNS columns across the photo's iris (where the
/// lids' curve shows against it; toward the corners the lids meet, the
/// openings shrink to nothing, and fitted there a column's closing ran to
/// the full blink beside none: 10 mm folds in sE's lids), the
/// closing whose opening there is the photo's (as [`rest`] measures it);
/// each vertex the lid's action moves takes the closing of its own column
/// (interpolated across them by image x) in place of the one at rest.
/// Moving only along the lid's own action keeps every change a lid's: it
/// slides over the eyeball and carries the lashes. `rest[action]` is the
/// closing already applied to `verts`. Offsets per moved vertex.
#[allow(clippy::too_many_arguments)]
pub fn contour(
    verts: &[V3],
    skin: &[[u32; 3]],
    eyes: &[Eye],
    blinks: &[(usize, Vec<V3>)],
    squints: &[(usize, Vec<V3>)],
    rest: &[f64],
    cam: &Camera,
    photo: &[PhotoEye],
) -> Vec<(u32, V3)> {
    let mut cur = verts.to_vec();
    for e in eyes {
        let Some((p, radius, q)) = matched(e, cam, photo) else {
            continue;
        };
        let k = radius / q.radius;
        let (x0, x1) = (q.iris[0] - q.radius, q.iris[0] + q.radius);
        let tris = near_eye(verts, skin, e);
        // Photo columns across its iris, and the model's matching ones (as
        // far from its pupil, in iris radii).
        let cols: Vec<(f64, f64)> = (0..COLUMNS)
            .map(|i| {
                let x = x0 + (i as f64 + 0.5) / COLUMNS as f64 * (x1 - x0);
                (x, p[0] + (x - q.iris[0]) * k)
            })
            .collect();
        for (acts, side) in [(squints, 1usize), (blinks, 0usize)] {
            let Some((action, delta)) = own(acts, &tris) else {
                continue;
            };
            let at_rest = rest[*action];
            let moved = |wt: f64| -> Vec<V3> {
                cur.iter()
                    .zip(delta)
                    .map(|(v, d)| add(*v, scale(*d, wt - at_rest)))
                    .collect()
            };
            // Per closing step, the opening on every column.
            let openings: Vec<Vec<f64>> = (0..STEPS)
                .map(|step| {
                    let m = moved(step as f64 / 10.0);
                    cols.iter()
                        .map(|&(_, x)| {
                            let o = model_opening(&m, &tris, e, cam, [x, p[1]]);
                            [o.0, o.1][side]
                        })
                        .collect()
                })
                .collect();
            // Per column, the closing the photo shows there (model columns).
            let closing: Vec<(f64, f64)> = cols
                .iter()
                .enumerate()
                .filter_map(|(i, &(x_photo, x))| {
                    let seen = q.opening(x_photo)?;
                    let col: Vec<f64> = openings.iter().map(|o| o[i]).collect();
                    // The model's eye has to show on the column at rest.
                    (col[0] > 0.0).then(|| (x, closing_weight(&col, [seen.0, seen.1][side] * k)))
                })
                .collect();
            if closing.is_empty() {
                continue;
            }
            tracing::info!(target: "thinfer::diag", action = *action, at_rest,
                ?closing, "face lid contour column");
            cur = cur
                .iter()
                .zip(delta)
                .map(|(v, d)| {
                    if *d == [0.0; 3] {
                        return *v;
                    }
                    let wt = across(&closing, cam.project(*v)[0]);
                    add(*v, scale(*d, wt - at_rest))
                })
                .collect();
        }
    }
    cur.iter()
        .zip(verts)
        .enumerate()
        .filter(|(_, (a, b))| *a != *b)
        .map(|(v, (a, b))| (v as u32, sub(*a, *b)))
        .collect()
}

/// The closing at image column `x`: linear between the measured columns,
/// the nearest's past the ends.
fn across(cols: &[(f64, f64)], x: f64) -> f64 {
    let (first, last) = (cols[0], cols[cols.len() - 1]);
    if x <= first.0 {
        return first.1;
    }
    if x >= last.0 {
        return last.1;
    }
    let k = cols.windows(2).position(|p| x <= p[1].0).unwrap_or(0);
    let ((xa, a), (xb, b)) = (cols[k], cols[k + 1]);
    a + (b - a) * (x - xa) / (xb - xa).max(1e-9)
}

/// The action of `acts` that moves `tris`' skin most (an eye's own).
fn own<'a>(acts: &'a [(usize, Vec<V3>)], tris: &[[u32; 3]]) -> Option<&'a (usize, Vec<V3>)> {
    let pull = |d: &[V3]| {
        tris.iter()
            .flatten()
            .map(|&v| norm(d[v as usize]))
            .sum::<f64>()
    };
    acts.iter().max_by(|a, b| pull(&a.1).total_cmp(&pull(&b.1)))
}

/// The weight (tenths between `openings`' steps, interpolated) whose
/// opening is `target`: only ever closing.
fn closing_weight(openings: &[f64], target: f64) -> f64 {
    if target >= openings[0] {
        return 0.0;
    }
    for k in 1..openings.len() {
        if openings[k] <= target {
            let (a, b) = (openings[k - 1], openings[k]);
            let f = if a > b { (a - target) / (a - b) } else { 1.0 };
            return (k as f64 - 1.0 + f) / 10.0;
        }
    }
    (openings.len() - 1) as f64 / 10.0
}

/// The model's eye on the column through `c`: where down the column a ray
/// from the camera meets the eyeball before the skin, as the run nearest
/// `c`'s extent above and below it (px).
fn model_opening(
    verts: &[V3],
    tris: &[[u32; 3]],
    e: &Eye,
    cam: &Camera,
    c: [f64; 2],
) -> (f64, f64) {
    let bvh = TriBvh::new(verts, tris);
    let f = cam.forward();
    let reach = 1.5 * e.radius * cam.s;
    let n = (2.0 * reach * RAYS_PER_PX) as usize;
    let seen: Vec<bool> = (0..=n)
        .map(|i| {
            let v = c[1] - reach + i as f64 / RAYS_PER_PX;
            let on = add(
                scale(cam.r[0], (c[0] - cam.t[0]) / cam.s),
                scale(cam.r[1], (v - cam.t[1]) / cam.s),
            );
            // The image plane passes through the origin: start a metre in
            // front of the face.
            let o = sub(on, scale(f, 1.0));
            let oc = sub(e.center, o);
            let b = dot(oc, f);
            let disc = b * b - dot(oc, oc) + e.radius * e.radius;
            if disc < 0.0 {
                return false;
            }
            let t_eye = b - disc.sqrt();
            bvh.ray(o, f, 2.0).is_none_or(|t_skin| t_eye < t_skin)
        })
        .collect();
    let mid = n / 2;
    let (mut best_d, mut best) = (usize::MAX, (0.0, 0.0));
    let mut i = 0;
    while i <= n {
        if !seen[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i <= n && seen[i] {
            i += 1;
        }
        let d = if mid < start {
            start - mid
        } else if mid >= i {
            mid + 1 - i
        } else {
            0
        };
        if d < best_d {
            let above = mid.saturating_sub(start) as f64 / RAYS_PER_PX;
            let below = i.saturating_sub(mid) as f64 / RAYS_PER_PX;
            (best_d, best) = (d, (above, below));
        }
    }
    best
}
