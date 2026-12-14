//! The lids at rest, measured as the photo shows them: how much eyeball the
//! front photo shows between the lids, on the column through each eye's
//! center, against how much the model shows there (its eyeball seen past
//! its skin, by rays from the photo's camera) as a blink closes it.
//!
//! The lid landmarks do not measure this: solving their gap to the photo's
//! closed the renders' eyes past the photos' (eye height by the face parse
//! 0.93 of the photos', 2d106 aperture 0.85, from 1.1 and 1.08 open).

use super::class;
use super::fit::Camera;
use crate::anny::geom::{TriBvh, V3, add, dot, norm, scale, sub};
use crate::character::surface::Eye;

/// Blink weights tried, `0..STEPS` in tenths (a lid closes unevenly: the
/// opening is interpolated between them).
const STEPS: usize = 9;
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
}

/// For each eye: `verts` the face at rest (no expression), `skin` its skin
/// triangles, `blinks` and `squints` each candidate action with its
/// per-vertex change, `cam` and `classes` (`w * h`, the face parse) the
/// front photo's. Each lid is placed on its own: the lower by the squint
/// (it raises the lower lid), then the upper by the blink, each to the
/// eyeball the photo shows on its side of the eye's center (one opening for
/// both left the iris centered between them where the photo's lids cover
/// its top and bottom, the white showing under it).
#[allow(clippy::too_many_arguments)]
pub fn rest(
    verts: &[V3],
    skin: &[[u32; 3]],
    eyes: &[Eye],
    blinks: &[(usize, Vec<V3>)],
    squints: &[(usize, Vec<V3>)],
    cam: &Camera,
    classes: &[u8],
    w: usize,
    h: usize,
) -> Vec<LidRest> {
    let mut out = Vec::new();
    for e in eyes {
        let c = cam.project(e.center);
        let Some(photo) = photo_opening(classes, w, h, c) else {
            continue;
        };
        let near = |v: u32| norm(sub(verts[v as usize], e.center)) < NEAR;
        let tris: Vec<[u32; 3]> = skin
            .iter()
            .filter(|t| t.iter().any(|&v| near(v)))
            .copied()
            .collect();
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
                    let o = model_opening(&moved(k as f64 / 10.0), &tris, e, cam, c);
                    [o.0, o.1][side]
                })
                .collect();
            let target = [photo.0, photo.1][side];
            let weight = closing_weight(&openings, target);
            out.push(LidRest {
                action: *action,
                weight,
                photo_px: target,
                model_px: openings[0],
            });
            cur = moved(weight);
        }
    }
    out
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

/// The photo's eye on the column through `c`: the run of eye-class pixels
/// nearest `c`'s row, as its extent above and below `c` (px).
fn photo_opening(classes: &[u8], w: usize, h: usize, c: [f64; 2]) -> Option<(f64, f64)> {
    let x = c[0].round();
    if x < 0.0 || x as usize >= w {
        return None;
    }
    let x = x as usize;
    let eye = |y: usize| matches!(classes[y * w + x], class::L_EYE | class::R_EYE);
    let mut best: Option<(f64, (f64, f64))> = None; // (distance to c, extent)
    let mut y = 0;
    while y < h {
        if !eye(y) {
            y += 1;
            continue;
        }
        let start = y;
        while y < h && eye(y) {
            y += 1;
        }
        let (a, b) = (start as f64, y as f64);
        let d = if c[1] < a {
            a - c[1]
        } else if c[1] > b {
            c[1] - b
        } else {
            0.0
        };
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, ((c[1] - a).max(0.0), (b - c[1]).max(0.0))));
        }
    }
    best.map(|(_, ext)| ext)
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
