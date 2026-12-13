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
/// triangles, `blinks` each candidate action with its per-vertex change,
/// `cam` and `classes` (`w * h`, the face parse) the front photo's.
#[allow(clippy::too_many_arguments)]
pub fn rest(
    verts: &[V3],
    skin: &[[u32; 3]],
    eyes: &[Eye],
    blinks: &[(usize, Vec<V3>)],
    cam: &Camera,
    classes: &[u8],
    w: usize,
    h: usize,
) -> Vec<LidRest> {
    let mut out = Vec::new();
    for e in eyes {
        let c = cam.project(e.center);
        let Some(photo_px) = photo_opening(classes, w, h, c) else {
            continue;
        };
        let near = |v: u32| norm(sub(verts[v as usize], e.center)) < NEAR;
        let tris: Vec<[u32; 3]> = skin
            .iter()
            .filter(|t| t.iter().any(|&v| near(v)))
            .copied()
            .collect();
        // The action that moves this eye's skin most is its blink.
        let Some((action, delta)) = blinks.iter().max_by(|a, b| {
            let pull = |d: &[V3]| {
                tris.iter()
                    .flatten()
                    .map(|&v| norm(d[v as usize]))
                    .sum::<f64>()
            };
            pull(&a.1).total_cmp(&pull(&b.1))
        }) else {
            continue;
        };
        let openings: Vec<f64> = (0..STEPS)
            .map(|k| {
                let wt = k as f64 / 10.0;
                let moved: Vec<V3> = verts
                    .iter()
                    .zip(delta)
                    .map(|(v, d)| add(*v, scale(*d, wt)))
                    .collect();
                model_opening(&moved, &tris, e, cam, c)
            })
            .collect();
        // The weight whose opening is the photo's (only ever closing).
        let mut weight = 0.0;
        if photo_px < openings[0] {
            weight = (STEPS - 1) as f64 / 10.0;
            for k in 1..STEPS {
                if openings[k] <= photo_px {
                    let (a, b) = (openings[k - 1], openings[k]);
                    let f = if a > b { (a - photo_px) / (a - b) } else { 1.0 };
                    weight = (k as f64 - 1.0 + f) / 10.0;
                    break;
                }
            }
        }
        out.push(LidRest {
            action: *action,
            weight,
            photo_px,
            model_px: openings[0],
        });
    }
    out
}

/// The photo's eye on the column through `c`: the run of eye-class pixels
/// nearest `c`'s row (px).
fn photo_opening(classes: &[u8], w: usize, h: usize, c: [f64; 2]) -> Option<f64> {
    let x = c[0].round();
    if x < 0.0 || x as usize >= w {
        return None;
    }
    let x = x as usize;
    let eye = |y: usize| matches!(classes[y * w + x], class::L_EYE | class::R_EYE);
    let mut best: Option<(f64, f64)> = None; // (distance to c, length)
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
            best = Some((d, b - a));
        }
    }
    best.map(|(_, len)| len)
}

/// The model's eye on the column through `c`: how far down the column (px)
/// a ray from the camera meets the eyeball before the skin, in the run
/// nearest `c`.
fn model_opening(verts: &[V3], tris: &[[u32; 3]], e: &Eye, cam: &Camera, c: [f64; 2]) -> f64 {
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
    let (mut best_d, mut best_len) = (usize::MAX, 0usize);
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
            (best_d, best_len) = (d, i - start);
        }
    }
    best_len as f64 / RAYS_PER_PX
}
