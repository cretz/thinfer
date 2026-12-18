//! The wet tissue the base mesh leaves out of each eye, built on the lid
//! rim (the skin's opening around each eye) so it fits any face: the
//! caruncle (the pink mound filling the inner corner), anchored to the
//! rim's vertices so it follows the lids' blinks and expressions, in the
//! person's measured mucosa color (the lips'). The lids' wet margins are
//! painted on the skin along the same rim ([`LID_MARGIN`]): a strip on the
//! eyeball under the rim (the waterline) met the skin where it rests on the
//! ball and showed only as specks through it.

use super::Layer;
use super::Look;
use super::gltf::Material;
use super::surface::Eye;
use crate::anny::AnnyData;
use crate::anny::geom::{V3, add, cross, dot, norm, scale, sub};

/// One eye's lid rim (skin vertices on the eye's opening), each lid from
/// the inner corner to the outer one; both lids share the corners.
pub struct Rim {
    pub upper: Vec<u32>,
    pub lower: Vec<u32>,
}

/// The lid margin's thickness (m, anatomical ~2 mm): the band of lid
/// between its lash line and its wet inner edge on the eyeball.
pub const LID_MARGIN: f64 = 0.002;

/// Rim vertices lie within this many eyeball radii of the eye's center.
const RIM_REACH: f64 = 1.5;
/// Skin more than this (m) behind the eyeball's front surface (at its
/// distance from the axis) is the socket's lining, hidden by the ball; the
/// lids' margins rest on that surface, some a little into the (oversized)
/// helper ball, so a cut by distance from the center dropped the rim.
const BEHIND_BALL: f64 = 0.001;
/// Angular bins around the gaze the rim is traced in.
const RIM_BINS: usize = 48;

/// Each eye's lid rim: the opening's edge as the front sees it. Around the
/// gaze axis, per angle, the skin vertex nearest the axis among those in
/// front of the eye's center and not hidden behind its ball (the lids fold into
/// the socket as one closed skin: the opening has no boundary edges). An
/// eye's opening is star-shaped about its axis. None for an eye whose
/// trace misses more than a quarter of the way around.
pub fn rims(data: &AnnyData, verts: &[V3], eyes: &[Eye]) -> Vec<Option<Rim>> {
    let mut skin: Vec<u32> = data
        .tris
        .iter()
        .zip(&data.tri_group)
        .filter(|(_, g)| **g == 0)
        .flat_map(|(t, _)| *t)
        .collect();
    skin.sort_unstable();
    skin.dedup();
    let gaze = [0.0, -1.0, 0.0];
    eyes.iter()
        .enumerate()
        .map(|(k, e)| {
            let other = eyes.iter().enumerate().find(|(j, _)| *j != k)?.1;
            let inward = unit(sub(other.center, e.center));
            let up = unit(cross(inward, gaze));
            // Up is +Z whichever side the eye is on.
            let up = if up[2] < 0.0 { scale(up, -1.0) } else { up };
            let mut nearest: Vec<Option<(f64, u32)>> = vec![None; RIM_BINS];
            for &v in &skin {
                let d = sub(verts[v as usize], e.center);
                let r = norm(d);
                let ahead = dot(d, gaze);
                if r > RIM_REACH * e.radius || ahead <= 0.0 {
                    continue;
                }
                let (x, y) = (dot(d, inward), dot(d, up));
                let surface = (e.radius * e.radius - x * x - y * y).max(0.0).sqrt();
                if ahead < surface - BEHIND_BALL {
                    continue;
                }
                let ang = y.atan2(x).rem_euclid(std::f64::consts::TAU);
                let b =
                    ((ang / std::f64::consts::TAU * RIM_BINS as f64) as usize).min(RIM_BINS - 1);
                let rho = x.hypot(y);
                if nearest[b].is_none_or(|(best, _)| rho < best) {
                    nearest[b] = Some((rho, v));
                }
            }
            let filled = nearest.iter().filter(|b| b.is_some()).count();
            let rhos_mm: Vec<i64> = nearest
                .iter()
                .step_by(RIM_BINS / 8)
                .map(|b| b.map_or(-1, |(r, _)| (r * 1000.0).round() as i64))
                .collect();
            tracing::info!(target: "thinfer::diag", eye = k, radius_mm = e.radius * 1000.0,
                skin = skin.len(), filled, ?rhos_mm, "eye rim trace");
            // A bin between sparse vertices can be empty: the trace goes on
            // past it; most of the way around must be seen.
            if filled * 4 < RIM_BINS * 3 {
                return None;
            }
            let mut ordered: Vec<u32> = Vec::with_capacity(RIM_BINS);
            for &(_, v) in nearest.iter().flatten() {
                if ordered.last() != Some(&v) {
                    ordered.push(v);
                }
            }
            if ordered.len() > 1 && ordered.first() == ordered.last() {
                ordered.pop();
            }
            if ordered.len() < 6 {
                return None;
            }
            // The corners: the rim's vertices furthest toward the nose and
            // away from it.
            let along = |v: u32| dot(sub(verts[v as usize], e.center), inward);
            let inner = *ordered
                .iter()
                .max_by(|a, b| along(**a).total_cmp(&along(**b)))?;
            let outer = *ordered
                .iter()
                .min_by(|a, b| along(**a).total_cmp(&along(**b)))?;
            let height = |v: u32| dot(sub(verts[v as usize], e.center), up);
            let at = |v: u32| ordered.iter().position(|&x| x == v).unwrap_or(0);
            let n = ordered.len();
            let walk = |from: usize, to: usize, step: usize| -> Vec<u32> {
                let mut out = vec![ordered[from]];
                let mut i = from;
                while i != to {
                    i = (i + step) % n;
                    out.push(ordered[i]);
                }
                out
            };
            let (i0, i1) = (at(inner), at(outer));
            let a = walk(i0, i1, 1);
            let b = walk(i0, i1, n - 1);
            let mean = |l: &[u32]| l.iter().map(|&v| height(v)).sum::<f64>() / l.len() as f64;
            let (upper, lower) = if mean(&a) > mean(&b) { (a, b) } else { (b, a) };
            Some(Rim { upper, lower })
        })
        .collect()
}

/// The tissue stands this far off the eyeball (m), in front of it.
const STANDOFF: f64 = 0.0001;
/// The caruncle's visible half-extents (m): along the rim, up, and off
/// the eyeball (its mound in the inner corner, ~3 x 2.4 mm).
const CARUNCLE: [f64; 3] = [0.0015, 0.0012, 0.0006];

/// The caruncle layer over every eye with a rim, in the person's mucosa
/// color (linear RGB).
pub fn layers(data: &AnnyData, verts: &[V3], eyes: &[Eye], mucosa: [f32; 3]) -> Vec<Layer> {
    let rims = rims(data, verts, eyes);
    let mut caruncle = empty("caruncle", mucosa);
    for (e, rim) in eyes.iter().zip(&rims) {
        let Some(rim) = rim else { continue };
        mound(&mut caruncle, data, verts, e, rim);
    }
    let rimmed = rims.iter().filter(|r| r.is_some()).count();
    tracing::info!(target: "thinfer::diag", eyes = eyes.len(), rimmed,
        rim_lens = ?rims.iter().map(|r| r.as_ref().map(|r| (r.upper.len(), r.lower.len()))).collect::<Vec<_>>(),
        "eye tissue");
    [caruncle]
        .into_iter()
        .filter(|l| !l.tris.is_empty())
        .collect()
}

/// A tear-film-wet mucosa: the cornea's clear coat over a matte base.
fn empty(name: &str, mucosa: [f32; 3]) -> Layer {
    Layer {
        motion: None,
        name: name.into(),
        positions: Vec::new(),
        uvs: Vec::new(),
        colors: Vec::new(),
        tris: Vec::new(),
        skin: Vec::new(),
        normals: Vec::new(),
        tangents: Vec::new(),
        anchor: Vec::new(),
        hides: Vec::new(),
        look: Look {
            material: Material {
                name: name.into(),
                color: [mucosa[0], mucosa[1], mucosa[2], 1.0],
                roughness: 0.55,
                clearcoat: Some(0.02),
                ..Material::default()
            },
            texture: None,
            normal: None,
            roughness: None,
        },
    }
}

fn unit(v: V3) -> V3 {
    scale(v, 1.0 / norm(v).max(1e-12))
}

/// The point on (just off) the eyeball in direction `u`.
fn on_ball(e: &Eye, u: V3) -> V3 {
    add(e.center, scale(u, e.radius + STANDOFF))
}

/// The direction (from the eye's center) of the eyeball's point behind `p`
/// as the front sees it: along the gaze, not toward the center (the lids'
/// corners stand well in front of the ball; toward the center put the
/// caruncle ~3 mm in from the corner, beside the iris). Past the ball's
/// silhouette, its rim.
fn behind(e: &Eye, p: V3) -> V3 {
    let gaze = [0.0, -1.0, 0.0];
    let d = sub(p, e.center);
    let side = sub(d, scale(gaze, dot(d, gaze)));
    let rho = norm(side).min(e.radius);
    let ahead = (e.radius * e.radius - rho * rho).max(0.0).sqrt();
    unit(add(scale(unit(side), rho), scale(gaze, ahead)))
}

/// A flattened half-ellipsoid on the eyeball centered on the inner corner:
/// the lids cover its outer half, as they tuck over the caruncle's.
fn mound(l: &mut Layer, data: &AnnyData, verts: &[V3], e: &Eye, rim: &Rim) {
    let (Some(&corner), Some(&next_up), Some(&next_down)) =
        (rim.upper.first(), rim.upper.get(1), rim.lower.get(1))
    else {
        return;
    };
    let mid = behind(e, verts[corner as usize]);
    // Its frame: toward the corner (from its neighbours on the rim, along
    // the eyeball), up, off the eyeball.
    let off = mid;
    let p = |v: u32| verts[v as usize];
    let into = sub(p(corner), scale(add(p(next_up), p(next_down)), 0.5));
    let along = unit(sub(into, scale(off, dot(into, off))));
    let up = unit(cross(off, along));
    let up = if up[2] < 0.0 { scale(up, -1.0) } else { up };
    let anchor = vec![(corner, 0.5), (next_up, 0.25), (next_down, 0.25)];
    let (rings, segs) = (4u32, 12u32);
    let base = l.positions.len() as u32;
    let center = on_ball(e, mid);
    for i in 0..=rings {
        // 0 = the top of the mound, `rings` = its rim on the eyeball.
        let th = std::f64::consts::FRAC_PI_2 * i as f64 / rings as f64;
        for j in 0..segs {
            let ph = std::f64::consts::TAU * j as f64 / segs as f64;
            let (x, y, z) = (th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos());
            let p = add(
                center,
                add(
                    add(scale(along, CARUNCLE[0] * x), scale(up, CARUNCLE[1] * y)),
                    scale(off, CARUNCLE[2] * z),
                ),
            );
            let nrm = unit(add(
                add(scale(along, x / CARUNCLE[0]), scale(up, y / CARUNCLE[1])),
                scale(off, z / CARUNCLE[2]),
            ));
            l.positions.push(p);
            l.normals.push(nrm);
            l.uvs
                .push([j as f64 / segs as f64, i as f64 / rings as f64]);
            l.skin.push(data.skin[corner as usize].clone());
            l.anchor.push(anchor.clone());
        }
    }
    for i in 0..rings {
        for j in 0..segs {
            let a = base + i * segs + j;
            let b = base + i * segs + (j + 1) % segs;
            let (c, d) = (a + segs, b + segs);
            face_out(l, e, [a, c, b]);
            face_out(l, e, [b, c, d]);
        }
    }
}

/// Push a triangle wound to face away from the eye's center.
fn face_out(l: &mut Layer, e: &Eye, t: [u32; 3]) {
    let p = |i: u32| l.positions[i as usize];
    let g = cross(sub(p(t[1]), p(t[0])), sub(p(t[2]), p(t[0])));
    let c = scale(add(add(p(t[0]), p(t[1])), p(t[2])), 1.0 / 3.0);
    let t = if dot(g, sub(c, e.center)) < 0.0 {
        [t[0], t[2], t[1]]
    } else {
        t
    };
    l.tris.push(t);
}
