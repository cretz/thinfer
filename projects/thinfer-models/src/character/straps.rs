//! Overall straps: each strap runs taut from the bib's top corner over the
//! shoulder down to the back panel. Skinned to the skin under it a strap
//! moved as paint does: reaching forward swung the shoulder blade's skin,
//! and the back strap with it, out sideways across the back; skinned to the
//! rib cage it sank under the shoulder as the shoulder came up.
//!
//! Here each strap is a chain of joints whose ends ride the skin under them
//! (the bib's corner, the back panel's top) and whose middle is, per frame,
//! the shortest path between them that keeps off the skin: each point stays
//! on the outside of the tangent plane at the strap's skin point nearest it
//! (a convex body's tangent planes lie outside it), and is pulled to the middle of its
//! neighbors until the chain settles (a taut strap is the shortest path).
//! The joints are plain children of the chest with their own animation, so
//! the straps move the same in any glTF viewer.

use crate::anny::AnnyData;
use crate::anny::geom::{
    I3, M3, V3, add, cross, dot, mat_mul, mat_vec, norm, scale, sub, transpose,
};
use crate::anny::model::{Body, Rigid, pose};

/// Joint spacing along a strap (m).
const SEGMENT: f64 = 0.03;

fn unit(v: V3) -> V3 {
    scale(v, 1.0 / norm(v).max(1e-12))
}

/// The frame (columns: along, out, across) of a strap running along
/// `along` with `out` its outward normal.
fn frame(along: V3, out: V3) -> M3 {
    let t = unit(along);
    let n = unit(sub(out, scale(t, dot(out, t))));
    let b = cross(t, n);
    [[t[0], n[0], b[0]], [t[1], n[1], b[1]], [t[2], n[2], b[2]]]
}

fn closest_t(p: V3, a: V3, b: V3) -> (f64, f64) {
    let ab = sub(b, a);
    let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
    (norm(sub(p, add(a, scale(ab, t)))), t)
}

/// One strap: its points from the bib's corner over the shoulder to the
/// back (Anny frame), each one's skin and the skin's outward normal there.
#[derive(Clone, Debug)]
struct Strap {
    points: Vec<V3>,
    skin: Vec<Vec<(u32, f32)>>,
    normals: Vec<V3>,
}

/// The straps of an overalls layer on a rest body.
#[derive(Clone, Debug)]
pub struct StrapsRig {
    /// The chest bone, the joints' parent.
    pub chest: usize,
    straps: Vec<Strap>,
    /// Which of the layer's vertices are a strap's (strap alone covers).
    on: Vec<bool>,
}

impl StrapsRig {
    /// The straps among a layer's `positions` (`skin` its weights, `normals`
    /// the skin's outward normals under them): `on` marks the vertices a
    /// strap alone covers, `front` those on the body's front. A strap runs
    /// from front to back over its side's shoulder.
    pub fn new(
        data: &AnnyData,
        positions: &[V3],
        skin: &[Vec<(u32, f32)>],
        normals: &[V3],
        on: Vec<bool>,
        front: &dyn Fn(V3) -> bool,
    ) -> Option<StrapsRig> {
        let chest = data.bone_labels.iter().position(|b| b == "Chest")?;
        let mut straps = Vec::new();
        for side in [-1.0f64, 1.0] {
            let mine: Vec<usize> = (0..positions.len())
                .filter(|&i| on[i] && positions[i][0] * side > 0.0)
                .collect();
            if mine.len() < 3 {
                continue;
            }
            let top = mine
                .iter()
                .map(|&i| positions[i][2])
                .fold(f64::NEG_INFINITY, f64::max);
            let low = mine
                .iter()
                .map(|&i| positions[i][2])
                .fold(f64::INFINITY, f64::min);
            // Front points by rising height, back points by falling height
            // (a strap does not fold back on itself).
            let key = |i: usize| {
                let p = positions[i];
                let up = p[2] - low;
                if front(p) { up } else { 2.0 * (top - low) - up }
            };
            let span = 2.0 * (top - low);
            let bins = ((span / SEGMENT).round() as usize).max(2);
            let mut points = Vec::new();
            let mut skins = Vec::new();
            let mut norms = Vec::new();
            for b in 0..=bins {
                let at = span * b as f64 / bins as f64;
                let band: Vec<usize> = mine
                    .iter()
                    .copied()
                    .filter(|&i| (key(i) - at).abs() <= 0.5 * span / bins as f64)
                    .collect();
                if band.is_empty() {
                    continue;
                }
                let n = band.len() as f64;
                let c = band
                    .iter()
                    .fold([0.0; 3], |a, &i| add(a, scale(positions[i], 1.0 / n)));
                let nearest = band
                    .iter()
                    .copied()
                    .min_by(|&a, &b| {
                        norm(sub(positions[a], c)).total_cmp(&norm(sub(positions[b], c)))
                    })
                    .unwrap_or(band[0]);
                let nm = unit(band.iter().fold([0.0; 3], |a, &i| add(a, normals[i])));
                points.push(c);
                skins.push(skin[nearest].clone());
                norms.push(nm);
            }
            if points.len() >= 3 {
                straps.push(Strap {
                    points,
                    skin: skins,
                    normals: norms,
                });
            }
        }
        (!straps.is_empty()).then_some(StrapsRig { chest, straps, on })
    }

    /// The joints, strap by strap (rest poses, Anny frame).
    pub fn rest(&self) -> Vec<Rigid> {
        self.straps
            .iter()
            .flat_map(|s| s.points.iter())
            .map(|&t| Rigid { r: I3, t })
            .collect()
    }

    /// Reweight the strap vertices among `positions` onto the joints,
    /// numbered from `first` in [`Self::rest`]'s order: each onto its
    /// strap's nearest segment, between its two joints.
    pub fn skin(&self, positions: &[V3], skin: &mut [Vec<(u32, f32)>], first: u32) {
        let mut base = Vec::with_capacity(self.straps.len());
        let mut at = first;
        for s in &self.straps {
            base.push(at);
            at += s.points.len() as u32;
        }
        for (i, (p, w)) in positions.iter().zip(skin.iter_mut()).enumerate() {
            if !self.on[i] {
                continue;
            }
            let mut best: Option<(f64, u32, f32)> = None;
            for (si, s) in self.straps.iter().enumerate() {
                for k in 0..s.points.len() - 1 {
                    let (d, t) = closest_t(*p, s.points[k], s.points[k + 1]);
                    if best.is_none_or(|b| d < b.0) {
                        best = Some((d, base[si] + k as u32, t as f32));
                    }
                }
            }
            if let Some((_, j, t)) = best {
                *w = vec![(j, 1.0 - t), (j + 1, t)];
                w.retain(|&(_, x)| x > 1e-4);
            }
        }
    }

    /// The joints' posed world poses ([`pose`]'s space), strap by strap, for
    /// every frame of a clip.
    pub fn animate(&self, data: &AnnyData, body: &Body, frames: &[Vec<Rigid>]) -> Vec<Vec<Rigid>> {
        // A point's skin place and its skin's blended turn in a frame's
        // pose (skinning's own linear part, which carries the normals: the
        // dominant bone's alone, the neck's near it, tipped the strap's
        // planes as the head bowed).
        let place = |tr: &[Rigid], w: &[(u32, f32)], p: V3| -> (V3, M3) {
            let mut q = [0.0; 3];
            let mut m = [[0.0; 3]; 3];
            for &(b, wt) in w {
                let t = &tr[b as usize];
                q = add(q, scale(t.apply(p), wt as f64));
                for (row, r) in m.iter_mut().zip(&t.r) {
                    for (x, y) in row.iter_mut().zip(r) {
                        *x += y * wt as f64;
                    }
                }
            }
            (q, m)
        };
        frames
            .iter()
            .map(|d| {
                let (_, tr) = pose(data, body, d);
                let mut poses = Vec::new();
                for s in &self.straps {
                    let n = s.points.len();
                    let track: Vec<(V3, M3)> = (0..n)
                        .map(|k| place(&tr, &s.skin[k], s.points[k]))
                        .collect();
                    let planes: Vec<V3> = (0..n)
                        .map(|k| unit(mat_vec(&track[k].1, s.normals[k])))
                        .collect();
                    let mut x: Vec<V3> = track.iter().map(|t| t.0).collect();
                    // Midpoint sweeps settle a chain of n in about n^2.
                    for _ in 0..n * n {
                        for k in 1..n - 1 {
                            let mid = scale(add(x[k - 1], x[k + 1]), 0.5);
                            // Off the skin where it now lies: the nearest
                            // skin point's tangent plane (a strap slides).
                            let j = (0..n)
                                .min_by(|&a, &b| {
                                    norm(sub(mid, track[a].0))
                                        .total_cmp(&norm(sub(mid, track[b].0)))
                                })
                                .unwrap_or(k);
                            let below = dot(sub(mid, track[j].0), planes[j]);
                            x[k] = if below < 0.0 {
                                sub(mid, scale(planes[j], below))
                            } else {
                                mid
                            };
                        }
                    }
                    // Each joint's turn: the strap's own frame (along it,
                    // out off the skin) at rest onto the frame now. (The
                    // dominant bone's turn swung a strap's width into the
                    // body where the neck weighs most.)
                    let near = |p: V3| {
                        (0..n)
                            .min_by(|&a, &b| {
                                norm(sub(p, track[a].0)).total_cmp(&norm(sub(p, track[b].0)))
                            })
                            .unwrap_or(0)
                    };
                    for k in 0..n {
                        let (a, b) = if k + 1 < n { (k, k + 1) } else { (k - 1, k) };
                        let rest = frame(sub(s.points[b], s.points[a]), s.normals[k]);
                        let now = frame(sub(x[b], x[a]), planes[near(x[k])]);
                        poses.push(Rigid {
                            r: mat_mul(&now, &transpose(&rest)),
                            t: x[k],
                        });
                    }
                }
                poses
            })
            .collect()
    }
}
