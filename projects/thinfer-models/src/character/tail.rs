//! A ponytail's rig (or any long, thin part hung off the body, such as a
//! costume's tail): a chain of joints down the tail, posed per frame by a
//! simulated chain, so the tail swings and falls as the head moves (a
//! cartwheel turns it over; skinned to the head it stood up off the crown
//! upside down). The joints are plain children of the head with their own
//! animation, so the tail moves the same in any glTF viewer.
//!
//! The chain: points along the tail's rest centerline, the first held at
//! the band. Per step each point moves by its velocity and gravity (Verlet),
//! loses speed to the air, keeps its segment's length, and stays out of the
//! head and the upper body. Near the band the bundle is held: each step,
//! each point is pulled toward its rest place on the head by a share
//! falling off as `exp(-s / hold)` with its distance `s` from the band over
//! the length the band holds it out ([`Tail::hold`]); past a few of those it
//! hangs free (a pendulum chain).

use crate::anny::AnnyData;
use crate::anny::geom::{M3, V3, add, cross, dot, mat_mul, mat_vec, norm, quat_mat, scale, sub};
use crate::anny::model::{Body, Rigid, pose};

use super::hair::Tail;

/// Joint spacing along the tail (m).
const SEGMENT: f64 = 0.04;
/// Gravity (m/s^2), down in [`pose`]'s space (Y up).
const GRAVITY: V3 = [0.0, -9.81, 0.0];
/// Air drag's time constant (s): a swinging tail of hair settles in about a
/// second.
const DRAG: f64 = 0.5;
/// Steps per frame (a 30 fps frame is too coarse a step for a chain).
const SUBSTEPS: usize = 8;
/// Length and collision passes per step.
const PASSES: usize = 4;
/// Clearance (m) the tail keeps off the body, past its own radius.
const CLEAR: f64 = 0.005;

fn unit(v: V3) -> V3 {
    scale(v, 1.0 / norm(v).max(1e-12))
}

fn bone(data: &AnnyData, name: &str) -> Option<usize> {
    data.bone_labels.iter().position(|b| b == name)
}

/// The smallest rotation taking unit `a` onto unit `b`.
fn between(a: V3, b: V3) -> M3 {
    let c = dot(a, b).clamp(-1.0, 1.0);
    let ax = cross(a, b);
    let s = norm(ax);
    if s < 1e-9 {
        return crate::anny::geom::I3;
    }
    let (sh, ch) = (s.atan2(c) * 0.5).sin_cos();
    let ax = scale(ax, 1.0 / s);
    quat_mat([ax[0] * sh, ax[1] * sh, ax[2] * sh, ch])
}

/// The point of segment `a`-`b` nearest `p`, and its parameter.
fn closest(p: V3, a: V3, b: V3) -> (V3, f64) {
    let ab = sub(b, a);
    let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
    (add(a, scale(ab, t)), t)
}

/// How far (m) past the skin a worn mesh's vertex is off the body: twice
/// the heaviest garment's standoff (a winter coat's 2.5 cm), so no fitted
/// clothing counts.
const OFF_BODY: f64 = 0.05;
/// How much longer than wide a part hung off the body is to swing as a
/// chain (a tail); flatter or rounder ones (wings, a bow) stay rigid.
const SLENDER: f64 = 4.0;

/// A worn mesh hung off the body (Anny frame `positions`), long and thin,
/// as a costume's tail is: most of it off the body, its extent along its
/// main axis [`SLENDER`] times its spread across. Its centerline from where
/// it meets the body (its vertices nearest the skin) out, a point every
/// half [`SEGMENT`] of distance from there, and its radius (its vertices'
/// mean distance from the centerline).
pub fn hung_line(body: &Body, positions: &[V3]) -> Option<(Vec<V3>, f64)> {
    if positions.len() < 8 {
        return None;
    }
    // Each vertex's distance from the skin (the nearest body vertex; a
    // sparse sample of the body is near enough at this scale).
    let step = (body.vertices.len() / 4000).max(1);
    let skin: Vec<V3> = body.vertices.iter().step_by(step).copied().collect();
    let gap: Vec<f64> = positions
        .iter()
        .map(|p| {
            skin.iter()
                .map(|q| norm(sub(*p, *q)))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let off = gap.iter().filter(|&&g| g > OFF_BODY).count();
    if 2 * off < positions.len() {
        return None;
    }
    // Its spread: the covariance's largest and next eigenvalues.
    let n = positions.len() as f64;
    let c = positions
        .iter()
        .fold([0.0; 3], |a, p| add(a, scale(*p, 1.0 / n)));
    let mut cov = [[0.0; 3]; 3];
    for p in positions {
        let d = sub(*p, c);
        for (i, row) in cov.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v += d[i] * d[j] / n;
            }
        }
    }
    let flat: Vec<f64> = cov.iter().flatten().copied().collect();
    let (vals, _) = super::correctives::sym_eigen(&flat, 3);
    // Along a curved tail the spread is its bend as well as its width;
    // the ratio still sets a tube apart from a sheet.
    if vals[0] < SLENDER * SLENDER * vals[1].max(1e-12) {
        return None;
    }
    // Where it meets the body: its vertices within a centimetre of the
    // nearest.
    let least = gap.iter().copied().fold(f64::INFINITY, f64::min);
    let base: Vec<V3> = positions
        .iter()
        .zip(&gap)
        .filter(|&(_, &g)| g <= least + 0.01)
        .map(|(p, _)| *p)
        .collect();
    let root = base
        .iter()
        .fold([0.0; 3], |a, p| add(a, scale(*p, 1.0 / base.len() as f64)));
    // Rings at each half segment out from the root, their centroids.
    let bin = 0.5 * SEGMENT;
    let far = positions
        .iter()
        .map(|p| norm(sub(*p, root)))
        .fold(0.0, f64::max);
    let rings = (far / bin).ceil() as usize + 1;
    let mut sums = vec![([0.0; 3], 0usize); rings];
    for p in positions {
        let k = ((norm(sub(*p, root)) / bin) as usize).min(rings - 1);
        sums[k].0 = add(sums[k].0, *p);
        sums[k].1 += 1;
    }
    let mut line = vec![root];
    line.extend(
        sums.iter()
            .filter(|s| s.1 > 0)
            .map(|s| scale(s.0, 1.0 / s.1 as f64))
            .skip(1),
    );
    // Its radius: each vertex's distance from the nearest centerline
    // segment.
    let radius = positions
        .iter()
        .map(|p| {
            line.windows(2)
                .map(|w| norm(sub(*p, closest(*p, w[0], w[1]).0)))
                .fold(f64::INFINITY, f64::min)
        })
        .sum::<f64>()
        / n;
    Some((line, radius))
}

/// A ponytail's (or hung part's) joints on a rest body (Anny frame).
#[derive(Clone, Debug)]
pub struct TailRig {
    /// The bone the tail hangs from (a ponytail's head), the joints'
    /// parent.
    pub parent: usize,
    /// The joints along the tail, the first at the band.
    pub points: Vec<V3>,
    /// Each joint's distance (m) along the tail from the band.
    along: Vec<f64>,
    hold: f64,
    radius: f64,
    /// The parent's ellipsoid (a ponytail's head), in its rest frame.
    ellipsoid: Option<(V3, V3)>,
    /// The body's capsules it swings clear of (bones from, to) and their
    /// radii.
    capsules: Vec<(usize, usize, f64)>,
}

/// `line` resampled every [`SEGMENT`]: the points and each one's distance
/// along it.
fn resample(line: &[V3]) -> Option<(Vec<V3>, Vec<f64>)> {
    let mut points = vec![*line.first()?];
    let mut along = vec![0.0];
    let mut s = 0.0;
    let mut next = SEGMENT;
    for w in line.windows(2) {
        let l = norm(sub(w[1], w[0]));
        while next <= s + l && l > 1e-9 {
            points.push(add(w[0], scale(sub(w[1], w[0]), (next - s) / l)));
            along.push(next);
            next += SEGMENT;
        }
        s += l;
    }
    (points.len() >= 3).then_some((points, along))
}

/// Capsules along bone pairs, each its skin's radius.
fn capsules(data: &AnnyData, body: &Body, pairs: &[(&str, &str)]) -> Vec<(usize, usize, f64)> {
    pairs
        .iter()
        .filter_map(|(a, b)| {
            let (a, b) = (bone(data, a)?, bone(data, b)?);
            Some((a, b, super::skirt::limb_radius(data, body, a, b)))
        })
        .collect()
}

impl TailRig {
    pub fn new(data: &AnnyData, body: &Body, tail: &Tail) -> Option<TailRig> {
        let (points, along) = resample(&tail.line)?;
        Some(TailRig {
            parent: bone(data, "Head")?,
            points,
            along,
            hold: tail.hold,
            radius: tail.radius,
            ellipsoid: Some(tail.head),
            capsules: capsules(data, body, &[("Spine2", "Neck1"), ("Neck1", "Head")]),
        })
    }

    /// A part hung off the pelvis (a costume's tail) along `line` from where
    /// it is fixed, `radius` thick: it swings clear of the legs (it hangs
    /// from the pelvis's skin, which it may brush).
    /// A stuffed tube holds its own shape over about its thickness, past
    /// which it hangs.
    pub fn hung(data: &AnnyData, body: &Body, line: &[V3], radius: f64) -> Option<TailRig> {
        let (points, along) = resample(line)?;
        Some(TailRig {
            parent: bone(data, "Hips")?,
            points,
            along,
            hold: 2.0 * radius,
            radius,
            ellipsoid: None,
            capsules: capsules(
                data,
                body,
                &[
                    ("LeftLeg", "LeftShin"),
                    ("RightLeg", "RightShin"),
                    ("LeftShin", "LeftFoot"),
                    ("RightShin", "RightFoot"),
                ],
            ),
        })
    }

    /// The joints' rest poses (Anny frame): unturned, at their points.
    pub fn rest(&self) -> Vec<Rigid> {
        self.points
            .iter()
            .map(|&t| Rigid {
                r: crate::anny::geom::I3,
                t,
            })
            .collect()
    }

    /// Reweight the tail's vertices among `positions` (a hair cards layer)
    /// onto the joints, numbered from `first`: those within the bundle's
    /// reach of the centerline past the band, between the two joints about
    /// them. The rest keep their weights.
    pub fn skin(&self, positions: &[V3], skin: &mut [Vec<(u32, f32)>], first: u32) {
        let reach = 1.5 * self.radius;
        for (p, s) in positions.iter().zip(skin.iter_mut()) {
            let mut best: Option<(f64, usize, f64)> = None;
            for k in 0..self.points.len() - 1 {
                let (c, t) = closest(*p, self.points[k], self.points[k + 1]);
                let d = norm(sub(*p, c));
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, k, t));
                }
            }
            let Some((d, k, t)) = best else { continue };
            // Before the band (t = 0 on the first segment, off its start):
            // the head's, as gathered.
            if d > reach || (k == 0 && t <= 0.0) {
                continue;
            }
            let f = t as f32;
            *s = vec![(first + k as u32, 1.0 - f), (first + k as u32 + 1, f)];
            s.retain(|&(_, w)| w > 1e-4);
        }
    }

    /// The joints' posed world poses ([`pose`]'s space) for every frame of
    /// a clip at `fps`, in air moving at `air` (m/s, that space; one per
    /// frame, a gusting wind's).
    pub fn animate(
        &self,
        data: &AnnyData,
        body: &Body,
        frames: &[Vec<Rigid>],
        fps: f32,
        air: &[V3],
    ) -> Vec<Vec<Rigid>> {
        let n = self.points.len();
        let dt = 1.0 / (fps.max(1.0) as f64 * SUBSTEPS as f64);
        let keep = (-dt / DRAG).exp();
        let lengths: Vec<f64> = (0..n - 1)
            .map(|k| norm(sub(self.points[k + 1], self.points[k])))
            .collect();
        // How much of its rest place each point keeps: held at the band,
        // free past the hold.
        let held: Vec<f64> = self
            .along
            .iter()
            .map(|&s| (-s / self.hold.max(1e-6)).exp())
            .collect();
        let mut out = Vec::with_capacity(frames.len());
        let mut state: Option<(Vec<V3>, Vec<V3>)> = None;
        let mut prev_tr: Option<Rigid> = None;
        let floor = super::clip_ground(data, body, frames);
        for (f, d) in frames.iter().enumerate() {
            let air = air.get(f).copied().unwrap_or([0.0; 3]);
            let (world, tr) = pose(data, body, d);
            let th = tr[self.parent];
            let (mut cur, mut old) = state.take().unwrap_or_else(|| {
                let p: Vec<V3> = self.points.iter().map(|&q| th.apply(q)).collect();
                (p.clone(), p)
            });
            let from = prev_tr.unwrap_or(th);
            for step in 1..=SUBSTEPS {
                // The head between the last frame and this one.
                let a = step as f64 / SUBSTEPS as f64;
                let root = add(
                    scale(from.apply(self.points[0]), 1.0 - a),
                    scale(th.apply(self.points[0]), a),
                );
                for k in 1..n {
                    // Drag settles the point to the air's velocity.
                    let still = scale(air, dt);
                    let v = add(still, scale(sub(sub(cur[k], old[k]), still), keep));
                    old[k] = cur[k];
                    cur[k] = add(add(cur[k], v), scale(GRAVITY, dt * dt));
                }
                old[0] = cur[0];
                cur[0] = root;
                for k in 1..n {
                    let rest = th.apply(self.points[k]);
                    cur[k] = add(cur[k], scale(sub(rest, cur[k]), held[k]));
                }
                // Each point's correction this step.
                let mut moved = vec![[0.0; 3]; n];
                for _ in 0..PASSES {
                    for k in 1..n {
                        // The segment's length, from the point before it.
                        let was = cur[k];
                        let dir = unit(sub(cur[k], cur[k - 1]));
                        cur[k] = add(cur[k - 1], scale(dir, lengths[k - 1]));
                        cur[k] = self.collide(cur[k], &world, &th, floor);
                        moved[k] = add(moved[k], sub(cur[k], was));
                    }
                }
                // Follow-the-leader moves each point by the next one's pull
                // too, which Verlet would keep as speed (a whip the root's
                // every move cracks): each point's velocity loses the
                // correction its successor took (Mueller et al. 2012,
                // "Fast Simulation of Inextensible Hair and Fur", DFTL).
                for k in 1..n - 1 {
                    old[k] = add(old[k], moved[k + 1]);
                }
            }
            prev_tr = Some(th);
            // The joints' world poses: the head's turn, then each segment's
            // swing from its rest direction.
            let poses = (0..n)
                .map(|k| {
                    let (a, b) = if k + 1 < n { (k, k + 1) } else { (k - 1, k) };
                    let rest = unit(mat_vec(&th.r, sub(self.points[b], self.points[a])));
                    let now = unit(sub(cur[b], cur[a]));
                    Rigid {
                        r: mat_mul(&between(rest, now), &th.r),
                        t: cur[k],
                    }
                })
                .collect();
            out.push(poses);
            state = Some((cur, old));
        }
        out
    }

    /// `p` out of the parent's ellipsoid and the body's capsules.
    fn collide(&self, p: V3, world: &[Rigid], th: &Rigid, floor: f64) -> V3 {
        let mut p = p;
        let clear = self.radius * 0.5 + CLEAR;
        // The head, in its rest frame: the ellipsoid grown by the clearance.
        if let Some((c, r)) = self.ellipsoid {
            let local = th.inverse().apply(p);
            let rel = sub(local, c);
            let grown = [r[0] + clear, r[1] + clear, r[2] + clear];
            let q = [rel[0] / grown[0], rel[1] / grown[1], rel[2] / grown[2]];
            let m = norm(q);
            if m < 1.0 && m > 1e-9 {
                let out = add(c, [rel[0] / m, rel[1] / m, rel[2] / m]);
                p = th.apply(out);
            }
        }
        for &(a, b, rad) in &self.capsules {
            let (q, _) = closest(p, world[a].t, world[b].t);
            let off = sub(p, q);
            let d = norm(off);
            let need = rad + clear;
            if d < need && d > 1e-9 {
                p = add(q, scale(off, need / d));
            }
        }
        // On the floor, not through it.
        p[1] = p[1].max(floor + clear);
        p
    }
}
