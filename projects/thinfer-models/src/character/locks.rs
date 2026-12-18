//! Loose hair's motion: chains of joints down the hanging hair, a ring of
//! locks around the head, each swinging its sector of the hair as the body
//! moves. Skinned to the head, neck and chest alone, long hair stayed as it
//! hung through a spin (a wig); here it lags a turn, flares out in a twirl
//! and swings back. The joints are plain children of the head with their
//! own animation, so the hair moves the same in any glTF viewer.
//!
//! Each lock is one chain (Verlet), its root held at its rest place on the
//! head. Its rest drape is where gravity and the body leave it, so each
//! segment's own "down" is its rest direction (the bone it rests on turns
//! it): a segment hangs along it under `g` as a pendulum does, the chain
//! keeps its lengths, and inertia does the rest: a spin flings the lock out
//! from the root down as one curve, a stop swings it on. Near the root a
//! hair holds its own shape before it bends under its weight: each point
//! keeps its rest place by `exp(-s / BEND)`, `BEND` a hair's gravity bending
//! length from its fiber's measured stiffness, thickness and density. Drag
//! settles the hair to the air; no point goes deeper into the body (its
//! capsules) than its rest place.

use crate::anny::AnnyData;
use crate::anny::geom::{M3, V3, add, cross, dot, mat_mul, norm, quat_mat, scale, sub};
use crate::anny::model::{Body, Rigid, pose};

/// Locks around the head.
pub const LOCKS: usize = 12;
/// Joint spacing down a lock (m).
const SEGMENT: f64 = 0.04;
/// Gravity (m/s^2).
const G: f64 = 9.81;
/// Air drag's time constant (s): a swinging lock settles in about a second.
const DRAG: f64 = 0.5;
/// How long (s) still hair is left to settle in the wind: ten of the drag's
/// time constants (it keeps e^-10 of the way still to go).
const SETTLE: f64 = 10.0 * DRAG;
/// Steps per frame.
const SUBSTEPS: usize = 8;
/// Length and collision passes per step.
const PASSES: usize = 4;
/// A hair fiber's Young's modulus (Pa; keratin, measured on human hair).
const FIBER_E: f64 = 3.9e9;
/// A hair fiber's diameter (m; human scalp hair runs 50 to 100 um).
const FIBER_D: f64 = 70e-6;
/// A hair fiber's density (kg/m^3).
const FIBER_RHO: f64 = 1320.0;

/// The length (m) over which a hair holds its shape before it bends under
/// its own weight: `(EI / (rho A g))^(1/3) = (E d^2 / (16 rho g))^(1/3)`
/// (about 4.5 cm).
fn bend() -> f64 {
    (FIBER_E * FIBER_D * FIBER_D / (16.0 * FIBER_RHO * G)).cbrt()
}
/// Clearance (m) a lock keeps off the body.
const CLEAR: f64 = 0.01;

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

fn closest(p: V3, a: V3, b: V3) -> V3 {
    let ab = sub(b, a);
    let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
    add(a, scale(ab, t))
}

/// One lock: its points down the hair (Anny frame, the first its root on
/// the hang line), each one's distance down it, and the skin it rests on.
#[derive(Clone, Debug)]
struct Lock {
    points: Vec<V3>,
    along: Vec<f64>,
    skin: Vec<Vec<(u32, f32)>>,
}

/// A lock's rest places in a frame's pose: per point, where it rests and
/// the turn of the bone it rests on most.
type LockRest = Vec<(V3, M3)>;

/// Loose hair's locks on a rest body.
#[derive(Clone, Debug)]
pub struct LocksRig {
    /// The head bone, the joints' parent.
    pub head: usize,
    locks: Vec<Lock>,
    hang: f64,
    capsules: Vec<(usize, usize, f64)>,
    /// The head's ellipsoid (center, radii; rest frame).
    skull: (V3, V3),
}

impl LocksRig {
    /// The locks of the hair below `hang` (Anny z: where it leaves the
    /// skull) among `positions` (a hair cards layer, `skin` its weights),
    /// around the vertical through the head's ellipsoid (`skull`: center,
    /// radii), which they swing clear of.
    pub fn new(
        data: &AnnyData,
        body: &Body,
        positions: &[V3],
        skin: &[Vec<(u32, f32)>],
        skull: (V3, V3),
        hang: f64,
    ) -> Option<LocksRig> {
        let axis = [skull.0[0], skull.0[1]];
        let head = bone(data, "Head")?;
        let sector = |p: &V3| {
            let a = (p[1] - axis[1])
                .atan2(p[0] - axis[0])
                .rem_euclid(std::f64::consts::TAU);
            ((a / std::f64::consts::TAU * LOCKS as f64).floor() as usize) % LOCKS
        };
        let mut locks = Vec::new();
        for k in 0..LOCKS {
            let mine: Vec<usize> = (0..positions.len())
                .filter(|&i| positions[i][2] < hang && sector(&positions[i]) == k)
                .collect();
            if mine.is_empty() {
                continue;
            }
            let low = mine
                .iter()
                .map(|&i| positions[i][2])
                .fold(f64::INFINITY, f64::min);
            // The lock's centerline: its hair's mean place at each height,
            // from the hang line down (each joint where most of its hair is).
            let mut points = Vec::new();
            let mut z = hang;
            while z > low {
                let band: Vec<usize> = mine
                    .iter()
                    .copied()
                    .filter(|&i| (positions[i][2] - z).abs() < 0.5 * SEGMENT)
                    .collect();
                if !band.is_empty() {
                    let n = band.len() as f64;
                    let c = band
                        .iter()
                        .fold([0.0; 3], |a, &i| add(a, scale(positions[i], 1.0 / n)));
                    points.push(c);
                }
                z -= SEGMENT;
            }
            if points.len() < 3 {
                continue;
            }
            let mut along = vec![0.0];
            for w in points.windows(2) {
                along.push(along[along.len() - 1] + norm(sub(w[1], w[0])));
            }
            // Each point rests on the skin of the hair vertex nearest it.
            let lock_skin = points
                .iter()
                .map(|p| {
                    let i = mine
                        .iter()
                        .copied()
                        .min_by(|&a, &b| {
                            norm(sub(positions[a], *p)).total_cmp(&norm(sub(positions[b], *p)))
                        })
                        .unwrap_or(0);
                    skin[i].clone()
                })
                .collect();
            locks.push(Lock {
                points,
                along,
                skin: lock_skin,
            });
        }
        if locks.is_empty() {
            return None;
        }
        let capsules = [
            ("Spine2", "Neck1", "Spine2", "Neck1"),
            ("Neck1", "Head", "Neck1", "Head"),
            ("Neck1", "LeftArm", "LeftArm", "LeftForeArm"),
            ("Neck1", "RightArm", "RightArm", "RightForeArm"),
        ]
        .iter()
        .filter_map(|(a, b, ra, rb)| {
            let (a, b) = (bone(data, a)?, bone(data, b)?);
            let (ra, rb) = (bone(data, ra)?, bone(data, rb)?);
            Some((a, b, super::skirt::limb_radius(data, body, ra, rb)))
        })
        .collect();
        Some(LocksRig {
            head,
            locks,
            hang,
            capsules,
            skull,
        })
    }

    /// The joints, lock by lock (rest poses, Anny frame).
    pub fn rest(&self) -> Vec<Rigid> {
        self.locks
            .iter()
            .flat_map(|l| l.points.iter())
            .map(|&t| Rigid {
                r: crate::anny::geom::I3,
                t,
            })
            .collect()
    }

    /// Reweight the hanging hair among `positions` onto the joints, numbered
    /// from `first` in [`Self::rest`]'s order: each vertex below the hang
    /// line onto its sector's lock, between the two joints about its
    /// height, fading in from the hang line over a segment.
    pub fn skin(&self, positions: &[V3], skin: &mut [Vec<(u32, f32)>], first: u32) {
        let mut base = Vec::with_capacity(self.locks.len());
        let mut at = first;
        for l in &self.locks {
            base.push(at);
            at += l.points.len() as u32;
        }
        for (p, s) in positions.iter().zip(skin.iter_mut()) {
            if p[2] >= self.hang {
                continue;
            }
            // Each lock's nearest segment, then the two nearest locks, each
            // by the other's distance (the hair between two locks follows
            // both, so it spreads when they part instead of splitting).
            let mut near: Vec<(f64, usize, usize, f32)> = self
                .locks
                .iter()
                .enumerate()
                .filter_map(|(li, l)| {
                    (0..l.points.len() - 1)
                        .map(|k| {
                            let (a, b) = (l.points[k], l.points[k + 1]);
                            let c = closest(*p, a, b);
                            let t = norm(sub(c, a)) / norm(sub(b, a)).max(1e-9);
                            (norm(sub(*p, c)), li, k, t as f32)
                        })
                        .min_by(|x, y| x.0.total_cmp(&y.0))
                })
                .collect();
            near.sort_by(|x, y| x.0.total_cmp(&y.0));
            near.truncate(2);
            if near.is_empty() {
                continue;
            }
            let total: f64 = near.iter().map(|x| x.0).sum();
            let share = |i: usize| -> f32 {
                if near.len() < 2 || total < 1e-12 {
                    return if i == 0 { 1.0 } else { 0.0 };
                }
                (near[1 - i].0 / total) as f32
            };
            let fade = (((self.hang - p[2]) / SEGMENT).min(1.0)) as f32;
            let mut w: Vec<(u32, f32)> = s.iter().map(|&(b, w)| (b, w * (1.0 - fade))).collect();
            for (i, &(_, li, k, t)) in near.iter().enumerate() {
                let j = base[li] + k as u32;
                let f = fade * share(i);
                w.push((j, f * (1.0 - t)));
                w.push((j + 1, f * t));
            }
            w.retain(|&(_, w)| w > 1e-4);
            *s = w;
        }
    }

    /// The joints' posed world poses ([`pose`]'s space), lock by lock, for
    /// every frame of a clip at `fps`, in air moving at `air` (m/s, that
    /// space, one per frame: drag settles the hair to it).
    pub fn animate(
        &self,
        data: &AnnyData,
        body: &Body,
        frames: &[Vec<Rigid>],
        fps: f32,
        air: &[V3],
    ) -> Vec<Vec<Rigid>> {
        // A point's rest place (and its turn) in a frame's pose: its skin's
        // blend of the bones' moves.
        let place = |tr: &[Rigid], w: &[(u32, f32)], p: V3| -> (V3, M3) {
            let mut q = [0.0; 3];
            let mut best = (0.0f32, 0usize);
            for &(b, wt) in w {
                q = add(q, scale(tr[b as usize].apply(p), wt as f64));
                if wt > best.0 {
                    best = (wt, b as usize);
                }
            }
            (q, tr[best.1].r)
        };
        // Every frame's pose and rest places (per lock, per point).
        let posed: Vec<(Vec<Rigid>, Vec<LockRest>, Rigid)> = frames
            .iter()
            .map(|d| {
                let (world, tr) = pose(data, body, d);
                let head = tr[self.head];
                let rests = self
                    .locks
                    .iter()
                    .map(|l| {
                        (0..l.points.len())
                            .map(|k| place(&tr, &l.skin[k], l.points[k]))
                            .collect()
                    })
                    .collect();
                (world, rests, head)
            })
            .collect();
        self.run(&posed, fps, air)
    }

    /// The hanging hair on the body standing at rest in air moving at `air`
    /// (m/s, the rest frame: Anny's, Z up), settled: each joint's pose
    /// there (rest frame, [`Self::rest`]'s order). A still character's hair
    /// shown in the wind.
    pub fn settle(&self, body: &Body, air: V3) -> Vec<Rigid> {
        // Long past the drag's time to bring the hair to the air.
        const FPS: f32 = 30.0;
        let frames = (SETTLE * FPS as f64).ceil() as usize;
        let world: Vec<Rigid> = body
            .heads
            .iter()
            .map(|&t| Rigid {
                r: crate::anny::geom::I3,
                t,
            })
            .collect();
        let rests: Vec<LockRest> = self
            .locks
            .iter()
            .map(|l| {
                l.points
                    .iter()
                    .map(|&q| (q, crate::anny::geom::I3))
                    .collect()
            })
            .collect();
        let posed = vec![(world, rests, Rigid::IDENTITY); frames.max(1)];
        self.run(&posed, FPS, &vec![air; posed.len()])
            .pop()
            .unwrap_or_default()
    }

    /// Move the hair layer `l` (its joints numbered from `first`) from rest
    /// to where the joints' `poses` (rest frame, [`Self::settle`]'s) carry
    /// it: its points by their weights, its normals and tangents turned
    /// with the joint that carries each most.
    pub fn deform(&self, poses: &[Rigid], l: &mut super::Layer, first: u32) {
        let rest = self.rest();
        let lock = |b: u32| {
            (b as usize)
                .checked_sub(first as usize)
                .filter(|&j| j < poses.len())
        };
        for (i, w) in l.skin.iter().enumerate() {
            let p = l.positions[i];
            let (mut q, mut total) = ([0.0; 3], 0.0);
            let mut most = (0.0f32, None);
            for &(b, wt) in w {
                let moved = match lock(b) {
                    Some(j) => poses[j].apply(sub(p, rest[j].t)),
                    None => p,
                };
                q = add(q, scale(moved, wt as f64));
                total += wt as f64;
                if wt > most.0 {
                    most = (wt, lock(b));
                }
            }
            if total > 1e-9 {
                l.positions[i] = scale(q, 1.0 / total);
            }
            if let (_, Some(j)) = most {
                let r = &poses[j].r;
                for d in [&mut l.normals, &mut l.tangents] {
                    if let Some(v) = d.get_mut(i) {
                        *v = crate::anny::geom::mat_vec(r, *v);
                    }
                }
            }
        }
    }

    /// The lock chains through every frame's pose (`posed`: the bones'
    /// world poses, each lock's rest places, the head's move) at `fps`.
    fn run(
        &self,
        posed: &[(Vec<Rigid>, Vec<LockRest>, Rigid)],
        fps: f32,
        air: &[V3],
    ) -> Vec<Vec<Rigid>> {
        let dt = 1.0 / (fps.max(1.0) as f64 * SUBSTEPS as f64);
        // How much of its rest place each point keeps: held at the root,
        // free past the hair's bending length.
        let hold: Vec<Vec<f64>> = self
            .locks
            .iter()
            .map(|l| l.along.iter().map(|&s| (-s / bend()).exp()).collect())
            .collect();
        let keep = (-dt / DRAG).exp();
        // Per lock: the chain's points now and a step ago.
        let mut state: Vec<(Vec<V3>, Vec<V3>)> = posed
            .first()
            .map(|(_, rests, _)| {
                rests
                    .iter()
                    .map(|r| {
                        let p: Vec<V3> = r.iter().map(|x| x.0).collect();
                        (p.clone(), p)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut out = Vec::with_capacity(posed.len());
        let mut peak_swing = 0.0f64;
        for (f, (world, rests, th)) in posed.iter().enumerate() {
            let air = air.get(f).copied().unwrap_or([0.0; 3]);
            let before = &posed[f.saturating_sub(1)].1;
            let mut poses = Vec::new();
            for (li, l) in self.locks.iter().enumerate() {
                let n = l.points.len();
                let rest = &rests[li];
                let (cur, old) = &mut state[li];
                for step in 1..=SUBSTEPS {
                    // The rest places between the last frame and this one.
                    let a = step as f64 / SUBSTEPS as f64;
                    let now: Vec<V3> = (0..n)
                        .map(|k| add(scale(before[li][k].0, 1.0 - a), scale(rest[k].0, a)))
                        .collect();
                    for k in 1..n {
                        // Each segment hangs along its rest direction.
                        let down = scale(unit(sub(now[k], now[k - 1])), G);
                        // Drag settles the point to the air's velocity.
                        let still = scale(air, dt);
                        let v = add(still, scale(sub(sub(cur[k], old[k]), still), keep));
                        old[k] = cur[k];
                        cur[k] = add(add(cur[k], v), scale(down, dt * dt));
                    }
                    old[0] = cur[0];
                    cur[0] = now[0];
                    for k in 1..n {
                        cur[k] = add(cur[k], scale(sub(now[k], cur[k]), hold[li][k]));
                    }
                    for _ in 0..PASSES {
                        for k in 1..n {
                            let len = norm(sub(now[k], now[k - 1]));
                            cur[k] = add(cur[k - 1], scale(unit(sub(cur[k], cur[k - 1])), len));
                            cur[k] = self.clear(cur[k], now[k], world, th);
                        }
                    }
                }
                for k in 1..n {
                    peak_swing =
                        peak_swing.max(norm(sub(cur[k], rest[k].0)) / l.along[k].max(SEGMENT));
                }
                for k in 0..n {
                    let (a, b) = if k + 1 < n { (k, k + 1) } else { (k - 1, k) };
                    let rest_dir = unit(sub(rest[b].0, rest[a].0));
                    let dir = unit(sub(cur[b], cur[a]));
                    poses.push(Rigid {
                        r: mat_mul(&between(rest_dir, dir), &rest[k].1),
                        t: cur[k],
                    });
                }
            }
            out.push(poses);
        }
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            frames = posed.len(),
            peak_swing,
            "hair locks"
        );
        out
    }

    /// `p` out of the body's capsules and the head's ellipsoid (`th` the
    /// head's move) by the clearance, but no deeper out than `rest` (its
    /// rest place, which may lie on the body) sits.
    fn clear(&self, p: V3, rest: V3, world: &[Rigid], th: &Rigid) -> V3 {
        let mut p = p;
        // The head, in its rest frame: the ellipsoid grown by the clearance,
        // in its own scaled units (1 on the surface).
        let (c, r) = self.skull;
        let grown = [r[0] + CLEAR, r[1] + CLEAR, r[2] + CLEAR];
        let inv = th.inverse();
        let depth = |q: V3| {
            let rel = sub(inv.apply(q), c);
            norm([rel[0] / grown[0], rel[1] / grown[1], rel[2] / grown[2]])
        };
        let (m, need) = (depth(p), depth(rest).min(1.0));
        if m < need && m > 1e-9 {
            let rel = sub(inv.apply(p), c);
            p = th.apply(add(c, scale(rel, need / m)));
        }
        for &(a, b, rad) in &self.capsules {
            let q = closest(p, world[a].t, world[b].t);
            let floor = norm(sub(rest, closest(rest, world[a].t, world[b].t)));
            let need = (rad + CLEAR).min(floor);
            let o = sub(p, q);
            let dist = norm(o);
            if dist < need && dist > 1e-9 {
                p = add(q, scale(o, need / dist));
            }
        }
        p
    }
}
