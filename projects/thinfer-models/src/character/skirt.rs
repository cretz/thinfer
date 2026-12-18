//! A skirt's rig: a ring of hinges around the waistband, each swinging its
//! sector of the skirt, posed per frame so the skirt clears the legs and
//! flares as the body spins. A skirt skinned to the body alone parts where
//! the legs part and lets a lifted knee through its front; game skirts take
//! bones of their own for this, driven procedurally. These are plain joints
//! (children of the hips) with their own animation, so the skirt moves the
//! same in any glTF viewer.
//!
//! Each hinge sits on the waistband at its angle around the hips' vertical
//! axis, its sector hanging to the hem. Per frame: the hinge's sector at
//! its rest angle under the hips, swung out by the spin's flare (a hinged
//! panel swinging under gravity, the hips' turning rate's outward pull and
//! the air's drag: it lags a spin's start and runs on past its end; at a
//! steady spin `tan(phi) = w^2 (r0 + 2 L sin(phi) / 3) / g`), no further
//! than the skirt's pattern lets its hem
//! open (a circle skirt's hem reaches the waist's radius plus its length:
//! straight out; a straight skirt's is already as wide as it hangs), then
//! pushed off the thigh and shin capsules, and smoothed around the ring so
//! neighbouring sectors never kink apart.
//!
//! A sector is a chain of [`SEGMENTS`] joints, not one rigid panel, so it
//! bends round a raised knee; neighbouring sectors' points keep no further
//! apart than the cloth between them hung straight (it bunches, it does
//! not stretch). A partner's legs are not kept out: folding the gown
//! around them needs cloth simulated per vertex (skinned to these joints,
//! a sharp fold tore the panels apart).

use crate::anny::AnnyData;
use crate::anny::geom::{M3, V3, add, cross, dot, mat_mul, mat_vec, norm, quat_mat, scale, sub};
use crate::anny::model::{Body, Rigid, pose};

/// Hinges around the waistband.
pub const HINGES: usize = 16;
/// Joints down each sector (the hinge, then knees along it).
pub const SEGMENTS: usize = 3;
/// How far (m) below the waistband a skirt hangs from its hinges alone
/// (above, it is the hips' and the hinges' in turn).
pub const HOLD: f64 = 0.1;
/// Vertices a sector's radius at a height is read from.
const RADIUS_POINTS: usize = 8;
/// Where along a sector's line (from the pivot, 1 the hem) the legs are
/// kept off: closer than a calf is long, so no leg slips between samples
/// (three samples let the calf through near the hem).
const LINE_SAMPLES: [f64; 7] = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
/// Gravity (m/s^2).
const G: f64 = 9.81;
/// Integration steps per frame for the sectors' swing.
const SUBSTEPS: usize = 8;
/// The least the cloth keeps off a leg (m), past the leg's own radius.
const LEG_CLEAR: f64 = 0.012;
/// Constraint passes per frame.
const PASSES: usize = 8;
/// Up in the posed space [`pose`] returns (Kimodo's world, Y up).
const UP: V3 = [0.0, 1.0, 0.0];

/// A skirt's hinges on a rest body (Anny frame, Z up).
#[derive(Clone, Debug)]
pub struct SkirtRig {
    /// The hips bone, the hinges' parent.
    pub hips: usize,
    /// Each hinge's pivot on the waistband and its sector's hem point.
    pub pivots: Vec<V3>,
    pub hems: Vec<V3>,
    /// How far (m) each sector's hem can open from the hips' axis.
    reach: Vec<f64>,
    /// The hips' vertical axis (x, y) and the waistband's height.
    axis: [f64; 2],
    band: f64,
    /// How far below the waistband the hips alone hold the skirt
    /// ([`HOLD`], or half a short skirt).
    hold: f64,
    /// The cloth's areal density (kg/m^2): how far the wind leans it and
    /// the air damps its swing.
    areal: f64,
}

fn unit(v: V3) -> V3 {
    scale(v, 1.0 / norm(v).max(1e-12))
}

fn bone(data: &AnnyData, name: &str) -> Option<usize> {
    data.bone_labels.iter().position(|b| b == name)
}

/// The rotation by `angle` about unit `axis`.
fn about(axis: V3, angle: f64) -> M3 {
    let (s, c) = (angle * 0.5).sin_cos();
    quat_mat([axis[0] * s, axis[1] * s, axis[2] * s, c])
}

/// The smallest rotation taking unit `a` onto unit `b`.
fn between(a: V3, b: V3) -> M3 {
    let c = dot(a, b).clamp(-1.0, 1.0);
    let ax = cross(a, b);
    let s = norm(ax);
    if s < 1e-9 {
        return crate::anny::geom::I3;
    }
    about(scale(ax, 1.0 / s), s.atan2(c))
}

impl SkirtRig {
    /// The hinges of the skirt among `positions` (a skirt layer's, or a
    /// dress's: what hangs below the waistband at `band`), on `body`, cut
    /// with `flare` (0 straight .. 1 a full circle).
    pub fn new(
        data: &AnnyData,
        body: &Body,
        positions: &[V3],
        band: f64,
        flare: f64,
        areal: f64,
    ) -> Option<SkirtRig> {
        let hips = bone(data, "Hips")?;
        let h = body.heads[hips];
        let axis = [h[0], h[1]];
        let angle = |p: &V3| (p[1] - axis[1]).atan2(p[0] - axis[0]);
        let sector = |p: &V3| {
            let a = angle(p).rem_euclid(std::f64::consts::TAU);
            ((a / std::f64::consts::TAU * HINGES as f64).round() as usize) % HINGES
        };
        let hem_z = positions.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        // A short skirt (a mini) is held by the hips over no more than its
        // top half: the hinges swing the rest.
        let hold = HOLD.min(0.5 * (band - hem_z));
        if hold <= 0.0 {
            return None;
        }
        let mut pivots = Vec::with_capacity(HINGES);
        let mut hems = Vec::with_capacity(HINGES);
        let mut reach = Vec::with_capacity(HINGES);
        for k in 0..HINGES {
            let a = std::f64::consts::TAU * k as f64 / HINGES as f64;
            let radial = [a.cos(), a.sin(), 0.0];
            // The sector's radius at a height: the mean distance from the
            // axis of its vertices nearest that height (a few, however far:
            // a fixed window left a sector of a dress empty, and no rig).
            let radius = |at: f64| {
                let mut near: Vec<(f64, f64)> = positions
                    .iter()
                    .filter(|p| sector(p) == k)
                    .map(|p| {
                        (
                            (p[2] - at).abs(),
                            ((p[0] - axis[0]).powi(2) + (p[1] - axis[1]).powi(2)).sqrt(),
                        )
                    })
                    .collect();
                near.sort_by(|a, b| a.0.total_cmp(&b.0));
                near.truncate(RADIUS_POINTS);
                (!near.is_empty())
                    .then(|| near.iter().map(|n| n.1).sum::<f64>() / near.len() as f64)
            };
            // The sector's own hem: a hem is not level (a long skirt's
            // follows the body, centimeters lower at the sides than the
            // front); the lowest hem's height left most sectors empty.
            let hem_z = positions
                .iter()
                .filter(|p| sector(p) == k)
                .map(|p| p[2])
                .fold(f64::INFINITY, f64::min);
            let top = radius(band)?;
            let bottom = radius(hem_z)?;
            let len = ((top - bottom).powi(2) + (band - hem_z).powi(2)).sqrt();
            reach.push(bottom + flare.clamp(0.0, 1.0) * (top + len - bottom).max(0.0));
            pivots.push([axis[0] + radial[0] * top, axis[1] + radial[1] * top, band]);
            hems.push([
                axis[0] + radial[0] * bottom,
                axis[1] + radial[1] * bottom,
                hem_z,
            ]);
        }
        Some(SkirtRig {
            hips,
            pivots,
            hems,
            reach,
            axis,
            band,
            hold,
            areal,
        })
    }

    /// The joints' rest poses (Anny frame): unturned, each sector's
    /// [`SEGMENTS`] spaced down its line from the pivot (sector `k`'s joint
    /// `j` at `k * SEGMENTS + j`).
    pub fn rest(&self) -> Vec<Rigid> {
        (0..HINGES)
            .flat_map(|k| {
                let (p, h) = (self.pivots[k], self.hems[k]);
                (0..SEGMENTS).map(move |j| Rigid {
                    r: crate::anny::geom::I3,
                    t: add(p, scale(sub(h, p), j as f64 / SEGMENTS as f64)),
                })
            })
            .collect()
    }

    /// Reweight `skin` (of `positions`) onto the joints, numbered from
    /// `first`: the hips at the waistband, the sector's two chains from
    /// [`HOLD`] below it, each blended between the two segments nearest
    /// (a bent chain stays smooth at its knees). What lies above the
    /// waistband keeps its weights.
    pub fn skin(&self, positions: &[V3], skin: &mut [Vec<(u32, f32)>], first: u32) {
        let n = SEGMENTS;
        for (p, s) in positions.iter().zip(skin.iter_mut()) {
            let below = self.band - p[2];
            if below <= 0.0 {
                continue;
            }
            let x = (below / self.hold).min(1.0);
            let take = (x * x * (3.0 - 2.0 * x)) as f32;
            let a = (p[1] - self.axis[1])
                .atan2(p[0] - self.axis[0])
                .rem_euclid(std::f64::consts::TAU)
                / std::f64::consts::TAU
                * HINGES as f64;
            let k0 = a.floor() as usize % HINGES;
            let k1 = (k0 + 1) % HINGES;
            let f = (a - a.floor()) as f32;
            let hips = self.hips as u32;
            let mut w = vec![(hips, 1.0 - take)];
            for (k, wk) in [(k0, 1.0 - f), (k1, f)] {
                // Along the sector's chain, segment midpoints at 0.5, 1.5..
                let along = (below / (self.band - self.hems[k][2]).max(1e-6)).clamp(0.0, 1.0);
                let c = (along * n as f64 - 0.5).clamp(0.0, (n - 1) as f64);
                let j0 = (c.floor() as usize).min(n.saturating_sub(2));
                let u = (c - j0 as f64).clamp(0.0, 1.0) as f32;
                let joint = |j: usize| first + (k * n + j.min(n - 1)) as u32;
                w.push((joint(j0), take * wk * (1.0 - u)));
                w.push((joint(j0 + 1), take * wk * u));
            }
            let mut merged: Vec<(u32, f32)> = Vec::with_capacity(w.len());
            for (j, x) in w {
                match merged.iter_mut().find(|m| m.0 == j) {
                    Some(m) => m.1 += x,
                    None => merged.push((j, x)),
                }
            }
            merged.retain(|&(_, w)| w > 1e-4);
            *s = merged;
        }
    }

    /// The joints' posed world poses (posed space, [`pose`]'s; ordered as
    /// [`Self::rest`]) for every frame of a clip at `fps`, in air moving at
    /// `air` (m/s, that space; one per frame, a gusting wind's).
    pub fn animate(
        &self,
        data: &AnnyData,
        body: &Body,
        frames: &[Vec<Rigid>],
        fps: f32,
        air: &[V3],
    ) -> Vec<Vec<Rigid>> {
        let legs = Legs::new(data, body);
        // How deep each sector's line (and the cloth between it and the
        // next) sits in each leg's capsule as fitted, at rest: allowed in
        // motion. A capsule only approximates a leg; the skirt at rest fits
        // by construction (pushed off the whole capsule, a snug skirt stood
        // out before it moved).
        let rest_segs = legs.at(&body.heads);
        let sink = |q: V3, &(a, b, rad): &(V3, V3, f64)| {
            (rad + LEG_CLEAR - norm(sub(q, closest(q, a, b)))).max(0.0)
        };
        let line_at =
            |k: usize, s: f64| add(self.pivots[k], scale(sub(self.hems[k], self.pivots[k]), s));
        let allow = |q: &dyn Fn(f64) -> V3| -> Vec<Vec<f64>> {
            rest_segs
                .iter()
                .map(|seg| LINE_SAMPLES.iter().map(|&s| sink(q(s), seg)).collect())
                .collect()
        };
        let allow_line: Vec<Vec<Vec<f64>>> =
            (0..HINGES).map(|k| allow(&|s| line_at(k, s))).collect();
        // The arms hang outside the skirt: a hand at the side, or brushing
        // it in a walk, keeps the cloth in toward the body, not through it
        // (as deep as the still skirt sits in an arm's capsule, allowed).
        let arms = Arms::new(data, body);
        let rest_arms = arms.at(&body.heads, None);
        let arm_allow = |q: &dyn Fn(f64) -> V3| -> Vec<Vec<f64>> {
            rest_arms
                .iter()
                .map(|seg| LINE_SAMPLES.iter().map(|&s| sink(q(s), seg)).collect())
                .collect()
        };
        let arm_line: Vec<Vec<Vec<f64>>> =
            (0..HINGES).map(|k| arm_allow(&|s| line_at(k, s))).collect();
        let allow_mid: Vec<Vec<Vec<f64>>> = (0..HINGES)
            .map(|k| {
                let k2 = (k + 1) % HINGES;
                allow(&|s| scale(add(line_at(k, s), line_at(k2, s)), 0.5))
            })
            .collect();
        let dt = 1.0 / fps.max(1.0) as f64;
        let drag = crate::character::wind::panel_drag(self.areal);
        // Per sector: its flare off straight down (rad) and that's rate.
        let mut swing = [[0.0f64; 2]; HINGES];
        let mut prev_front: Option<V3> = None;
        let mut out = Vec::with_capacity(frames.len());
        for (f, d) in frames.iter().enumerate() {
            let lean = crate::character::wind::Wind::cloth_lean(
                air.get(f).copied().unwrap_or([0.0; 3]),
                self.areal,
            );
            let (world, tr) = pose(data, body, d);
            // What the cloth keeps off: the legs (thigh and shin capsules).
            let heads: Vec<V3> = world.iter().map(|w| w.t).collect();
            let segs = legs.at(&heads);
            let arm_segs = arms.at(&heads, Some(&tr));
            let th = &tr[self.hips];
            // The hips' turning rate about up (the waistband turns with
            // them; the cloth below follows by its own swing).
            let f = mat_vec(&th.r, [0.0, -1.0, 0.0]);
            let front = unit(sub(f, scale(UP, dot(f, UP))));
            let rate = prev_front.map_or(0.0, |p| {
                let s = dot(cross(p, front), UP);
                s.atan2(dot(p, front)) / dt
            });
            prev_front = Some(front);
            // Each sector at its rest angle under the hips, flared out.
            let mut pivots = Vec::with_capacity(HINGES);
            let mut ends = Vec::with_capacity(HINGES);
            for (k, sw) in swing.iter_mut().enumerate() {
                let pivot = th.apply(self.pivots[k]);
                let hem = th.apply(self.hems[k]);
                let rest = sub(hem, pivot);
                let len = norm(rest);
                // The sector's outward direction, level.
                let out_dir = sub(pivot, scale(UP, dot(pivot, UP)));
                let centre = th.apply([self.axis[0], self.axis[1], self.band]);
                let out_dir = sub(out_dir, sub(centre, scale(UP, dot(centre, UP))));
                let out_dir = unit(out_dir);
                // The conical pendulum's angle off straight down.
                let r0 = norm(sub(
                    sub(pivot, scale(UP, dot(pivot, UP))),
                    sub(centre, scale(UP, dot(centre, UP))),
                ));
                // The sector as a hinged panel (a uniform rod of the hem's
                // length): gravity, the spin's outward pull and the air's
                // drag on it swinging, `I phi'' = -m g L/2 sin(phi) + m w^2
                // cos(phi) (r0 L/2 + L^2 sin(phi) / 3) - drag`, so the flare
                // lags the spin's start and runs on past its end by the
                // cloth's own weight and drag. No further out than the
                // pattern lets the hem open.
                let open = ((self.reach[k] - r0) / len.max(1e-6))
                    .clamp(0.0, 1.0)
                    .asin();
                let l = len.max(1e-3);
                let h = dt / SUBSTEPS as f64;
                let [mut phi, mut vel] = *sw;
                for _ in 0..SUBSTEPS {
                    let (sn, cs) = phi.sin_cos();
                    let acc = (-G * l / 2.0 * sn
                        + rate * rate * cs * (r0 * l / 2.0 + l * l * sn / 3.0))
                        / (l * l / 3.0)
                        - drag * l * vel * vel.abs();
                    vel += acc * h;
                    phi += vel * h;
                    if phi < 0.0 {
                        (phi, vel) = (0.0, vel.max(0.0));
                    }
                    if phi > open {
                        (phi, vel) = (open, vel.min(0.0));
                    }
                }
                *sw = [phi, vel];
                let down = scale(UP, -1.0);
                let rest_phi = dot(unit(rest), out_dir).clamp(-1.0, 1.0).asin();
                let dir = if phi > rest_phi {
                    unit(add(scale(down, phi.cos()), scale(out_dir, phi.sin())))
                } else {
                    unit(rest)
                };
                pivots.push(pivot);
                ends.push(add(pivot, scale(dir, len)));
            }
            // The wind leans each sector downwind as far as the body lets
            // it (no deeper into a leg than the still skirt, nor in past
            // straight down: under the waistband the hips are at least as
            // wide as the band), the windward side resting on the body and
            // the leeward billowing out; all of them scaled back together
            // until the hem is no longer than the pattern's (a ring at the
            // furthest the hem reaches, or the still hem if longer): the
            // hem does not stretch, so neighbouring sectors never part.
            if norm(lean) > 0.0 {
                let still = ends.clone();
                let centre = th.apply([self.axis[0], self.axis[1], self.band]);
                let level = |v: V3| sub(v, scale(UP, dot(v, UP)));
                let outs: Vec<V3> = pivots
                    .iter()
                    .map(|&p| unit(level(sub(p, centre))))
                    .collect();
                let leaned = |k: usize, t: f64| -> V3 {
                    let d = sub(still[k], pivots[k]);
                    let len = norm(d);
                    let drop = (-dot(d, UP)).max(0.0);
                    add(pivots[k], scale(unit(add(d, scale(lean, t * drop))), len))
                };
                let depth = |k: usize, end: V3| -> f64 {
                    let mut worst = -dot(level(sub(end, pivots[k])), outs[k]);
                    for &(a, b, rad) in &segs {
                        for s in LINE_SAMPLES {
                            let q = add(pivots[k], scale(sub(end, pivots[k]), s));
                            worst = worst.max(rad + LEG_CLEAR - norm(sub(q, closest(q, a, b))));
                        }
                    }
                    worst
                };
                let largest = |ok: &dyn Fn(f64) -> bool| -> f64 {
                    if ok(1.0) {
                        return 1.0;
                    }
                    let (mut lo, mut hi) = (0.0, 1.0);
                    for _ in 0..20 {
                        let mid = 0.5 * (lo + hi);
                        if ok(mid) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    lo
                };
                let bound: Vec<f64> = (0..HINGES)
                    .map(|k| {
                        let floor = depth(k, still[k]).max(0.0);
                        largest(&|t| depth(k, leaned(k, t)) <= floor)
                    })
                    .collect();
                let hem = |ends: &[V3]| -> f64 {
                    (0..HINGES)
                        .map(|k| norm(sub(ends[(k + 1) % HINGES], ends[k])))
                        .sum()
                };
                let reach = self.reach.iter().sum::<f64>() / HINGES as f64;
                let most = hem(&still).max(std::f64::consts::TAU * reach);
                let at =
                    |s: f64| -> Vec<V3> { (0..HINGES).map(|k| leaned(k, s * bound[k])).collect() };
                let s = largest(&|s| hem(&at(s)) <= most);
                ends = at(s);
            }
            // Each sector a chain down its swung line. Per pass: pushed
            // out off the legs, then the cloth's own shape (no stretch
            // around the rings, lengths kept from the pivot).
            let n = SEGMENTS;
            let straight: Vec<Vec<V3>> = (0..HINGES)
                .map(|k| {
                    (0..=n)
                        .map(|j| {
                            add(
                                pivots[k],
                                scale(sub(ends[k], pivots[k]), j as f64 / n as f64),
                            )
                        })
                        .collect()
                })
                .collect();
            let seg_len: Vec<f64> = (0..HINGES)
                .map(|k| norm(sub(ends[k], pivots[k])) / n as f64)
                .collect();
            let mut pts = straight.clone();
            let centre = th.apply([self.axis[0], self.axis[1], self.band]);
            // How far apart neighbouring sectors' points may be at each
            // level: the cloth between them hung straight (it bunches, it
            // does not stretch: a sector pushed alone parted from its
            // neighbours and the skirt tore open).
            let ring: Vec<Vec<f64>> = (0..HINGES)
                .map(|k| {
                    let k2 = (k + 1) % HINGES;
                    (0..=n)
                        .map(|j| norm(sub(straight[k2][j], straight[k][j])))
                        .collect()
                })
                .collect();
            for _ in 0..PASSES {
                // Off the legs.
                for k in 0..HINGES {
                    for (j, &(a, b, rad)) in segs.iter().enumerate() {
                        for (si, s) in LINE_SAMPLES.into_iter().enumerate() {
                            let q = chain_at(&pts[k], s);
                            let off = sub(q, closest(q, a, b));
                            let dist = norm(off);
                            let need = rad + LEG_CLEAR - allow_line[k][j][si];
                            if dist < need {
                                chain_push(&mut pts[k], s, off_leg(q, off, dist, need, centre));
                            }
                        }
                    }
                }
                // In off the arms (the legs' pass after keeps it out of them).
                for k in 0..HINGES {
                    for (j, &(a, b, rad)) in arm_segs.iter().enumerate() {
                        for (si, s) in LINE_SAMPLES.into_iter().enumerate() {
                            let q = chain_at(&pts[k], s);
                            let off = sub(q, closest(q, a, b));
                            let dist = norm(off);
                            let need = rad + LEG_CLEAR - arm_line[k][j][si];
                            if dist < need {
                                chain_push(&mut pts[k], s, off_arm(q, off, dist, need, centre));
                            }
                        }
                    }
                }
                // The cloth between two sectors (their chains' blend) clears
                // the legs too, both sides moving with it: a leg between two
                // lines parted them and the panel between ran through it (a
                // slit, the leg showing).
                for k in 0..HINGES {
                    let k2 = (k + 1) % HINGES;
                    for (j, &(a, b, rad)) in segs.iter().enumerate() {
                        for (si, s) in LINE_SAMPLES.into_iter().enumerate() {
                            let q = scale(add(chain_at(&pts[k], s), chain_at(&pts[k2], s)), 0.5);
                            let off = sub(q, closest(q, a, b));
                            let dist = norm(off);
                            let need = rad + LEG_CLEAR - allow_mid[k][j][si];
                            if dist >= need || dist < 1e-9 {
                                continue;
                            }
                            let push = off_leg(q, off, dist, need, centre);
                            chain_push(&mut pts[k], s, push);
                            chain_push(&mut pts[k2], s, push);
                        }
                    }
                }
                // The cloth's own shape: no stretch around the rings, then
                // each sector's length from its pivot down.
                for k in 0..HINGES {
                    let k2 = (k + 1) % HINGES;
                    for j in 1..=n {
                        let d = sub(pts[k2][j], pts[k][j]);
                        let len = norm(d);
                        if len > ring[k][j] && len > 1e-9 {
                            let fix = scale(d, 0.5 * (len - ring[k][j]) / len);
                            pts[k][j] = add(pts[k][j], fix);
                            pts[k2][j] = sub(pts[k2][j], fix);
                        }
                    }
                }
                for (k, chain) in pts.iter_mut().enumerate() {
                    for j in 1..=n {
                        let dir = unit(sub(chain[j], chain[j - 1]));
                        chain[j] = add(chain[j - 1], scale(dir, seg_len[k]));
                    }
                }
            }
            // The joints' world poses: the hips' turn, then each segment's
            // swing about its own start.
            let mut poses = Vec::with_capacity(HINGES * n);
            for (k, chain) in pts.iter().enumerate() {
                let rest = unit(sub(th.apply(self.hems[k]), pivots[k]));
                for j in 0..n {
                    let swing = between(rest, unit(sub(chain[j + 1], chain[j])));
                    poses.push(Rigid {
                        r: mat_mul(&swing, &th.r),
                        t: chain[j],
                    });
                }
            }
            out.push(poses);
        }
        out
    }
}

/// `v` without its vertical part.
fn level_of(v: V3) -> V3 {
    sub(v, scale(UP, dot(v, UP)))
}

/// The move taking cloth at `q` (`off` from its nearest point on a leg,
/// `dist` long) `need` off the leg: straight away from the leg, but never in
/// toward the body's axis through `centre` (cloth pressed in between the
/// legs went out behind them, baring their fronts): that part of the
/// direction is dropped, the move kept as long.
fn off_leg(q: V3, off: V3, dist: f64, need: f64, centre: V3) -> V3 {
    let out = level_of(sub(q, centre));
    let mut away = if dist > 1e-9 { unit(off) } else { unit(out) };
    let o = norm(out);
    if o > 1e-6 {
        let out = scale(out, 1.0 / o);
        let inward = dot(away, out).min(0.0);
        away = sub(away, scale(out, inward));
        if norm(away) < 1e-6 {
            away = out;
        }
        away = unit(away);
    }
    scale(away, need - dist)
}

/// The move taking cloth at `q` `need` off an arm outside it (`off` from its
/// nearest point on the arm, `dist` long): away from the arm, but never out
/// from the body's axis through `centre` (an arm is outside the skirt: the
/// cloth gives way inward under it), the move kept as long.
fn off_arm(q: V3, off: V3, dist: f64, need: f64, centre: V3) -> V3 {
    let out = level_of(sub(q, centre));
    let o = norm(out);
    let inward = if o > 1e-6 {
        scale(out, -1.0 / o)
    } else {
        scale(UP, -1.0)
    };
    let mut away = if dist > 1e-9 { unit(off) } else { inward };
    if o > 1e-6 {
        let out = scale(out, 1.0 / o);
        let outward = dot(away, out).max(0.0);
        away = sub(away, scale(out, outward));
        away = if norm(away) < 1e-6 {
            inward
        } else {
            unit(away)
        };
    }
    scale(away, need - dist)
}

/// The point at `s` (0 the pivot, 1 the hem) down a chain of equal segments.
fn chain_at(chain: &[V3], s: f64) -> V3 {
    let n = chain.len() - 1;
    let x = s.clamp(0.0, 1.0) * n as f64;
    let j = (x.floor() as usize).min(n - 1);
    let t = x - j as f64;
    add(chain[j], scale(sub(chain[j + 1], chain[j]), t))
}

/// Move a chain so its point at `s` moves by `d`: the segment's two ends
/// share the move by their nearness to it (the pivot stays).
fn chain_push(chain: &mut [V3], s: f64, d: V3) {
    let n = chain.len() - 1;
    let x = s.clamp(0.0, 1.0) * n as f64;
    let j = (x.floor() as usize).min(n - 1);
    let t = x - j as f64;
    if j == 0 {
        chain[1] = add(chain[1], scale(d, 1.0 / t.max(0.1)));
        return;
    }
    let w = (1.0 - t) * (1.0 - t) + t * t;
    chain[j] = add(chain[j], scale(d, (1.0 - t) / w));
    chain[j + 1] = add(chain[j + 1], scale(d, t / w));
}

/// A body's legs as capsules: thigh and shin, each wide enough to hold
/// the limb.
struct Legs {
    /// Hip, knee and ankle joints, and the thigh's and shin's radii.
    joints: Vec<[usize; 3]>,
    radii: Vec<[f64; 2]>,
}

impl Legs {
    fn new(data: &AnnyData, body: &Body) -> Legs {
        let joints: Vec<[usize; 3]> = ["Left", "Right"]
            .iter()
            .filter_map(|s| {
                Some([
                    bone(data, &format!("{s}Leg"))?,
                    bone(data, &format!("{s}Shin"))?,
                    bone(data, &format!("{s}Foot"))?,
                ])
            })
            .collect();
        let radii = joints
            .iter()
            .map(|&[hip, knee, ankle]| {
                [
                    limb_bound(data, body, hip, knee),
                    limb_bound(data, body, knee, ankle),
                ]
            })
            .collect();
        Legs { joints, radii }
    }

    /// The capsules (ends, radius) with the joints at `heads`.
    fn at(&self, heads: &[V3]) -> Vec<(V3, V3, f64)> {
        self.joints
            .iter()
            .zip(&self.radii)
            .flat_map(|(l, r)| {
                [
                    (heads[l[0]], heads[l[1]], r[0]),
                    (heads[l[1]], heads[l[2]], r[1]),
                ]
            })
            .collect()
    }
}

/// A body's arms as capsules: upper arm, forearm and hand (the hand from
/// its joint to its fingertips' reach).
struct Arms {
    /// Shoulder, elbow and wrist joints, the hand's tip on the rest body,
    /// and the upper arm's, forearm's and hand's radii.
    joints: Vec<[usize; 3]>,
    tips: Vec<V3>,
    radii: Vec<[f64; 3]>,
}

impl Arms {
    fn new(data: &AnnyData, body: &Body) -> Arms {
        let (mut joints, mut tips, mut radii) = (Vec::new(), Vec::new(), Vec::new());
        for s in ["Left", "Right"] {
            let (Some(arm), Some(fore), Some(hand)) = (
                bone(data, &format!("{s}Arm")),
                bone(data, &format!("{s}ForeArm")),
                bone(data, &format!("{s}Hand")),
            ) else {
                continue;
            };
            // The hand's skin (its bone's and its fingers'): its tip is the
            // farthest of it along the forearm, its radius the farthest of
            // it off the wrist-to-tip line.
            let wrist = body.heads[hand];
            let along = unit(sub(wrist, body.heads[fore]));
            let skin: Vec<V3> = (0..body.vertices.len())
                .filter(|&v| {
                    data.skin[v]
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .is_some_and(|&(b, _)| under(data, b as usize, hand))
                })
                .map(|v| body.vertices[v])
                .collect();
            let reach = skin
                .iter()
                .map(|&p| dot(sub(p, wrist), along))
                .fold(0.0f64, f64::max);
            let tip = add(wrist, scale(along, reach));
            let hand_r = skin
                .iter()
                .map(|&p| norm(sub(p, closest(p, wrist, tip))))
                .fold(0.0f64, f64::max);
            joints.push([arm, fore, hand]);
            tips.push(tip);
            radii.push([
                limb_bound(data, body, arm, fore),
                limb_bound(data, body, fore, hand),
                hand_r,
            ]);
        }
        Arms {
            joints,
            tips,
            radii,
        }
    }

    /// The capsules (ends, radius) with the joints at `heads`, the hands'
    /// tips carried by their bones' skinning transforms `tr` (the rest body's
    /// without).
    fn at(&self, heads: &[V3], tr: Option<&[Rigid]>) -> Vec<(V3, V3, f64)> {
        self.joints
            .iter()
            .zip(&self.tips)
            .zip(&self.radii)
            .flat_map(|((j, &tip), r)| {
                let tip = tr.map_or(tip, |t| t[j[2]].apply(tip));
                [
                    (heads[j[0]], heads[j[1]], r[0]),
                    (heads[j[1]], heads[j[2]], r[1]),
                    (heads[j[2]], tip, r[2]),
                ]
            })
            .collect()
    }
}

/// Whether bone `x` is `top` or under it.
fn under(data: &AnnyData, x: usize, top: usize) -> bool {
    let mut y = x as i32;
    while y >= 0 {
        if y as usize == top {
            return true;
        }
        y = data.bone_parents[y as usize];
    }
    false
}

/// The point of segment `a`-`b` nearest `p`.
fn closest(p: V3, a: V3, b: V3) -> V3 {
    let ab = sub(b, a);
    let t = (dot(sub(p, a), ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
    add(a, scale(ab, t))
}

/// A limb's middle (m): each of its middle's vertices (the ones `from`
/// moves alone) from the bone's line between joints `from` and `to`.
fn limb_spread(data: &AnnyData, body: &Body, from: usize, to: usize) -> Vec<f64> {
    let (a, b) = (body.heads[from], body.heads[to]);
    let ab = sub(b, a);
    body.vertices
        .iter()
        .enumerate()
        .filter_map(|(v, p)| {
            let own = data.skin[v]
                .iter()
                .find(|&&(k, _)| k as usize == from)
                .map_or(0.0, |&(_, w)| w);
            let t = dot(sub(*p, a), ab) / dot(ab, ab).max(1e-12);
            (own > 0.9 && (0.3..0.7).contains(&t)).then(|| norm(sub(*p, add(a, scale(ab, t)))))
        })
        .collect()
}

/// A limb's mean radius (m) between joints `from` and `to`: what hangs
/// close behind it (a tail, a lock of hair) keeps off this.
pub(crate) fn limb_radius(data: &AnnyData, body: &Body, from: usize, to: usize) -> f64 {
    let d = limb_spread(data, body, from, to);
    if d.is_empty() {
        0.06
    } else {
        d.iter().sum::<f64>() / d.len() as f64
    }
}

/// The radius (m) of a capsule holding the limb between `from` and `to`:
/// a skirt, outside the legs, keeps off this (off the mean, the calf behind
/// the shin's line came through a gown). Too fat for what hangs between
/// the legs (a tail crumpled against it).
fn limb_bound(data: &AnnyData, body: &Body, from: usize, to: usize) -> f64 {
    limb_spread(data, body, from, to)
        .into_iter()
        .fold(None, |m: Option<f64>, d| Some(m.map_or(d, |m| m.max(d))))
        .unwrap_or(0.06)
}
