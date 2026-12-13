//! Kimodo motion correction (`MotionCorrection` `CorrectMotion`, on by
//! default in Kimodo's CLI and demo): warps the root and joint rotation
//! trajectories onto pinned targets, plants every foot contact interval with
//! IK, and blends each edit back into the clip with a solve that preserves
//! positions, velocities and accelerations. Runs on the model's `somaskel30`
//! joints; foot contacts are then re-detected from the corrected kinematics,
//! as Kimodo's re-encode does.
//!
//! Matches the reference including its quirks: per-frame velocity weights
//! are computed there but never reach the solve (dropped here), the left toe
//! floor height reuses the right toe's, and two-bone IK aims its final swing
//! with the end joint position from before the bend.

use std::collections::BTreeMap;

use super::band::{self, Band};
use super::encode::foot_contacts;
use super::motion::Motion;
use super::skeleton::{NEUTRAL77, PARENTS30, SLICE30};
use crate::anny::geom::{
    M3, Q4, QI, V3, add, cross, dot, norm, qconj, qmul, qnormalize, qrot, quat, quat_mat, scale,
    sub,
};

const J: usize = 30;
const POS_WEIGHT: f64 = 0.001;
const VEL_WEIGHT: f64 = 1.0;
const ACC_WEIGHT: f64 = 10.0;
const ADMM_ITERS: usize = 100;
const ROOT_MARGIN: f64 = 0.04;
/// SOMA rigs sit this far above the floor (the model generates low).
const ABOVE_GROUND: f64 = 0.02;

const LEFT_HAND: usize = 13;
const RIGHT_HAND: usize = 19;
const LEFT_FOOT: usize = 24;
const LEFT_TOE: usize = 25;
const RIGHT_FOOT: usize = 28;
const RIGHT_TOE: usize = 29;

/// What a pin holds on its frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pin {
    /// The whole pose: root position and every rotation.
    FullBody,
    LeftHand,
    RightHand,
    LeftFoot,
    RightFoot,
    /// Root ground position (x, z), within a small margin.
    Root,
}

impl Pin {
    pub const ALL: [Pin; 6] = [
        Pin::FullBody,
        Pin::LeftHand,
        Pin::RightHand,
        Pin::LeftFoot,
        Pin::RightFoot,
        Pin::Root,
    ];
}

/// Per-frame targets (`somaskel30` local rotations + hips position) and the
/// frames each pin holds them on. A frame no pin holds ignores its target.
#[derive(Clone, Debug)]
pub struct Pins {
    pub local: Vec<[M3; J]>,
    pub root: Vec<V3>,
    pub frames: BTreeMap<usize, Vec<Pin>>,
}

impl Pins {
    pub fn none() -> Self {
        Self {
            local: Vec::new(),
            root: Vec::new(),
            frames: BTreeMap::new(),
        }
    }

    fn mask(&self, pin: Pin, n: usize) -> Vec<bool> {
        (0..n)
            .map(|f| self.frames.get(&f).is_some_and(|p| p.contains(&pin)))
            .collect()
    }
}

impl Motion {
    /// Apply Kimodo's post-processing in place.
    pub fn correct(&mut self, pins: &Pins) {
        let n = self.frames();
        if n == 0 {
            return;
        }
        let rig = Rig::new();
        let pose_of = |local: &[M3; 77], root: V3| Pose {
            q: std::array::from_fn(|j| quat(&local[SLICE30[j]])),
            root,
        };
        let mut poses: Vec<Pose> = (0..n)
            .map(|t| pose_of(&self.local[t], self.root[t]))
            .collect();
        let targets: Vec<Pose> = (0..n)
            .map(|t| match (pins.local.get(t), pins.root.get(t)) {
                (Some(l), Some(&r)) => Pose {
                    q: std::array::from_fn(|j| quat(&l[j])),
                    root: r,
                },
                _ => Pose {
                    q: [QI; J],
                    root: [0.0; 3],
                },
            })
            .collect();
        let masks: Vec<Vec<bool>> = Pin::ALL.iter().map(|&p| pins.mask(p, n)).collect();
        correct_motion(&rig, &mut poses, &targets, &masks, &self.contacts);
        for (t, p) in poses.iter().enumerate() {
            for (&s, &q) in SLICE30.iter().zip(&p.q) {
                self.local[t][s] = quat_mat(q);
            }
            self.root[t] = p.root;
        }
        let positions: Vec<[V3; J]> = poses
            .iter()
            .map(|p| std::array::from_fn(|j| rig.global(p, Some(j)).1))
            .collect();
        self.contacts = foot_contacts(&positions, self.fps as f64);
    }
}

/// `somaskel30` local translations: neutral offsets (Kimodo's `fk`); in the
/// rest pose the root is lifted so the lowest joint sits `ABOVE_GROUND`
/// over the floor.
struct Rig {
    offset: [V3; J],
}

impl Rig {
    fn new() -> Self {
        let neutral: [V3; J] = std::array::from_fn(|j| NEUTRAL77[SLICE30[j]]);
        let floor = neutral.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let offset = std::array::from_fn(|j| match parent(j) {
            None => add(neutral[0], [0.0, ABOVE_GROUND - floor, 0.0]),
            Some(p) => sub(neutral[j], neutral[p]),
        });
        Self { offset }
    }

    /// World rotation and position of joint `j` (`None`: identity); the
    /// root sits at the pose's hips position.
    fn global(&self, pose: &Pose, j: Option<usize>) -> (Q4, V3) {
        let Some(j) = j else {
            return (QI, [0.0; 3]);
        };
        let (gq, gp) = self.global(pose, parent(j));
        let t = if j == 0 { pose.root } else { self.offset[j] };
        (qmul(gq, pose.q[j]), add(gp, qrot(gq, t)))
    }

    /// Height of `j` in the rest pose.
    fn rest_height(&self, j: usize) -> f64 {
        let rest = Pose {
            q: [QI; J],
            root: self.offset[0],
        };
        self.global(&rest, Some(j)).1[1]
    }
}

fn parent(j: usize) -> Option<usize> {
    usize::try_from(PARENTS30[j]).ok()
}

#[derive(Clone)]
struct Pose {
    q: [Q4; J],
    root: V3,
}

#[derive(Clone, Copy, PartialEq)]
enum Ik {
    OneBone,
    TwoBone,
}

struct Contact {
    joint: usize,
    on: Vec<bool>,
    ik: Ik,
    hint: V3,
    floor: f64,
}

fn correct_motion(
    rig: &Rig,
    poses: &mut [Pose],
    targets: &[Pose],
    masks: &[Vec<bool>],
    contacts: &[[bool; 4]],
) {
    let n = poses.len();
    let mask = |p: Pin| &masks[Pin::ALL.iter().position(|&x| x == p).unwrap()];
    let full = mask(Pin::FullBody).clone();
    let pin = |joint: usize, p: Pin, hint_z: f64| Contact {
        joint,
        on: (0..n).map(|f| !full[f] && mask(p)[f]).collect(),
        ik: Ik::TwoBone,
        hint: [0.0, 0.0, hint_z],
        floor: 0.0,
    };
    let effectors = [
        pin(LEFT_HAND, Pin::LeftHand, -0.1),
        pin(RIGHT_HAND, Pin::RightHand, -0.1),
        pin(LEFT_FOOT, Pin::LeftFoot, 0.1),
        pin(RIGHT_FOOT, Pin::RightFoot, 0.1),
    ];
    let (lf, rf) = (mask(Pin::LeftFoot), mask(Pin::RightFoot));
    let side = |held: &[bool], k: &dyn Fn(&[bool; 4]) -> bool| -> Vec<bool> {
        (0..n).map(|f| !held[f] && k(&contacts[f])).collect()
    };
    let right_toe_floor = rig.rest_height(RIGHT_TOE);
    let feet = [
        Contact {
            joint: RIGHT_FOOT,
            on: side(rf, &|c| c[2] || c[3]),
            ik: Ik::TwoBone,
            hint: [0.0, 0.0, 0.1],
            floor: rig.rest_height(RIGHT_FOOT),
        },
        Contact {
            joint: LEFT_FOOT,
            on: side(lf, &|c| c[0] || c[1]),
            ik: Ik::TwoBone,
            hint: [0.0, 0.0, 0.1],
            floor: rig.rest_height(LEFT_FOOT),
        },
        Contact {
            joint: RIGHT_TOE,
            on: side(rf, &|c| c[3]),
            ik: Ik::OneBone,
            hint: [0.0; 3],
            floor: right_toe_floor,
        },
        Contact {
            joint: LEFT_TOE,
            on: side(lf, &|c| c[1]),
            ik: Ik::OneBone,
            hint: [0.0; 3],
            floor: right_toe_floor,
        },
    ];

    correct_hips_y(poses, targets, &full);
    correct_hips_xz(poses, targets, &full, mask(Pin::Root), &effectors);
    let fixed = Corrector::new(&margins(&full), POS_WEIGHT * 10.0, ACC_WEIGHT);
    for bone in 0..J {
        correct_bone(poses, targets, &full, &fixed, bone, true);
    }
    effector_ik(rig, poses, targets, &full, &effectors);
    contact_ik(rig, poses, &full, &feet, &effectors);
}

fn margins(held: &[bool]) -> Vec<Margin> {
    held.iter()
        .map(|&h| if h { Margin::Pinned } else { Margin::Free })
        .collect()
}

fn correct_hips_y(poses: &mut [Pose], targets: &[Pose], full: &[bool]) {
    let c = Corrector::new(&margins(full), POS_WEIGHT * 10.0, ACC_WEIGHT * 0.1);
    let x: Vec<f64> = poses.iter().map(|p| p.root[1]).collect();
    let obs: Vec<f64> = targets.iter().map(|p| p.root[1]).collect();
    for (p, y) in poses.iter_mut().zip(c.interpolate(&obs, &x, 1)) {
        p.root[1] = y;
    }
}

fn correct_hips_xz(
    poses: &mut [Pose],
    targets: &[Pose],
    full: &[bool],
    root: &[bool],
    effectors: &[Contact],
) {
    let n = poses.len();
    let mut m = margins(full);
    let mut held = vec![false; n];
    for i in 0..n {
        held[i] = full[i] || root[i];
        let pinned_any = root[i] || effectors.iter().any(|c| c.on[i]);
        if pinned_any && m[i] != Margin::Pinned {
            m[i] = Margin::Within(ROOT_MARGIN);
        }
    }
    let c = Corrector::new(&m, POS_WEIGHT, ACC_WEIGHT);
    let mut x: Vec<f64> = poses.iter().flat_map(|p| [p.root[0], p.root[2]]).collect();
    let obs: Vec<f64> = targets
        .iter()
        .flat_map(|p| [p.root[0], p.root[2]])
        .collect();
    smooth_channels(&mut x, 2, &held);
    let fixed = c.interpolate(&obs, &x, 2);
    for (i, p) in poses.iter_mut().enumerate() {
        p.root[0] = fixed[2 * i];
        p.root[2] = fixed[2 * i + 1];
    }
}

/// A held frame next to a free one takes the mean of its neighbors (in
/// place, front to back, so it sees already-smoothed predecessors).
fn smooth_channels(x: &mut [f64], cols: usize, held: &[bool]) {
    let n = held.len();
    for i in 0..n {
        let prev = i.saturating_sub(1);
        let next = (i + 1).min(n - 1);
        let avg = |x: &mut [f64]| {
            for c in 0..cols {
                x[i * cols + c] = 0.5 * (x[prev * cols + c] + x[next * cols + c]);
            }
        };
        if i > 0 && held[i] && !held[prev] {
            avg(x);
        }
        if held[i] && !held[next] {
            avg(x);
        }
    }
}

/// Warp one bone's rotation track onto `targets` where `held`, through its
/// forward (Z) and up (Y) axes so quaternion sign flips can't tear it.
fn correct_bone(
    poses: &mut [Pose],
    targets: &[Pose],
    held: &[bool],
    corrector: &Corrector,
    bone: usize,
    smooth: bool,
) {
    let n = poses.len();
    let axes = |q: Q4| {
        let f = qrot(q, [0.0, 0.0, 1.0]);
        let u = qrot(q, [0.0, 1.0, 0.0]);
        [f[0], f[1], f[2], u[0], u[1], u[2]]
    };
    let cur: Vec<[f64; 6]> = poses.iter().map(|p| axes(p.q[bone])).collect();
    let tgt: Vec<[f64; 6]> = targets.iter().map(|p| axes(p.q[bone])).collect();
    let mut out = vec![[0.0; 6]; n];
    for d in 0..6 {
        let mut x: Vec<f64> = cur.iter().map(|a| a[d]).collect();
        let obs: Vec<f64> = (0..n)
            .map(|f| if held[f] { tgt[f][d] } else { 0.0 })
            .collect();
        if smooth {
            smooth_channels(&mut x, 1, held);
        }
        for (o, v) in out.iter_mut().zip(corrector.interpolate(&obs, &x, 1)) {
            o[d] = v;
        }
    }
    for (p, a) in poses.iter_mut().zip(&out) {
        p.q[bone] = look_rotation(unit([a[0], a[1], a[2]]), unit([a[3], a[4], a[5]]));
    }
}

fn unit(v: V3) -> V3 {
    let l = norm(v);
    if l > 0.0 { scale(v, 1.0 / l) } else { v }
}

/// The rotation whose Z axis is `forward` and whose Y axis is `up`
/// orthogonalized against it.
fn look_rotation(forward: V3, up: V3) -> Q4 {
    let t = unit(cross(up, forward));
    let y = cross(forward, t);
    quat(&[
        [t[0], y[0], forward[0]],
        [t[1], y[1], forward[1]],
        [t[2], y[2], forward[2]],
    ])
}

/// Every bone a pass edited, with the frames it must hit.
type Edited = BTreeMap<usize, Vec<bool>>;

fn blend_edits(poses: &mut [Pose], edited: &[Pose], masks: &Edited) {
    for (&bone, held) in masks {
        let c = Corrector::new(&margins(held), POS_WEIGHT * 10.0, ACC_WEIGHT);
        correct_bone(poses, edited, held, &c, bone, false);
    }
}

fn effector_ik(
    rig: &Rig,
    poses: &mut [Pose],
    targets: &[Pose],
    full: &[bool],
    effectors: &[Contact],
) {
    let mut masks = Edited::new();
    let mut ik = poses.to_vec();
    for c in effectors {
        let joint = c.joint;
        let par = parent(joint).unwrap();
        let grand = parent(par).unwrap();
        masks.entry(joint).or_insert_with(|| full.to_vec());
        masks.entry(par).or_insert_with(|| full.to_vec());
        masks.entry(grand).or_insert_with(|| full.to_vec());
        for f in 0..full.len() {
            if !c.on[f] {
                continue;
            }
            let (tq, tp) = rig.global(&targets[f], Some(joint));
            masks.get_mut(&par).unwrap()[f] = true;
            masks.get_mut(&grand).unwrap()[f] = true;
            two_bone_ik(rig, &mut ik[f], joint, tp, c.hint);
            masks.get_mut(&joint).unwrap()[f] = true;
            let (pq, _) = rig.global(&ik[f], Some(par));
            ik[f].q[joint] = qmul(qconj(pq), tq);
        }
    }
    blend_edits(poses, &ik, &masks);
}

fn contact_ik(
    rig: &Rig,
    poses: &mut [Pose],
    full: &[bool],
    feet: &[Contact],
    effectors: &[Contact],
) {
    // Frames this joint (or, for a toe, its foot) is pinned by an effector.
    let held_for = |joint: usize, par: usize| -> Vec<bool> {
        let mut m = full.to_vec();
        let pin = effectors
            .iter()
            .find(|c| c.joint == joint)
            .or_else(|| effectors.iter().find(|c| c.joint == par));
        if let Some(c) = pin {
            for (m, &on) in m.iter_mut().zip(&c.on) {
                *m |= on;
            }
        }
        m
    };
    let mut masks = Edited::new();
    let mut ik = poses.to_vec();

    for c in feet.iter().filter(|c| c.ik == Ik::TwoBone) {
        let joint = c.joint;
        let par = parent(joint).unwrap();
        let grand = parent(par).unwrap();
        let held = held_for(joint, par);
        for b in [par, grand, joint] {
            masks.entry(b).or_insert_with(|| held.clone());
        }
        let mut spans = contact_spans(&c.on, &held);
        spans.retain(|s| !(s.held_before(&held) && s.held_after(&held)));
        let points = contact_points(rig, poses, joint, &spans, &held, c.floor);
        for (f, target) in points.iter().enumerate() {
            let Some(target) = *target else {
                continue;
            };
            for b in [par, grand, joint] {
                masks.get_mut(&b).unwrap()[f] = true;
            }
            let pose = &mut ik[f];
            let (jq, _) = rig.global(pose, Some(joint));
            let w = reach_falloff(rig, joint, target, pose);
            let (op, og) = (pose.q[par], pose.q[grand]);
            two_bone_ik(rig, pose, joint, target, c.hint);
            pose.q[par] = slerp(op, pose.q[par], w);
            pose.q[grand] = slerp(og, pose.q[grand], w);
            let (pq, _) = rig.global(pose, Some(par));
            pose.q[joint] = qmul(qconj(pq), jq);
        }
    }
    blend_edits(poses, &ik, &masks);
    masks.clear();

    for c in feet.iter().filter(|c| c.ik == Ik::OneBone) {
        let joint = c.joint;
        let par = parent(joint).unwrap();
        let held = held_for(joint, par);
        masks.entry(par).or_insert_with(|| held.clone());
        let mut spans = contact_spans(&c.on, &held);
        spans.retain(|s| !s.held_before(&held) && !s.held_after(&held));
        for s in &spans {
            for (f, pose) in ik.iter_mut().enumerate().take(s.end).skip(s.start) {
                // Swing the toe down onto the floor at fixed length; it may slide.
                let (_, pp) = rig.global(pose, Some(par));
                let (_, mut target) = rig.global(pose, Some(joint));
                let len = norm(sub(target, pp));
                for _ in 0..10 {
                    target[1] = c.floor;
                    target = add(pp, scale(unit(sub(target, pp)), len));
                }
                one_bone_ik(rig, pose, joint, target);
                masks.get_mut(&par).unwrap()[f] = true;
            }
        }
    }
    blend_edits(poses, &ik, &masks);
}

/// `[start, end)` frames in contact.
struct Span {
    start: usize,
    end: usize,
}

impl Span {
    fn held_before(&self, held: &[bool]) -> bool {
        self.start != 0 && held[self.start - 1]
    }
    fn held_after(&self, held: &[bool]) -> bool {
        self.end != held.len() && held[self.end]
    }
}

fn contact_spans(on: &[bool], held: &[bool]) -> Vec<Span> {
    let mut spans = Vec::new();
    let mut start = None;
    for f in 0..held.len() {
        let c = on[f] && !held[f];
        match (c, start) {
            (true, None) => start = Some(f),
            (false, Some(s)) => {
                spans.push(Span { start: s, end: f });
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        spans.push(Span {
            start: s,
            end: held.len(),
        });
    }
    spans
}

/// Per frame, where the joint plants: one spot per span (the held frame it
/// touches, else its middle frame), at the frame's own height (at least the
/// floor) unless a held neighbor fixes it fully.
fn contact_points(
    rig: &Rig,
    poses: &[Pose],
    joint: usize,
    spans: &[Span],
    held: &[bool],
    floor: f64,
) -> Vec<Option<V3>> {
    let mut points = vec![None; poses.len()];
    for s in spans {
        let (before, after) = (s.held_before(held), s.held_after(held));
        let frame = if before {
            s.start - 1
        } else if after {
            s.end
        } else {
            (s.start + s.end) / 2
        };
        let target = rig.global(&poses[frame], Some(joint)).1;
        for (f, p) in points.iter_mut().enumerate().take(s.end).skip(s.start) {
            let mut t = target;
            if !before && !after {
                t[1] = rig.global(&poses[f], Some(joint)).1[1].max(floor);
            }
            *p = Some(t);
        }
    }
    points
}

/// IK weight: 1 while the target is within 99% of the chain's reach, then a
/// fast Gaussian falloff.
fn reach_falloff(rig: &Rig, joint: usize, target: V3, pose: &Pose) -> f64 {
    let mid = parent(joint).unwrap();
    let reach = norm(rig.offset[joint]) + norm(rig.offset[mid]);
    let base = rig.global(pose, parent(mid)).1;
    let t = ((norm(sub(target, base)) / reach - 0.99).max(0.0) / 0.01).powi(2);
    (-2.0 * t * t).exp()
}

fn axis_angle(axis: V3, angle: f64) -> Q4 {
    let (s, c) = (0.5 * angle).sin_cos();
    [axis[0] * s, axis[1] * s, axis[2] * s, c]
}

/// The shortest rotation taking direction `from` to `to`.
fn between(from: V3, to: V3) -> Q4 {
    const EPS: f64 = 1e-6;
    let (f, t) = (unit(from), unit(to));
    let d = dot(f, t);
    if d >= 1.0 - EPS {
        QI
    } else if d <= EPS - 1.0 {
        qnormalize([-f[2], f[1], f[0], 0.0])
    } else {
        let c = cross(f, t);
        let len = (dot(c, c) + d * d).sqrt();
        qnormalize([c[0], c[1], c[2], d + len])
    }
}

fn slerp(from: Q4, to: Q4, t: f64) -> Q4 {
    let mut cos = from.iter().zip(&to).map(|(a, b)| a * b).sum::<f64>();
    let sign = if cos < 0.0 { -1.0 } else { 1.0 };
    cos *= sign;
    let (s0, s1) = if cos < 1.0 - 1e-5 {
        let sin = (1.0 - cos * cos).sqrt();
        let omega = sin.atan2(cos);
        (((1.0 - t) * omega).sin() / sin, (t * omega).sin() / sin)
    } else {
        (1.0 - t, t)
    };
    std::array::from_fn(|k| from[k] * s0 + to[k] * s1 * sign)
}

/// Bend the chain `a -> b -> c` (c = `joint`) so `c` reaches `target`,
/// bending in the plane of the chain and `b`'s `hint` offset.
fn two_bone_ik(rig: &Rig, pose: &mut Pose, joint: usize, target: V3, hint: V3) {
    let (ci, bi) = (joint, parent(joint).unwrap());
    let ai = parent(bi).unwrap();
    let up = rig.global(pose, parent(ai));
    let child = |(gq, gp): (Q4, V3), q: Q4, t: V3| (qmul(gq, q), add(gp, qrot(gq, t)));
    let aw = child(up, pose.q[ai], rig.offset[ai]);
    let bw = child(aw, pose.q[bi], rig.offset[bi]);
    let cw = child(bw, pose.q[ci], rig.offset[ci]);
    let (a, b, c) = (aw.1, bw.1, cw.1);

    let eps = 1e-4;
    let l_ab = norm(sub(b, a));
    let l_bc = norm(sub(c, b));
    let l_at = norm(sub(a, target)).clamp(eps, (l_ab + l_bc) * 0.999);
    let angle = |l: V3, r: V3| {
        let (l, r) = (unit(l), unit(r));
        norm(cross(l, r)).atan2(dot(l, r))
    };
    let cosine_rule = |left: f64, right: f64, across: f64| {
        ((right * right + left * left - across * across) / (2.0 * left * right))
            .clamp(-1.0, 1.0)
            .acos()
    };
    let bac = angle(sub(a, b), sub(a, c));
    let abc = angle(sub(b, a), sub(b, c));
    if l_ab < eps || l_bc < eps {
        return;
    }
    let bac_want = cosine_rule(l_ab, l_at, l_bc);
    let abc_want = cosine_rule(l_ab, l_bc, l_at);

    let hint_world = add(b, qrot(bw.0, hint));
    let axis = cross(sub(c, a), sub(hint_world, a));
    let l = norm(axis);
    let axis = if l == 0.0 {
        [0.0, 0.0, 1.0]
    } else {
        scale(axis, 1.0 / l)
    };
    let in_b = qrot(qconj(bw.0), axis);
    pose.q[bi] = qmul(pose.q[bi], axis_angle(in_b, abc_want - abc));
    let in_a = qrot(qconj(aw.0), axis);
    pose.q[ai] = qmul(pose.q[ai], axis_angle(in_a, bac_want - bac));

    let aq = qmul(up.0, pose.q[ai]);
    let ac = qrot(qconj(aq), sub(c, a));
    let at = qrot(qconj(aq), sub(target, a));
    pose.q[ai] = qmul(pose.q[ai], between(ac, at));
}

/// Swing `joint`'s parent so `joint` points at `target`.
fn one_bone_ik(rig: &Rig, pose: &mut Pose, joint: usize, target: V3) {
    let ai = parent(joint).unwrap();
    let (aq, ap) = rig.global(pose, Some(ai));
    let b = add(ap, qrot(aq, rig.offset[joint]));
    let ab = qrot(qconj(aq), sub(b, ap));
    let at = qrot(qconj(aq), sub(target, ap));
    pose.q[ai] = qmul(pose.q[ai], between(ab, at));
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Margin {
    Free,
    /// Must hit the observation exactly.
    Pinned,
    /// Must land within this distance of the observation.
    Within(f64),
}

/// `TrajectoryCorrector`: per channel, minimize
/// `pos |x - r|^2 + vel |V(x - r)|^2 + acc |A(x - r)|^2` around a reference
/// `r`, pinned frames exact, margin frames held inside their ball by ADMM.
struct Corrector {
    pinned: Vec<usize>,
    free: Vec<usize>,
    within: Vec<(usize, f64)>,
    /// The normal matrix `pos I + vel V^T V + acc A^T A`.
    normal: Band,
    step: f64,
    /// Cholesky of `N + step S^T S` over the free frames.
    chol: Band,
}

impl Corrector {
    fn new(margins: &[Margin], pos: f64, acc: f64) -> Self {
        let n = margins.len();
        let mut normal = vec![[0.0; 3]; n];
        for i in 0..n {
            band::add_outer(&mut normal, &[(i, 1.0)], pos);
        }
        for i in 0..n.saturating_sub(1) {
            band::add_outer(&mut normal, &[(i, -1.0), (i + 1, 1.0)], VEL_WEIGHT);
        }
        for i in 0..n.saturating_sub(2) {
            band::add_outer(&mut normal, &[(i, -1.0), (i + 1, 2.0), (i + 2, -1.0)], acc);
        }
        let diag_max = normal.iter().map(|r| r[0]).fold(0.0, f64::max);
        let step = 0.5 * diag_max.sqrt();
        let mut pinned = Vec::new();
        let mut free = Vec::new();
        let mut within = Vec::new();
        for (i, m) in margins.iter().enumerate() {
            match *m {
                Margin::Pinned => pinned.push(i),
                Margin::Free => free.push(i),
                Margin::Within(r) => {
                    free.push(i);
                    within.push((i, r));
                }
            }
        }
        let m = free.len();
        let mut reduced = vec![[0.0; 3]; m];
        for a in 0..m {
            for k in 0..3 {
                if a + k < m {
                    let d = free[a + k] - free[a];
                    if d <= 2 {
                        reduced[a][k] = normal[free[a]][d];
                    }
                }
            }
            if within.iter().any(|&(i, _)| i == free[a]) {
                reduced[a][0] += step;
            }
        }
        Self {
            pinned,
            free,
            within,
            normal,
            step,
            chol: band::cholesky(&reduced),
        }
    }

    /// `observations` and `reference` are `[frames, cols]` row-major.
    fn interpolate(&self, obs: &[f64], reference: &[f64], cols: usize) -> Vec<f64> {
        if self.pinned.is_empty() && self.within.is_empty() {
            return reference.to_vec();
        }
        let mut x = reference.to_vec();
        if self.within.is_empty() {
            self.x_update(&mut x, &[], &[], reference, obs, cols);
            return x;
        }
        let w = self.within.len();
        let mut z = vec![0.0; w * cols];
        let mut zt = vec![0.0; w * cols];
        let mut u = vec![0.0; w * cols];
        for (k, &(i, _)) in self.within.iter().enumerate() {
            for c in 0..cols {
                zt[k * cols + c] = obs[i * cols + c];
                z[k * cols + c] = reference[i * cols + c];
            }
        }
        for _ in 0..ADMM_ITERS {
            self.x_update(&mut x, &z, &u, reference, obs, cols);
            for (k, &(i, r)) in self.within.iter().enumerate() {
                let d: Vec<f64> = (0..cols)
                    .map(|c| x[i * cols + c] + u[k * cols + c] - zt[k * cols + c])
                    .collect();
                let len = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                let s = if len > r { r / len } else { 1.0 };
                for c in 0..cols {
                    z[k * cols + c] = zt[k * cols + c] + d[c] * s;
                }
            }
            for (k, &(i, _)) in self.within.iter().enumerate() {
                for c in 0..cols {
                    u[k * cols + c] += x[i * cols + c] - z[k * cols + c];
                }
            }
        }
        x
    }

    fn x_update(&self, x: &mut [f64], z: &[f64], u: &[f64], xt: &[f64], xo: &[f64], cols: usize) {
        let n = self.normal.len();
        let mut diff = xt.to_vec();
        for &i in &self.pinned {
            for c in 0..cols {
                diff[i * cols + c] -= xo[i * cols + c];
            }
        }
        for c in 0..cols {
            let col: Vec<f64> = (0..n).map(|i| diff[i * cols + c]).collect();
            let mut r = band::mul(&self.normal, &col);
            for (k, &(i, _)) in self.within.iter().enumerate() {
                r[i] += self.step * (z[k * cols + c] - u[k * cols + c]);
            }
            let mut red: Vec<f64> = self.free.iter().map(|&i| r[i]).collect();
            band::solve(&self.chol, &mut red);
            for (&i, v) in self.free.iter().zip(red) {
                x[i * cols + c] = v;
            }
            for &i in &self.pinned {
                x[i * cols + c] = xo[i * cols + c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pinned frames are hit exactly and drag their neighbors along.
    #[test]
    fn corrector_pins_exactly_and_stays_smooth() {
        let n = 20;
        let mut m = vec![Margin::Free; n];
        m[5] = Margin::Pinned;
        m[12] = Margin::Pinned;
        let c = Corrector::new(&m, POS_WEIGHT * 10.0, ACC_WEIGHT);
        let reference: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin()).collect();
        let mut obs = vec![0.0; n];
        obs[5] = 2.0;
        obs[12] = -1.0;
        let x = c.interpolate(&obs, &reference, 1);
        assert_eq!(x[5], 2.0);
        assert_eq!(x[12], -1.0);
        // Neighbors follow the pin (velocity preservation carries the shift).
        assert!(x[4] - reference[4] > 0.5 && x[6] - reference[6] > 0.5);
    }

    #[test]
    fn margin_holds_inside_the_ball() {
        let n = 30;
        let mut m = vec![Margin::Free; n];
        m[10..15].fill(Margin::Within(0.04));
        let c = Corrector::new(&m, POS_WEIGHT, ACC_WEIGHT);
        let reference: Vec<f64> = (0..n).flat_map(|i| [i as f64 * 0.01, 0.0]).collect();
        let obs: Vec<f64> = (0..n).flat_map(|_| [0.5, 0.5]).collect();
        let x = c.interpolate(&obs, &reference, 2);
        for f in 10..15 {
            let d = ((x[2 * f] - 0.5).powi(2) + (x[2 * f + 1] - 0.5).powi(2)).sqrt();
            assert!(d < 0.04 + 1e-3, "frame {f}: {d}");
        }
    }

    #[test]
    fn two_bone_ik_reaches() {
        let rig = Rig::new();
        let mut pose = Pose {
            q: [QI; J],
            root: rig.offset[0],
        };
        let (_, foot) = rig.global(&pose, Some(LEFT_FOOT));
        let target = add(foot, [0.05, 0.12, 0.08]);
        two_bone_ik(&rig, &mut pose, LEFT_FOOT, target, [0.0, 0.0, 0.1]);
        let (_, got) = rig.global(&pose, Some(LEFT_FOOT));
        assert!(norm(sub(got, target)) < 1e-3, "{got:?} vs {target:?}");
    }
}
