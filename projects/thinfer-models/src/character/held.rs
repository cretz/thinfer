//! Holding an object: a prop bound rigidly to one hand, and, for a
//! two-handed grip, the other hand brought onto the prop's second grip in
//! every clip frame, both hands' fingers closed around the handle.
//!
//! The arms move as arms do: the elbow is a hinge, the forearm turns the
//! hand within its range, the wrist bends within its own; a hand may hold a
//! handle at any roll about it, so each frame takes the elbow's swivel and
//! the hand's roll that keep every joint in its range, nearest the motion.
//! The fingers close joint by joint until their skin meets the handle.
//!
//! A hand's grip frame comes from its bones and skin on the shaped body:
//! the handle runs across the palm along the knuckle line (pinky to index),
//! its surface on the palm's skin. A prop marks where it is held with nodes
//! `grip.R` (and `grip.L` for two hands): the right grip's +Y runs along the
//! handle toward the left grip and its +Z out of the palm. Both thumbs point
//! down the handle, away from the left grip (toward a tool's working end):
//! `grip.R` is the lead hand's, nearer the working end.

use std::f64::consts::PI;

use crate::anny::AnnyData;
use crate::anny::geom::{
    I3, M3, V3, add, cross, dot, mat_mul, mat_vec, norm, quat, quat_mat, scale, sub, transpose,
};
use crate::anny::model::{Body, Rigid, pose};

const DEG: f64 = PI / 180.0;
/// Where along wrist -> knuckles the palm's middle sits.
pub(crate) const PALM_ALONG: f64 = 0.6;
/// Where a handle may lie across the hand (share of wrist -> knuckles:
/// from the palm's heel to the fingers' first segments), in steps.
const GRIP_FROM: f64 = 0.3;
const GRIP_TO: f64 = 1.2;
const GRIP_STEPS: usize = 36;
/// Up in the posed space [`pose`] returns (Kimodo's world, Y up; the rest
/// body is Z up).
pub(crate) const UP: V3 = [0.0, 1.0, 0.0];
/// The share of the arm's full reach a grip may ask for (a held tool never
/// locks the elbow straight).
pub(crate) const ELBOW_SLACK: f64 = 0.95;
/// Hands within this (m) of each other can share one handle.
const SHARED_SPAN: f64 = 0.8;
/// The least a ground tool's handle leans forward off straight down from
/// the lead hand (rad): where the handle could reach the ground beneath the
/// hand, the working end still lands ahead of it, as a hoe's or a rake's
/// does.
const MIN_LEAN: f64 = 0.5;
/// What a handle and the fist on it keep off the head (m) past the head's
/// radius: above the hands it runs past the face.
const HEAD_CLEAR: f64 = 0.03;
// Normal adult joint ranges (American Academy of Orthopaedic Surgeons).
/// Elbow flexion from straight (it does not bend the other way).
const ELBOW_FLEX: f64 = 150.0 * DEG;
/// Forearm pronation and supination, each way from the rest pose's
/// neutral (palm toward the thigh).
const FOREARM_TURN: f64 = 80.0 * DEG;
/// Wrist flexion (toward the palm), extension, radial (thumb side) and
/// ulnar deviation, off the forearm's line.
const WRIST_FLEX: f64 = 80.0 * DEG;
const WRIST_EXT: f64 = 70.0 * DEG;
const WRIST_RADIAL: f64 = 20.0 * DEG;
const WRIST_ULNAR: f64 = 30.0 * DEG;
/// A finger's sideways swing at its knuckle (MCP abduction and adduction,
/// each way).
const FINGER_ABDUCT: f64 = 20.0 * DEG;
/// Finger flexion at the knuckle, middle and end joints; the thumb's
/// knuckle and end joints.
const FINGER_FLEX: [f64; 3] = [90.0 * DEG, 100.0 * DEG, 90.0 * DEG];
const THUMB_FLEX: [f64; 2] = [50.0 * DEG, 80.0 * DEG];
/// The thumb's base (carpometacarpal) joint: flexion, extension and palmar
/// abduction.
const THUMB_CMC_FLEX: f64 = 15.0 * DEG;
const THUMB_CMC_EXT: f64 = 20.0 * DEG;
const THUMB_CMC_ABDUCT: f64 = 70.0 * DEG;
/// The torso's bones, pelvis to neck: the capsules a handle stays out of.
pub(crate) const TORSO: [&str; 5] = ["Hips", "Spine1", "Spine2", "Chest", "Neck"];
/// Steps across the box a ground tool's upper grip is sought in (and its
/// headings), per refinement.
const STAND_STEPS: usize = 12;
/// Steps across each of the thumb's four ranges, per refinement.
const THUMB_STEPS: usize = 12;
/// The widest handle (radius, m) a hand closes around: past it, a part of
/// the object is not its handle.
const FIST_HANDLE: f64 = 0.05;
/// Steps of the search over the elbow's swivel and the hand's roll about
/// the handle (a full turn each).
const TURNS: usize = 72;
/// Steps of the first, whole-range search of a finger's bends.
const HUG_STEPS: usize = 30;
/// How far (m) a segment's skin may stand off what it rests on and still
/// hold it: the skin's own give under a grip.
pub(crate) const SKIN_GIVE: f64 = 0.002;
const FINGERS: [&str; 4] = ["Index", "Middle", "Ring", "Pinky"];

/// A hand's grip on the rest body (Anny frame): the handle's center point,
/// its axis (pinky -> index), the palm's normal (out of the palm), the
/// hand's run (wrist -> knuckles) and how far the fist reaches from the
/// handle's center.
#[derive(Clone, Copy, Debug)]
pub struct HandFrame {
    pub point: V3,
    pub axis: V3,
    pub normal: V3,
    pub along: V3,
    pub fist: f64,
}

impl HandFrame {
    /// The frame a held handle takes: y along the handle toward the other
    /// hand, the thumb's side (a hammer's or a broom's grip: the thumbs
    /// point up the handle, its working end leaves the fist on the pinky's
    /// side, so a tool carried at rest hangs end down), z = the palm's normal.
    pub(crate) fn rigid(&self) -> Rigid {
        let y = self.axis;
        let x = cross(y, self.normal);
        Rigid {
            r: [
                [x[0], y[0], self.normal[0]],
                [x[1], y[1], self.normal[1]],
                [x[2], y[2], self.normal[2]],
            ],
            t: self.point,
        }
    }
}

/// What a hand needs to know of a held object, measured in its grip's frame
/// (+Y along the handle toward the other grip).
#[derive(Clone, Copy, Debug)]
pub struct Tool {
    /// The handle's radius (m).
    pub radius: f64,
    /// Which way, square to the handle, the working end's head stands off
    /// it (a hoe's blade, a rake's tines), if it does.
    pub head: Option<V3>,
}

/// Measure a held object from its points in its first grip's frame; `upper`
/// is how far it runs past that grip toward the second.
pub fn tool(points: &[V3], upper: f64) -> Tool {
    let perp = |p: &V3| (p[0] * p[0] + p[2] * p[2]).sqrt();
    // The handle: what runs from the grip toward the far end, as thin as a
    // fist closes on.
    let mut handle: Vec<f64> = points
        .iter()
        .filter(|p| p[1] >= 0.0 && p[1] <= upper)
        .map(perp)
        .filter(|&r| r < FIST_HANDLE)
        .collect();
    if handle.is_empty() {
        handle = points
            .iter()
            .map(perp)
            .filter(|&r| r < FIST_HANDLE)
            .collect();
    }
    handle.sort_by(f64::total_cmp);
    let radius = handle
        .get(handle.len() / 2)
        .copied()
        .unwrap_or(0.5 * FIST_HANDLE);
    // The head: the working end's points standing off the handle.
    let off: Vec<V3> = points
        .iter()
        .filter(|p| p[1] < 0.0 && perp(p) > 2.0 * radius)
        .map(|p| [p[0], 0.0, p[2]])
        .collect();
    let head = (!off.is_empty())
        .then(|| off.iter().fold([0.0; 3], |a, p| add(a, *p)))
        .filter(|s| norm(*s) > 1e-9)
        .map(unit);
    Tool { radius, head }
}

pub(crate) fn unit(v: V3) -> V3 {
    scale(v, 1.0 / norm(v).max(1e-12))
}

/// Rotation by `angle` (rad) about unit `axis`.
pub(crate) fn about(axis: V3, angle: f64) -> M3 {
    let (s, c) = (angle * 0.5).sin_cos();
    quat_mat([axis[0] * s, axis[1] * s, axis[2] * s, c])
}

/// The smallest rotation taking unit `a` onto unit `b`.
fn between(a: V3, b: V3) -> M3 {
    let c = dot(a, b).clamp(-1.0, 1.0);
    let ax = cross(a, b);
    let s = norm(ax);
    if s < 1e-9 {
        if c > 0.0 {
            return I3;
        }
        // Opposite: half a turn about any perpendicular.
        let p = if a[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        return about(unit(cross(a, p)), PI);
    }
    about(scale(ax, 1.0 / s), s.atan2(c))
}

/// The rotation with columns `x`, `y` and `x` x `y` (`x`, `y` orthonormal).
fn frame(x: V3, y: V3) -> M3 {
    let z = cross(x, y);
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}

/// How far (rad) rotation `m` turns.
pub(crate) fn angle(m: &M3) -> f64 {
    ((m[0][0] + m[1][1] + m[2][2] - 1.0) * 0.5)
        .clamp(-1.0, 1.0)
        .acos()
}

/// The part of rotation `m` about unit `axis` (rad, -pi..pi): its twist in
/// a swing-twist split.
fn twist(m: &M3, axis: V3) -> f64 {
    let q = quat(m);
    let t = 2.0 * dot([q[0], q[1], q[2]], axis).atan2(q[3]);
    if t > PI {
        t - 2.0 * PI
    } else if t < -PI {
        t + 2.0 * PI
    } else {
        t
    }
}

/// `v` without its part along unit `n`.
pub(crate) fn square_to(v: V3, n: V3) -> V3 {
    sub(v, scale(n, dot(v, n)))
}

pub(crate) fn bone(data: &AnnyData, name: &str) -> Option<usize> {
    data.bone_labels.iter().position(|b| b == name)
}

/// The body's vertices bound mostly to bone `b`.
pub(crate) fn owned(data: &AnnyData, b: usize) -> impl Iterator<Item = usize> + '_ {
    (0..data.skin.len()).filter(move |&v| {
        data.skin[v]
            .iter()
            .any(|&(x, w)| x as usize == b && w > 0.5)
    })
}

/// The `side` ("Left" / "Right") hand's grip frame on the rest body, about
/// a handle of `radius` (m). The handle lies on the palm's skin, across it
/// where the fingers close farthest around it (a power grip: across the
/// fingers' roots, not the palm's middle).
pub fn hand_frame(data: &AnnyData, body: &Body, side: &str, radius: f64) -> Option<HandFrame> {
    let h = |n: &str| bone(data, &format!("{side}Hand{n}")).map(|b| body.heads[b]);
    let hand = bone(data, &format!("{side}Hand"))?;
    let wrist = body.heads[hand];
    let (index, pinky, thumb) = (h("Index2")?, h("Pinky2")?, h("Thumb3")?);
    let knuckles = scale(add(index, pinky), 0.5);
    let along = unit(sub(knuckles, wrist));
    // The knuckle line, square to the fingers.
    let axis = unit(square_to(sub(index, pinky), along));
    let mut normal = unit(cross(axis, along));
    let palm = add(wrist, scale(sub(knuckles, wrist), PALM_ALONG));
    if dot(sub(thumb, palm), normal) < 0.0 {
        normal = scale(normal, -1.0);
    }
    // The hand's skin, the fingers' included, the thumb's not (its root
    // stands off the palm: a handle lies across the palm, the thumb closes
    // over it).
    let prefix = format!("{side}Hand");
    let skin: Vec<V3> = (0..data.skin.len())
        .filter(|&v| {
            data.skin[v].iter().any(|&(b, w)| {
                let name = &data.bone_labels[b as usize];
                w > 0.5 && name.starts_with(&prefix) && !name.contains("Thumb")
            })
        })
        .map(|v| body.vertices[v])
        .collect();
    let width = 0.5 * norm(sub(index, pinky));
    let run = norm(sub(knuckles, wrist));
    // The handle laid on the skin at `t` of the way wrist -> knuckles:
    // the skin under a handle's width there, across the knuckles' width.
    let at = |t: f64| -> Option<HandFrame> {
        let on = add(wrist, scale(along, t * run));
        let top = skin
            .iter()
            .map(|p| sub(*p, on))
            .filter(|o| dot(*o, along).abs() < radius && dot(*o, axis).abs() < width)
            .map(|o| dot(o, normal))
            .reduce(f64::max)?;
        let point = add(on, scale(normal, top + radius));
        let fist = skin
            .iter()
            .filter(|p| dot(sub(**p, wrist), along) < run)
            .map(|p| norm(sub(*p, point)))
            .fold(0.0, f64::max);
        Some(HandFrame {
            point,
            axis,
            normal,
            along,
            fist,
        })
    };
    // How the fingers fit a handle there: their segments' summed gap to
    // its surface (m), and how far round it their tips reach from the palm
    // (rad, the mean).
    let fit = |g: &HandFrame| -> Option<(f64, f64)> {
        let (mut gap, mut round) = (0.0, 0.0);
        let palm = scale(normal, -1.0);
        for name in FINGERS {
            let digit = Digit::new(data, body, side, name, 2, &FINGER_FLEX, g)?;
            let (_, moved) = digit.drawn_in(g);
            let closed = digit.hug(moved, g.point, g.axis, radius, palm, along)?;
            let o = sub(closed.tip, g.point);
            // 0 on the palm, a quarter turn past the knuckles' side, half
            // on the far side, on round toward the wrist.
            let a = dot(o, along).atan2(dot(o, palm));
            round += if a < 0.0 { a + 2.0 * PI } else { a };
            gap += closed.gap;
        }
        Some((gap, round / FINGERS.len() as f64))
    };
    let mut best: Option<(f64, f64, HandFrame)> = None;
    for i in 0..=GRIP_STEPS {
        let t = GRIP_FROM + (GRIP_TO - GRIP_FROM) * i as f64 / GRIP_STEPS as f64;
        let Some(g) = at(t) else { continue };
        let Some((gap, w)) = fit(&g) else { continue };
        // Fingers on the handle all along first, then the farthest round.
        let snug = FINGERS.len() as f64 * 3.0 * SKIN_GIVE;
        if best
            .as_ref()
            .is_none_or(|b| match (gap <= snug, b.0 <= snug) {
                (true, true) => w > b.1,
                (true, false) => true,
                (false, true) => false,
                (false, false) => gap < b.0,
            })
        {
            best = Some((gap, w, g));
        }
    }
    let (gap, w, g) = best.or_else(|| at(PALM_ALONG).map(|g| (0.0, 0.0, g)))?;
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        side,
        along = dot(sub(g.point, wrist), along) / run,
        wrap_deg = (w / DEG).round(),
        gap,
        "held: grip across the hand"
    );
    Some(g)
}

/// The lead hand of a two-handed tool in `frames`, the one nearer its
/// working end. A tool held by its handle reaches away from the holder: the
/// hand nearer the shoulders grips toward the butt, the other toward the
/// head (a hoe's lower hand, a bat's or an axe's top hand as it swings out).
/// Taken over the frames whose hands are within a handle's reach of each
/// other; Right without such frames.
pub fn lead_hand(data: &AnnyData, body: &Body, frames: &[Vec<Rigid>]) -> Side {
    let (Some(r), Some(l), Some(la), Some(ra)) = (
        bone(data, "RightHand"),
        bone(data, "LeftHand"),
        bone(data, "LeftArm"),
        bone(data, "RightArm"),
    ) else {
        return Side::Right;
    };
    let (mut further, mut shared) = (0.0, 0);
    for d in frames {
        let (world, _) = pose(data, body, d);
        if norm(sub(world[l].t, world[r].t)) < SHARED_SPAN {
            let shoulders = scale(add(world[la].t, world[ra].t), 0.5);
            further += norm(sub(world[l].t, shoulders)) - norm(sub(world[r].t, shoulders));
            shared += 1;
        }
    }
    let side = if further > 0.0 {
        Side::Left
    } else {
        Side::Right
    };
    tracing::info!(target: thinfer_core::trace::DIAG, frames = frames.len(), shared, lead = side.name(), "held: lead hand");
    side
}

/// A hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Right,
    Left,
}

impl Side {
    pub fn name(self) -> &'static str {
        match self {
            Side::Right => "Right",
            Side::Left => "Left",
        }
    }

    pub fn other(self) -> Side {
        match self {
            Side::Right => Side::Left,
            Side::Left => Side::Right,
        }
    }
}

/// The `side` hand's palm on the rest body, for laying it on a surface: the
/// palm side's skin centroid (between the wrist and the knuckles), the
/// knuckle line, the palm's normal and the fingers' run.
pub(crate) fn palm_frame(data: &AnnyData, body: &Body, side: &str) -> Option<HandFrame> {
    let h = |n: &str| bone(data, &format!("{side}Hand{n}")).map(|b| body.heads[b]);
    let hand = bone(data, &format!("{side}Hand"))?;
    let wrist = body.heads[hand];
    let (index, pinky, thumb) = (h("Index2")?, h("Pinky2")?, h("Thumb3")?);
    let knuckles = scale(add(index, pinky), 0.5);
    let along = unit(sub(knuckles, wrist));
    let axis = unit(square_to(sub(index, pinky), along));
    let mut normal = unit(cross(axis, along));
    let mid = add(wrist, scale(sub(knuckles, wrist), PALM_ALONG));
    if dot(sub(thumb, mid), normal) < 0.0 {
        normal = scale(normal, -1.0);
    }
    let run = norm(sub(knuckles, wrist));
    let palm: Vec<V3> = owned(data, hand)
        .map(|v| body.vertices[v])
        .filter(|p| {
            let o = sub(*p, wrist);
            dot(o, normal) > 0.0 && (0.0..run).contains(&dot(o, along))
        })
        .collect();
    if palm.is_empty() {
        return None;
    }
    let c = scale(
        palm.iter().fold([0.0; 3], |a, p| add(a, *p)),
        1.0 / palm.len() as f64,
    );
    Some(HandFrame {
        point: c,
        axis,
        normal,
        along,
        fist: 0.0,
    })
}

/// Where a prop goes on the rest body: the transform taking the prop's
/// space onto `side`'s hand, its first grip (`grip`: origin, +Y along the
/// handle, +Z out of the palm) on the hand's grip frame about a handle of
/// `radius`.
pub fn place(data: &AnnyData, body: &Body, grip: &Rigid, side: Side, radius: f64) -> Option<Rigid> {
    let hand = hand_frame(data, body, side.name(), radius)?.rigid();
    Some(hand.then(&grip.inverse()))
}

/// A segment with a radius: a body part kept clear of.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Capsule {
    pub(crate) from: V3,
    pub(crate) to: V3,
    pub(crate) radius: f64,
}

/// An arm on the rest body: its bones (upper arm, forearm, hand), their
/// runs, the elbow's hinge axis (the rest pose's bend), and the hand's grip.
pub(crate) struct Arm {
    pub(crate) bones: [usize; 3],
    pub(crate) upper: V3,
    pub(crate) fore: V3,
    pub(crate) hinge: V3,
    pub(crate) lengths: [f64; 2],
    pub(crate) grip: HandFrame,
    /// The upper arm's and the forearm's skin radius (their skin's mean
    /// distance from the bone).
    pub(crate) thick: [f64; 2],
}

impl Arm {
    pub(crate) fn new(data: &AnnyData, body: &Body, side: &str, grip: HandFrame) -> Option<Arm> {
        let [a, f, h] = ["Arm", "ForeArm", "Hand"].map(|n| bone(data, &format!("{side}{n}")));
        let (a, f, h) = (a?, f?, h?);
        let up = |b: usize| data.bone_parents[b] as usize;
        if up(f) != a || up(h) != f {
            return None;
        }
        let (upper, fore) = (
            sub(body.heads[f], body.heads[a]),
            sub(body.heads[h], body.heads[f]),
        );
        let mut hinge = cross(upper, fore);
        if norm(hinge) < 1e-6 * norm(upper) * norm(fore) {
            // A straight rest arm: the elbow bends toward the palm.
            hinge = cross(upper, grip.normal);
        }
        let thick = [(a, f), (f, h)].map(|(b, c)| {
            let ds: Vec<f64> = owned(data, b)
                .map(|v| segment_gap(body.vertices[v], body.heads[b], body.heads[c]))
                .collect();
            ds.iter().sum::<f64>() / ds.len().max(1) as f64
        });
        Some(Arm {
            thick,
            bones: [a, f, h],
            upper: unit(upper),
            fore: unit(fore),
            hinge: unit(hinge),
            lengths: [norm(upper), norm(fore)],
            grip,
        })
    }
}

/// One candidate arm: how far its joints pass their ranges (rad), how far
/// it strays from the motion (rad), and its turns (rest to posed) of the
/// upper arm, the forearm and the hand.
struct Reach {
    over: f64,
    stray: f64,
    turns: [M3; 3],
}

impl Reach {
    fn better(&self, o: &Reach) -> bool {
        if (self.over - o.over).abs() > 1e-9 {
            self.over < o.over
        } else {
            self.stray < o.stray
        }
    }
}

/// Close `arm`'s hand on the handle through `at` running along `down`
/// (toward the working end, out of the fist's pinky side): the hand at the
/// roll about the handle and the elbow at the swivel that keep the joints in
/// their ranges, nearest the motion's arm and `prev` (the hand's turn the
/// frame before), `steer` adding what a roll costs the held object (rad).
/// The hand's turn (rest to posed) it takes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn grasp(
    data: &AnnyData,
    body: &Body,
    d: &mut [Rigid],
    arm: &Arm,
    at: V3,
    down: V3,
    steer: &dyn Fn(&M3) -> f64,
    prev: Option<&M3>,
    avoid: &[Capsule],
) -> M3 {
    let [ua, fa, h] = arm.bones;
    let (world, tr) = pose(data, body, d);
    let shoulder = world[ua].t;
    let (motion_upper, motion_hand) = (tr[ua].r, tr[h].r);
    let near = prev.copied().unwrap_or(motion_hand);
    let elbow_now = world[fa].t;
    // The hand turned so its knuckle line runs along the handle.
    let lined = mat_mul(
        &between(
            unit(mat_vec(&motion_hand, scale(arm.grip.axis, -1.0))),
            down,
        ),
        &motion_hand,
    );
    let wrist_to_grip = sub(arm.grip.point, body.heads[h]);
    let try_arm = |roll: f64, swivel: f64| -> Reach {
        let hand = mat_mul(&about(down, roll), &lined);
        let wrist = sub(at, mat_vec(&hand, wrist_to_grip));
        let Shape {
            turns,
            elbow,
            wrist: reached,
            over: joints,
        } = arm.shape(shoulder, elbow_now, &hand, wrist, swivel);
        let upper = turns[0];
        // The arm's skin kept out of `avoid` (m).
        let into = [
            (scale(add(shoulder, elbow), 0.5), arm.thick[0]),
            (elbow, arm.thick[0].max(arm.thick[1])),
            (scale(add(elbow, reached), 0.5), arm.thick[1]),
        ]
        .iter()
        .map(|&(p, r)| {
            avoid
                .iter()
                .map(|c| (c.radius + r - segment_gap(p, c.from, c.to)).max(0.0))
                .fold(0.0, f64::max)
        })
        .sum::<f64>();
        let over = into + joints;
        let stray = angle(&mat_mul(&upper, &transpose(&motion_upper)))
            + angle(&mat_mul(&hand, &transpose(&near)))
            + steer(&hand);
        Reach { over, stray, turns }
    };
    let step = 2.0 * PI / TURNS as f64;
    let (mut roll, mut swivel) = (0.0, 0.0);
    let mut best = try_arm(0.0, 0.0);
    for i in 0..TURNS {
        for j in 0..TURNS {
            let (r, s) = (i as f64 * step, j as f64 * step);
            let c = try_arm(r, s);
            if c.better(&best) {
                (best, roll, swivel) = (c, r, s);
            }
        }
    }
    // Finer about the best, twice.
    let mut span = step;
    for _ in 0..2 {
        let (r0, s0) = (roll, swivel);
        for i in -4..=4 {
            for j in -4..=4 {
                let (r, s) = (r0 + i as f64 * span / 4.0, s0 + j as f64 * span / 4.0);
                let c = try_arm(r, s);
                if c.better(&best) {
                    (best, roll, swivel) = (c, r, s);
                }
            }
        }
        span /= 4.0;
    }
    arm.set(data, body, d, &world, &best.turns);
    best.turns[2]
}

/// One shape of an arm: the upper arm's, the forearm's and the hand's turns
/// (rest to posed), the elbow, the wrist it reaches (short of the one asked
/// for when that is out of reach) and how far the elbow, the forearm's turn
/// and the wrist pass their ranges (rad).
pub(crate) struct Shape {
    pub(crate) turns: [M3; 3],
    pub(crate) elbow: V3,
    pub(crate) wrist: V3,
    pub(crate) over: f64,
}

impl Arm {
    /// The arm from `shoulder` to `wrist` with the hand turned `hand` (rest
    /// to posed), the elbow swung `swivel` (rad) about the shoulder-wrist
    /// line from toward `hint` (where the motion holds it).
    pub(crate) fn shape(&self, shoulder: V3, hint: V3, hand: &M3, wrist: V3, swivel: f64) -> Shape {
        let [a, b] = self.lengths;
        let rest_upper = frame(self.upper, self.hinge);
        let rest_fore = frame(self.fore, self.hinge);
        // The wrist's axes on the forearm: flexion toward the palm, radial
        // toward the thumb.
        let palmward = unit(square_to(self.grip.normal, self.fore));
        let radial = unit(square_to(square_to(self.grip.axis, self.fore), palmward));
        let to = sub(wrist, shoulder);
        let dist = norm(to).clamp((a - b).abs() + 1e-4, a + b - 1e-4);
        let k = if norm(to) > 1e-9 {
            unit(to)
        } else {
            scale(UP, -1.0)
        };
        let along = (a * a - b * b + dist * dist) / (2.0 * dist);
        let radius = (a * a - along * along).max(0.0).sqrt();
        let mut p0 = square_to(sub(hint, shoulder), k);
        if norm(p0) < 1e-6 {
            p0 = square_to(scale(UP, -1.0), k);
        }
        let p0 = unit(p0);
        let q0 = cross(k, p0);
        let out = add(scale(p0, swivel.cos()), scale(q0, swivel.sin()));
        let elbow = add(shoulder, add(scale(k, along), scale(out, radius)));
        let reached = add(shoulder, scale(k, dist));
        let (u, f) = (unit(sub(elbow, shoulder)), unit(sub(reached, elbow)));
        let n = unit(cross(out, k));
        let upper = mat_mul(&frame(u, n), &transpose(&rest_upper));
        let fore0 = mat_mul(&frame(f, n), &transpose(&rest_fore));
        let bend = dot(u, f).clamp(-1.0, 1.0).acos();
        // The hand off the forearm: its turn about the forearm (the
        // forearm's own), then the wrist's bend.
        let rel = mat_mul(&transpose(&fore0), hand);
        let turn = twist(&rel, self.fore);
        let fore = mat_mul(&fore0, &about(self.fore, 0.5 * turn));
        let bent = mat_vec(&mat_mul(&rel, &about(self.fore, -turn)), self.grip.along);
        let ahead = dot(bent, self.fore);
        let flex = dot(bent, palmward).atan2(ahead);
        let dev = dot(bent, radial).atan2(ahead);
        let over = (bend - ELBOW_FLEX).max(0.0)
            + (turn.abs() - FOREARM_TURN).max(0.0)
            + (flex - WRIST_FLEX).max(0.0)
            + (-flex - WRIST_EXT).max(0.0)
            + (dev - WRIST_RADIAL).max(0.0)
            + (-dev - WRIST_ULNAR).max(0.0);
        Shape {
            turns: [upper, fore, *hand],
            elbow,
            wrist: reached,
            over,
        }
    }

    /// Pose the arm in `d` with `turns` (rest to posed: upper arm, forearm,
    /// hand), the bones above it as in `world`.
    pub(crate) fn set(
        &self,
        data: &AnnyData,
        body: &Body,
        d: &mut [Rigid],
        world: &[Rigid],
        turns: &[M3; 3],
    ) {
        let [ua, fa, h] = self.bones;
        let up = data.bone_parents[ua] as usize;
        let w_ua = mat_mul(&turns[0], &body.rest[ua].r);
        let w_fa = mat_mul(&turns[1], &body.rest[fa].r);
        let w_h = mat_mul(&turns[2], &body.rest[h].r);
        d[ua].r = delta(data, &world[up].r, up, &w_ua, ua);
        d[fa].r = delta(data, &w_ua, ua, &w_fa, fa);
        d[h].r = delta(data, &w_fa, fa, &w_h, h);
    }
}

/// The delta giving bone `b` world rotation `w_b` under its parent `p` at
/// `w_p`: `W_b = W_p U_p^T D_b U_b`.
pub(crate) fn delta(data: &AnnyData, w_p: &M3, p: usize, w_b: &M3, b: usize) -> M3 {
    let u = &data.reference;
    mat_mul(
        &mat_mul(&mat_mul(&u[p], &transpose(w_p)), w_b),
        &transpose(&u[b]),
    )
}

/// One finger (or the thumb) on the rest body: its bones from the first
/// that closes, their joints and the tip, each segment's skin radius, each
/// joint's hinge axis (toward the handle) and range.
struct Digit {
    name: &'static str,
    bones: Vec<usize>,
    joints: Vec<V3>,
    thick: Vec<f64>,
    hinges: Vec<V3>,
    ranges: Vec<f64>,
}

impl Digit {
    fn new(
        data: &AnnyData,
        body: &Body,
        side: &str,
        name: &'static str,
        from: usize,
        ranges: &[f64],
        grip: &HandFrame,
    ) -> Option<Digit> {
        let at = |k: &str| bone(data, &format!("{side}Hand{name}{k}"));
        let bones: Option<Vec<usize>> = (0..ranges.len())
            .map(|k| at(&(from + k).to_string()))
            .collect();
        let (bones, tip) = (bones?, at("End")?);
        let joints: Vec<V3> = bones
            .iter()
            .map(|&b| body.heads[b])
            .chain(std::iter::once(body.heads[tip]))
            .collect();
        let thick = bones
            .iter()
            .enumerate()
            .map(|(k, &b)| {
                let (p, q) = (joints[k], joints[k + 1]);
                let ds: Vec<f64> = owned(data, b)
                    .map(|v| segment_gap(body.vertices[v], p, q))
                    .collect();
                ds.iter().sum::<f64>() / ds.len().max(1) as f64
            })
            .collect();
        // Each joint bends its finger toward the handle's line.
        let hinges = (0..bones.len())
            .map(|k| {
                let run = unit(sub(joints[k + 1], joints[k]));
                // Square to the handle's line, not toward its middle point:
                // the index and the pinky lie to either side of that.
                let to = square_to(square_to(sub(grip.point, joints[k]), grip.axis), run);
                unit(cross(run, to))
            })
            .collect();
        Some(Digit {
            name,
            bones,
            joints,
            thick,
            hinges,
            ranges: ranges.to_vec(),
        })
    }

    /// The finger drawn in at its knuckle (within its sideways range) to
    /// run straight round the handle, beside the others: a closed hand's
    /// fingers lie together, not spread as at rest. The swing (rad) and the
    /// move.
    fn drawn_in(&self, grip: &HandFrame) -> (f64, Rigid) {
        let run = square_to(sub(self.joints[1], self.joints[0]), grip.normal);
        let toward = square_to(grip.along, grip.normal);
        let turn = if norm(run) > 1e-9 && norm(toward) > 1e-9 {
            let (run, toward) = (unit(run), unit(toward));
            dot(cross(run, toward), grip.normal)
                .atan2(dot(run, toward))
                .clamp(-FINGER_ABDUCT, FINGER_ABDUCT)
        } else {
            0.0
        };
        let r = about(grip.normal, turn);
        let knuckle = self.joints[0];
        let moved = Rigid {
            r,
            t: sub(knuckle, mat_vec(&r, knuckle)),
        };
        (turn, moved)
    }

    /// Each bone's turn and the joints (the tip last) with the digit moved
    /// by `moved` (rest hand space) and bent `th` (rad) at its joints.
    fn pose(&self, moved: Rigid, th: &[f64]) -> (Vec<M3>, Vec<V3>) {
        let n = self.bones.len();
        let mut m = moved;
        let mut turns = Vec::with_capacity(n);
        let mut pts = vec![moved.apply(self.joints[0])];
        for (k, &bend) in th.iter().enumerate().take(n) {
            let pivot = m.apply(self.joints[k]);
            let r = about(mat_vec(&m.r, self.hinges[k]), bend);
            m = Rigid {
                r: mat_mul(&r, &m.r),
                t: add(pivot, mat_vec(&r, sub(m.t, pivot))),
            };
            turns.push(m.r);
            pts.push(m.apply(self.joints[k + 1]));
        }
        (turns, pts)
    }
}

impl Digit {
    /// Wrap the finger around the handle (`c`, `along`, `radius`, the palm
    /// on its `palm` side): of its bends within their ranges, the one
    /// carrying its tip farthest round the handle from the palm (past the
    /// knuckles' side, `ahead`, and over) of those laying every segment on
    /// the handle's surface or, past it, the palm's (within the skin's
    /// give, none inside); with none, the one nearest that. None if no bend
    /// keeps it out.
    fn hug(
        &self,
        moved: Rigid,
        c: V3,
        along: V3,
        radius: f64,
        palm: V3,
        ahead: V3,
    ) -> Option<Closed> {
        let n = self.bones.len();
        // Each segment's least gap to the handle's surface, the sum; None
        // if one is inside it.
        let gaps = |pts: &[V3]| -> Option<f64> {
            let mut sum = 0.0;
            for s in 0..n {
                let g = (0..=4)
                    .map(|i| {
                        let x = add(pts[s], scale(sub(pts[s + 1], pts[s]), i as f64 / 4.0));
                        let o = sub(x, c);
                        let on_handle = norm(square_to(o, along)) - radius - self.thick[s];
                        // Behind the handle (toward the wrist) the palm's
                        // skin, where a long finger's tip comes to rest.
                        if dot(o, ahead) < -radius {
                            on_handle.min(-dot(o, palm) - radius - self.thick[s])
                        } else {
                            on_handle
                        }
                    })
                    .fold(f64::INFINITY, f64::min);
                if g < 0.0 {
                    return None;
                }
                sum += g;
            }
            Some(sum)
        };
        let round = |tip: V3| {
            let o = sub(tip, c);
            let a = dot(o, ahead).atan2(dot(o, palm));
            if a < 0.0 { a + 2.0 * PI } else { a }
        };
        let place = |th: &[f64]| self.pose(moved, th);
        // Every bend on a grid, then finer about the best, twice.
        let mut best: Option<(f64, f64, Vec<f64>)> = None;
        let mut centre = vec![0.0; n];
        let mut span: Vec<f64> = self.ranges.clone();
        for pass in 0..3 {
            let steps = if pass == 0 { HUG_STEPS } else { 8 };
            let total = (steps + 1).pow(n as u32);
            for code in 0..total {
                let mut th = vec![0.0; n];
                let mut rest = code;
                for k in 0..n {
                    let i = rest % (steps + 1);
                    rest /= steps + 1;
                    th[k] = if pass == 0 {
                        self.ranges[k] * i as f64 / steps as f64
                    } else {
                        (centre[k] + span[k] * (i as f64 / steps as f64 - 0.5))
                            .clamp(0.0, self.ranges[k])
                    };
                }
                let (_, pts) = place(&th);
                let Some(g) = gaps(&pts) else {
                    continue;
                };
                let a = round(pts[n]);
                let snug = n as f64 * SKIN_GIVE;
                let better = best
                    .as_ref()
                    .is_none_or(|b| match (g <= snug, b.0 <= snug) {
                        (true, true) => a > b.1,
                        (true, false) => true,
                        (false, true) => false,
                        (false, false) => g < b.0,
                    });
                if better {
                    best = Some((g, a, th));
                }
            }
            let (_, _, th) = best.as_ref()?;
            centre = th.clone();
            span = span
                .iter()
                .map(|s| 2.0 * s / if pass == 0 { HUG_STEPS } else { 8 } as f64)
                .collect();
        }
        let (gap, _, th) = best?;
        let (turns, pts) = place(&th);
        Some(Closed {
            gap,
            turns,
            tip: pts[n],
            bends: th,
            points: pts,
        })
    }
}

/// A digit closed on a handle.
struct Closed {
    /// The segments' summed gap to the handle's surface (m).
    gap: f64,
    turns: Vec<M3>,
    bends: Vec<f64>,
    tip: V3,
    /// Its joints where it closed, the tip last.
    points: Vec<V3>,
}

/// A hand's fingers and thumb closed about a handle in `grip`: every finger
/// bone's turn off the rest hand (rest space, the hand held still), parents
/// before children. A grip is the hand's own: the same in every frame.
struct Hand {
    bone: usize,
    turns: Vec<(usize, M3)>,
}

impl Hand {
    fn new(data: &AnnyData, body: &Body, side: &str, grip: HandFrame, radius: f64) -> Option<Hand> {
        let hand = bone(data, &format!("{side}Hand"))?;
        let (c, along) = (grip.point, grip.axis);
        let gap = |p: V3| norm(square_to(sub(p, c), along));
        let mut turns = Vec::new();
        // The metacarpals stay as on the rest hand.
        for f in FINGERS.iter().chain(std::iter::once(&"Thumb")) {
            if let Some(b) = bone(data, &format!("{side}Hand{f}1")) {
                turns.push((b, I3));
            }
        }
        // The index finger closed: where the thumb comes to rest.
        let mut index: Option<(Vec<V3>, Vec<f64>)> = None;
        for name in FINGERS {
            let Some(digit) = Digit::new(data, body, side, name, 2, &FINGER_FLEX, &grip) else {
                continue;
            };
            let (turn, moved) = digit.drawn_in(&grip);
            let Some(closed) = digit.hug(
                moved,
                c,
                along,
                radius,
                scale(grip.normal, -1.0),
                grip.along,
            ) else {
                continue;
            };
            tracing::info!(
                target: thinfer_core::trace::DIAG,
                side, finger = digit.name,
                bends = ?closed.bends.iter().map(|b| (b / DEG).round()).collect::<Vec<_>>(),
                drawn_in = (turn / DEG).round(),
                tip_gap = gap(closed.tip) - radius,
                "held: finger closed"
            );
            if name == "Index" {
                index = Some((closed.points.clone(), digit.thick.clone()));
            }
            turns.extend(digit.bones.iter().copied().zip(closed.turns));
        }
        // The thumb swings at its base (flexion and palmar abduction) to
        // close across the handle from the fingers' far side: its tip on the
        // handle's far side from the palm.
        let base = bone(data, &format!("{side}HandThumb1"));
        let thumb = Digit::new(data, body, side, "Thumb", 2, &THUMB_FLEX, &grip);
        let pinky = bone(data, &format!("{side}HandPinky1"));
        if let (Some(base), Some(mut thumb), Some(pinky)) = (base, thumb, pinky) {
            // The thumb flexes across the palm toward the little finger's
            // knuckle (its own hinge, not the handle's: at rest it lies in
            // the handle's way).
            let toward = body.heads[pinky];
            thumb.hinges = (0..thumb.bones.len())
                .map(|k| {
                    let run = unit(sub(thumb.joints[k + 1], thumb.joints[k]));
                    unit(cross(run, square_to(sub(toward, thumb.joints[k]), run)))
                })
                .collect();
            let pivot = body.heads[base];
            let run = unit(sub(thumb.joints[0], pivot));
            let flex = unit(cross(run, square_to(sub(toward, pivot), run)));
            let mut abduct = unit(cross(run, grip.normal));
            if dot(cross(abduct, run), grip.normal) < 0.0 {
                abduct = scale(abduct, -1.0);
            }
            // A power grip's thumb lies across the outside of the index
            // finger's middle segment; without one, on the handle's far side.
            let thick = *thumb.thick.last().unwrap_or(&0.0);
            let target = match &index {
                Some((pts, t)) if pts.len() > 2 => {
                    let mid = scale(add(pts[1], pts[2]), 0.5);
                    let out = unit(square_to(sub(mid, c), along));
                    add(mid, scale(out, t[1] + thick))
                }
                _ => add(c, scale(grip.normal, radius + thick)),
            };
            // Clear of the handle: every segment's least gap to its surface.
            let clear = |pts: &[V3]| {
                (0..thumb.bones.len()).all(|s| {
                    (0..=4).all(|i| {
                        let x = add(pts[s], scale(sub(pts[s + 1], pts[s]), i as f64 / 4.0));
                        norm(square_to(sub(x, c), along)) >= radius + thumb.thick[s] - SKIN_GIVE
                    })
                })
            };
            // Of the base's swing (flexion, palmar abduction) and the
            // joints' bends within their ranges, the one clear of the handle
            // landing the tip nearest the target, refined about the best.
            let ranges = [
                (-THUMB_CMC_EXT, THUMB_CMC_FLEX),
                (0.0, THUMB_CMC_ABDUCT),
                (0.0, THUMB_FLEX[0]),
                (0.0, THUMB_FLEX[1]),
            ];
            let at = |q: [f64; 4]| {
                let r = mat_mul(&about(abduct, q[1]), &about(flex, q[0]));
                let moved = Rigid {
                    r,
                    t: sub(pivot, mat_vec(&r, pivot)),
                };
                thumb.pose(moved, &q[2..])
            };
            let mut best: Option<(f64, [f64; 4])> = None;
            let mut span = ranges;
            for _ in 0..3 {
                let n = THUMB_STEPS;
                let mut found = best;
                for i in 0..=n {
                    for j in 0..=n {
                        for k in 0..=n {
                            for l in 0..=n {
                                let step = [i, j, k, l];
                                let q: [f64; 4] = std::array::from_fn(|m| {
                                    let (lo, hi) = span[m];
                                    lo + (hi - lo) * step[m] as f64 / n as f64
                                });
                                let (_, pts) = at(q);
                                if !clear(&pts) {
                                    continue;
                                }
                                let miss = norm(sub(pts[pts.len() - 1], target));
                                if found.is_none_or(|b| miss < b.0) {
                                    found = Some((miss, q));
                                }
                            }
                        }
                    }
                }
                best = found;
                let Some((_, q)) = best else { break };
                span = std::array::from_fn(|m| {
                    let w = (span[m].1 - span[m].0) / n as f64;
                    ((q[m] - w).max(ranges[m].0), (q[m] + w).min(ranges[m].1))
                });
            }
            if let Some((miss, q)) = best {
                let (bone_turns, _) = at(q);
                tracing::info!(
                    target: thinfer_core::trace::DIAG,
                    side,
                    turns = ?q.map(|v| (v / DEG).round()),
                    miss,
                    "held: thumb closed"
                );
                let r = mat_mul(&about(abduct, q[1]), &about(flex, q[0]));
                if let Some(t) = turns.iter_mut().find(|t| t.0 == base) {
                    t.1 = r;
                }
                turns.extend(thumb.bones.iter().copied().zip(bone_turns));
            }
        }
        Some(Hand { bone: hand, turns })
    }

    /// Pose the fingers in `d` as the grip holds them, the hand where `d`
    /// has it.
    fn close(&self, data: &AnnyData, body: &Body, d: &mut [Rigid]) {
        let (_, tr) = pose(data, body, d);
        let hand = tr[self.bone].r;
        let turn = |b: usize| self.turns.iter().find(|t| t.0 == b).map_or(I3, |t| t.1);
        let held = |b: usize| mat_mul(&mat_mul(&hand, &turn(b)), &body.rest[b].r);
        for &(b, _) in &self.turns {
            let p = data.bone_parents[b] as usize;
            d[b].r = delta(data, &held(p), p, &held(b), b);
        }
    }
}

/// How far `x` is from the segment `p`-`q`.
pub(crate) fn segment_gap(x: V3, p: V3, q: V3) -> f64 {
    let pq = sub(q, p);
    let t = (dot(sub(x, p), pq) / dot(pq, pq).max(1e-12)).clamp(0.0, 1.0);
    norm(sub(x, add(p, scale(pq, t))))
}

/// Close the hands on the handle of a prop bound rigidly to `side`'s hand
/// and, given `second` (the prop's second grip on the rest body), pose the
/// tool and both arms in every frame of `frames` (per-bone deltas, [`pose`]'s
/// convention). `reach` is how far the prop runs past the first grip to its
/// working end, `far_end` how far it runs past the first grip the other way
/// (a handle's far end); `tool` is the prop measured in its first grip's
/// frame ([`tool`]).
///
/// A two-handed object: the upper hand stays where the motion holds it and
/// the lead hand moves onto the handle the grips' span along. `ground`, the
/// object works the ground (a hoe, a rake, a shovel): its working end goes on
/// the ground in front of the body where its length reaches, its head turned
/// back toward the holder (a hoe's blade draws the soil in). Otherwise the
/// handle runs from the upper hand through the lead hand's place in the
/// motion (a bat, an axe, an oar), an end the motion would put through the
/// floor resting on it. The motion holds no object (it is made for empty
/// hands), so whether its end works the ground is the wearer's to say, not
/// the motion's: held across the body, a hoe was a barbell.
#[allow(clippy::too_many_arguments)]
pub fn hold(
    data: &AnnyData,
    body: &Body,
    frames: &mut [Vec<Rigid>],
    side: Side,
    second: Option<V3>,
    reach: f64,
    far_end: f64,
    ground: bool,
    tool: &Tool,
) {
    let (one, two) = (side.name(), side.other().name());
    // The head as a sphere on its bone, face and jaw included: about its
    // skin's mean place, out to its farthest vertex.
    let head = bone(data, "Head").and_then(|h| {
        let of_head = |b: u32| {
            let n = data.bone_labels[b as usize].as_str();
            n.contains("Head") || n.contains("Jaw") || n.contains("Eye")
        };
        let own: Vec<V3> = (0..body.vertices.len())
            .filter(|&v| {
                data.skin[v]
                    .iter()
                    .filter(|&&(b, _)| of_head(b))
                    .map(|&(_, w)| w)
                    .sum::<f32>()
                    > 0.9
            })
            .map(|v| body.vertices[v])
            .collect();
        if own.is_empty() {
            return None;
        }
        let n = own.len() as f64;
        let c = own.iter().fold([0.0; 3], |a, p| add(a, scale(*p, 1.0 / n)));
        let r = own.iter().map(|p| norm(sub(*p, c))).fold(0.0, f64::max);
        Some((h, c, r))
    });
    let Some(first) = hand_frame(data, body, one, tool.radius) else {
        return;
    };
    let other = hand_frame(data, body, two, tool.radius);
    let lead = Arm::new(data, body, one, first);
    let upper = other.and_then(|of| Arm::new(data, body, two, of));
    let hands: Vec<Hand> = std::iter::once(Some((one, first)))
        .chain(std::iter::once(second.and(other).map(|of| (two, of))))
        .flatten()
        .filter_map(|(s, g)| Hand::new(data, body, s, g, tool.radius))
        .collect();
    // The working end's head on the rest body (the prop rides the lead
    // hand).
    let head_dir = tool.head.map(|h| mat_vec(&first.rigid().r, h));
    let pelvis = bone(data, "Hips");
    let floor_y = super::clip_ground(data, body, frames);
    // How far an arm reaches from the shoulder to the palm's grip.
    let arm_reach = |a: &Option<Arm>| {
        a.as_ref().map_or(0.0, |a| {
            let h = body.rest[a.bones[2]].t;
            a.lengths[0] + a.lengths[1] + norm(sub(a.grip.point, h))
        })
    };
    let (lead_reach, upper_reach) = (arm_reach(&lead), arm_reach(&upper));
    // The torso as capsules along its bones (each its skin's mean distance
    // from the bone): the handle stays out of it.
    let torso: Vec<(usize, usize, f64)> = TORSO
        .windows(2)
        .filter_map(|w| {
            let (a, b) = (bone(data, w[0])?, bone(data, w[1])?);
            let ds: Vec<f64> = owned(data, a)
                .map(|v| segment_gap(body.vertices[v], body.heads[a], body.heads[b]))
                .collect();
            (!ds.is_empty()).then(|| (a, b, ds.iter().sum::<f64>() / ds.len() as f64))
        })
        .collect();
    // Frames whose handle tilted off the head, and the most its grip moved.
    let mut cleared = (0usize, 0.0f64);
    // The most any frame's stance fell short (m: past reach, into the
    // torso, short of the lean).
    let mut stood_off = 0.0f64;
    let (mut prev_top, mut jump): (Option<V3>, f64) = (None, 0.0);
    let mut prev_stance: Option<(V3, V3, f64)> = None;
    let (mut prev_lead, mut prev_upper): (Option<M3>, Option<M3>) = (None, None);
    let mut worst = 0.0f64;
    for d in frames.iter_mut() {
        if let (Some(target), Some(of), Some(lead), Some(upper), Some(pelvis)) =
            (second, other, &lead, &upper, pelvis)
        {
            let span = norm(sub(target, first.point));
            let (world, tr) = pose(data, body, d);
            let floor = floor_y;
            // The rest body faces -Y.
            let f = mat_vec(&tr[pelvis].r, [0.0, -1.0, 0.0]);
            let level = sub(f, scale(UP, dot(f, UP)));
            let mid = world[pelvis].t;
            // The upper hand where the motion holds it, within its reach.
            let mut top = tr[upper.bones[2]].apply(of.point);
            let shoulder = world[upper.bones[0]].t;
            let far = norm(sub(top, shoulder)) - upper_reach * ELBOW_SLACK;
            if far > 0.0 {
                top = add(top, scale(unit(sub(shoulder, top)), far));
            }
            let high = dot(top, UP) - floor;
            if high > 0.0 {
                // The handle runs from the upper hand through where the
                // motion holds the lead hand, the whole tool's length (grip
                // to grip, then to the working end); an end that would go
                // through the floor rests on it, the same way out. (Always
                // set on the ground ahead, every two-handed object was a
                // hoe: a bat or a raised axe pointed at the floor.)
                let length = span + reach;
                let held_at = tr[lead.bones[2]].apply(first.point);
                let mut down = sub(held_at, top);
                if norm(down) < 1e-6 {
                    down = scale(UP, -1.0);
                }
                down = unit(down);
                if ground && norm(level) > 1e-6 {
                    // Its end on the floor, the handle leaning at least
                    // MIN_LEAN: of the upper grips about where the motion
                    // holds the upper hand and the handle's headings, those
                    // with both grips in their arms' reach and the handle
                    // (and the upper fist) clear of the torso, the one with
                    // the grips nearest where the motion holds the hands.
                    let front = unit(level);
                    let lead_shoulder = world[lead.bones[0]].t;
                    let caps: Vec<(V3, V3, f64)> = torso
                        .iter()
                        .map(|&(a, b, r)| (world[a].t, world[b].t, r))
                        .collect();
                    let butt = (far_end - span).max(0.0);
                    // Its violation of the stance (m: past either arm's reach,
                    // into the torso, short of the lean, a hand behind its
                    // shoulder) and its stray from
                    // the motion's hands; None where the tool cannot reach
                    // the floor from there.
                    let fit = |t: V3, heading: f64| -> Option<(f64, f64, V3)> {
                        let high = dot(t, UP) - floor;
                        if high <= 0.0 || high >= length {
                            return None;
                        }
                        let flat = (length * length - high * high).sqrt();
                        let across = unit(cross(UP, front));
                        let way = add(scale(front, heading.cos()), scale(across, heading.sin()));
                        let dir = unit(add(scale(way, flat), scale(UP, -high)));
                        let g = add(t, scale(dir, span));
                        let into = |p: V3, r: f64| {
                            caps.iter()
                                .map(|&(a, b, cr)| (cr + r - segment_gap(p, a, b)).max(0.0))
                                .fold(0.0, f64::max)
                        };
                        let n = 16;
                        let along = (0..=n)
                            .map(|i| {
                                let x = -butt + (length + butt) * i as f64 / n as f64;
                                into(add(t, scale(dir, x)), tool.radius)
                            })
                            .fold(0.0, f64::max);
                        let over = (norm(sub(t, shoulder)) - upper_reach * ELBOW_SLACK).max(0.0)
                            + (norm(sub(g, lead_shoulder)) - lead_reach * ELBOW_SLACK).max(0.0)
                            + into(t, of.fist)
                            + along
                            + (high * MIN_LEAN.tan() - flat).max(0.0)
                            // Working hands stay ahead of the shoulders.
                            + (-dot(sub(t, shoulder), front)).max(0.0)
                            + (-dot(sub(g, lead_shoulder), front)).max(0.0);
                        // Near the motion's hands, and the last frame's
                        // stance (a tool does not jump between frames).
                        let stray = norm(sub(t, top)).powi(2)
                            + norm(sub(g, held_at)).powi(2)
                            + prev_stance.map_or(0.0, |(pt, pg, _): (V3, V3, f64)| {
                                norm(sub(t, pt)).powi(2) + norm(sub(g, pg)).powi(2)
                            });
                        Some((over, stray, dir))
                    };
                    let better = |a: (f64, f64), b: (f64, f64)| {
                        a.0 < b.0 - 1e-9 || (a.0 <= b.0 + 1e-9 && a.1 < b.1)
                    };
                    // Every place the upper arm reaches (a box about its
                    // shoulder) and every heading ahead of the body, refined
                    // about the best.
                    let mut best: Option<((f64, f64), V3, V3)> = None;
                    // After the first frame, about the last frame's stance:
                    // one coarse step each way (a tool follows on, it does
                    // not leap to another stance as good).
                    let box_half = upper_reach * ELBOW_SLACK;
                    let n = STAND_STEPS;
                    let (mut lo, mut hi) = match prev_stance {
                        Some((pt, _, ph)) => {
                            let w = 2.0 * box_half / n as f64;
                            let q = PI / n as f64;
                            (
                                [sub(pt, [w; 3]), [(ph - q).max(-0.5 * PI); 3]],
                                [add(pt, [w; 3]), [(ph + q).min(0.5 * PI); 3]],
                            )
                        }
                        None => (
                            [sub(shoulder, [box_half; 3]), [-0.5 * PI; 3]],
                            [add(shoulder, [box_half; 3]), [0.5 * PI; 3]],
                        ),
                    };
                    let mut heading_best = 0.0;
                    for _ in 0..3 {
                        let mut found = best;
                        let at = |m: usize, k: usize, i: usize| {
                            let (a, b) = (lo[k][m], hi[k][m]);
                            a + (b - a) * i as f64 / n as f64
                        };
                        let mut best_q = None;
                        for i in 0..=n {
                            for j in 0..=n {
                                for k in 0..=n {
                                    let t = [at(0, 0, i), at(1, 0, j), at(2, 0, k)];
                                    for h in 0..=n {
                                        let heading = at(0, 1, h);
                                        if let Some((over, stray, dir)) = fit(t, heading)
                                            && found.is_none_or(|b| better((over, stray), b.0))
                                        {
                                            found = Some(((over, stray), t, dir));
                                            best_q = Some(heading);
                                            heading_best = heading;
                                        }
                                    }
                                }
                            }
                        }
                        best = found;
                        let Some((_, t, _)) = best else { break };
                        for m in 0..3 {
                            let w = (hi[0][m] - lo[0][m]) / n as f64;
                            lo[0][m] = t[m] - w;
                            hi[0][m] = t[m] + w;
                        }
                        if let Some(q) = best_q {
                            let w = (hi[1][0] - lo[1][0]) / n as f64;
                            lo[1][0] = (q - w).max(-0.5 * PI);
                            hi[1][0] = (q + w).min(0.5 * PI);
                        }
                    }
                    if let Some(((over, _), t, dir)) = best {
                        if let Some(p) = prev_top {
                            jump = jump.max(norm(sub(t, p)));
                        }
                        prev_top = Some(t);
                        prev_stance = Some((t, add(t, scale(dir, span)), heading_best));
                        top = t;
                        down = dir;
                        stood_off = stood_off.max(over);
                    }
                } else if high + length * dot(down, UP) < 0.0 {
                    let flat = sub(down, scale(UP, dot(down, UP)));
                    let out = if norm(flat) > 1e-6 {
                        unit(flat)
                    } else if norm(level) > 1e-6 {
                        unit(level)
                    } else {
                        [1.0, 0.0, 0.0]
                    };
                    let ahead = (length * length - high * high).max(0.0).sqrt();
                    let ground = add(sub(top, scale(UP, high)), scale(out, ahead));
                    down = unit(sub(ground, top));
                }
                // The lead hand on the handle, the grips' span below.
                // Out of the lead arm's reach, the handle slides toward its
                // shoulder (the motion held no tool: its hands are where
                // empty hands go).
                let mut place = add(top, scale(down, span));
                let shoulder = world[lead.bones[0]].t;
                let far = norm(sub(place, shoulder)) - lead_reach * ELBOW_SLACK;
                if far > 0.0 {
                    place = add(place, scale(unit(sub(shoulder, place)), far));
                }
                // Slid up (and the lead arm short of its place), the upper
                // grip and the handle past it can reach the face: the handle
                // tilts about the lead hand until both, and the upper fist,
                // clear the head.
                let butt = (far_end - span).max(0.0);
                let before = prev_lead;
                for _ in 0..4 {
                    // A ground tool's head turns back toward the holder.
                    let steer = |hand: &M3| match (ground, head_dir) {
                        (true, Some(h)) => {
                            let toward = square_to(sub(mid, place), down);
                            let now = square_to(mat_vec(hand, h), down);
                            if norm(toward) < 1e-6 || norm(now) < 1e-6 {
                                0.0
                            } else {
                                dot(unit(toward), unit(now)).clamp(-1.0, 1.0).acos()
                            }
                        }
                        _ => 0.0,
                    };
                    let hand = grasp(
                        data,
                        body,
                        d,
                        lead,
                        place,
                        down,
                        &steer,
                        before.as_ref(),
                        &[],
                    );
                    prev_lead = Some(hand);
                    let Some((h, c, r)) = head else { break };
                    let (_, now) = pose(data, body, d);
                    let c = now[h].apply(c);
                    let palm = now[lead.bones[2]].apply(first.point);
                    let grip = now[lead.bones[2]].apply(target);
                    let along = unit(sub(grip, palm));
                    let end = add(grip, scale(along, butt));
                    let (off, need) = [(grip, of.fist), (end, 0.0)]
                        .map(|(p, fist)| {
                            let off = sub(p, c);
                            (off, r + HEAD_CLEAR + fist - norm(off))
                        })
                        .into_iter()
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .unwrap_or(([0.0; 3], 0.0));
                    if need <= 0.0 {
                        break;
                    }
                    cleared = (cleared.0 + 1, cleared.1.max(need));
                    let moved = add(grip, scale(unit(off), need));
                    place = palm;
                    down = unit(sub(palm, moved));
                }
            }
            // The upper hand on the second grip, where the lead hand put it
            // (exactly, if the lead hand fell short of its place).
            let (_, tr) = pose(data, body, d);
            let grip = tr[lead.bones[2]].apply(target);
            // Toward the working end: the lead fist's pinky side.
            let down = unit(mat_vec(&tr[lead.bones[2]].r, scale(first.axis, -1.0)));
            let hand = grasp(
                data,
                body,
                d,
                upper,
                grip,
                down,
                &|_| 0.0,
                prev_upper.as_ref(),
                &[],
            );
            prev_upper = Some(hand);
            let (_, tr) = pose(data, body, d);
            worst = worst.max(norm(sub(tr[upper.bones[2]].apply(of.point), grip)));
        }
        for hand in &hands {
            hand.close(data, body, d);
        }
    }
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        frames = frames.len(),
        cleared = cleared.0,
        most = cleared.1,
        head = ?head.map(|h| h.2),
        radius = tool.radius,
        upper_miss = worst,
        stood_off,
        jump,
        "held: handle tilted off the head"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn between_carries_a_onto_b() {
        for (a, b) in [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, 1.0], unit([0.3, -0.5, -0.8])),
            ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]),
        ] {
            let got = mat_vec(&between(a, b), a);
            assert!(norm(sub(got, b)) < 1e-9, "{a:?} -> {got:?}, want {b:?}");
        }
    }

    #[test]
    fn twist_splits_off_the_turn_about_an_axis() {
        let axis = unit([0.2, 0.9, -0.3]);
        let side = unit(cross(axis, [1.0, 0.0, 0.0]));
        for t in [-2.5, -0.7, 0.0, 0.4, 3.0] {
            // A swing square to the axis after the twist leaves the twist.
            let m = mat_mul(&about(side, 0.6), &about(axis, t));
            assert!(
                (twist(&m, axis) - t).abs() < 1e-9,
                "{t}: {}",
                twist(&m, axis)
            );
        }
    }

    #[test]
    fn frames_carry_one_pair_onto_another() {
        let (x, y) = (unit([1.0, 2.0, 0.5]), unit([0.3, -0.2, 0.2]));
        let y = unit(square_to(y, x));
        let (u, v) = (unit([0.0, 0.4, 1.0]), [1.0, 0.0, 0.0]);
        let m = mat_mul(&frame(u, v), &transpose(&frame(x, y)));
        assert!(norm(sub(mat_vec(&m, x), u)) < 1e-9);
        assert!(norm(sub(mat_vec(&m, y), v)) < 1e-9);
    }

    #[test]
    fn a_tool_s_handle_and_head_are_measured() {
        // A 1.5 cm handle along +Y from -0.2 to 1.0, a blade at its low
        // end standing off toward +Z.
        let mut pts = Vec::new();
        for i in 0..=60 {
            let y = -0.2 + i as f64 * 0.02;
            for k in 0..8 {
                let a = k as f64 * PI / 4.0;
                pts.push([0.015 * a.cos(), y, 0.015 * a.sin()]);
            }
        }
        for i in 0..10 {
            pts.push([0.0, -0.2, 0.03 + 0.01 * i as f64]);
        }
        let t = tool(&pts, 1.0);
        assert!((t.radius - 0.015).abs() < 1e-6, "{}", t.radius);
        let h = t.head.expect("a head");
        assert!(norm(sub(h, [0.0, 0.0, 1.0])) < 1e-6, "{h:?}");
    }
}
