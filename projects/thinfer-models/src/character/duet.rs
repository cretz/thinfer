//! Two people moving together, each from a clip of their own, held where
//! they touch. A touch ([`Contact`]) joins a place on one body to a place on
//! the other ([`Place`]: a body part, a side of it and how far along it)
//! over part of the clip. Nothing here knows what a touch means (a kiss, a
//! hand on a back, foreheads together, a head on a shoulder): every touch
//! is solved the same way, from the places alone.
//!
//! Per frame:
//! 1. The partner stands where the touches bring their places closest,
//!    turned as the clip's touches want it ([`arrange`]), its torso just
//!    clear of the lead's; with no touch, before the lead and facing it.
//! 2. Each touch: the places meet, each side moving its share by the mass
//!    it moves (an arm reaches a back the back barely leans to; two heads
//!    meet halfway), the places' surfaces turned to face each other. A
//!    place on a hand is reached by its arm's two bones, the elbow, the
//!    forearm's turn and the wrist kept in their ranges, the trunk leaning
//!    only when the arm cannot reach; any other place by the chain of
//!    joints from its part up to the hips, within their ranges of motion.
//! 3. The touch's free turns (a hand's roll and its elbow's swivel; another
//!    part's turn about the normal and a limb's swivel about the line to
//!    the touch) are taken where the bodies pass through each other least:
//!    noses pass, an arm goes round a body, not through it.

use super::held::{
    self, Arm, Capsule, ELBOW_SLACK, SKIN_GIVE, TORSO, UP, about, bone, delta, segment_gap,
    square_to, unit,
};
use crate::anny::AnnyData;
use crate::anny::geom::{
    I3, M3, TriBvh, V3, add, cross, dot, mat_mul, mat_vec, norm, qnormalize, quat, quat_mat, scale,
    sub, transpose,
};
use crate::anny::model::{Body, Rigid, pose};

/// The body parts a place can be on: its name and its bone (the part is
/// the skin of the bone and of the bones under it that are no part of their
/// own: the head holds the jaw and the eyes, a hand its fingers).
pub const PARTS: [(&str, &str); 20] = [
    ("head", "Head"),
    ("neck", "Neck1"),
    ("chest", "Chest"),
    ("belly", "Spine2"),
    ("waist", "Spine1"),
    ("hips", "Hips"),
    ("shoulder-l", "LeftShoulder"),
    ("shoulder-r", "RightShoulder"),
    ("upper-arm-l", "LeftArm"),
    ("upper-arm-r", "RightArm"),
    ("forearm-l", "LeftForeArm"),
    ("forearm-r", "RightForeArm"),
    ("hand-l", "LeftHand"),
    ("hand-r", "RightHand"),
    ("thigh-l", "LeftLeg"),
    ("thigh-r", "RightLeg"),
    ("shin-l", "LeftShin"),
    ("shin-r", "RightShin"),
    ("foot-l", "LeftFoot"),
    ("foot-r", "RightFoot"),
];

/// A side of a body part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    /// The way the body faces.
    Front,
    Back,
    /// The body's own left and right.
    Left,
    Right,
    Top,
    Bottom,
    /// A limb's side toward the body's middle, and away from it.
    Inner,
    Outer,
    /// A hand's palm (a hand's `back` is the back of the hand).
    Palm,
}

impl Face {
    pub const ALL: [Face; 9] = [
        Face::Front,
        Face::Back,
        Face::Left,
        Face::Right,
        Face::Top,
        Face::Bottom,
        Face::Inner,
        Face::Outer,
        Face::Palm,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Face::Front => "front",
            Face::Back => "back",
            Face::Left => "left",
            Face::Right => "right",
            Face::Top => "top",
            Face::Bottom => "bottom",
            Face::Inner => "inner",
            Face::Outer => "outer",
            Face::Palm => "palm",
        }
    }

    pub fn parse(s: &str) -> Option<Face> {
        Face::ALL.into_iter().find(|f| f.name() == s)
    }
}

/// A place on a body: a part ([`PARTS`] index), a side of it, and how far
/// along it (0 the end at its joint: a limb's end nearer the body, the
/// head's chin, the torso's lowest; 1 the far end).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub part: usize,
    pub face: Face,
    pub along: f64,
}

/// Pair contacts written before places had faces (`hand-r:upper-back`):
/// the same places (the lips span 0.2-0.3 of the head, chin to crown, on
/// the bake's own mesh).
const OLD_SITES: [(&str, &str, Face, f64); 7] = [
    ("hand-l", "hand-l", Face::Palm, 0.5),
    ("hand-r", "hand-r", Face::Palm, 0.5),
    ("shoulder-l", "shoulder-l", Face::Top, 0.5),
    ("shoulder-r", "shoulder-r", Face::Top, 0.5),
    ("upper-back", "chest", Face::Back, 0.5),
    ("waist", "waist", Face::Back, 0.5),
    ("mouth", "head", Face::Front, 0.25),
];

impl Place {
    /// `part/face[/along]` (along 0.5 when left out), e.g. `hand-r/palm`,
    /// `head/front/0.2`.
    pub fn parse(s: &str) -> Result<Place, String> {
        let s = s.trim();
        let part_of = |name: &str| {
            PARTS.iter().position(|p| p.0 == name).ok_or_else(|| {
                let all: Vec<&str> = PARTS.iter().map(|p| p.0).collect();
                format!("place `{s}`: `{name}` is not one of {}", all.join(", "))
            })
        };
        if let Some(&(_, part, face, along)) = OLD_SITES.iter().find(|o| o.0 == s) {
            return Ok(Place {
                part: part_of(part)?,
                face,
                along,
            });
        }
        let mut it = s.split('/');
        let part = part_of(it.next().unwrap_or("").trim())?;
        let face = it
            .next()
            .ok_or_else(|| format!("place `{s}`: want PART/FACE[/ALONG]"))?
            .trim();
        let face = Face::parse(face).ok_or_else(|| {
            let all: Vec<&str> = Face::ALL.iter().map(|f| f.name()).collect();
            format!("place `{s}`: `{face}` is not one of {}", all.join(", "))
        })?;
        let along = match it.next() {
            Some(a) => a
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|a| (0.0..=1.0).contains(a))
                .ok_or_else(|| format!("place `{s}`: along `{a}` is not a number in 0..1"))?,
            None => 0.5,
        };
        if it.next().is_some() {
            return Err(format!("place `{s}`: want PART/FACE[/ALONG]"));
        }
        let p = Place { part, face, along };
        let name = PARTS[part].0;
        if face == Face::Palm && !name.starts_with("hand-") {
            return Err(format!("place `{s}`: only a hand has a palm"));
        }
        if matches!(face, Face::Inner | Face::Outer) && p.side().is_none() {
            return Err(format!(
                "place `{s}`: `{}` is on the body's middle (no inner or outer side)",
                name
            ));
        }
        Ok(p)
    }

    pub fn name(&self) -> String {
        format!(
            "{}/{}/{}",
            PARTS[self.part].0,
            self.face.name(),
            trim_number(self.along)
        )
    }

    /// The part's side of the body (true left), for a limb's part.
    fn side(&self) -> Option<bool> {
        let n = PARTS[self.part].0;
        if n.ends_with("-l") {
            Some(true)
        } else if n.ends_with("-r") {
            Some(false)
        } else {
            None
        }
    }
}

/// `x` to two decimals, without trailing zeros.
fn trim_number(x: f64) -> String {
    let s = format!("{x:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() { "0".into() } else { s.into() }
}

/// A place on the lead joined to one on the partner, from `start` to `end`
/// (shares of the clip).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    pub lead: Place,
    pub partner: Place,
    pub start: f64,
    pub end: f64,
}

impl Contact {
    /// `LEAD:PARTNER[@START-END]`, e.g. `hand-r/palm:chest/back/0.6@0.2-0.9`
    /// (the whole clip when the times are left out).
    pub fn parse(s: &str) -> Result<Contact, String> {
        let (places, times) = match s.split_once('@') {
            Some((p, t)) => (p, Some(t)),
            None => (s, None),
        };
        let (a, b) = places
            .split_once(':')
            .ok_or_else(|| format!("contact `{s}`: want LEAD:PARTNER[@START-END]"))?;
        let (start, end) = match times {
            None => (0.0, 1.0),
            Some(t) => {
                let (x, y) = t
                    .split_once('-')
                    .ok_or_else(|| format!("contact `{s}`: times want START-END"))?;
                let num = |v: &str| {
                    v.trim()
                        .parse::<f64>()
                        .ok()
                        .filter(|v| (0.0..=1.0).contains(v))
                        .ok_or_else(|| format!("contact `{s}`: `{v}` is not a share 0..1"))
                };
                let (x, y) = (num(x)?, num(y)?);
                if x > y {
                    return Err(format!("contact `{s}`: it ends before it starts"));
                }
                (x, y)
            }
        };
        Ok(Contact {
            lead: Place::parse(a)?,
            partner: Place::parse(b)?,
            start,
            end,
        })
    }

    pub fn name(&self) -> String {
        let mut s = format!("{}:{}", self.lead.name(), self.partner.name());
        if self.start > 0.0 || self.end < 1.0 {
            s += &format!("@{}-{}", trim_number(self.start), trim_number(self.end));
        }
        s
    }

    /// How fully the touch holds at `t` seconds of a clip `seconds` long:
    /// 1 over its times, easing in over the reach before them and out over
    /// the reach after.
    fn weight(&self, t: f64, seconds: f64) -> f64 {
        let (a, b) = (self.start * seconds, self.end * seconds);
        let w = if t < a {
            1.0 - (a - t) / REACH_SECONDS
        } else if t > b {
            1.0 - (t - b) / REACH_SECONDS
        } else {
            1.0
        };
        let w = w.clamp(0.0, 1.0);
        w * w * (3.0 - 2.0 * w)
    }
}

/// How long (s) a reach to a touch takes: reach-to-grasp movements run
/// about 0.5-0.8 s (Jeannerod 1984).
const REACH_SECONDS: f64 = 0.6;
/// The share of a part's length a place's `along` is read to (two
/// decimals of a share, a slab a fortieth of the part either way).
const ALONG_SLAB: f64 = 1.0 / 40.0;
/// How far each joint may bend from the motion's pose to make a touch
/// (radians), a ball joint any way, a hinge (`true`) only about its axis,
/// from straight to its full flexion. Normal adult ranges of motion (AAOS;
/// Greene & Heckman 1994): thoracolumbar flexion about 80 degrees over the
/// three spine bones; cervical rotation about 70 over the two neck bones
/// and the head; sternoclavicular elevation about 35; shoulder flexion 180;
/// elbow flexion 150; wrist flexion and extension about 75; hip abduction
/// and rotation 45; knee flexion 135; ankle about 35 each way.
const RANGES: [(&str, f64, bool); 13] = [
    ("Spine1", 0.45, false),
    ("Spine2", 0.45, false),
    ("Chest", 0.45, false),
    ("Neck1", 0.4, false),
    ("Neck2", 0.4, false),
    ("Head", 0.4, false),
    ("Shoulder", 0.6, false),
    ("Arm", 3.1, false),
    ("ForeArm", 2.6, true),
    ("Hand", 1.3, false),
    ("Leg", 0.8, false),
    ("Shin", 2.36, true),
    ("Foot", 0.6, false),
];
/// Each body segment's share of the body's mass (%, adult; de Leva 1996,
/// after Zatsiorsky-Seluyanov), on the bone it rides: a joint turning moves
/// the mass of every segment under it, and a touch is made the way that
/// moves least (an arm reaches; a trunk leans only for what the arm cannot).
const MASSES: [(&str, f64); 10] = [
    ("Head", 6.94),
    ("Chest", 15.96),
    ("Spine2", 16.33),
    ("Hips", 11.17),
    ("Arm", 2.71),
    ("ForeArm", 1.62),
    ("Hand", 0.61),
    ("Leg", 14.16),
    ("Shin", 4.33),
    ("Foot", 1.37),
];
/// CCD passes over a chain per reach.
const PASSES: usize = 12;
/// Rounds of both sides reaching for the other's place (each a reach of
/// [`PASSES`]): heavy joints turn a sliver of their step per pass, so they
/// lean in only while the light ones leave a gap.
const ROUNDS: usize = 4;
/// The free turns searched: steps (radians) and how many each way.
const TWIST_STEP: f64 = 0.17;
const SWIVEL_STEP: f64 = 0.26;
const TURN_STEPS: i32 = 6;
/// The hand's roll and the elbow's swivel searched for a hand's touch: a
/// full turn in this many steps where the touch starts, after it this many
/// steps either way of the frame before.
const ARM_TURNS: usize = 24;
const ARM_NEAR: i32 = 2;
/// Where along the upper arm (shoulder to elbow) and the forearm (elbow to
/// wrist) the arm is kept out of the bodies: not at the shoulder, which
/// meets its own torso, nor at the wrist, whose hand lies on the other.
const UPPER_SAMPLES: [f64; 3] = [0.5, 0.75, 1.0];
const FORE_SAMPLES: [f64; 3] = [0.25, 0.5, 0.75];
/// Passes over the touches each frame: a touch's moving one body shifts
/// another touch's place on it.
const SWEEPS: usize = 2;
/// The partner's turns from facing the lead searched by [`arrange`].
const FACINGS: usize = 24;
/// The most region points a penetration is measured on.
const SAMPLES: usize = 400;

/// One joint of a reaching chain.
#[derive(Clone, Copy, Debug)]
struct Joint {
    bone: usize,
    range: f64,
    /// The body mass (%) the joint moves ([`MASSES`] under it).
    mass: f64,
    /// A hinge's axis on the rest body (fixed in the bone above it).
    hinge: Option<V3>,
}

/// A place found on one rest body: its bone, skin point and outward normal,
/// the part's skin (vertex indices) and the joints from the part up to the
/// hips (the part's own first).
#[derive(Clone, Debug)]
struct Spot {
    bone: usize,
    point: V3,
    normal: V3,
    region: Vec<usize>,
    chain: Vec<Joint>,
}

/// One body of the pair on the rest body: its torso capsules (bones and
/// skin radius), pelvis, vertex normals and each vertex's main bone.
struct Person<'a> {
    body: &'a Body,
    torso: Vec<(usize, usize, f64)>,
    pelvis: usize,
    normals: Vec<V3>,
    main: Vec<usize>,
    limbs: Vec<Limb>,
}

/// An arm a hand's touch is reached with, and its body's skin without the
/// arm (from the collarbone down), which the arm keeps out of.
struct Limb {
    arm: Arm,
    rest: Vec<[u32; 3]>,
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

impl<'a> Person<'a> {
    fn new(data: &AnnyData, body: &'a Body) -> Option<Person<'a>> {
        let main: Vec<usize> = data
            .skin
            .iter()
            .map(|s| {
                s.iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map_or(0, |&(b, _)| b as usize)
            })
            .collect();
        let torso = TORSO
            .windows(2)
            .filter_map(|w| {
                let (a, b) = (bone(data, w[0])?, bone(data, w[1])?);
                let ds: Vec<f64> = (0..main.len())
                    .filter(|&v| main[v] == a)
                    .map(|v| segment_gap(body.vertices[v], body.heads[a], body.heads[b]))
                    .collect();
                (!ds.is_empty()).then(|| (a, b, ds.iter().sum::<f64>() / ds.len() as f64))
            })
            .collect();
        let limbs = ["Left", "Right"]
            .iter()
            .filter_map(|side| {
                let arm = Arm::new(data, body, side, held::palm_frame(data, body, side)?)?;
                let top = bone(data, &format!("{side}Shoulder")).unwrap_or(arm.bones[0]);
                let rest = data
                    .tris
                    .iter()
                    .filter(|t| t.iter().all(|&v| !under(data, main[v as usize], top)))
                    .copied()
                    .collect();
                Some(Limb { arm, rest })
            })
            .collect();
        Some(Person {
            body,
            torso,
            pelvis: bone(data, "Hips")?,
            normals: super::vertex_normals(&body.vertices, &data.tris),
            main,
            limbs,
        })
    }

    fn capsules(&self, world: &[Rigid]) -> Vec<Capsule> {
        self.torso
            .iter()
            .map(|&(a, b, radius)| Capsule {
                from: world[a].t,
                to: world[b].t,
                radius,
            })
            .collect()
    }

    /// Where the body faces, on the ground (the rest body faces -Y).
    fn facing(&self, tr: &[Rigid]) -> V3 {
        let f = mat_vec(&tr[self.pelvis].r, [0.0, -1.0, 0.0]);
        let level = square_to(f, UP);
        if norm(level) < 1e-9 {
            [0.0, 0.0, 1.0]
        } else {
            unit(level)
        }
    }

    /// Where `place` is on this rest body.
    fn spot(&self, data: &AnnyData, place: &Place) -> Option<Spot> {
        let body = self.body;
        let b = bone(data, PARTS[place.part].1)?;
        // Each bone's part: the nearest part bone at or above it.
        let parts: Vec<usize> = PARTS.iter().filter_map(|p| bone(data, p.1)).collect();
        let part_of = |mut x: usize| -> Option<usize> {
            loop {
                if parts.contains(&x) {
                    return Some(x);
                }
                let p = data.bone_parents[x];
                if p < 0 {
                    return None;
                }
                x = p as usize;
            }
        };
        let region: Vec<usize> = (0..self.main.len())
            .filter(|&v| part_of(self.main[v]) == Some(b))
            .collect();
        if region.is_empty() {
            return None;
        }
        let head = body.heads[b];
        let centroid = region.iter().fold([0.0; 3], |c, &v| {
            add(c, scale(body.vertices[v], 1.0 / region.len() as f64))
        });
        // A limb's length runs from its joint to its skin's middle; the
        // body's middle parts (head, neck, torso, hips) run up.
        let axis = if place.side().is_some() && norm(sub(centroid, head)) > 1e-6 {
            unit(sub(centroid, head))
        } else {
            [0.0, 0.0, 1.0]
        };
        let ts: Vec<f64> = region
            .iter()
            .map(|&v| dot(sub(body.vertices[v], head), axis))
            .collect();
        let (lo, hi) = ts
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &t| {
                (l.min(t), h.max(t))
            });
        let want = lo + place.along * (hi - lo);
        let slab = (hi - lo) * ALONG_SLAB;
        let dir = self.face_dir(data, place)?;
        // Across the part (a side along its length, an end past it): the
        // skin farthest that way, at the place's share of the length.
        let lengthwise = dot(dir, axis).abs() > std::f64::consts::FRAC_1_SQRT_2;
        let centre = add(head, scale(axis, want));
        let pick = |within: f64| {
            region
                .iter()
                .zip(&ts)
                .filter(|&(_, &t)| lengthwise || (t - want).abs() <= within)
                .map(|(&v, _)| v)
                .max_by(|&x, &y| {
                    let s = |v: usize| dot(sub(body.vertices[v], centre), dir);
                    s(x).total_cmp(&s(y))
                })
        };
        // A slab too thin for a vertex widens until it holds one.
        let mut within = slab;
        let v = loop {
            if let Some(v) = pick(within) {
                break v;
            }
            within *= 2.0;
            if within > hi - lo {
                return None;
            }
        };
        // The chain: the part's bone, then up to (not through) the hips.
        let mut chain = Vec::new();
        let mut x = b;
        while x != self.pelvis {
            let Some(j) = joint(data, body, x) else { break };
            chain.push(j);
            let p = data.bone_parents[x];
            if p < 0 {
                break;
            }
            x = p as usize;
        }
        // A palm is its own surface: the palm side's middle and the palm's
        // normal (the most palmward skin is the thumb's tip, facing any
        // way).
        let (point, normal) = match (place.face, place.side()) {
            (Face::Palm, Some(left)) => {
                let palm = held::palm_frame(data, body, if left { "Left" } else { "Right" })?;
                (palm.point, palm.normal)
            }
            _ => (body.vertices[v], unit(self.normals[v])),
        };
        Some(Spot {
            bone: b,
            point,
            normal,
            region,
            chain,
        })
    }

    /// The rest direction a place's face looks (the rest body faces -Y, Z
    /// up).
    fn face_dir(&self, data: &AnnyData, place: &Place) -> Option<V3> {
        let body = self.body;
        let left = unit(square_to(
            sub(
                body.heads[bone(data, "LeftArm")?],
                body.heads[bone(data, "RightArm")?],
            ),
            [0.0, 0.0, 1.0],
        ));
        let palm = |p: &Place| -> Option<V3> {
            let side = if p.side()? { "Left" } else { "Right" };
            Some(held::palm_frame(data, body, side)?.normal)
        };
        let inward =
            |p: &Place| -> Option<V3> { Some(if p.side()? { scale(left, -1.0) } else { left }) };
        let hand = PARTS[place.part].0.starts_with("hand-");
        Some(match place.face {
            Face::Front => [0.0, -1.0, 0.0],
            Face::Back if hand => scale(palm(place)?, -1.0),
            Face::Back => [0.0, 1.0, 0.0],
            Face::Left => left,
            Face::Right => scale(left, -1.0),
            Face::Top => [0.0, 0.0, 1.0],
            Face::Bottom => [0.0, 0.0, -1.0],
            Face::Inner => inward(place)?,
            Face::Outer => scale(inward(place)?, -1.0),
            Face::Palm => palm(place)?,
        })
    }

    /// The posed skin and its normals under `tr`.
    fn posed(&self, data: &AnnyData, tr: &[Rigid]) -> (Vec<V3>, Vec<V3>) {
        let p = crate::anny::model::skin(data, self.body, tr);
        let n = self
            .normals
            .iter()
            .zip(&self.main)
            .map(|(&n, &b)| mat_vec(&tr[b].r, n))
            .collect();
        (p, n)
    }
}

/// Bone `b`'s joint for a reaching chain (None: no range of motion known,
/// the chain stops below it).
fn joint(data: &AnnyData, body: &Body, b: usize) -> Option<Joint> {
    let label = &data.bone_labels[b];
    let bare = label
        .strip_prefix("Left")
        .or_else(|| label.strip_prefix("Right"))
        .unwrap_or(label);
    let &(_, range, is_hinge) = RANGES.iter().find(|r| r.0 == bare)?;
    let hinge = if is_hinge {
        // The rest pose's own bend gives the hinge's axis.
        let p = data.bone_parents[b];
        let c = data.bone_parents.iter().position(|&q| q == b as i32);
        match (p, c) {
            (p, Some(c)) if p >= 0 => {
                let upper = sub(body.heads[b], body.heads[p as usize]);
                let lower = sub(body.heads[c], body.heads[b]);
                let a = cross(upper, lower);
                (norm(a) > 1e-6 * norm(upper) * norm(lower)).then(|| unit(a))
            }
            _ => None,
        }
    } else {
        None
    };
    // The mass of every segment at or under the bone.
    let mass = (0..data.bone_labels.len())
        .filter(|&x| under(data, x, b))
        .map(|x| {
            let l = &data.bone_labels[x];
            let bare = l
                .strip_prefix("Left")
                .or_else(|| l.strip_prefix("Right"))
                .unwrap_or(l);
            MASSES.iter().find(|m| m.0 == bare).map_or(0.0, |m| m.1)
        })
        .sum();
    Some(Joint {
        bone: b,
        // A hinge without a bend to read its axis from turns as a ball, as
        // far as its flexion.
        range,
        mass,
        hinge,
    })
}

/// A posed body's skin, to find how deep points are inside it.
struct Skin<'s> {
    bvh: TriBvh<'s>,
    normals: &'s [V3],
    tris: &'s [[u32; 3]],
}

impl<'s> Skin<'s> {
    fn new(points: &'s [V3], normals: &'s [V3], tris: &'s [[u32; 3]]) -> Skin<'s> {
        Skin {
            bvh: TriBvh::new(points, tris),
            normals,
            tris,
        }
    }

    /// How far (m) `q` is outside the skin (< 0 inside): off its nearest
    /// surface point, by the skin's normal there.
    fn outside(&self, q: V3) -> f64 {
        let hit = self.bvh.nearest(q);
        let t = self.tris[hit.tri as usize];
        let (mut at, mut n) = ([0.0; 3], [0.0; 3]);
        for (&v, &w) in t.iter().zip(&hit.bary) {
            at = add(at, scale(self.bvh.verts()[v as usize], w));
            n = add(n, scale(self.normals[v as usize], w));
        }
        dot(sub(q, at), n) / norm(n).max(1e-12)
    }

    /// How deep (m) `q` is inside the skin.
    fn depth(&self, q: V3) -> f64 {
        (-self.outside(q)).max(0.0)
    }
}

/// The least gap between two capsule sets (m; < 0 overlapping).
fn clearance(a: &[Capsule], b: &[Capsule]) -> f64 {
    let mut least = f64::INFINITY;
    for x in a {
        for y in b {
            let n = 8;
            for i in 0..=n {
                let p = add(x.from, scale(sub(x.to, x.from), i as f64 / n as f64));
                least = least.min(segment_gap(p, y.from, y.to) - x.radius - y.radius);
            }
            for i in 0..=n {
                let p = add(y.from, scale(sub(y.to, y.from), i as f64 / n as f64));
                least = least.min(segment_gap(p, x.from, x.to) - x.radius - y.radius);
            }
        }
    }
    least
}

/// `d` with the whole body moved by the world rigid `m` (through the root's
/// delta: `world[0] = U0^T D0 U0`, every bone below it follows).
fn move_body(data: &AnnyData, d: &mut [Rigid], m: &Rigid) {
    let u = data.reference[0];
    let ut = transpose(&u);
    let r = mat_mul(&mat_mul(&u, &m.r), &ut);
    d[0] = Rigid {
        r: mat_mul(&r, &d[0].r),
        t: add(mat_vec(&r, d[0].t), mat_vec(&u, m.t)),
    };
}

/// The turn about UP taking ground direction `from` onto `to`.
fn yaw(from: V3, to: V3) -> M3 {
    let a = dot(cross(from, to), UP).atan2(dot(from, to));
    about(UP, a)
}

/// The partner's place for one frame: turned `turn` (rad, about UP) from
/// facing the lead, its touching places drawn together by their weights,
/// then backed off along the line between the pelvises until the torsos
/// just clear. The world move to apply to the partner's posed body.
struct Stand<'p, 'a> {
    a: &'p Person<'a>,
    b: &'p Person<'a>,
    spots: &'p [(Spot, Spot)],
}

impl Stand<'_, '_> {
    fn place(
        &self,
        data: &AnnyData,
        da: &[Rigid],
        db: &[Rigid],
        turn: f64,
        weights: &[f64],
    ) -> (Rigid, f64) {
        let (wa, ta) = pose(data, self.a.body, da);
        let (wb, tb) = pose(data, self.b.body, db);
        let fa = self.a.facing(&ta);
        let fb = self.b.facing(&tb);
        let r = mat_mul(&about(UP, turn), &yaw(fb, scale(fa, -1.0)));
        let pa = wa[self.a.pelvis].t;
        let pb = wb[self.b.pelvis].t;
        // Before the lead (as close as the torsos let it), or where the
        // touches' places meet, by how fully they hold.
        let total: f64 = weights.iter().sum();
        let level = |v: V3| [v[0], 0.0, v[2]];
        let before = add(pa, fa);
        let mut goal = [before[0], pb[1], before[2]];
        if total > 0.0 {
            let mut shift = [0.0; 3];
            for ((sa, sb), &w) in self.spots.iter().zip(weights) {
                let qa = ta[sa.bone].apply(sa.point);
                let qb = mat_vec(&r, sub(tb[sb.bone].apply(sb.point), pb));
                shift = add(shift, scale(level(sub(qa, qb)), w / total));
            }
            let met = [shift[0], pb[1], shift[2]];
            let most = weights.iter().fold(0.0f64, |m, &w| m.max(w));
            goal = add(scale(goal, 1.0 - most), scale(met, most));
        }
        let mv = |g: V3| Rigid {
            r,
            t: sub(g, mat_vec(&r, pb)),
        };
        let caps_a = self.a.capsules(&wa);
        let caps_b = self.b.capsules(&wb);
        let clear = |m: &Rigid| -> f64 {
            let moved: Vec<Capsule> = caps_b
                .iter()
                .map(|c| Capsule {
                    from: m.apply(c.from),
                    to: m.apply(c.to),
                    radius: c.radius,
                })
                .collect();
            clearance(&caps_a, &moved)
        };
        // Backed off from the lead along the ground until clear.
        let away = {
            let v = level(sub(goal, pa));
            if norm(v) < 1e-6 { fa } else { unit(v) }
        };
        let at = |gap: f64| mv(add(goal, scale(away, gap)));
        let (mut lo, mut hi) = (0.0, 0.05);
        if total == 0.0 {
            // No touch: as near before the lead as clears.
            goal = [pa[0], pb[1], pa[2]];
            let at0 = |gap: f64| mv(add(goal, scale(fa, gap)));
            let (mut lo, mut hi) = (0.0, 0.1);
            while clear(&at0(hi)) < SKIN_GIVE && hi < 3.0 {
                lo = hi;
                hi *= 2.0;
            }
            for _ in 0..30 {
                let mid = 0.5 * (lo + hi);
                if clear(&at0(mid)) >= SKIN_GIVE {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let m = at0(hi);
            return (m, clear(&m));
        }
        if clear(&at(0.0)) >= SKIN_GIVE {
            let m = at(0.0);
            return (m, clear(&m));
        }
        while clear(&at(hi)) < SKIN_GIVE && hi < 3.0 {
            lo = hi;
            hi *= 2.0;
        }
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            if clear(&at(mid)) >= SKIN_GIVE {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let m = at(hi);
        (m, clear(&m))
    }
}

/// The touches' places on each body (None: a body has no such place).
fn spots(
    data: &AnnyData,
    a: &Person,
    b: &Person,
    contacts: &[Contact],
) -> Result<Vec<(Spot, Spot)>, String> {
    contacts
        .iter()
        .map(|c| {
            let sa = a
                .spot(data, &c.lead)
                .ok_or_else(|| format!("contact {}: no such place on the character", c.name()))?;
            let sb = b
                .spot(data, &c.partner)
                .ok_or_else(|| format!("contact {}: no such place on the partner", c.name()))?;
            Ok((sa, sb))
        })
        .collect()
}

/// How the partner stands to the lead over a clip: turned this far (rad,
/// about the vertical) from facing it, the turn that brings the clip's
/// touching places closest (every `fps / 2`-th frame weighed).
pub fn arrange(
    data: &AnnyData,
    lead: &Body,
    partner: &Body,
    lead_frames: &[Vec<Rigid>],
    partner_frames: &[Vec<Rigid>],
    contacts: &[Contact],
    fps: f64,
) -> Result<f64, String> {
    if contacts.is_empty() {
        return Ok(0.0);
    }
    let (Some(a), Some(b)) = (Person::new(data, lead), Person::new(data, partner)) else {
        return Ok(0.0);
    };
    let spots = spots(data, &a, &b, contacts)?;
    let stand = Stand {
        a: &a,
        b: &b,
        spots: &spots,
    };
    let n = lead_frames.len().min(partner_frames.len());
    let seconds = n as f64 / fps;
    let every = (fps / 2.0).round().max(1.0) as usize;
    let mut best = (f64::INFINITY, 0.0f64);
    for k in 0..FACINGS {
        // From facing, both ways out, so a tie keeps the smaller turn.
        let i = k.div_ceil(2) as f64 * if k % 2 == 1 { 1.0 } else { -1.0 };
        let turn = i * std::f64::consts::TAU / FACINGS as f64;
        let mut cost = 0.0;
        for f in (0..n).step_by(every) {
            let t = f as f64 / fps;
            let weights: Vec<f64> = contacts.iter().map(|c| c.weight(t, seconds)).collect();
            let (m, _) = stand.place(data, &lead_frames[f], &partner_frames[f], turn, &weights);
            let (_, ta) = pose(data, lead, &lead_frames[f]);
            let (_, tb) = pose(data, partner, &partner_frames[f]);
            for ((sa, sb), &w) in spots.iter().zip(&weights) {
                let qa = ta[sa.bone].apply(sa.point);
                let qb = m.apply(tb[sb.bone].apply(sb.point));
                cost += w * norm(sub(qa, qb));
            }
        }
        if cost < best.0 - 1e-9 {
            best = (cost, turn);
        }
    }
    Ok(best.1)
}

/// The partner's ground path for its own clip, from the lead's frames and
/// the partner standing still at rest (its clip is made to walk it): each
/// frame's spot as [`pair`] will stand it, in the partner's clip frame
/// (starting at the origin facing +Z, as Kimodo's clips do). Every
/// `every`-th frame (frame, x, z).
pub fn partner_path(
    data: &AnnyData,
    lead: &Body,
    partner: &Body,
    frames: &[Vec<Rigid>],
    contacts: &[Contact],
    fps: f64,
    every: usize,
) -> Result<Vec<(usize, [f64; 2])>, String> {
    let (Some(a), Some(b)) = (Person::new(data, lead), Person::new(data, partner)) else {
        return Ok(Vec::new());
    };
    let still = vec![Rigid { r: I3, t: [0.0; 3] }; data.bone_count()];
    let stills = vec![still.clone(); frames.len()];
    let turn = arrange(data, lead, partner, frames, &stills, contacts, fps)?;
    let spots = spots(data, &a, &b, contacts)?;
    let stand = Stand {
        a: &a,
        b: &b,
        spots: &spots,
    };
    let seconds = frames.len() as f64 / fps;
    let (wb, tb) = pose(data, partner, &still);
    let spots: Vec<(V3, V3)> = frames
        .iter()
        .enumerate()
        .map(|(f, d)| {
            let t = f as f64 / fps;
            let weights: Vec<f64> = contacts.iter().map(|c| c.weight(t, seconds)).collect();
            let (m, _) = stand.place(data, d, &still, turn, &weights);
            let p = m.apply(wb[b.pelvis].t);
            let facing = mat_vec(&m.r, b.facing(&tb));
            (p, facing)
        })
        .collect();
    let Some(&(start, f0)) = spots.first() else {
        return Ok(Vec::new());
    };
    let r = yaw(f0, [0.0, 0.0, 1.0]);
    Ok(spots
        .iter()
        .enumerate()
        .step_by(every.max(1))
        .skip(1)
        .map(|(i, (p, _))| {
            let q = mat_vec(&r, sub(*p, start));
            (i, [q[0], q[2]])
        })
        .collect())
}

/// How a pair's frames came out.
#[derive(Clone, Debug, Default)]
pub struct Paired {
    /// The partner's turn from facing the lead (rad).
    pub turn: f64,
    /// The spacing's range over the frames (m, pelvis to pelvis).
    pub spacing: [f64; 2],
    /// Each contact's largest miss while it fully holds (m: place to place).
    pub miss: Vec<f64>,
    /// The least torso clearance (m).
    pub clearance: f64,
    /// Each contact's deepest pass into the other body (m).
    pub inside: Vec<f64>,
}

/// One side of a touch for a frame: whose body, its frames' deltas and the
/// motion's own (the ranges are measured from them).
struct Side<'p, 'a> {
    person: &'p Person<'a>,
    spot: &'p Spot,
    start: Vec<Rigid>,
}

impl Side<'_, '_> {
    /// The place and its normal, posed.
    fn at(&self, data: &AnnyData, d: &[Rigid]) -> (V3, V3) {
        let (_, tr) = pose(data, self.person.body, d);
        let t = &tr[self.spot.bone];
        (
            t.apply(self.spot.point),
            unit(mat_vec(&t.r, self.spot.normal)),
        )
    }

    /// Turn bone `j` (world turn `turn` about its joint), kept within its
    /// range of the motion's pose.
    fn turn(&self, data: &AnnyData, d: &mut [Rigid], j: &Joint, turn: &M3) {
        let b = j.bone;
        let (world, tr) = pose(data, self.person.body, d);
        let p = data.bone_parents[b] as usize;
        match j.hinge {
            Some(axis) => {
                // About the hinge only, flexion kept in 0..range.
                let ax = unit(mat_vec(&tr[p].r, axis));
                let child = data.bone_parents.iter().position(|&q| q == b as i32);
                let Some(c) = child else { return };
                let upper = sub(world[b].t, world[p].t);
                let lower = sub(world[c].t, world[b].t);
                let flex = signed(upper, lower, ax);
                let moved = mat_vec(turn, lower);
                let want = signed(lower, moved, ax);
                let to = (flex + want).clamp(0.0, j.range);
                let w = mat_mul(&about(ax, to - flex), &world[b].r);
                d[b].r = rotation(&delta(data, &world[p].r, p, &w, b));
            }
            None => {
                let w = mat_mul(turn, &world[b].r);
                let mut local = delta(data, &world[p].r, p, &w, b);
                let off = mat_mul(&local, &transpose(&self.start[b].r));
                let a = angle_of(&off);
                if a > j.range {
                    local = mat_mul(&slerp_to(&off, j.range / a), &self.start[b].r);
                }
                d[b].r = rotation(&local);
            }
        }
    }

    /// Bend the chain so the place reaches `aim`'s goal, its surface facing
    /// its way (CCD, the part's own joint turning the surface last), each
    /// joint taking `light / mass` of its step (`light`: the lightest mass a
    /// joint of the touch moves).
    fn reach(&self, data: &AnnyData, d: &mut [Rigid], aim: &Aim, light: f64, passes: usize) {
        let share = |j: &Joint| (light / j.mass.max(light)).min(1.0);
        for _ in 0..passes {
            for j in &self.spot.chain {
                let (world, _) = pose(data, self.person.body, d);
                let at = world[j.bone].t;
                let (p, _) = self.at(data, d);
                let (from, to) = (sub(p, at), sub(aim.goal, at));
                if norm(from) < 1e-6 || norm(to) < 1e-6 {
                    continue;
                }
                let turn = slerp_to(&between(unit(from), unit(to)), share(j));
                self.turn(data, d, j, &turn);
            }
            if let Some(j) = self.spot.chain.first().filter(|j| j.hinge.is_none()) {
                let (_, n) = self.at(data, d);
                let turn = slerp_to(&between(n, aim.facing), share(j));
                self.turn(data, d, j, &turn);
            }
        }
    }

    /// The lightest mass a joint of the chain moves.
    fn lightest(&self) -> f64 {
        self.spot
            .chain
            .iter()
            .map(|j| j.mass)
            .filter(|&m| m > 0.0)
            .fold(f64::INFINITY, f64::min)
    }

    /// How deep the part's skin passes into `other` (m, summed over its
    /// samples).
    fn inside(&self, data: &AnnyData, d: &[Rigid], other: &Skin<'_>, region: &[usize]) -> f64 {
        let (_, tr) = pose(data, self.person.body, d);
        let step = (region.len() / SAMPLES).max(1);
        region
            .iter()
            .step_by(step)
            .map(|&v| {
                let q = tr[self.person.main[v]].apply(self.person.body.vertices[v]);
                other.depth(q)
            })
            .sum()
    }

    /// The skin joint `from` of the chain moves (its bone's and every bone's
    /// under it).
    fn moving(&self, data: &AnnyData, from: usize) -> Vec<usize> {
        let top = self.spot.chain[from].bone;
        (0..self.person.main.len())
            .filter(|&v| under(data, self.person.main[v], top))
            .collect()
    }

    /// The arm the touch is reached with, when its place is on a hand.
    fn limb(&self) -> Option<&Limb> {
        self.person
            .limbs
            .iter()
            .find(|l| l.arm.bones[2] == self.spot.bone)
    }

    /// Lean the joints above the arm (collarbone, then the spine) just
    /// enough to bring the shoulder within the arm's reach of `aim`, each
    /// taking `light / mass` of its step.
    fn lean(&self, data: &AnnyData, d: &mut [Rigid], limb: &Limb, aim: &Aim) {
        let [ua, _, h] = limb.arm.bones;
        let [a, b] = limb.arm.lengths;
        let reach = ELBOW_SLACK * (a + b);
        let off = sub(self.spot.point, self.person.body.heads[h]);
        let Some(top) = self.spot.chain.iter().position(|j| j.bone == ua) else {
            return;
        };
        let above = &self.spot.chain[top + 1..];
        let light = above
            .iter()
            .map(|j| j.mass)
            .filter(|&m| m > 0.0)
            .fold(f64::INFINITY, f64::min);
        if !light.is_finite() {
            return;
        }
        for _ in 0..PASSES {
            for j in above {
                let (world, tr) = pose(data, self.person.body, d);
                let shoulder = world[ua].t;
                let wrist = sub(aim.goal, mat_vec(&tr[h].r, off));
                let to = sub(wrist, shoulder);
                let short = norm(to) - reach;
                if short <= 0.0 {
                    return;
                }
                let goal = add(shoulder, scale(unit(to), short));
                let at = world[j.bone].t;
                let (from, to) = (sub(shoulder, at), sub(goal, at));
                if norm(from) < 1e-6 || norm(to) < 1e-6 {
                    continue;
                }
                let share = (light / j.mass.max(light)).min(1.0);
                let turn = slerp_to(&between(unit(from), unit(to)), share);
                self.turn(data, d, j, &turn);
            }
        }
    }

    /// Lay the hand's place on `aim` with the arm's two-bone reach: the
    /// hand's roll about the place's normal and the elbow's swivel taken
    /// where the arm passes into neither body and keeps its joints in range,
    /// the elbow lowest; searched in full where the touch starts (`full`, or
    /// no `memory`), after it near the arm it held last.
    #[allow(clippy::too_many_arguments)]
    fn hand(
        &self,
        data: &AnnyData,
        d: &mut [Rigid],
        limb: &Limb,
        aim: &Aim,
        other: &Skin<'_>,
        memory: &mut Option<ArmHeld>,
        full: bool,
    ) {
        let body = self.person.body;
        let (world, tr) = pose(data, body, d);
        let (points, normals) = self.person.posed(data, &tr);
        let own = Skin::new(&points, &normals, &limb.rest);
        let reach = self.arm_reach(data, limb, &world, &tr, memory.as_ref(), aim, other, &own);
        let better = |x: &Fit, y: &Fit| {
            let (a, b) = (x.over(), y.over());
            if (a - b).abs() > 1e-9 {
                a < b
            } else {
                x.stray < y.stray
            }
        };
        let step = std::f64::consts::TAU / ARM_TURNS as f64;
        let (mut roll, mut swivel) = (0.0, 0.0);
        let mut best = reach.fit(roll, swivel);
        let (lo, hi) = if !full && memory.is_some() {
            (-ARM_NEAR, ARM_NEAR)
        } else {
            (0, ARM_TURNS as i32 - 1)
        };
        for i in lo..=hi {
            for j in lo..=hi {
                let (r, s) = (i as f64 * step, j as f64 * step);
                let c = reach.fit(r, s);
                if better(&c, &best) {
                    (best, roll, swivel) = (c, r, s);
                }
            }
        }
        let mut span = step;
        for _ in 0..2 {
            let (r0, s0) = (roll, swivel);
            for i in -4..=4 {
                for j in -4..=4 {
                    let (r, s) = (r0 + i as f64 * span / 4.0, s0 + j as f64 * span / 4.0);
                    let c = reach.fit(r, s);
                    if better(&c, &best) {
                        (best, roll, swivel) = (c, r, s);
                    }
                }
            }
            span /= 4.0;
        }
        limb.arm.set(data, body, d, &world, &best.turns);
        let (world, tr) = pose(data, body, d);
        *memory = Some(ArmHeld::of(data, limb, &world, &tr));
    }

    /// What an arm reaching `aim` from the pose (`world`, `tr`) is tried
    /// against: roll and swivel 0 the arm it `held` last (on the trunk as it
    /// is now), or the pose's own.
    #[allow(clippy::too_many_arguments)]
    fn arm_reach<'r>(
        &self,
        data: &AnnyData,
        limb: &'r Limb,
        world: &[Rigid],
        tr: &[Rigid],
        held: Option<&ArmHeld>,
        aim: &'r Aim,
        other: &'r Skin<'r>,
        own: &'r Skin<'r>,
    ) -> ArmReach<'r> {
        let [ua, fa, h] = limb.arm.bones;
        let top = data.bone_parents[ua] as usize;
        let shoulder = world[ua].t;
        let (hint, hand) = match held {
            Some(a) => (
                add(shoulder, mat_vec(&tr[top].r, a.elbow)),
                mat_mul(&tr[top].r, &a.hand),
            ),
            None => (world[fa].t, tr[h].r),
        };
        let facing = unit(mat_vec(&hand, self.spot.normal));
        ArmReach {
            arm: &limb.arm,
            shoulder,
            hint,
            base: mat_mul(&between(facing, aim.facing), &hand),
            off: sub(self.spot.point, self.person.body.heads[h]),
            aim,
            other,
            own,
        }
    }
}

/// The arm a hand's touch held last, on the bone above the arm (the
/// collarbone), so the next reach starts from it wherever the trunk has
/// gone: the elbow's offset from the shoulder and the hand's turn.
#[derive(Clone, Copy)]
struct ArmHeld {
    elbow: V3,
    hand: M3,
}

impl ArmHeld {
    fn of(data: &AnnyData, limb: &Limb, world: &[Rigid], tr: &[Rigid]) -> ArmHeld {
        let [ua, fa, h] = limb.arm.bones;
        let back = transpose(&tr[data.bone_parents[ua] as usize].r);
        ArmHeld {
            elbow: mat_vec(&back, sub(world[fa].t, world[ua].t)),
            hand: mat_mul(&back, &tr[h].r),
        }
    }
}

/// An arm reaching for a touch: from its shoulder (`hint`: its elbow now),
/// the hand turned `base` to face the aim, its place `off` its wrist, kept
/// out of the other body and its own.
struct ArmReach<'r> {
    arm: &'r Arm,
    shoulder: V3,
    hint: V3,
    base: M3,
    off: V3,
    aim: &'r Aim,
    other: &'r Skin<'r>,
    own: &'r Skin<'r>,
}

/// One arm shape tried for a hand's touch: how far it is from fitting (its
/// joints past their ranges, its skin into the other body and into its own,
/// the hand off its goal) and how high its elbow sits.
struct Fit {
    joints: f64,
    other: f64,
    own: f64,
    miss: f64,
    stray: f64,
    turns: [M3; 3],
}

impl Fit {
    fn over(&self) -> f64 {
        self.joints + self.other + self.own + self.miss
    }
}

impl ArmReach<'_> {
    /// The arm with the hand rolled `roll` about the aim's facing and the
    /// elbow swivelled `swivel`.
    fn fit(&self, roll: f64, swivel: f64) -> Fit {
        let arm = self.arm;
        let hand = mat_mul(&about(self.aim.facing, roll), &self.base);
        let wrist = sub(self.aim.goal, mat_vec(&hand, self.off));
        let s = arm.shape(self.shoulder, self.hint, &hand, wrist, swivel);
        let (mut other, mut own) = (0.0, 0.0);
        for (from, to, r, ts) in [
            (self.shoulder, s.elbow, arm.thick[0], &UPPER_SAMPLES[..]),
            (s.elbow, s.wrist, arm.thick[1], &FORE_SAMPLES[..]),
        ] {
            for &t in ts {
                let q = add(from, scale(sub(to, from), t));
                other += (r - self.other.outside(q)).max(0.0);
                own += (r - self.own.outside(q)).max(0.0);
            }
        }
        Fit {
            joints: s.over,
            other,
            own,
            miss: norm(sub(s.wrist, wrist)),
            // Of the arms that fit, the one holding itself up least: the
            // elbow lowest (people's arm postures keep to least potential
            // energy; the motion's own arm, made without the partner, says
            // nothing of a hold).
            stray: dot(sub(s.elbow, self.shoulder), UP),
            turns: s.turns,
        }
    }
}

/// The rotation nearest `m`: a joint turned again and again from world
/// frames read back off the rest pose's (float) bone frames drifted from a
/// rotation, and the drift compounded until the body flew apart.
fn rotation(m: &M3) -> M3 {
    quat_mat(qnormalize(quat(m)))
}

/// The smallest rotation taking unit `a` onto unit `b`.
fn between(a: V3, b: V3) -> M3 {
    let ax = cross(a, b);
    let s = norm(ax);
    if s < 1e-9 {
        return I3;
    }
    about(scale(ax, 1.0 / s), s.atan2(dot(a, b)))
}

/// The angle (rad) from `u` to `v` about unit `axis`, both seen across it.
fn signed(u: V3, v: V3, axis: V3) -> f64 {
    let (u, v) = (square_to(u, axis), square_to(v, axis));
    dot(cross(u, v), axis).atan2(dot(u, v))
}

/// A rotation's angle (radians).
fn angle_of(m: &M3) -> f64 {
    (0.5 * (m[0][0] + m[1][1] + m[2][2] - 1.0))
        .clamp(-1.0, 1.0)
        .acos()
}

/// `t` of rotation `m` (same axis, `t` times the angle).
fn slerp_to(m: &M3, t: f64) -> M3 {
    let axis = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let n = norm(axis);
    if n < 1e-12 {
        return I3;
    }
    about(scale(axis, 1.0 / n), angle_of(m) * t)
}

/// A free turn of one side's touch: which joint of its chain turns and
/// about what.
#[derive(Clone, Copy)]
enum Free {
    /// The part's own joint, about the touch's normal.
    Twist,
    /// The joint above the chain's hinge, about the line from it to the
    /// place (the place stays, the limb swings round it).
    Swivel(usize),
}

/// Where one side reaches for a touch this frame: its goal and the way its
/// surface should face.
struct Aim {
    goal: V3,
    facing: V3,
}

/// Where one side reaches: `share` of the way to the other's place (its
/// part of the meeting), eased in by `w` (a touch easing in), the goal
/// [`SKIN_GIVE`] off the other's skin, the surface turned to face it.
fn aim_at(
    data: &AnnyData,
    (s, d): (&Side, &[Rigid]),
    (o, od): (&Side, &[Rigid]),
    share: f64,
    w: f64,
) -> Aim {
    let ((p, n), (q, m)) = (s.at(data, d), o.at(data, od));
    let goal = add(q, scale(m, SKIN_GIVE));
    Aim {
        goal: add(p, scale(sub(goal, p), share * w)),
        facing: unit(add(scale(n, 1.0 - w), scale(m, -w))),
    }
}

/// What one side of a touch took the frame before: its free turns' steps
/// (twist, swivel) and the arm a hand held.
#[derive(Clone, Copy, Default)]
struct Memory {
    turns: [Option<i32>; 2],
    arm: Option<ArmHeld>,
    /// The touch starts this frame: every pass searches its turns in full.
    start: bool,
}

/// Move side `s` (`d`) `share` of the way to the other side's place (`o`,
/// `od`): a hand by its arm (the trunk leaning only when the arm cannot
/// reach), any other part by its chain, its free turns where it passes
/// least into the other body.
#[allow(clippy::too_many_arguments)]
fn step(
    data: &AnnyData,
    s: &Side,
    d: &mut Vec<Rigid>,
    (o, od): (&Side, &[Rigid]),
    share: f64,
    w: f64,
    light: f64,
    memory: &mut Memory,
) {
    let (_, to) = pose(data, o.person.body, od);
    let (points, normals) = o.person.posed(data, &to);
    let other = Skin::new(&points, &normals, &data.tris);
    let aim = aim_at(data, (s, d), (o, od), share, w);
    if let Some(limb) = s.limb() {
        s.lean(data, d, limb, &aim);
        s.hand(data, d, limb, &aim, &other, &mut memory.arm, memory.start);
    } else {
        s.reach(data, d, &aim, light, PASSES);
        settle(data, s, d, &aim, &other, light, &mut memory.turns);
    }
}

/// One side's free turns, each taken where its skin passes least into
/// `other` (the motion's own turn on a tie): searched in full on a touch's
/// first frame, after it one step either way of the last frame's.
fn settle(
    data: &AnnyData,
    s: &Side,
    d: &mut Vec<Rigid>,
    aim: &Aim,
    other: &Skin<'_>,
    light: f64,
    prev: &mut [Option<i32>; 2],
) {
    let hinge = s.spot.chain.iter().position(|j| j.hinge.is_some());
    let frees = [
        s.spot
            .chain
            .first()
            .filter(|j| j.hinge.is_none())
            .map(|_| Free::Twist),
        hinge
            .map(|h| h + 1)
            .filter(|&k| k < s.spot.chain.len())
            .map(Free::Swivel),
    ];
    for (free, prev) in frees.into_iter().zip(prev.iter_mut()) {
        let Some(free) = free else { continue };
        let (step, from) = match free {
            Free::Twist => (TWIST_STEP, 0),
            Free::Swivel(k) => (SWIVEL_STEP, k),
        };
        let region = s.moving(data, from);
        let range: Vec<i32> = match *prev {
            Some(p) => (p - 1..=p + 1).filter(|k| k.abs() <= TURN_STEPS).collect(),
            None => (-TURN_STEPS..=TURN_STEPS).collect(),
        };
        let mut tried: Vec<(i32, f64, Vec<Rigid>)> = Vec::new();
        for k in range {
            let mut t = d.clone();
            if k != 0 {
                let (world, _) = pose(data, s.person.body, &t);
                let (p, n) = s.at(data, &t);
                let j = &s.spot.chain[from];
                let axis = match free {
                    Free::Twist => n,
                    Free::Swivel(_) => unit(sub(p, world[j.bone].t)),
                };
                s.turn(data, &mut t, j, &about(axis, k as f64 * step));
                s.reach(data, &mut t, aim, light, PASSES);
            }
            let cost = s.inside(data, &t, other, &region);
            tried.push((k, cost, t));
        }
        let least = tried.iter().fold(f64::INFINITY, |m, t| m.min(t.1));
        if let Some((k, _, t)) = tried
            .into_iter()
            .filter(|t| t.1 <= least + SKIN_GIVE)
            .min_by_key(|t| t.0.abs())
        {
            *d = t;
            *prev = Some(k);
        }
    }
}

/// Hold the pair together over a clip (both `frames` the same length, `fps`
/// frames a second): the partner stands as the touches want it, and each
/// touch's places meet.
pub fn pair(
    data: &AnnyData,
    lead: &Body,
    partner: &Body,
    lead_frames: &mut [Vec<Rigid>],
    partner_frames: &mut [Vec<Rigid>],
    contacts: &[Contact],
    fps: f64,
) -> Result<Paired, String> {
    let (Some(a), Some(b)) = (Person::new(data, lead), Person::new(data, partner)) else {
        return Ok(Paired::default());
    };
    let turn = arrange(
        data,
        lead,
        partner,
        lead_frames,
        partner_frames,
        contacts,
        fps,
    )?;
    let spots = spots(data, &a, &b, contacts)?;
    let stand = Stand {
        a: &a,
        b: &b,
        spots: &spots,
    };
    let mut out = Paired {
        turn,
        spacing: [f64::INFINITY, 0.0],
        miss: vec![0.0; contacts.len()],
        clearance: f64::INFINITY,
        inside: vec![0.0; contacts.len()],
    };
    let n = lead_frames.len().min(partner_frames.len());
    let seconds = n as f64 / fps;
    // What each touch's sides took the frame before: the lead's, then the
    // partner's.
    let mut memory: Vec<[Memory; 2]> = vec![[Memory::default(); 2]; contacts.len()];
    for (f, (da, db)) in lead_frames
        .iter_mut()
        .zip(partner_frames.iter_mut())
        .enumerate()
    {
        let t = f as f64 / fps;
        let weights: Vec<f64> = contacts.iter().map(|c| c.weight(t, seconds)).collect();
        // 1. Where the partner stands.
        let (m, clear) = stand.place(data, da, db, turn, &weights);
        move_body(data, db, &m);
        let (wa, _) = pose(data, lead, da);
        let (wb, _) = pose(data, partner, db);
        let gap = norm(sub(wa[a.pelvis].t, wb[b.pelvis].t));
        out.spacing = [out.spacing[0].min(gap), out.spacing[1].max(gap)];
        out.clearance = out.clearance.min(clear);
        // 2-3. Each touch: the sides meet, each moving its share.
        let (sa, sb) = (da.clone(), db.clone());
        let side = |k: usize, lead_side: bool| Side {
            person: if lead_side { &a } else { &b },
            spot: if lead_side { &spots[k].0 } else { &spots[k].1 },
            start: if lead_side { sa.clone() } else { sb.clone() },
        };
        // The touches without a hand first (they bend the trunks), then the
        // hands' (an arm moves nothing but itself).
        let mut order: Vec<usize> = (0..contacts.len()).collect();
        order.sort_by_key(|&k| side(k, true).limb().is_some() || side(k, false).limb().is_some());
        for m in memory.iter_mut().flatten() {
            m.start = m.arm.is_none();
        }
        for _ in 0..SWEEPS {
            for &k in &order {
                let w = weights[k];
                if w <= 0.0 {
                    memory[k] = [Memory::default(); 2];
                    continue;
                }
                let (side_a, side_b) = (side(k, true), side(k, false));
                let (la, lb) = (side_a.lightest(), side_b.lightest());
                let light = la.min(lb);
                let light = if light.is_finite() { light } else { 1.0 };
                // Each side's share of the meeting. A hand reaches on its
                // own: what it touches moves only for what the arm cannot
                // reach. Otherwise the lighter moves more (the pair's centre
                // of mass, as near as their joints go, stays put). The
                // heavier moves its share, the lighter the rest; past the
                // first round each closes what is left.
                let share_a = match (side_a.limb().is_some(), side_b.limb().is_some()) {
                    (true, false) => 1.0,
                    (false, true) => 0.0,
                    _ if (la + lb).is_finite() => lb / (la + lb),
                    _ => 0.5,
                };
                let heavy_a = share_a <= 0.5;
                for round in 0..ROUNDS {
                    for turn in 0..2 {
                        let on_a = (turn == 0) == heavy_a;
                        let share = match (round, turn) {
                            (0, 0) if on_a => share_a,
                            (0, 0) => 1.0 - share_a,
                            _ => 1.0,
                        };
                        if share <= 0.0 {
                            continue;
                        }
                        let [ma, mb] = &mut memory[k];
                        if on_a {
                            step(data, &side_a, da, (&side_b, db), share, w, light, ma);
                        } else {
                            step(data, &side_b, db, (&side_a, da), share, w, light, mb);
                        }
                    }
                    let gap = norm(sub(side_a.at(data, da).0, side_b.at(data, db).0));
                    if gap <= 2.0 * SKIN_GIVE {
                        break;
                    }
                }
            }
        }
        // How the frame came out.
        let (_, ta) = pose(data, lead, da);
        let (pa, na) = a.posed(data, &ta);
        let skin_a = Skin::new(&pa, &na, &data.tris);
        let (_, tb) = pose(data, partner, db);
        let (pb, nb) = b.posed(data, &tb);
        let skin_b = Skin::new(&pb, &nb, &data.tris);
        for (k, &w) in weights.iter().enumerate() {
            if w <= 0.0 {
                continue;
            }
            let (side_a, side_b) = (side(k, true), side(k, false));
            let ((qa, _), (qb, _)) = (side_a.at(data, da), side_b.at(data, db));
            if w >= 1.0 {
                out.miss[k] = out.miss[k].max(norm(sub(qa, qb)));
            }
            // A hand's whole arm, or the part, into the other body.
            let deepest = |s: &Side, tr: &[Rigid], other: &Skin<'_>| -> f64 {
                let region: Vec<usize> = match s.limb() {
                    Some(l) => (0..s.person.main.len())
                        .filter(|&v| under(data, s.person.main[v], l.arm.bones[0]))
                        .collect(),
                    None => s.spot.region.clone(),
                };
                let step = (region.len() / SAMPLES).max(1);
                region
                    .iter()
                    .step_by(step)
                    .map(|&v| other.depth(tr[s.person.main[v]].apply(s.person.body.vertices[v])))
                    .fold(0.0f64, f64::max)
            };
            out.inside[k] = out.inside[k]
                .max(deepest(&side_a, &ta, &skin_b))
                .max(deepest(&side_b, &tb, &skin_a));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contacts_parse() {
        let c = Contact::parse("hand-r/palm:chest/back/0.6@0.2-0.9").unwrap();
        assert_eq!(PARTS[c.lead.part].0, "hand-r");
        assert_eq!(c.lead.face, Face::Palm);
        assert_eq!(c.lead.along, 0.5);
        assert_eq!(
            (PARTS[c.partner.part].0, c.partner.face),
            ("chest", Face::Back)
        );
        assert_eq!((c.start, c.end), (0.2, 0.9));
        assert_eq!(c.name(), "hand-r/palm/0.5:chest/back/0.6@0.2-0.9");
        assert_eq!(Contact::parse(&c.name()).unwrap(), c);
        // Whole-clip touches name no times.
        let k = Contact::parse("head/front/0.2:head/front/0.2").unwrap();
        assert_eq!(k.name(), "head/front/0.2:head/front/0.2");
        // Pairs written before places had faces.
        let old = Contact::parse("hand-r:upper-back").unwrap();
        assert_eq!(old.name(), "hand-r/palm/0.5:chest/back/0.5");
        assert_eq!(
            Contact::parse("mouth:mouth").unwrap().name(),
            "head/front/0.25:head/front/0.25"
        );
        for bad in [
            "hand-r",
            "hand-r/palm",
            "elbow/front:head/front",
            "chest/palm:head/front",
            "chest/inner:head/front",
            "head/front/1.5:head/front",
            "head/front:head/front@0.8-0.2",
        ] {
            assert!(Contact::parse(bad).is_err(), "{bad} parsed");
        }
    }

    #[test]
    fn weight_eases_round_its_times() {
        let c = Contact::parse("hand-r/palm:chest/back@0.5-0.5").unwrap();
        assert_eq!(c.weight(5.0, 10.0), 1.0);
        assert!(c.weight(5.0 - REACH_SECONDS, 10.0) < 1e-12);
        assert!(c.weight(5.0 + REACH_SECONDS, 10.0) < 1e-12);
        let h = c.weight(5.0 - REACH_SECONDS / 2.0, 10.0);
        assert!((h - 0.5).abs() < 1e-9);
    }

    #[test]
    fn signed_turns() {
        let z = [0.0, 0.0, 1.0];
        let a = signed([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], z);
        assert!((a - std::f64::consts::FRAC_PI_2).abs() < 1e-9);
        let b = signed([1.0, 0.0, 5.0], [0.0, -1.0, -2.0], z);
        assert!((b + std::f64::consts::FRAC_PI_2).abs() < 1e-9);
    }

    #[test]
    fn yaw_turns_onto() {
        for (f, t) in [
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]),
            (unit([1.0, 0.0, 1.0]), unit([-1.0, 0.0, 0.3])),
        ] {
            let got = mat_vec(&yaw(f, t), f);
            assert!(norm(sub(got, t)) < 1e-9, "{f:?} -> {got:?}, want {t:?}");
        }
    }
}
