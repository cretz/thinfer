//! Procedural hair on the shaped body's scalp (head skin above a hairline
//! measured from the eyes and crown). The mass lying on the head is a stack
//! of shells: the scalp lifted and combed in steps, each shell cutting an
//! alpha strand texture (streaks along the comb, so higher shells keep only
//! the longer strands); past a buzz cut the shells are only a thin undercoat
//! and the hair itself is strand cards:
//! each strand combed, pulled by gravity, kept outside a head/torso proxy and
//! turned into a ribbon card that faces out of the head.

use serde::{Deserialize, Serialize};

use super::atlas::{Sheet, SkinAtlas};
use super::groom::PhotoPx;
use super::surface::Texel;
use super::{Layer, vertex_normals};
use crate::anny::AnnyData;
use crate::anny::geom::{TriBvh, V3, add, cross, dot, norm, scale, sub};
use crate::anny::model::Body;

/// A hairstyle.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Style {
    /// Strand length (m) at the back of the head.
    pub length: f64,
    /// 0 straight .. 1 tight curls.
    pub curl: f64,
    /// Gather the hair into a ponytail at the back.
    pub ponytail: bool,
    /// Gather the hair into a bun.
    pub bun: bool,
    /// Gathered in two, one each side of the crown (two buns or puffs),
    /// each strand to its own side's.
    #[serde(default)]
    pub two: bool,
    /// Where gathered hair is tied: 0 low at the nape .. 1 high at the back
    /// of the crown (a high ponytail or top bun).
    #[serde(default)]
    pub tie_height: f64,
    /// Fringe over the forehead (m; 0 combed back).
    pub fringe: f64,
    /// The front hairline's height between the eyes (0) and the crown (1),
    /// measured from photos; `None` is the usual [`DEFAULT_FRONT`].
    #[serde(default)]
    pub hairline: Option<f64>,
    /// How far (m) the hair stands above the crown, measured from photos;
    /// `None` lies close (short) or as the length falls (longer).
    #[serde(default)]
    pub volume: Option<f64>,
    /// Which way the front hair is swept (-1..1 along x), measured from
    /// photos; `None` or 0 parts in the middle and combs back.
    #[serde(default)]
    pub sweep: Option<f64>,
    /// How far (m) below the crown the hair is cut, measured from photos:
    /// every strand ends at that height, wherever its root sits (a root at
    /// the temple hangs less far than one at the crown). `None`: each
    /// strand runs its own length.
    #[serde(default)]
    pub hem: Option<f64>,
    /// How far (m) hanging hair stands out past the head's outline (ears
    /// included) at eye level, measured from photos: sets its body (the
    /// stand-off past the first centimeters). `None`: [`LONG_BODY`].
    #[serde(default)]
    pub side: Option<f64>,
    /// Hanging hair falls behind the ears (photos show them), not over.
    #[serde(default)]
    pub behind_ears: bool,
    /// The hairline measured across the forehead from photos: (signed
    /// azimuth / pi, height fraction eyes 0 .. crown 1), ascending. Empty:
    /// the parametric curve through `hairline`.
    #[serde(default)]
    pub hairline_curve: Vec<[f64; 2]>,
    /// The hair's outer surface seen from every photo (their silhouettes
    /// intersected): strands stay inside it and fill it. `None`: free.
    #[serde(default)]
    pub envelope: Option<Envelope>,
    /// Strands a strand model grew from the photos (or imported), cut into
    /// cards on this body in place of the procedural ones.
    #[serde(skip)]
    pub groom: Option<std::sync::Arc<super::groom::Groom>>,
}

/// A head-and-hair volume as its outer radius about a vertical axis, on a
/// grid of azimuths (0 = facing the front, -Y; increasing toward +X) by
/// heights. A radius < 0 is unknown there (no photo saw it).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Envelope {
    /// The axis (Anny x, y).
    pub axis: [f64; 2],
    /// Heights (Anny z) of the first and last rows.
    pub z: [f64; 2],
    pub azimuths: usize,
    pub heights: usize,
    /// Row-major by height, then azimuth (m).
    pub radius: Vec<f32>,
}

impl Envelope {
    /// Azimuth (rad, front 0) and radius of `p` about the axis.
    pub fn polar(&self, p: V3) -> (f64, f64) {
        let (dx, dy) = (p[0] - self.axis[0], p[1] - self.axis[1]);
        (dx.atan2(-dy), (dx * dx + dy * dy).sqrt())
    }

    /// The outer radius at `p`'s azimuth and height (bilinear over the
    /// known cells), or `None` where no photo saw it.
    pub fn outer(&self, p: V3) -> Option<f64> {
        let (a, _) = self.polar(p);
        let fa =
            (a.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU) * self.azimuths as f64;
        let fz = (p[2] - self.z[0]) / (self.z[1] - self.z[0]) * (self.heights - 1) as f64;
        if !(0.0..=(self.heights - 1) as f64).contains(&fz) {
            return None;
        }
        let (a0, z0) = (fa.floor() as usize % self.azimuths, fz.floor() as usize);
        let (a1, z1) = ((a0 + 1) % self.azimuths, (z0 + 1).min(self.heights - 1));
        let (ta, tz) = (fa.fract(), fz.fract());
        let at = |z: usize, a: usize| self.radius[z * self.azimuths + a];
        let cells = [
            (at(z0, a0), (1.0 - ta) * (1.0 - tz)),
            (at(z0, a1), ta * (1.0 - tz)),
            (at(z1, a0), (1.0 - ta) * tz),
            (at(z1, a1), ta * tz),
        ];
        let (mut sum, mut w) = (0.0, 0.0);
        for (r, k) in cells {
            if r >= 0.0 {
                sum += r as f64 * k;
                w += k;
            }
        }
        (w > 1e-6).then(|| sum / w)
    }

    /// Whether `p` lies within what the photos allow (unknown counts in).
    pub fn contains(&self, p: V3) -> bool {
        self.outer(p).is_none_or(|r| self.polar(p).1 <= r)
    }

    /// How far (m) hair may stand off the body at surface point `s` along
    /// its outward normal `n` (unit) before leaving the envelope; `None`
    /// where nothing bounds it. Along the normal, not the radius: over the
    /// crown the envelope's edge is level, and a radial pull dragged strands
    /// onto the axis (spikes).
    /// Forget every cell whose outer radius lies inside the body (`skin`,
    /// its vertices): a hull inside the body is a view's mistake (a
    /// generated view cut narrow, a mask's stray background row), not where
    /// the hair ends. Taken as one, it pinned the hair to the skin there.
    pub fn drop_inside(&mut self, skin: impl Iterator<Item = V3>) {
        let (na, nh) = (self.azimuths, self.heights);
        // The body's radius per cell: its farthest vertex there or in the
        // neighbouring cells (vertices are sparser than cells).
        let mut own = vec![0.0f64; na * nh];
        for p in skin {
            let fz = (p[2] - self.z[0]) / (self.z[1] - self.z[0]) * (nh - 1) as f64;
            if !(-1.0..=nh as f64).contains(&fz) {
                continue;
            }
            let (t, r) = self.polar(p);
            let a = (t.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU * na as f64)
                .round() as usize
                % na;
            let h = fz.round() as i64;
            for hh in h - 1..=h + 1 {
                if !(0..nh as i64).contains(&hh) {
                    continue;
                }
                for da in [na - 1, 0, 1] {
                    let i = hh as usize * na + (a + da) % na;
                    own[i] = own[i].max(r);
                }
            }
        }
        for (r, own) in self.radius.iter_mut().zip(&own) {
            if *r >= 0.0 && (*r as f64) < *own {
                *r = -1.0;
            }
        }
    }

    pub fn room(&self, s: V3, n: V3) -> Option<f64> {
        let steps = (ROOM_REACH / ROOM_STEP) as usize;
        (1..=steps)
            .find(|&k| !self.contains(add(s, scale(n, k as f64 * ROOM_STEP))))
            .map(|k| (k - 1) as f64 * ROOM_STEP)
    }
}

/// [`Envelope::room`]'s march along the normal (m): step and reach.
const ROOM_STEP: f64 = 0.001;
const ROOM_REACH: f64 = 0.3;

/// Pull on a hanging lock once it has left the skull (per segment, against
/// its direction of unit length): it falls from there rather than running
/// on the way it left the head (a cape).
const FREE_FALL: f64 = 2.5;
/// What a free-falling lock keeps of its sideways direction per segment.
const FALL_SIDE: f64 = 0.5;
/// Most a lock's shading normal turns about its strand (rad): locks catch
/// the light each their own way instead of the mass shading as one sheet.
const LOCK_TILT: f64 = 0.35;
/// Least share of the ray from the head's center left square to a card's
/// strand (sin of their angle) for it to give the card's facing; below, the
/// strand hangs along the ray and the ray's direction is noise.
const SQUARE_MIN: f64 = 0.3;
/// Least share of the body's normal a sideways-free push must keep (else it
/// pushes along the normal: a wall facing sideways).
const HANG_MIN_LIFT: f64 = 0.3;
/// A segment the body shortened below this share of its step has stalled.
const STALL: f64 = 0.5;
/// Corner-cutting passes over a hanging strand (each doubles its points).
const SMOOTH_PASSES: usize = 2;
/// How far (m) a smoothed strand keeps off the body.
const SMOOTH_CLEAR: f64 = 0.004;

/// One corner-cutting (Chaikin) pass over a polyline, ends kept.
fn chaikin(pts: &[V3]) -> Vec<V3> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(2 * pts.len());
    out.push(pts[0]);
    for w in pts.windows(2) {
        let d = sub(w[1], w[0]);
        out.push(add(w[0], scale(d, 0.25)));
        out.push(add(w[0], scale(d, 0.75)));
    }
    out.push(pts[pts.len() - 1]);
    out
}

/// Path a cut strand may spend over the skull before it falls (m).
const HEM_REACH: f64 = 0.15;
/// Scalp cell (m) whose strands fall as one lock, and how much of each
/// strand's random draws is its lock's.
const LOCK_CELL: f64 = 0.015;
const LOCK_SHARE: f64 = 0.75;
/// The most a hanging lock lies above the others (m): the hair mass's
/// thickness over the head and shoulders.
const LOCK_DEPTH: f64 = 0.012;
/// A falling lock's sideways drift per unit of fall, outward at most, and
/// the share of that it may drift inward (toward the face).
const LOCK_FAN: f64 = 0.08;
const FAN_INWARD: f64 = 0.2;
/// Spread of a cut's line, a fraction of its drop either way.
const HEM_JITTER: f64 = 0.03;
/// The most a strand ends short of the cut (fraction of its drop), most of
/// them near it: ends thin out instead of all stopping on one line (a blunt
/// slab edge).
const HEM_LAYERS: f64 = 0.15;

/// A bun's radius (m).
const BUN_RADIUS: f64 = 0.045;
/// Two buns' place on the skull: turned this far (radians) from the top
/// toward each side, and this far (share) toward the back.
const TWO_SIDE: f64 = 0.8;
const TWO_BACK: f64 = 0.25;
/// The tie's elevation (radians) over the back of the skull for
/// [`Style::tie_height`] 0 (just under its middle) and 1 (the crown's back).
const TIE_LOW: f64 = -0.25;
const TIE_HIGH: f64 = 0.95;
/// How far (m) a tail's strands keep off the head (its bulk, about).
const TAIL_CLEAR: f64 = 0.015;
/// A gathered strand's segment length (m).
const GATHERED_STEP: f64 = 0.02;
/// A path over the skull to the tie over the straight line there.
const SKULL_ARC: f64 = 1.25;
/// A tail's rise out of a high tie (over 1 back), and how much it bends down
/// a step (over 1 of the step's direction): it arcs over, then hangs.
const TAIL_RISE: f64 = 0.4;
const TAIL_FALL: f64 = 0.6;
/// How far (m) past the tie the band holds a tail out before it hangs.
const TAIL_HOLD: f64 = 0.04;
/// A ponytail's radius (m) below the band: a head of hair gathered, about
/// as thick as a wrist.
const TAIL_RADIUS: f64 = 0.022;
/// The tail's radius right at the band, over its full radius.
const TAIL_NECK: f64 = 0.45;
/// How far the tail's centerline runs over the hair's length (the longest
/// strands' reach).
const TAIL_REACH: f64 = 1.2;
/// How far (m) gathered hair lies off the scalp on its way to the tie, on
/// average: pulled back sleek, a layer a few millimetres thick (at 6 mm, with
/// the cards' own offsets, it stood a centimetre off: a helmet).
const GATHERED_LIFT: f64 = 0.003;

/// Front hairline height between the eyes (0) and the crown (1).
pub const DEFAULT_FRONT: f64 = 0.62;

impl Style {
    /// A named style: `buzz`, `short`, `medium`, `long`, `curly`, `ponytail`,
    /// `high ponytail`, `bun`, `high bun`, `two buns`.
    pub fn named(name: &str) -> Self {
        let s = |length: f64| Self {
            length,
            curl: 0.0,
            ponytail: false,
            bun: false,
            two: false,
            tie_height: 0.0,
            fringe: 0.0,
            hairline: None,
            volume: None,
            sweep: None,
            hem: None,
            side: None,
            behind_ears: false,
            hairline_curve: Vec::new(),
            envelope: None,
            groom: None,
        };
        match name {
            "buzz" => s(0.0),
            "short" => s(0.06),
            "medium" => Self {
                fringe: 0.05,
                ..s(0.2)
            },
            "long" => s(0.42),
            "curly" => Self {
                curl: 0.7,
                ..s(0.18)
            },
            "ponytail" => Self {
                ponytail: true,
                ..s(0.3)
            },
            "high ponytail" => Self {
                ponytail: true,
                tie_height: 1.0,
                ..s(0.3)
            },
            "bun" => Self {
                bun: true,
                ..s(0.25)
            },
            "high bun" => Self {
                bun: true,
                tie_height: 1.0,
                ..s(0.25)
            },
            "two buns" => Self {
                bun: true,
                two: true,
                ..s(0.25)
            },
            _ => s(0.2),
        }
    }
}

/// Deterministic hash in [0, 1).
pub(crate) fn rnd(i: u64, k: u64) -> f64 {
    let mut h = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ k.wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    h ^= h >> 31;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 29;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

fn normalize(v: V3) -> V3 {
    let l = norm(v);
    if l > 1e-12 {
        scale(v, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

struct Head {
    center: V3,
    /// Ellipsoid radii (x, y, z) of the collision proxy.
    radii: V3,
    neck: V3,
    chest: V3,
}

/// Where hair grows: a hairline height by azimuth around the skull.
pub struct Hairline {
    center: V3,
    eye_z: f64,
    span: f64,
    /// Front height (fraction of `span` above the eyes).
    front: f64,
    /// Measured hairline (signed azimuth / pi, height fraction), ascending:
    /// it wins over the parametric curve where it reaches.
    measured: Vec<[f64; 2]>,
    /// Where the line leaves the ear behind it: the ear's back edge
    /// (azimuth / pi, plus a hairline's softness of arc) and its lowest
    /// point's height.
    ear: Option<(f64, f64)>,
}

/// Azimuth (/ pi) over which a measured hairline hands over to the
/// parametric curve past its ends.
const MEASURED_BLEND: f64 = 0.08;

/// The card texture's root zone (v from the root edge): its strands start
/// anywhere within [`CARD_EMERGE`] and fade in over [`CARD_RISE`] more, so
/// a row of cards shows no hard line where they begin.
pub const CARD_EMERGE: f64 = 0.1;
pub const CARD_RISE: f64 = 0.06;

/// Width (m) of the hairline's density ramp: a real hairline thins out
/// over a centimeter or so (sparser hairs in front), not a line; wider
/// (2.6 cm) read as thinning hair without a shell undercoat.
const HAIRLINE_SOFT: f64 = 0.015;
/// The least vertical slope of the skin the ramp divides by (the crown is
/// level; it lies far inside the hair anyway).
const MIN_SLOPE: f64 = 0.3;

impl Hairline {
    /// Hairline height at `p`'s azimuth (0 front .. pi back): forehead, temples, nape.
    pub fn height(&self, p: V3) -> f64 {
        let ts = (p[0] - self.center[0]).atan2(-(p[1] - self.center[1])) / std::f64::consts::PI;
        let param = self.parametric(ts.abs());
        let m = &self.measured;
        let (Some(first), Some(last)) = (m.first(), m.last()) else {
            return param;
        };
        let at = |f: f64| self.eye_z + f * self.span;
        if ts < first[0] {
            let w = ((first[0] - ts) / MEASURED_BLEND).min(1.0);
            return at(first[1]) + (param - at(first[1])) * w;
        }
        if ts > last[0] {
            let w = ((ts - last[0]) / MEASURED_BLEND).min(1.0);
            return at(last[1]) + (param - at(last[1])) * w;
        }
        let k = m.partition_point(|s| s[0] <= ts).clamp(1, m.len() - 1);
        let (a, b) = (m[k - 1], m[k]);
        let f = if b[0] > a[0] {
            (ts - a[0]) / (b[0] - a[0])
        } else {
            0.0
        };
        at(a[1] + (b[1] - a[1]) * f)
    }

    /// The parametric hairline at azimuth `t` (/ pi, 0 front .. 1 back).
    fn parametric(&self, t: f64) -> f64 {
        let front = self.eye_z + self.front * self.span;
        // The temples follow a lower or higher forehead halfway.
        let side = self.eye_z + (0.06 + 0.5 * (self.front - DEFAULT_FRONT)) * self.span;
        let back = self.eye_z - 0.55 * self.span;
        if t < 0.35 {
            return front + (side - front) * (t / 0.35).powf(1.5);
        }
        // Over the ear the line arches at the side's height; behind it, it
        // comes down the ear's back edge to where the lobe joins the head,
        // then on down to the nape. (Ramped straight from above the ear to
        // the nape, it left the skin behind the ear bare: under gathered
        // hair a band of painted scalp.)
        let Some((ear_t, lobe)) = self.ear.filter(|e| e.0 > 0.35 && e.0 < 0.95) else {
            return if t < 0.6 {
                side
            } else {
                side + (back - side) * ((t - 0.6) / 0.4)
            };
        };
        let lobe = lobe.max(back);
        if t < ear_t {
            side
        } else {
            lobe + (back - lobe) * ((t - ear_t) / (1.0 - ear_t)).min(1.0)
        }
    }

    /// Painted hair coverage at a head skin point `p` (normal `n`): 0
    /// below the hairline, 1 a little above it, soft between. The ramp runs
    /// over distance along the skin, not height: a high hairline sits where
    /// the skull already curves back, and the same height there spans several
    /// times the scalp (a wide sparse wedge over the forehead).
    pub fn coverage(&self, p: V3, n: V3) -> f64 {
        let nz = n[2] / norm(n).max(1e-12);
        let slope = (1.0 - nz * nz).max(0.0).sqrt().max(MIN_SLOPE);
        ((p[2] - self.height(p)) / slope / HAIRLINE_SOFT + 0.5).clamp(0.0, 1.0)
    }
}

/// The head's skin vertices, the skull proxy and the hairline.
struct HeadFrame {
    verts: Vec<usize>,
    /// Rendered triangles made of head vertices only.
    verts_set: std::collections::HashSet<usize>,
    head: Head,
    line: Hairline,
    eye_z: f64,
    crown_z: f64,
    head_b: u32,
    ears: Option<Ears>,
}

/// The ears: head skin standing out past the skull proxy's sides.
struct Ears {
    /// Their back edge (Anny's +Y is backward).
    back_y: f64,
    /// Their back edge's azimuth about the skull (/ pi, 0 front .. 1 back).
    back_t: f64,
    /// Their height range.
    z: (f64, f64),
}

/// How far (m) behind an ear's back edge hair tucked behind it falls.
const EAR_TUCK: f64 = 0.006;

/// The head's skin points and its eye height: what a groom's head is fitted
/// to ([`super::groom::Groom::fit`]).
pub fn head_points(data: &AnnyData, body: &Body) -> Option<(Vec<V3>, f64)> {
    let f = head_frame(data, body, &Style::named("short"))?;
    Some((f.verts.iter().map(|&v| body.vertices[v]).collect(), f.eye_z))
}

fn head_frame(data: &AnnyData, body: &Body, style: &Style) -> Option<HeadFrame> {
    let bone = |n: &str| data.bone_labels.iter().position(|b| b == n).unwrap_or(0);
    let h = |n: &str| body.heads[bone(n)];
    let head_b = bone("Head") as u32;
    let skin_verts: std::collections::HashSet<u32> =
        super::skin_vertices(data).into_iter().collect();
    // Head skin: vertices dominated by the head bone.
    let is_head = |v: usize| {
        data.skin[v]
            .iter()
            .filter(|(b, _)| *b == head_b)
            .map(|(_, w)| *w)
            .sum::<f32>()
            > 0.6
    };
    let verts: Vec<usize> = (0..data.vertex_count())
        .filter(|&v| skin_verts.contains(&(v as u32)) && is_head(v))
        .collect();
    if verts.is_empty() {
        return None;
    }
    let head_set: std::collections::HashSet<usize> = verts.iter().copied().collect();
    let verts_set = (0..data.tris.len())
        .filter(|&i| {
            data.tris[i]
                .iter()
                .all(|&v| head_set.contains(&(v as usize)))
        })
        .collect();
    let pts: Vec<V3> = verts.iter().map(|&v| body.vertices[v]).collect();
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in &pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let eye_z = (h("LeftEye")[2] + h("RightEye")[2]) / 2.0;
    let crown_z = hi[2];
    // Skull proxy: centered above the eyes, sized to the head.
    let center = [
        (lo[0] + hi[0]) / 2.0,
        (lo[1] + hi[1]) / 2.0 + 0.01,
        eye_z + 0.35 * (crown_z - eye_z),
    ];
    // Width from the skull above the ears (the ears would widen the proxy).
    let (mut sx0, mut sx1) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in pts
        .iter()
        .filter(|p| p[2] > eye_z + 0.3 * (crown_z - eye_z))
    {
        sx0 = sx0.min(p[0]);
        sx1 = sx1.max(p[0]);
    }
    let half_w = if sx1 > sx0 {
        (sx1 - sx0) / 2.0
    } else {
        (hi[0] - lo[0]) / 2.0
    };
    let radii = [
        half_w * 0.97,
        (hi[1] - lo[1]) / 2.0 * 0.9,
        (crown_z - center[2]) * 0.98,
    ];
    let span = crown_z - eye_z;
    let ear_pts: Vec<&V3> = pts
        .iter()
        .filter(|p| {
            (p[0] - center[0]).abs() > half_w
                && p[2] < eye_z + 0.3 * span
                && p[2] > eye_z - 0.8 * span
        })
        .collect();
    let ears = (ear_pts.len() >= 8).then(|| Ears {
        back_y: ear_pts
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max),
        back_t: ear_pts
            .iter()
            .map(|p| (p[0] - center[0]).abs().atan2(-(p[1] - center[1])) / std::f64::consts::PI)
            .fold(f64::NEG_INFINITY, f64::max),
        z: (
            ear_pts.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min),
            ear_pts
                .iter()
                .map(|p| p[2])
                .fold(f64::NEG_INFINITY, f64::max),
        ),
    });
    Some(HeadFrame {
        verts,
        verts_set,
        head: Head {
            center,
            radii,
            neck: h("Neck2"),
            chest: h("Chest"),
        },
        line: Hairline {
            center,
            eye_z,
            span: crown_z - eye_z,
            front: style.hairline.unwrap_or(DEFAULT_FRONT).clamp(0.3, 0.9),
            measured: style.hairline_curve.clone(),
            ear: ears.as_ref().map(|e| {
                let reach = HAIRLINE_SOFT / (std::f64::consts::PI * radii[0].max(radii[1]));
                (e.back_t + reach, e.z.0)
            }),
        },
        eye_z,
        crown_z,
        head_b,
        ears,
    })
}

impl HeadFrame {
    /// The comb direction at scalp point `p` (normal `n`): front locks back
    /// over the top (Anny's +Y is backward), the rest parting from the crown,
    /// back and down (short hair around the head). Unit, in the tangent plane.
    fn comb(&self, style: &Style, p: V3, n: V3) -> V3 {
        let (center, radii) = (self.head.center, self.head.radii);
        let rel = sub(p, center);
        let fr = (-rel[1] / radii[1]).max(0.0); // 1 at the forehead
        let rest = if style.length < 0.1 {
            [rel[0] * 2.0, rel[1].max(0.0) * 2.0 + 0.05, -0.4]
        } else {
            [
                0.35 * (rel[0] / radii[0]).clamp(-1.0, 1.0),
                0.15 + 0.35 * (rel[1] / radii[1]).max(0.0),
                -1.0,
            ]
        };
        // The front locks part in the middle and go back, or sweep across.
        // Long loose hair falls from the part to either side, down over the
        // temples (combed back it reads as slicked, the scalp receding).
        let sw = style.sweep.unwrap_or(0.0).clamp(-1.0, 1.0);
        let falls = style.length >= NO_SHELLS && !style.ponytail && !style.bun;
        let (out, back, up) = if falls {
            (1.0, LOOSE_BACK, -0.3)
        } else {
            (0.5, 1.1, 0.15)
        };
        // Short hair has no part: locks near the middle go straight back (a
        // split there leaves a bare strip); long hair parts.
        let split = if falls {
            rel[0].signum()
        } else {
            (rel[0] / (SHORT_SPLIT * radii[0])).clamp(-1.0, 1.0)
        };
        let front = [
            (1.0 - sw.abs()) * split * out + 1.2 * sw,
            back * (1.0 - 0.6 * sw.abs()),
            up,
        ];
        let comb = add(scale(front, fr), scale(rest, 1.0 - fr));
        let along = sub(comb, scale(n, dot(comb, n)));
        if norm(along) > 1e-3 {
            normalize(along)
        } else {
            [0.0, 0.0, -1.0]
        }
    }
}

/// Shells cover every triangle the hairline reaches into at all, so their
/// edge is where the strand texture's alpha fades out (ragged, following
/// the hairline), not the mesh's triangle edges: covering only the
/// well-covered scalp cut the shells off along a staircase of triangles
/// whose alpha was still high there (a zig-zag cap edge, a square notch at
/// the parting).
const SHELL_COVERAGE: f64 = 0.0;
/// Cards root wherever the hairline's coverage reaches this (0..1), ever
/// sparser toward it: the front edge is scattered hairs.
const HAIRLINE_ROOTS: f64 = 0.03;
/// Hair at least this long (m) has no shell undercoat.
const NO_SHELLS: f64 = 0.1;
/// How far back (against sideways 1) loose long front hair falls from its part.
const LOOSE_BACK: f64 = 0.4;
/// Short front hair turns sideways fully this far from the midline (of the
/// skull's half width).
const SHORT_SPLIT: f64 = 0.4;

/// Within this distance (m) of the skin a hair card lies along it.
const ON_SCALP: f64 = 0.02;

/// Up to this curl hair waves flat; toward 1 its waves round into helices.
const WAVE_UNTIL: f64 = 0.35;
/// How far (m) below the skull's widest part a wave takes its full swing.
const WAVE_DROP: f64 = 0.06;

/// How far (m) curled strands keep off the head and shoulders.
const CURL_CLEAR: f64 = 0.003;

/// How far (m) hanging hair stands off the scalp past its roots: photos'
/// hair is 1-1.5 cm wider each side at eye level than hair lying close
/// (0.008 filled a bob out like its photo but flared sleek hair).
const LONG_BODY: f64 = 0.006;

/// What hanging hair stands off at eye level besides its body: the base
/// margin, the skull's snap and the first centimeters' lift (m). A measured
/// side stand-off pays this first; the rest is body.
const SIDE_BASE: f64 = 0.01;
/// The most body a measured stand-off gives (m).
const MAX_BODY: f64 = 0.02;

/// Short hair's length at the sides and back, against the top's.
const SHORT_SIDES: f64 = 0.2;

/// The most volume (m) short hair takes from photos.
const MAX_VOLUME: f64 = 0.05;

/// Hair at least this long (m) is strand cards over a thin shell undercoat;
/// shorter straight hair (a buzz cut) is shells alone.
const CARD_MIN: f64 = 0.02;

/// Shell stack height (m) and count for a style: a buzz cut's whole depth,
/// else a thin undercoat that keeps the scalp dark between the cards (tall
/// stacks show their slices at grazing angles and under ray tracing).
/// A groom's cards: at most this many (the procedural hair's most).
const GROOM_CARDS: usize = 8000;
/// How many cards cover each point of the scalp.
const GROOM_OVERLAP: f64 = 2.0;
/// How far (m) a groom's strands keep off the body.
const GROOM_CLEAR: f64 = 0.002;
/// How far (m) a strand point in view over the photo's bare body steps back
/// per collision (a few rounds carry it off a shoulder's top).
const BARE_STEP: f64 = 0.004;
/// How far (m) behind the body, along the photo camera's ray, a strand
/// point hides: a lock's thickness. (Within a few millimetres, hair lying on
/// a shoulder's top, seen almost edge on from the eyes' height, counted as
/// hidden behind its front and stayed where the photo shows bare shoulder.)
const BARE_HIDDEN: f64 = 0.01;
/// A curl's period along the strand and its radius (m), for `curl` 0..1,
/// along the hair-typing scale: loose waves (2A) a hand's width apart,
/// ringlets (3A-3C) the size of a finger down to a pencil, coils (4A) a
/// few millimeters. The period falls geometrically with the curl (each type
/// about halves it); a wave swings a quarter of its period, a coil is about
/// as wide as its pitch. A fixed 3.6-7 cm period left short coily hair
/// straight: a 12 mm strand never turned.
pub fn curl_size(curl: f64) -> (f64, f64) {
    // Straight's end of the scale: at 0.25 ("wavy") a 6 cm S-wave (a 7 cm
    // start put a 3.4 cm ringlet there).
    const WAVE_PERIOD: f64 = 0.15;
    const COIL_PERIOD: f64 = 0.004;
    let curl = curl.clamp(0.0, 1.0);
    let period = WAVE_PERIOD * (COIL_PERIOD / WAVE_PERIOD).powf(curl);
    (period, period * (0.25 + 0.25 * curl))
}

/// Whether fibers grown on `style`'s strands must coil on their own: only
/// where the strands are too coarse to draw the curl (long tight curls past
/// [`MAX_SEGMENTS`], a groom's fixed spacing). Where the strands draw it,
/// the fibers follow their lock's waves; coiling each again on its own
/// frizzed wavy hair into fluff.
pub fn fibers_coil(style: &Style) -> bool {
    if style.curl <= 0.0 {
        return false;
    }
    let (period, _) = curl_size(style.curl);
    let spacing = if style.groom.is_some() {
        GROOM_SEGMENT
    } else {
        style.length / MAX_SEGMENTS as f64
    };
    spacing * CURL_SEGMENTS > period
}

/// Segments per curl period: a turn drawn as a hexagon or finer.
const CURL_SEGMENTS: f64 = 6.0;
/// The most segments a procedural strand gets (long tight curls).
const MAX_SEGMENTS: usize = 160;

/// A groom strand's segment length (m): short enough for its curls.
const GROOM_SEGMENT: f64 = 0.008;
const GROOM_MAX_POINTS: usize = 96;
/// A groom card's narrowing to its tip (the procedural long hair's).
const GROOM_TAPER: f64 = 0.3;

fn shell_stack(style: &Style) -> (f64, usize) {
    // Under a groom's strands only a coat over the bare scalp: one layer
    // (a stack of combed shells under strands that run their own way showed
    // as a blocky patch wherever the strands thin out).
    if style.groom.is_some() {
        return (0.001, 1);
    }
    if style.length >= CARD_MIN {
        return (0.003, 4);
    }
    let t = (0.2 * style.length + 0.012 * style.curl).clamp(0.0015, 0.014);
    (t, if t < 0.003 { 4 } else { 12 })
}

/// Hair geometry: shells (innermost first) and hanging cards.
pub struct Hair {
    pub shells: Vec<Layer>,
    pub cards: Option<Layer>,
    /// A ponytail's elastic, at the tail's neck (rigid on the head).
    pub band: Option<Layer>,
    /// A ponytail: what swings below the band (see [`super::tail`]).
    pub tail: Option<Tail>,
    /// Loose long hair: where it leaves the skull (Anny z) and the head's
    /// ellipsoid (center, radii; its vertical axis through the center), for
    /// its locks (see [`super::locks`]).
    pub hang: Option<(f64, (V3, V3))>,
}

/// A ponytail below its band, on the rest body (Anny frame).
#[derive(Clone, Debug)]
pub struct Tail {
    /// The tail's centerline from the band to its end.
    pub line: Vec<V3>,
    /// How far (m) the band holds the tail out before it hangs.
    pub hold: f64,
    /// The bundle's radius (m), its cards' width included.
    pub radius: f64,
    /// The head's ellipsoid (center, radii), which the tail swings around.
    pub head: (V3, V3),
}

/// A long strand's card width (m).
const LONG_CARD: f64 = 0.02;
/// A hair elastic: about a centimetre wide, a few millimetres thick.
const BAND_WIDTH: f64 = 0.01;
const BAND_THICK: f64 = 0.003;
/// Where the band sits along the tail (m past its start).
const BAND_AT: f64 = 0.005;

/// A band around the tail at `c`, running along `d`, wrapping a bundle of
/// radius `r`: a flattened ring (oval tube), rigid on bone `head`.
fn tie_band(c: V3, d: V3, r: f64, head: u32) -> Layer {
    const AROUND: usize = 24;
    const TUBE: usize = 8;
    let x = {
        let a = if d[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize(sub(a, scale(d, dot(a, d))))
    };
    let y = cross(d, x);
    // Not "hair" by name: renderers shade those as hair.
    let mut l = empty_layer("ponytail elastic".into());
    let ring = r + 0.5 * BAND_THICK;
    for i in 0..AROUND {
        let a = std::f64::consts::TAU * i as f64 / AROUND as f64;
        let out = add(scale(x, a.cos()), scale(y, a.sin()));
        for j in 0..TUBE {
            let b = std::f64::consts::TAU * j as f64 / TUBE as f64;
            let (cb, sb) = (b.cos(), b.sin());
            let p = add(
                c,
                add(
                    scale(out, ring + 0.5 * BAND_THICK * cb),
                    scale(d, 0.5 * BAND_WIDTH * sb),
                ),
            );
            // The oval's normal: across its flat sides along the tail.
            let n = normalize(add(scale(out, cb / BAND_THICK), scale(d, sb / BAND_WIDTH)));
            l.positions.push(p);
            l.normals.push(n);
            l.uvs
                .push([i as f64 / AROUND as f64, j as f64 / TUBE as f64]);
            l.skin.push(vec![(head, 1.0)]);
        }
    }
    for i in 0..AROUND {
        for j in 0..TUBE {
            let at = |i: usize, j: usize| ((i % AROUND) * TUBE + j % TUBE) as u32;
            let (a, b, c2, e) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            l.tris.push([a, b, c2]);
            l.tris.push([a, c2, e]);
        }
    }
    l
}

pub(crate) fn empty_layer(name: String) -> Layer {
    Layer {
        motion: None,
        name,
        positions: Vec::new(),
        uvs: Vec::new(),
        colors: Vec::new(),
        tris: Vec::new(),
        skin: Vec::new(),
        normals: Vec::new(),
        tangents: Vec::new(),
        anchor: Vec::new(),
        hides: Vec::new(),
        look: super::Look {
            material: Default::default(),
            texture: None,
            normal: None,
            roughness: None,
        },
    }
}

/// The hair shells: the head-sheet skin under the hair, lifted along the
/// normals and leaned along the comb, UVs on the head sheet (the shell
/// texture shares its layout).
fn shells(
    data: &AnnyData,
    body: &Body,
    atlas: &SkinAtlas,
    f: &HeadFrame,
    style: &Style,
) -> Vec<Layer> {
    let normals = vertex_normals(&body.vertices, &data.tris);
    let head: std::collections::HashSet<usize> = f.verts.iter().copied().collect();
    let tris: Vec<usize> = (0..data.tris.len())
        .filter(|&i| {
            data.tri_group[i] == 0
                && atlas.tri_sheet[i] == Sheet::Head
                && data.tris[i].iter().all(|&v| head.contains(&(v as usize)))
                && data.tris[i].iter().any(|&v| {
                    f.line
                        .coverage(body.vertices[v as usize], normals[v as usize])
                        > SHELL_COVERAGE
                })
        })
        .collect();
    let (thick, n) = shell_stack(style);
    let lean = if style.length < 0.1 { 1.2 } else { 0.8 };
    (0..n)
        .map(|k| {
            let h = thick * (k as f64 + 1.0) / n as f64;
            let mut l = empty_layer(format!("hair shell {k}"));
            let mut index = std::collections::HashMap::new();
            for &i in &tris {
                let tri = [0, 1, 2].map(|c| {
                    let (v, u) = (data.tris[i][c], data.uv_tris[i][c]);
                    *index.entry((v, u)).or_insert_with(|| {
                        let (p, nv) = (body.vertices[v as usize], normals[v as usize]);
                        let d = f.comb(style, p, nv);
                        l.positions
                            .push(add(p, add(scale(nv, h), scale(d, h * lean))));
                        l.uvs.push(atlas.uv[u as usize]);
                        l.skin.push(vec![(f.head_b, 1.0)]);
                        l.anchor.push(vec![(v, 1.0)]);
                        (l.positions.len() - 1) as u32
                    })
                });
                l.tris.push(tri);
            }
            l
        })
        .collect()
}

/// The shells' streak noise (cell, span; m): fine strands, and the clumps
/// they gather in (straight hair's).
const SHELL_STRANDS: (f64, f64) = (0.00035, 0.012);
const SHELL_CLUMPS: (f64, f64) = (0.0022, 0.03);

/// Strand-texture texel size against the head sheet's.
pub const SHELL_TEXEL: u32 = 2;
/// The coat's luminance under a groom (a root's: a little under the
/// streaks' mean).
const ROOT_COAT: f64 = 0.8;

/// The shell texture (luminance, alpha) at 1/[`SHELL_TEXEL`] of the head
/// sheet: line-integral streaks of 3D noise along the comb, a fine strand
/// scale over a clump scale, thinning out across the hairline. Alpha is the
/// strand's height in the stack: shell `k` of `n` keeps alpha above `k/n`.
pub fn shell_texture(
    data: &AnnyData,
    body: &Body,
    atlas: &SkinAtlas,
    texels: &[Texel],
    style: &Style,
    seed: u64,
) -> (u32, u32, Vec<[u8; 2]>) {
    let Some(f) = head_frame(data, body, style) else {
        let (hw, hh) = atlas.size(Sheet::Head);
        let (w, h) = (hw.div_ceil(SHELL_TEXEL), hh.div_ceil(SHELL_TEXEL));
        return (w, h, vec![[0u8; 2]; (w * h) as usize]);
    };
    // A hair runs straight for about a quarter of its curl's turn, and
    // curls gather into locks the size of a coil: streaks no longer than
    // that, clumps no larger (12 mm streaks drew coily hair as a combed
    // brush).
    let (fine, clump) = if style.curl > 0.0 {
        let (period, radius) = curl_size(style.curl);
        (
            (SHELL_STRANDS.0, SHELL_STRANDS.1.min(0.25 * period)),
            (SHELL_CLUMPS.0.max(2.0 * radius), SHELL_CLUMPS.1.min(period)),
        )
    } else {
        (SHELL_STRANDS, SHELL_CLUMPS)
    };
    let (w, h, ranks) = strand_ranks(atlas, texels, f.head.center, seed, [fine, clump], |_, t| {
        let cov = f.line.coverage(t.p, t.n);
        (cov > 0.0 && f.verts_set.contains(&(t.tri as usize)))
            .then(|| (cov, f.comb(style, t.p, t.n)))
    });
    let mut out = vec![[0u8; 2]; (w * h) as usize];
    let mut set = vec![false; (w * h) as usize];
    // Under a groom: the roots' smooth color, no streaks of its own.
    let streaks = style.groom.is_none();
    for (o, v, cov) in ranks {
        if !streaks {
            let edge = (cov * cov * (3.0 - 2.0 * cov)).powi(3);
            out[o] = [
                (ROOT_COAT * 255.0) as u8,
                (edge * 255.0).round().max(1.0) as u8,
            ];
            set[o] = true;
            continue;
        }
        // Across the hairline the coat fades in smoothly, strands still
        // varying: thinning to only the longest strands read as dark specks
        // (full-height strands at the edge render as solid dark blobs).
        // Steep in coverage: the stacked shells add up, so a plain fade would
        // still read as a cap's edge.
        let edge = (cov * cov * (3.0 - 2.0 * cov)).powi(3);
        // Toward the hairline only some strands go on (the longest, then
        // more as the coverage grows): the edge breaks up into hairs rather
        // than following one contour.
        let present = v > 1.0 - (cov * 1.4).min(1.0);
        let alpha = if present {
            edge * (0.35 + 0.65 * v)
        } else {
            0.0
        };
        // Low contrast: the undercoat shows between cards, and strong streaks
        // read as wood grain up close.
        let lum = 0.78 + 0.22 * v;
        out[o] = [(lum * 255.0) as u8, (alpha * 255.0).round().max(1.0) as u8];
        set[o] = true;
    }
    bleed(w, h, &mut out, &mut set);
    (w, h, out)
}

/// Strand streaks on the head sheet's shell grid (1/[`SHELL_TEXEL`]):
/// line-integral streaks of 3D noise along each texel's comb, a fine strand
/// scale over a clump scale (`(cell, span)` in meters each), ranked to a
/// uniform 0..1 (the strand's height). `select` gives a texel's (index into
/// `texels`) weight and comb (unit, tangent), or skips it. Returns the grid
/// size and, per selected texel, (grid offset, rank, weight).
pub(crate) fn strand_ranks(
    atlas: &SkinAtlas,
    texels: &[Texel],
    origin: V3,
    seed: u64,
    scales: [(f64, f64); 2],
    select: impl Fn(usize, &Texel) -> Option<(f64, V3)>,
) -> (u32, u32, Vec<(usize, f64, f64)>) {
    let (hw, hh) = atlas.size(Sheet::Head);
    let (w, h) = (hw.div_ceil(SHELL_TEXEL), hh.div_ceil(SHELL_TEXEL));
    // Trilinear value noise on a grid of `cell` meters.
    let noise = |q: V3, cell: f64, salt: u64| -> f64 {
        let g = q.map(|x| x / cell);
        let b = g.map(f64::floor);
        let t = [0, 1, 2].map(|k| {
            let x = g[k] - b[k];
            x * x * (3.0 - 2.0 * x)
        });
        let mut acc = 0.0;
        for c in 0..8u64 {
            let o = [c & 1, (c >> 1) & 1, (c >> 2) & 1];
            let id = (0..3).fold(seed ^ salt, |a, k| {
                a.wrapping_mul(0x100_0000_01b3)
                    ^ ((b[k] as i64 + o[k] as i64) as u64).wrapping_mul(0x9e37_79b9)
            });
            let wgt: f64 = (0..3)
                .map(|k| if o[k] == 1 { t[k] } else { 1.0 - t[k] })
                .product();
            acc += wgt * rnd(id, 11);
        }
        acc
    };
    // Streak contrast: averaging `STEPS` samples narrows the spread.
    const STEPS: usize = 24;
    let mut raw: Vec<(usize, f64, f64)> = Vec::new();
    for (i, t) in texels
        .iter()
        .enumerate()
        .filter(|(_, t)| t.sheet == Sheet::Head && t.x % SHELL_TEXEL == 0 && t.y % SHELL_TEXEL == 0)
    {
        let Some((cov, d)) = select(i, t) else {
            continue;
        };
        let rel = sub(t.p, origin);
        let lic = |cell: f64, span: f64, salt: u64| -> f64 {
            let mut a = 0.0;
            for s in 0..STEPS {
                let u = (s as f64 / (STEPS - 1) as f64 - 0.5) * span;
                a += noise(add(rel, scale(d, u)), cell, salt);
            }
            let m = a / STEPS as f64;
            (0.5 + (m - 0.5) * 3.2).clamp(0.0, 1.0)
        };
        let fine = lic(scales[0].0, scales[0].1, 1);
        let clump = lic(scales[1].0, scales[1].1, 2);
        raw.push((
            (t.y / SHELL_TEXEL * w + t.x / SHELL_TEXEL) as usize,
            0.6 * fine + 0.4 * clump,
            cov,
        ));
    }
    // Equalize the strand heights (rank -> uniform), so shell `k` of `n`
    // keeps the longest `1 - k/n` of the strands.
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_by(|&a, &b| raw[a].1.total_cmp(&raw[b].1));
    let n = raw.len().max(1) as f64;
    let mut ranks = vec![(0, 0.0, 0.0); raw.len()];
    for (rank, &i) in order.iter().enumerate() {
        let (o, _, cov) = raw[i];
        ranks[i] = (o, (rank as f64 + 0.5) / n, cov);
    }
    (w, h, ranks)
}

/// Bleed a few texels so filtering at island edges keeps the strands.
pub(crate) fn bleed(w: u32, h: u32, out: &mut [[u8; 2]], set: &mut [bool]) {
    for _ in 0..4 {
        let mut next = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) as usize;
                if set[o] {
                    continue;
                }
                let n = [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)]
                    .iter()
                    .map(|(dx, dy)| (x as i32 + dx, y as i32 + dy))
                    .filter(|(a, b)| *a >= 0 && *b >= 0 && *a < w as i32 && *b < h as i32)
                    .map(|(a, b)| (b as u32 * w + a as u32) as usize)
                    .find(|&q| set[q]);
                if let Some(q) = n {
                    next.push((o, out[q]));
                }
            }
        }
        for (o, v) in next {
            out[o] = v;
            set[o] = true;
        }
    }
}

/// The hairline of `body` (for painting the hair edge into the skin).
pub fn hairline(data: &AnnyData, body: &Body, style: &Style) -> Option<Hairline> {
    head_frame(data, body, style).map(|f| f.line)
}

/// A front edge measured lower than this (fraction eyes -> crown) is a
/// fringe's, hanging over the forehead, not the hairline (measured scalp
/// hairlines sit around 0.5-0.65).
pub const FRINGE_EDGE: f64 = 0.4;
/// A fringe card's length over the height it drops (it arcs forward over
/// the forehead).
const FRINGE_ARC: f64 = 1.35;
/// How much wider a fully curled card is (a lock of curls, not a strand).
const CURL_CLUMP: f64 = 1.2;
/// And past the edge by its card's thinning tip, so the mass ends there.
const FRINGE_TIP: f64 = 0.015;

/// The photos' front hair edge at height `z` (on `body`): a hairline (a
/// [`Style::hairline`] fraction), or, when it is a fringe's edge, the usual
/// hairline and the fringe's length (m) down to that edge.
pub enum FrontEdge {
    Hairline(f64),
    Fringe(f64),
}

/// Hairline points on `body` (measured from photos) as [`Style::hairline_curve`]
/// samples, ascending by azimuth.
pub fn hairline_samples(data: &AnnyData, body: &Body, points: &[V3]) -> Vec<[f64; 2]> {
    let Some(f) = head_frame(data, body, &Style::named("short")) else {
        return Vec::new();
    };
    let (c, l) = (f.head.center, &f.line);
    let mut v: Vec<[f64; 2]> = points
        .iter()
        .map(|p| {
            [
                (p[0] - c[0]).atan2(-(p[1] - c[1])) / std::f64::consts::PI,
                (p[2] - l.eye_z) / l.span,
            ]
        })
        .collect();
    // The front only (a column past the face's edge can land on the back of
    // the head), and no lone spikes: a sample off both neighbours' mean by
    // more than [`CURVE_SPIKE`] is a parse or fit slip.
    v.retain(|s| s[0].abs() <= CURVE_REACH);
    v.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let keep: Vec<bool> = (0..v.len())
        .map(|i| {
            let (Some(a), Some(b)) = (i.checked_sub(1).map(|j| v[j]), v.get(i + 1)) else {
                return true;
            };
            (v[i][1] - (a[1] + b[1]) / 2.0).abs() <= CURVE_SPIKE
        })
        .collect();
    v.into_iter()
        .zip(keep)
        .filter_map(|(s, k)| k.then_some(s))
        .collect()
}

/// Hairline samples only this far round from the front (azimuth / pi).
const CURVE_REACH: f64 = 0.45;
/// A hairline sample this far (span fraction) off its neighbours is dropped.
const CURVE_SPIKE: f64 = 0.08;

pub fn front_edge(data: &AnnyData, body: &Body, z: f64) -> Option<FrontEdge> {
    let f = head_frame(data, body, &Style::named("short"))?;
    let frac = (z - f.line.eye_z) / f.line.span;
    Some(if frac < FRINGE_EDGE {
        FrontEdge::Fringe((DEFAULT_FRONT - frac) * f.line.span)
    } else {
        FrontEdge::Hairline(frac)
    })
}

/// Build hair on `body`: shells over the scalp, and strand cards where the
/// style hangs longer than the shells reach.
pub fn build(
    data: &AnnyData,
    body: &Body,
    atlas: &SkinAtlas,
    style: &Style,
    seed: u64,
) -> Option<Hair> {
    let bone = |n: &str| data.bone_labels.iter().position(|b| b == n).unwrap_or(0);
    let frame = head_frame(data, body, style)?;
    // Hair long enough to lie over the head covers the scalp with its
    // cards; a shell undercoat under them shows as scaly bands (seen on long
    // hair from the front). Short cuts keep it: their cards stand apart.
    // A groom's cards leave the scalp between them (at a parting, where
    // strands lifted off it): it keeps the thin undercoat at any length.
    let shells = if style.length >= NO_SHELLS && style.groom.is_none() {
        Vec::new()
    } else {
        shells(data, body, atlas, &frame, style)
    };
    // Curls are shape, not a pattern on a coat: short curly hair grows
    // strands too (its coils drawn by the fibers grown on them).
    if style.length < CARD_MIN && style.groom.is_none() && style.curl == 0.0 {
        return Some(Hair {
            shells,
            cards: None,
            band: None,
            tail: None,
            hang: None,
        });
    }
    let (head, line, head_verts) = (&frame.head, &frame.line, &frame.verts);
    let (eye_z, crown_z, head_b) = (frame.eye_z, frame.crown_z, frame.head_b);
    let (center, radii) = (head.center, head.radii);
    // Envelopes measured before inner cells were dropped heal here.
    let envelope = style.envelope.clone().map(|mut e| {
        e.drop_inside(body.vertices.iter().copied());
        e
    });
    let envelope = envelope.as_ref();
    let span = crown_z - eye_z;
    let normals = vertex_normals(&body.vertices, &data.tris);
    // Roots: the scalp, and into the soft hairline, where the cards come
    // thinner and shorter (the fine hair at a real hairline). Wherever the
    // hairline covers skin near the skull, not only the head bone's own
    // skin: the low occiput and nape blend into the neck's, and rooting on
    // the head's alone left their painted scalp bare (a grey band behind
    // the ears under gathered hair).
    let near_skull = 2.0 * radii.iter().copied().fold(0.0, f64::max);
    let scalp: std::collections::HashSet<usize> = super::skin_vertices(data)
        .into_iter()
        .map(|v| v as usize)
        .filter(|&v| {
            let p = body.vertices[v];
            norm(sub(p, center)) < near_skull && line.coverage(p, normals[v]) >= HAIRLINE_ROOTS
        })
        .collect();
    // Scalp triangles of the rendered skin.
    let scalp_tris: Vec<[u32; 3]> = data
        .tris
        .iter()
        .zip(&data.tri_group)
        .filter(|(t, g)| **g == 0 && t.iter().all(|&v| scalp.contains(&(v as usize))))
        .map(|(t, _)| *t)
        .collect();
    if scalp_tris.is_empty() {
        return Some(Hair {
            shells,
            cards: None,
            band: None,
            tail: None,
            hang: None,
        });
    }
    // The real surface strands rest on: head, ears, neck and shoulders.
    let floor_z = head.chest[2] - 0.15;
    let surface_tris: Vec<[u32; 3]> = data
        .tris
        .iter()
        .zip(&data.tri_group)
        .filter(|(t, g)| **g == 0 && t.iter().all(|&v| body.vertices[v as usize][2] > floor_z))
        .map(|(t, _)| *t)
        .collect();
    let bvh = TriBvh::new(&body.vertices, &surface_tris);
    // Nearest surface point and its normal.
    let surface = |q: V3| -> (V3, V3) {
        let hit = bvh.nearest(q);
        let t = surface_tris[hit.tri as usize];
        let (mut p, mut n) = ([0.0; 3], [0.0; 3]);
        for k in 0..3 {
            p = add(p, scale(body.vertices[t[k] as usize], hit.bary[k]));
            n = add(n, scale(normals[t[k] as usize], hit.bary[k]));
        }
        (p, normalize(n))
    };
    // Keep `q` at least `margin` outside the surface; `snap` puts it exactly there.
    let rest_on = |q: V3, margin: f64, snap: bool| -> V3 {
        let (p, n) = surface(q);
        if snap || dot(sub(q, p), n) < margin {
            add(p, scale(n, margin))
        } else {
            q
        }
    };
    // Hanging hair against the body keeps its place across it: pushed out
    // front/back and up only. Along the normal, the hollows above the
    // collarbones steered every lock falling there into one spot (a knot of
    // a hundred tips).
    // Nothing but a fringe hangs in front of the face; beside it, locks may
    // fall forward over the shoulders and frame it. Holds for every point of
    // a strand, its curls' too (they swung out over the face).
    let off_face = |mut q: V3| -> V3 {
        let face_plane = center[1] - 0.35 * radii[1];
        let beside = (q[0] - center[0]).abs() > 0.75 * radii[0];
        if !beside && q[1] < face_plane && q[2] < eye_z + 0.55 * span {
            q[1] = face_plane;
        }
        q
    };
    let hang_on = |q: V3, margin: f64| -> V3 {
        let (p, n) = surface(q);
        let short_by = margin - dot(sub(q, p), n);
        if short_by <= 0.0 {
            return q;
        }
        let across = [0.0, n[1], n[2]];
        let lift = dot(across, n);
        if lift < HANG_MIN_LIFT {
            return add(p, scale(n, margin));
        }
        add(q, scale(across, short_by / lift))
    };
    // Never past what the photos saw of the hair: a point's standoff off the
    // body is compressed into the room the envelope leaves along the normal,
    // `room (1 - e^(-d / room))`: nearly unchanged well inside, never past the
    // edge, and in order, so the layers stay layers (a clamp laid every
    // overshooting strand on one surface, the cards coincident and
    // self-shadowing into a dark sheet).
    let in_envelope = |q: V3| -> V3 {
        let Some(env) = envelope else { return q };
        let (s, n) = surface(q);
        let Some(room) = env.room(s, n).map(|r| r.max(CURL_CLEAR)) else {
            return q;
        };
        let d = dot(sub(q, s), n);
        if d <= 0.0 {
            return q;
        }
        add(q, scale(n, room * (1.0 - (-d / room).exp()) - d))
    };

    // Roots: area-weighted over the scalp, ~1 card per 0.8 cm^2 (short hair
    // denser: its cards are small and lie flat).
    let area = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|v| body.vertices[v as usize]);
        norm(cross(sub(b, a), sub(c, a))) / 2.0
    };
    let total: f64 = scalp_tris.iter().map(area).sum();
    // Hanging hair needs more and wider cards to read as a mass.
    let long = style.length > 0.15;
    // Where hanging hair leaves the skull (its widest part): below, it falls
    // free.
    let hangs_from = center[2] - 0.15 * radii[2];
    let short = style.length < 0.1;
    let density = if long {
        0.2e-4
    } else if short {
        0.3e-4
    } else {
        0.8e-4
    };
    let n_roots = ((total / density) as usize).clamp(300, if short { 7000 } else { 8000 });
    let mut cdf = Vec::with_capacity(scalp_tris.len());
    let mut acc = 0.0;
    for t in &scalp_tris {
        acc += area(t) / total;
        cdf.push(acc);
    }
    // Straight hair's segments; curls need more (see `CURL_SEGMENTS`).
    let segs = if short { 6 } else { 12 };
    let (period, amplitude) = curl_size(style.curl);
    let (neck_b, chest_b) = (bone("Neck2") as u32, bone("Chest") as u32);
    // The tie on the back of the skull, from just under its middle (low) up
    // to the back of the crown (high).
    let tie = {
        let a = TIE_LOW + (TIE_HIGH - TIE_LOW) * style.tie_height.clamp(0.0, 1.0);
        add(
            center,
            [0.0, radii[1] * 0.95 * a.cos(), radii[2] * 0.95 * a.sin()],
        )
    };
    // Two buns: one each side, halfway from the crown down to the ear, a
    // little behind the top (where space buns and puffs sit).
    let side_ties: Vec<V3> = [-1.0f64, 1.0]
        .iter()
        .map(|&sx| {
            let d = normalize([sx * TWO_SIDE.sin(), TWO_BACK, TWO_SIDE.cos()]);
            add(
                center,
                [
                    radii[0] * 0.95 * d[0],
                    radii[1] * 0.95 * d[1],
                    radii[2] * 0.95 * d[2],
                ],
            )
        })
        .collect();
    // A bun over `tie`: its center, axis (out from the head) and radius;
    // two share the hair, each half the bulk.
    let bun_at = |tie: V3| -> (V3, V3, f64) {
        if style.two {
            let rad = BUN_RADIUS * 0.5f64.cbrt();
            let axis = normalize(sub(tie, center));
            (add(tie, scale(axis, 0.6 * rad)), axis, rad)
        } else {
            let c = add(tie, [0.0, 0.025, 0.01]);
            (c, normalize(sub(c, center)), BUN_RADIUS)
        }
    };
    // The tie a strand from `root` gathers to.
    let tie_of = |root: V3| -> V3 {
        if style.two && style.bun {
            side_ties[usize::from(root[0] > center[0])]
        } else {
            tie
        }
    };
    // A ponytail's centerline: out of the tie, held out by the band, then
    // hanging under its weight, its bulk kept off the head and the back.
    // Every tied strand runs along it at its own place in the bundle.
    let tail_line: Vec<V3> = if style.ponytail {
        // From the band's outside, the bundle's radius off the scalp.
        let mut line = vec![rest_on(tie, TAIL_RADIUS + TAIL_CLEAR, true)];
        let mut d = normalize([0.0, 1.0, TAIL_RISE * style.tie_height]);
        let mut s = 0.0;
        while s < style.length * TAIL_REACH + GATHERED_STEP {
            let g = TAIL_FALL * (s / TAIL_HOLD).min(1.0).powi(2);
            d = normalize(add(d, [0.0, 0.0, -g]));
            let p = line[line.len() - 1];
            let q = hang_on(add(p, scale(d, GATHERED_STEP)), TAIL_RADIUS + TAIL_CLEAR);
            if norm(sub(q, p)) > 1e-6 {
                d = normalize(sub(q, p));
            }
            s += norm(sub(q, p)).max(1e-3);
            line.push(q);
        }
        line
    } else {
        Vec::new()
    };
    // The centerline's point and direction `t` (m) along it.
    let along_tail = |t: f64| -> (V3, V3) {
        let mut left = t;
        let mut last = (tie, [0.0, 0.0, -1.0]);
        for w in tail_line.windows(2) {
            let l = norm(sub(w[1], w[0]));
            let d = normalize(sub(w[1], w[0]));
            if left <= l {
                return (add(w[0], scale(d, left)), d);
            }
            left -= l;
            last = (w[1], d);
        }
        // Past the line's end: on along its last direction.
        (add(last.0, scale(last.1, left)), last.1)
    };
    // Hanging hair's body: as the photos show it, else the usual.
    let hang_body = style
        .side
        .map_or(LONG_BODY, |s| (s - SIDE_BASE).clamp(0.0, MAX_BODY));
    // A strand's card: a ribbon along `strand`, oriented by `centerline`
    // (the strand before its curls), `width` wide at the root and
    // narrowing by `taper` to the tip, on column `band` of the strand
    // texture, its shading normal turned `tilt` about the strand.
    let emit = |cards: &mut Layer,
                strand: &[V3],
                centerline: &[V3],
                width: f64,
                taper: f64,
                band: usize,
                tilt: f64| {
        let base = cards.positions.len() as u32;
        let n = strand.len();
        let mut prev_side: Option<V3> = None;
        // Along the card, v: the texture's root zone over at most a
        // hairline's softness of strand, the rest of it over the rest. Spread
        // over a fixed share of the card, a long card (gathered hair from the
        // nape to the tie and down the tail) faded in over its first 5 cm:
        // the nape's hair all but transparent over its painted scalp.
        let arc: Vec<f64> = std::iter::once(0.0)
            .chain(strand.windows(2).scan(0.0, |s, w| {
                *s += norm(sub(w[1], w[0]));
                Some(*s)
            }))
            .collect();
        let length = arc[n - 1].max(1e-9);
        let root_v = CARD_EMERGE + CARD_RISE;
        let root_len = HAIRLINE_SOFT.min(root_v * length);
        let v_at = |s: f64| {
            if s < root_len {
                root_v * s / root_len.max(1e-9)
            } else {
                root_v + (1.0 - root_v) * (s - root_len) / (length - root_len).max(1e-9)
            }
        };
        for (k, &q) in strand.iter().enumerate() {
            // Oriented by the centerline: a curled strand's own tangent turns
            // with every curl and would twist the ribbon edge-on.
            let c = centerline;
            let tangent = normalize(sub(c[(k + 1).min(n - 1)], c[k.saturating_sub(1)]));
            // Out of the head, square to the strand (a card faces across its
            // strand). Hair hanging below the head runs along the ray from
            // its center: there, out from the head's vertical axis.
            let square = |v: V3| sub(v, scale(tangent, dot(v, tangent)));
            let ray = sub(c[k], center);
            let mut out = square(normalize(ray));
            if norm(out) < SQUARE_MIN {
                out = square(normalize([ray[0], ray[1], 0.0]));
            }
            // Lying on the head, a card faces out of the skin itself: the
            // skull is no sphere, and a card square to the ray from its
            // center cut into the flatter temples and nape (dark shards
            // where its edge dipped under the skin).
            let (on, skin_n) = surface(q);
            let near = (1.0 - norm(sub(q, on)) / ON_SCALP).clamp(0.0, 1.0);
            let along_skin = square(skin_n);
            if near > 0.0 && norm(along_skin) > SQUARE_MIN {
                out = add(
                    scale(normalize(out), 1.0 - near),
                    scale(normalize(along_skin), near),
                );
            }
            let out = normalize(out);
            // The ribbon's width keeps its sense along the strand (its u edge
            // stays on one side; a flip would twist the card through itself).
            let mut side = normalize(cross(tangent, out));
            if prev_side.is_some_and(|p| dot(p, side) < 0.0) {
                side = scale(side, -1.0);
            }
            prev_side = Some(side);
            // The lock's own shading normal: the mass's, turned about the strand.
            let lit = normalize(add(scale(out, tilt.cos()), scale(side, tilt.sin())));
            let f = k as f64 / (n - 1).max(1) as f64;
            let half = width * (1.0 - taper * f) / 2.0;
            for (sgn, u) in [(-1.0, 0.0), (1.0, 1.0)] {
                cards.positions.push(add(q, scale(side, sgn * half)));
                // Shade as the hair mass (out of the head), not the card.
                cards.normals.push(lit);
                // Across the strand, as the card's u runs: an importer that
                // derives tangents from the UVs gets the same direction.
                cards.tangents.push(side);
                let col = band as f64 / 8.0;
                // Layer UVs are v-up (flipped on export); the strand
                // texture has its roots at the image's top row.
                cards.uvs.push([col + u / 8.0, 1.0 - v_at(arc[k])]);
                let depth =
                    ((crown_z - q[2]) / (crown_z - head.chest[2]).max(1e-3)).clamp(0.0, 1.0) as f32;
                cards.skin.push(if q[2] > head.neck[2] + 0.02 {
                    vec![(head_b, 1.0)]
                } else {
                    let a = (depth * 1.4).min(1.0);
                    vec![
                        (head_b, 1.0 - 0.7 * a),
                        (neck_b, 0.4 * a),
                        (chest_b, 0.3 * a),
                    ]
                });
            }
        }
        // Wind every quad to face out of the head like its shading normal:
        // renderers flip the normal of a back face, which shades a card the
        // wrong way round as if lit from inside the head. Per quad: a card
        // that turns along its strand faces out all the way.
        let at = |i: u32| cards.positions[i as usize];
        for k in 0..n as u32 - 1 {
            let (a, b, c, d) = (
                base + 2 * k,
                base + 2 * k + 1,
                base + 2 * k + 2,
                base + 2 * k + 3,
            );
            let geo = cross(sub(at(b), at(a)), sub(at(d), at(a)));
            let lit = add(cards.normals[a as usize], cards.normals[d as usize]);
            if dot(geo, lit) < 0.0 {
                cards.tris.push([a, d, b]);
                cards.tris.push([a, c, d]);
            } else {
                cards.tris.push([a, b, d]);
                cards.tris.push([a, d, c]);
            }
        }
    };
    let mut cards = empty_layer("hair".into());
    if let Some(g) = style.groom.as_deref() {
        // A strand model's groom: its head fitted onto this one above the
        // eyes, each strand then moved so its root sits on this scalp, and
        // kept out of the body. One card per strand, taken evenly through
        // the groom up to the procedural hair's count, as wide as the cards'
        // roots lie apart times the overlap (a sparse groom, a few short
        // strands, stays sparse).
        let target: Vec<V3> = head_verts.iter().map(|&v| body.vertices[v]).collect();
        let sim = g.fit(&target, eye_z);
        let n = g.strands.len().min(GROOM_CARDS);
        // The root moves onto this scalp; the rest of the strand less the
        // farther along it lies, the tip not at all: the groom's outline was
        // fitted to the photo, the template's skull was not this one (moved
        // whole, every strand dropped with a lower crown: sP's hair top
        // 11% under the photo's).
        let mut shifts = 0.0;
        let placed: Vec<Vec<V3>> = (0..n)
            .map(|k| {
                let src = &g.strands[k * g.strands.len() / n];
                let moved: Vec<V3> = src.iter().map(|&p| sim.apply(p)).collect();
                let shift = sub(surface(moved[0]).0, moved[0]);
                shifts += shift[2];
                let along: Vec<f64> = std::iter::once(0.0)
                    .chain(moved.windows(2).scan(0.0, |s, w| {
                        *s += norm(sub(w[1], w[0]));
                        Some(*s)
                    }))
                    .collect();
                let length = along.last().copied().unwrap_or(0.0).max(1e-9);
                moved
                    .iter()
                    .zip(&along)
                    .map(|(&q, &a)| {
                        rest_on(add(q, scale(shift, 1.0 - a / length)), GROOM_CLEAR, false)
                    })
                    .collect()
            })
            .collect();
        tracing::info!(target: thinfer_core::trace::DIAG, up_mm = format!("{:.1}", shifts / n.max(1) as f64 * 1e3), "groom roots moved onto the scalp (mean)");
        let roots: Vec<V3> = placed.iter().map(|l| l[0]).collect();
        let spacing = super::groom::median_spacing(&roots);
        // Settled as real hair hangs: from the follicle, by its weight, on
        // the whole body standing at ease (arms down beside the torso: long
        // hair ended inside the torso and out at the armpits against the
        // head-and-shoulders surface), strands keeping their spacing (the
        // hair's volume).
        let skin_tris: Vec<[u32; 3]> = data
            .tris
            .iter()
            .zip(&data.tri_group)
            .filter(|(_, g)| **g == 0)
            .map(|(t, _)| *t)
            .collect();
        let at_ease = crate::anny::model::arms_down(data, body);
        let ease_normals = vertex_normals(&at_ease, &data.tris);
        let skin = TriBvh::new(&at_ease, &skin_tris);
        // Below the face, where the photo saw the body or the background with
        // no hair in front, none lies in view: hair from behind the head
        // that landed on the shoulders spread over them in a fan where the
        // photo shows bare shoulders (seen from the eyes' height, hair on a
        // shoulder's top stands against the background above it). Such a
        // point, `above` the body, steps back until the body hides it; over
        // the background only while it rests on the body (hanging free
        // beside it, stepping back never hides it).
        let eye = g.photo.as_ref().map(|p| sim.apply(p.eye));
        let clear_in_view = |q: V3, above: f64| -> bool {
            let (Some(photo), Some(eye)) = (&g.photo, eye) else {
                return false;
            };
            if q[2] > head.neck[2] {
                return false;
            }
            let clear = match photo.at(sim.invert(q)) {
                PhotoPx::Body => true,
                PhotoPx::Empty => above < BARE_HIDDEN,
                PhotoPx::Hair | PhotoPx::Unknown => false,
            };
            let to = sub(q, eye);
            let dist = norm(to);
            clear
                && skin
                    .ray(eye, scale(to, 1.0 / dist), dist - BARE_HIDDEN)
                    .is_none()
        };
        // Where the photo saw the hair (a fringe over the forehead).
        let seen = |q: V3| g.photo.as_ref().is_some_and(|p| p.seen(sim.invert(q)));
        // Out of the body, and off the face unless the photo saw the hair
        // there; resting on it within twice the clearance (or held off the
        // face).
        let collide = |q: V3| -> (V3, Option<V3>) {
            let hit = skin.nearest(q);
            let t = skin_tris[hit.tri as usize];
            let (mut p, mut nrm) = ([0.0; 3], [0.0; 3]);
            for k in 0..3 {
                p = add(p, scale(at_ease[t[k] as usize], hit.bary[k]));
                nrm = add(nrm, scale(ease_normals[t[k] as usize], hit.bary[k]));
            }
            let nrm = normalize(nrm);
            let above = dot(sub(q, p), nrm);
            let q = if above < GROOM_CLEAR {
                add(p, scale(nrm, GROOM_CLEAR))
            } else {
                q
            };
            let out = if seen(q) { q } else { off_face(q) };
            // Tucked behind the ears (as grown): the drape must not carry
            // the hair forward over them again; it rests on a plane at the
            // ear's back edge.
            if let Some(e) = frame.ears.as_ref().filter(|_| style.behind_ears)
                && !style.ponytail
                && !style.bun
                && (out[0] - center[0]).abs() > 0.8 * radii[0]
                && out[2] > e.z.0 - EAR_TUCK
                && out[2] < e.z.1 + EAR_TUCK
                && out[1] < e.back_y + EAR_TUCK
            {
                return ([out[0], e.back_y + EAR_TUCK, out[2]], Some([0.0, 1.0, 0.0]));
            }
            if clear_in_view(out, above.max(GROOM_CLEAR)) {
                return (add(out, [0.0, BARE_STEP, 0.0]), None);
            }
            // Held off the face: against an upright plane facing front.
            let support = if out != q {
                Some([0.0, -1.0, 0.0])
            } else {
                (above < 2.0 * GROOM_CLEAR).then_some(nrm)
            };
            (out, support)
        };
        let settled = super::drape::settle(
            &placed,
            style.curl,
            super::drape::guide_spacing(placed.len()),
            &seen,
            &collide,
        );
        let top = |ls: &[Vec<V3>]| {
            ls.iter()
                .flatten()
                .map(|p| p[2])
                .fold(f64::NEG_INFINITY, f64::max)
                - eye_z
        };
        if style.behind_ears {
            // Hair points in front of an ear's back edge beside it (what
            // covers the ears), grown and draped.
            let over = |ls: &[Vec<V3>]| -> usize {
                frame.ears.as_ref().map_or(0, |e| {
                    ls.iter()
                        .flatten()
                        .filter(|q| {
                            (q[0] - center[0]).abs() > 0.8 * radii[0]
                                && q[2] > e.z.0
                                && q[2] < e.z.1
                                && q[1] < e.back_y
                        })
                        .count()
                })
            };
            tracing::info!(
                target: thinfer_core::trace::DIAG,
                ears = frame.ears.is_some(),
                placed = over(&placed),
                settled = over(&settled),
                "hair over the ears (tucked behind them)"
            );
        }
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            placed_mm = format!("{:.1}", top(&placed) * 1e3),
            settled_mm = format!("{:.1}", top(&settled) * 1e3),
            "hair groom top above the eyes"
        );
        // Above the neck, hair in view where the photo saw bare skin is not
        // there: the strand ends before it (a pixie's sides hung to the jaw
        // like a bob, its fringe low over the forehead: the groom's length is
        // one floor for the whole head). Hair hidden from the camera behind
        // the head says nothing; below the neck, hair goes behind the
        // shoulders instead ([`clear_in_view`]).
        let over_bare = |q: V3| -> bool {
            let (Some(photo), Some(eye)) = (&g.photo, eye) else {
                return false;
            };
            if q[2] < head.neck[2] || photo.at(sim.invert(q)) != PhotoPx::Body {
                return false;
            }
            let to = sub(q, eye);
            let dist = norm(to);
            skin.ray(eye, scale(to, 1.0 / dist), dist - BARE_HIDDEN)
                .is_none()
        };
        let before: usize = settled.iter().map(Vec::len).sum();
        // Diagnosis: the cut strands, those the photo sees as hair again past
        // the cut (long hair passing an ear), and the cuts above the eyes
        // (a fringe ending on the hairline), with the points each loses.
        let (mut cut, mut seen_again, mut above_eyes) = (0usize, 0usize, 0usize);
        let (mut lost_seen_again, mut lost_above) = (0usize, 0usize);
        let settled: Vec<Vec<V3>> = settled
            .into_iter()
            .map(|mut line| {
                if let Some(k) = (1..line.len()).find(|&k| over_bare(line[k])) {
                    let keep = k.max(2);
                    let lost = line.len().saturating_sub(keep);
                    cut += 1;
                    if line[k..].iter().any(|&q| seen(q)) {
                        seen_again += 1;
                        lost_seen_again += lost;
                    }
                    if line[k][2] > eye_z {
                        above_eyes += 1;
                        lost_above += lost;
                    }
                    line.truncate(keep);
                }
                line
            })
            .collect();
        let after: usize = settled.iter().map(Vec::len).sum();
        let share = |n: usize| format!("{:.3}", n as f64 / before.max(1) as f64);
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            kept = share(after),
            strands = settled.len(),
            cut,
            seen_again,
            lost_seen_again = share(lost_seen_again),
            above_eyes,
            lost_above_eyes = share(lost_above),
            "hair cut where the photo saw bare skin"
        );
        let lines: Vec<Vec<V3>> = settled
            .iter()
            .map(|line| {
                let length: f64 = line.windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
                let points = ((length / GROOM_SEGMENT) as usize).clamp(2, GROOM_MAX_POINTS);
                super::groom::resample(line, points)
            })
            .collect();
        let width = GROOM_OVERLAP * spacing;
        for (k, line) in lines.iter().enumerate() {
            let tilt = LOCK_TILT * (2.0 * rnd(seed ^ k as u64, 12) - 1.0);
            emit(&mut cards, line, line, width, GROOM_TAPER, 1 + k % 7, tilt);
        }
        return Some(Hair {
            shells,
            cards: Some(cards),
            band: None,
            tail: None,
            hang: None,
        });
    }
    for i in 0..n_roots {
        let r = rnd(seed ^ i as u64, 1);
        let ti = cdf.partition_point(|&c| c < r).min(scalp_tris.len() - 1);
        let t = scalp_tris[ti];
        let (mut a, mut b) = (rnd(seed ^ i as u64, 2), rnd(seed ^ i as u64, 3));
        if a + b > 1.0 {
            (a, b) = (1.0 - a, 1.0 - b);
        }
        let w = [1.0 - a - b, a, b];
        let mut root = [0.0; 3];
        let mut nrm = [0.0; 3];
        for k in 0..3 {
            root = add(root, scale(body.vertices[t[k] as usize], w[k]));
            nrm = add(nrm, scale(normals[t[k] as usize], w[k]));
        }
        let nrm = normalize(nrm);
        let edge = line.coverage(root, nrm).clamp(0.0, 1.0);
        // Fewer roots toward the hairline's edge.
        if rnd(seed ^ i as u64, 9) > edge {
            continue;
        }
        // Hanging hair falls in locks: strands rooted in one cell of the
        // scalp mostly share their lock's draws (scatter, length, curl,
        // shading, where they end), each a little its own. Drawn per strand,
        // thousands of ribbons ran independently (no locks, a flat sheet).
        let cell = root.map(|x| (x / LOCK_CELL).floor() as i64);
        let lock_id = seed
            ^ (cell[0].wrapping_mul(73_856_093)
                ^ cell[1].wrapping_mul(19_349_663)
                ^ cell[2].wrapping_mul(83_492_791)) as u64;
        let draw = |k: u64| {
            let own = rnd(seed ^ i as u64, k);
            if short {
                own
            } else {
                LOCK_SHARE * rnd(lock_id, k) + (1.0 - LOCK_SHARE) * own
            }
        };
        let rel = sub(root, center);
        let front = -rel[1] / radii[1]; // 1 at the forehead
        let along = frame.comb(style, root, nrm);
        // A little scatter about the comb, so locks do not run in lockstep.
        let side = normalize(cross(along, nrm));
        let along = normalize(add(along, scale(side, 0.35 * (draw(7) - 0.5))));
        // Short hair with volume (measured) stands off the top of the head,
        // each lock its own height (tousled, not a smooth cap).
        let up = ((root[2] - center[2]) / radii[2]).clamp(-1.0, 1.0);
        let lift = if short {
            style.volume.unwrap_or(0.0).clamp(0.0, MAX_VOLUME)
                * ((up - 0.1) / 0.5).clamp(0.0, 1.0)
                * (0.55 + 0.9 * rnd(seed ^ i as u64, 10))
        } else {
            0.0
        };
        let stand = (lift / 0.03).min(1.0);
        let mut dir = normalize(add(
            along,
            scale(nrm, if short { 0.3 + 1.2 * stand } else { 0.18 }),
        ));
        let fringe = style.fringe > 0.0 && front > 0.55 && root[2] > eye_z + 0.45 * span;
        let mut len = style.length * (0.85 + 0.3 * draw(4)) * (0.5 + 0.5 * edge);
        if short {
            // Short cuts are cut closer at the sides and back than on top.
            // The sides clear the ears (about a centimeter there); full
            // length only over the top.
            len *= (SHORT_SIDES + (1.0 - SHORT_SIDES) * (up / 0.6).clamp(0.0, 1.0))
                * (0.7 + 0.6 * rnd(seed ^ i as u64, 8));
            // Long enough to reach the height it stands at.
            len = len.max(1.6 * lift);
        }
        if fringe {
            dir = normalize(add(scale(nrm, 0.3), [0.0, -0.35, -1.0]));
            // Down to the measured edge from this root (rooted further back
            // than the hairline, over the forehead's curve), not a single
            // length from the hairline: that stops short of the brows.
            let edge = line.eye_z + DEFAULT_FRONT * line.span - style.fringe;
            len = ((root[2] - edge) * FRINGE_ARC + FRINGE_TIP).max(style.fringe)
                * (0.9 + 0.2 * rnd(seed ^ i as u64, 5));
        }
        let gathered = (style.ponytail || style.bun) && !fringe;
        let tie = tie_of(root);
        // Gathered hair reaches the tie over the skull (shorter strands at
        // the hairline's edge stood as stubs), then hangs its length past it.
        if gathered {
            len = norm(sub(tie, root)) * SKULL_ARC + style.length * (0.85 + 0.3 * draw(4));
        }
        // A cut: long enough to reach the hem from any root (over the
        // skull first), then ended where it crosses it.
        let hem = style.hem.filter(|_| !gathered && !fringe).map(|h| {
            len = len.max(h + HEM_REACH);
            let layer = draw(13);
            crown_z
                - h * (1.0 - HEM_JITTER + 2.0 * HEM_JITTER * rnd(seed ^ i as u64, 11)
                    - HEM_LAYERS * layer * layer)
        });
        // A curl's turn drawn in [`CURL_SEGMENTS`] segments (fewer cut its
        // circle into a zigzag), up to [`MAX_SEGMENTS`] a strand.
        let segs = if style.curl > 0.0 {
            segs.max(((len / period) * CURL_SEGMENTS).ceil() as usize)
                .min(MAX_SEGMENTS)
        } else if gathered {
            // As many as it takes to reach the tie over the skull (the tail
            // is laid along its own line from there).
            MAX_SEGMENTS
        } else {
            segs
        };
        let step = len / segs as f64;
        let mut p = root;
        let mut strand = vec![p];
        let mut tied = false;
        // How far the strand has run past the tie.
        let mut past = 0.0;
        for s in 1..=segs {
            let f = s as f64 / segs as f64;
            if gathered && !tied {
                // Head toward the tie point, along the skull.
                let to = sub(tie, p);
                let dist = norm(to);
                if dist < 0.02 && style.ponytail {
                    // Through the band, then down the tail at the strand's
                    // own place in it: narrow under the band, full below it,
                    // the ends thinning out where strands of other lengths
                    // stop.
                    let tail = style.length * (0.85 + 0.3 * draw(4));
                    let angle = std::f64::consts::TAU * rnd(seed ^ i as u64, 21);
                    let depth = rnd(seed ^ i as u64, 22).sqrt();
                    let n = (tail / GATHERED_STEP).ceil().max(1.0) as usize;
                    // Pinched through the band first.
                    let ts =
                        std::iter::once(BAND_AT).chain((1..=n).map(|k| tail * k as f64 / n as f64));
                    for t in ts {
                        let (c, d) = along_tail(t);
                        let x = normalize(sub([1.0, 0.0, 0.0], scale(d, d[0])));
                        let y = cross(d, x);
                        let r = TAIL_RADIUS
                            * (TAIL_NECK + (1.0 - TAIL_NECK) * (t / TAIL_HOLD).min(1.0))
                            * depth;
                        let off = add(scale(x, r * angle.cos()), scale(y, r * angle.sin()));
                        strand.push(hang_on(add(c, off), TAIL_CLEAR));
                    }
                    break;
                } else if dist < 0.02 {
                    tied = true;
                    dir = normalize([0.0, 1.0, TAIL_RISE * style.tie_height]);
                } else {
                    dir = normalize(add(scale(dir, 0.3), normalize(to)));
                }
            }
            // Short hair stands; longer hair falls, freely once off the
            // skull's widest part.
            // Gathered hair runs to the tie, never falls loose on the way
            // (side locks hung over the ears and beside the face).
            let free = !short && !gathered && !fringe && p[2] < hangs_from;
            let gravity = if tied {
                // The band holds the bundle out before it bends over.
                TAIL_FALL * (past / TAIL_HOLD).min(1.0).powi(2)
            } else if short {
                0.2 * f * (1.0 - 0.8 * stand)
            } else if free {
                FREE_FALL
            } else {
                0.9 * f
            };
            dir = normalize(add(dir, [0.0, 0.0, -gravity]));
            if free {
                // Each lock fans its own way as it falls (all dropping straight
                // from the skull's side, a quarter of the hair met in one spot),
                // mostly away from the middle: drifting inward, curls fell
                // across the face.
                let away = (p[0] - center[0]).signum();
                let fan = away * ((1.0 + FAN_INWARD) * draw(15) - FAN_INWARD);
                dir = normalize([dir[0] * FALL_SIDE + LOCK_FAN * fan, dir[1], dir[2]]);
            }
            let mut q = add(
                p,
                scale(
                    dir,
                    if gathered && !tied {
                        step.max(0.012)
                    } else {
                        step
                    },
                ),
            );
            // Curly hair stands off the head (volume).
            let margin = if tied {
                // The tail's bulk: each strand at its own depth off the head.
                TAIL_CLEAR * (0.5 + draw(14))
            } else if gathered {
                // Pulled back tight: no hanging body (it puffed the head up).
                GATHERED_LIFT * (0.5 + draw(14))
            } else if short {
                // Short cuts lie close, a little standing off toward the tips
                // (with volume, up to its height).
                0.002 + (0.005 + 0.015 * style.curl) * f + lift * f
            } else {
                // Hanging hair has body: it leaves the scalp and stands off
                // it within its first few centimeters, then keeps clear.
                // Each lock lies at its own depth in the mass (one standoff for
                // all laid every strand on one surface). The photos' envelope
                // only caps this below: a visual hull bounds the hair from
                // outside and overshoots wherever no view pins it, so it
                // cannot say how deep the mass is.
                0.004
                    + LOCK_DEPTH * draw(14)
                    + hang_body * (f / 0.2).min(1.0)
                    + (0.012 + 0.03 * style.curl) * f
            };
            q = if free {
                hang_on(q, margin)
            } else {
                rest_on(q, margin, false)
            };
            if !fringe && !tied && q[2] > center[2] - 0.15 * radii[2] {
                // Hair lies on the skull down to below its widest part, then falls.
                q = rest_on(q, margin + 0.004, true);
            }
            if !tied {
                q = in_envelope(q);
            }
            if !fringe {
                q = off_face(q);
            }
            // Tucked behind the ears: hair beside an ear stays behind its
            // back edge (then off the skull as before).
            if let Some(e) = frame.ears.as_ref().filter(|_| style.behind_ears)
                && !fringe
                && !tied
                && (q[0] - center[0]).abs() > 0.8 * radii[0]
                && q[2] > e.z.0 - EAR_TUCK
                && q[2] < e.z.1 + EAR_TUCK
                && q[1] < e.back_y + EAR_TUCK
            {
                q[1] = e.back_y + EAR_TUCK;
                q = rest_on(q, margin, false);
            }
            if !short && !fringe && !gathered && norm(sub(q, p)) < STALL * step {
                // Stopped by the body (a shoulder under falling hair): slide
                // down along it, else outward off a level top. Stalled, every
                // later segment piled at one spot (a dense dark knot at the
                // tips).
                // Front or back, never sideways (as hang_on).
                let (_, sn) = surface(q);
                let downhill = [0.0, sn[1] * sn[2], sn[2] * sn[2] - 1.0];
                let slide = if norm(downhill) > 0.3 {
                    normalize(downhill)
                } else {
                    [0.0, (q[1] - center[1]).signum(), 0.0]
                };
                q = hang_on(add(p, scale(slide, step)), margin);
            }
            if norm(sub(q, p)) > 1e-6 && !gathered {
                dir = normalize(sub(q, p)); // follow the path the surface allowed
            }
            if let Some(z) = hem
                && q[2] < z
            {
                // Ends on the hem.
                let t = ((p[2] - z) / (p[2] - q[2]).max(1e-9)).clamp(0.0, 1.0);
                strand.push(add(p, scale(sub(q, p), t)));
                break;
            }
            if tied {
                past += norm(sub(q, p));
            }
            strand.push(q);
            p = q;
            if style.bun && tied {
                // Wound around the bun: up its side and over, a turn and a
                // half about its axis, at the strand's own phase and depth
                // in the coil (the bun is the hair itself, which the fibers
                // grow along).
                let (c, axis, rad) = bun_at(tie);
                let x = cross(axis, [0.0, 0.0, 1.0]);
                let x = if norm(x) < 0.5 {
                    [1.0, 0.0, 0.0]
                } else {
                    normalize(x)
                };
                let y = cross(axis, x);
                let phase = std::f64::consts::TAU * rnd(seed ^ i as u64, 23);
                let depth = 0.6 + 0.4 * rnd(seed ^ i as u64, 24).sqrt();
                let n = 24;
                for k in 0..=n {
                    let f = k as f64 / n as f64;
                    let th = std::f64::consts::FRAC_PI_2 * (1.05 - 0.9 * f);
                    let ph = phase + 1.5 * std::f64::consts::TAU * f;
                    let out = add(
                        scale(axis, th.cos()),
                        add(scale(x, th.sin() * ph.cos()), scale(y, th.sin() * ph.sin())),
                    );
                    strand.push(add(c, scale(out, rad * depth)));
                }
                break;
            }
        }
        // Hanging hair's few long segments bend at visible corners (a
        // faceted lock, an angular silhouette): rounded off, kept outside the
        // body.
        if !short && !gathered {
            for _ in 0..SMOOTH_PASSES {
                strand = chaikin(&strand);
            }
            for q in strand.iter_mut().skip(1) {
                *q = if q[2] < center[2] - 0.15 * radii[2] {
                    hang_on(*q, SMOOTH_CLEAR)
                } else {
                    rest_on(*q, SMOOTH_CLEAR, false)
                };
            }
        }
        // Curls: a helix around the combed centerline, growing from the root;
        // waves a flat S across the strand (no corkscrew), only where the
        // hair hangs (wavy hair lies smooth over the head: waved there it
        // rolled into a wig's barrel curls).
        let centerline = strand.clone();
        let round = ((style.curl - WAVE_UNTIL) / (1.0 - WAVE_UNTIL)).clamp(0.0, 1.0);
        if style.curl > 0.0 && !fringe {
            let base = &centerline;
            let n = base.len();
            // A lock waves as one: its crests run across it at one height
            // (each strand's phase from its own root and length twisted the
            // lock into a rope). Curls coil each strand its own way.
            let phase0 =
                std::f64::consts::TAU * ((1.0 - round) * rnd(lock_id, 6) + round * draw(6));
            let mut along = 0.0;
            for k in 1..n {
                along += norm(sub(base[k], base[k - 1]));
                let tangent = normalize(sub(base[(k + 1).min(n - 1)], base[k - 1]));
                let out = normalize(sub(base[k], center));
                let side = normalize(cross(tangent, out));
                let up = normalize(cross(side, tangent));
                let drop = (hangs_from - base[k][2]).max(0.0);
                let ph = phase0
                    + std::f64::consts::TAU * ((1.0 - round) * drop + round * along) / period;
                let hang = ((hangs_from - base[k][2]) / WAVE_DROP).clamp(0.0, 1.0);
                let grow = (k as f64 / (n - 1) as f64).sqrt().min(1.0) * hang.max(round);
                let amp = amplitude * grow;
                strand[k] = add(
                    base[k],
                    add(
                        scale(side, amp * ph.sin()),
                        scale(up, 0.5 * round * amp * ph.cos()),
                    ),
                );
                // The curl swings about a centerline lying on the skull: kept
                // outside it (else half of every curl over the top is buried
                // in the head, leaving the crown bare), and inside what the
                // photos saw (the centerline alone fits the envelope; its
                // curls stood out past it, the crown a helmet).
                let q = rest_on(strand[k], CURL_CLEAR, false);
                strand[k] = off_face(if tied { q } else { in_envelope(q) });
            }
        }
        // Card: a ribbon facing out from the head, tapering to the tip.
        let width = if fringe {
            0.012
        } else if long {
            LONG_CARD
        } else if short {
            0.009
        } else {
            0.011
        } * (0.4 + 0.6 * edge)
            // Curls clump into locks: a narrow card reads as a wisp, and
            // many of them as spikes.
            * (1.0 + CURL_CLUMP * style.curl);
        let taper = if long || style.curl > 0.3 { 0.3 } else { 0.55 };
        // Each card samples its own column band of the strand texture; band
        // 0 is a dense under-layer lock (a third of long hair).
        let band = if long && i % 3 == 0 { 0 } else { 1 + i % 7 };
        let tilt = LOCK_TILT * (2.0 * draw(12) - 1.0);
        emit(&mut cards, &strand, &centerline, width, taper, band, tilt);
    }
    let buns: Vec<V3> = match (style.bun, style.two) {
        (false, _) => Vec::new(),
        (true, false) => vec![tie],
        (true, true) => side_ties.clone(),
    };
    for &tie in &buns {
        // A ball of hair over the tie under the strands wound on it (what
        // viewers drawing only cards show).
        let (rings, segs) = (8u32, 12u32);
        let (c, _, rad) = bun_at(tie);
        let rad = 0.85 * rad;
        let base = cards.positions.len() as u32;
        for i in 0..=rings {
            let th = std::f64::consts::PI * i as f64 / rings as f64;
            for j in 0..=segs {
                let ph = 2.0 * std::f64::consts::PI * j as f64 / segs as f64;
                let out = [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()];
                cards.positions.push(add(c, scale(out, rad)));
                // Shaded as a ball (every card vertex carries its own normal:
                // a short count dropped them all); tangent along its u.
                cards.normals.push(out);
                cards.tangents.push([-ph.sin(), ph.cos(), 0.0]);
                cards
                    .uvs
                    .push([j as f64 / segs as f64, i as f64 / rings as f64]);
                cards.skin.push(vec![(head_b, 1.0)]);
            }
        }
        for i in 0..rings {
            for j in 0..segs {
                let a = base + i * (segs + 1) + j;
                let b = a + segs + 1;
                cards.tris.push([a, b, a + 1]);
                cards.tris.push([a + 1, b, b + 1]);
            }
        }
    }
    let band = (style.ponytail && !tail_line.is_empty()).then(|| {
        let (c, d) = along_tail(BAND_AT);
        // Around the strands and their cards' width.
        tie_band(c, d, TAIL_RADIUS * TAIL_NECK + 0.5 * LONG_CARD, head_b)
    });
    let tail = (style.ponytail && tail_line.len() > 2).then(|| {
        let mut line = vec![along_tail(BAND_AT).0];
        let mut s = 0.0;
        for w in tail_line.windows(2) {
            let l = norm(sub(w[1], w[0]));
            if s + l > BAND_AT {
                line.push(w[1]);
            }
            s += l;
        }
        Tail {
            line,
            hold: TAIL_HOLD,
            radius: TAIL_RADIUS + 0.5 * LONG_CARD,
            head: (center, radii),
        }
    });
    let hang = (long && !style.ponytail && !style.bun).then_some((hangs_from, (center, radii)));
    Some(Hair {
        shells,
        cards: Some(cards),
        band,
        tail,
        hang,
    })
}

#[cfg(test)]
mod tests {
    use super::{Envelope, Hairline};

    /// A hairline about the origin, eyes at 0, crown 0.1 m above, its ear's
    /// back edge at `ear_t` (azimuth / pi) and lobe 4 cm below the eyes.
    fn line(ear_t: f64) -> Hairline {
        Hairline {
            center: [0.0; 3],
            eye_z: 0.0,
            span: 0.1,
            front: 0.6,
            measured: Vec::new(),
            ear: Some((ear_t, -0.04)),
        }
    }

    /// The point on the line's skull at azimuth `t` (/ pi; the rest body
    /// faces -Y).
    fn at(t: f64) -> [f64; 3] {
        let a = t * std::f64::consts::PI;
        [a.sin(), -a.cos(), 0.0]
    }

    #[test]
    fn hairline_arches_over_the_ear_then_drops_behind_it() {
        let l = line(0.6);
        let side = l.height(at(0.5));
        // Over the ear, at the side's height (above the eyes).
        assert!(side > 0.0, "{side}");
        assert_eq!(l.height(at(0.59)), side);
        // Just behind its back edge, down at the lobe: hair grows there.
        let behind = l.height(at(0.61));
        assert!((behind + 0.04).abs() < 0.002, "{behind}");
        // On down to the nape, never back up.
        let nape = l.height(at(1.0));
        assert!(nape <= behind && (nape + 0.055).abs() < 1e-9, "{nape}");
    }

    fn uniform(r: f32) -> Envelope {
        Envelope {
            axis: [0.1, -0.2],
            z: [1.0, 2.0],
            azimuths: 8,
            heights: 4,
            radius: vec![r; 32],
        }
    }

    #[test]
    fn envelope_room_runs_along_the_normal_to_its_edge() {
        let e = uniform(0.1);
        assert!(e.contains([0.1, -0.25, 1.5]) && !e.contains([0.1, -0.35, 1.5]));
        // From a surface point 4 cm in front of the axis, facing front:
        // 6 cm to the edge (to the march's 1 mm).
        let r = e.room([0.1, -0.24, 1.5], [0.0, -1.0, 0.0]).unwrap();
        assert!((r - 0.06).abs() <= 0.0011, "{r}");
        // Up out of the top: past the known heights nothing bounds it.
        assert_eq!(e.room([0.1, -0.2, 1.9], [0.0, 0.0, 1.0]), None);
    }

    #[test]
    fn envelope_is_unknown_past_its_heights_and_unseen_cells() {
        let e = uniform(0.1);
        assert_eq!(e.outer([0.3, -0.2, 2.5]), None);
        assert_eq!(uniform(-1.0).outer([0.3, -0.2, 1.5]), None);
    }
}
