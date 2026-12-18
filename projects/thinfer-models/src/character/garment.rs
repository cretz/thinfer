//! Garments and hair cut from MakeHuman's helper shells. The helpers (a full
//! tights suit, a long tube skirt, a long hair shell) are part of the base
//! mesh, so every phenotype and local change already reshapes them: a
//! garment refits any body exactly. Pieces are cut where a signed coverage
//! field (body region, height and a limb parameter measured on the shaped
//! body's bones) crosses zero, so hems run straight across triangles instead
//! of along their edges; then inflated along the normals and skinned from the
//! body's weights (smoothed for loose cloth).

use serde::{Deserialize, Serialize};

use super::cords;
use super::subdiv::{Stencil, mix, mix_skin};
use super::vertex_normals;
use crate::anny::AnnyData;
use crate::anny::geom::{V3, add, cross, dot, norm, scale, sub};
use crate::anny::mesh::triangulate;
use crate::anny::model::Body;

/// Serde: leave a zero (the default) out.
fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

fn is_one(x: &f64) -> bool {
    *x == 1.0
}

fn one() -> f64 {
    1.0
}

fn is_false(x: &bool) -> bool {
    !*x
}

/// What a garment is.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Cut {
    /// Upper body. `sleeve`: 0 sleeveless .. 0.3 short .. 0.55 elbow .. 1
    /// wrist. `length`: 0 cropped .. 0.5 waist .. 1 hips .. 1.4 upper thigh.
    /// `neck`: 0 crew .. 1 deep scoop. `strap`, sleeveless: 0 spaghetti ..
    /// 1 wide tank (unset: from the neckline, narrower as it is deeper).
    /// `ease`: 0 skin-tight (a stretch top) .. 0.5 fitted .. 1 regular (a
    /// tee: hangs straight down from the bust and shoulder blades, a
    /// pattern's semi-fitted ease at the chest) .. 2 oversized.
    Top {
        sleeve: f64,
        length: f64,
        neck: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strap: Option<f64>,
        #[serde(default, skip_serializing_if = "is_zero")]
        ease: f64,
    },
    /// Lower body from the waist. `leg`: 0 high-cut briefs (a bikini's,
    /// a leotard's leg openings) .. 0.12 boy shorts .. 0.35 shorts .. 0.6
    /// knee .. 1 ankle. `ease`: 0 skin-tight .. 0.6 regular jeans .. 1
    /// straight trousers .. 1.5 baggy (below the knee the leg hangs straight
    /// instead of following the calf).
    Bottom {
        leg: f64,
        #[serde(default)]
        ease: f64,
        /// How far below the waist the top edge sits, as a share of the
        /// waist's height over the crotch: 0 at the waist .. 0.25 low-rise
        /// .. 0.5 low on the hips (a bikini's).
        #[serde(default, skip_serializing_if = "is_zero")]
        low: f64,
        /// Briefs (`leg` under boy shorts'): how high the sides stand
        /// between the leg openings and the top edge, 1 full sides .. 0 none
        /// (string sides: a tie around the hips holds the front and back).
        #[serde(default = "one", skip_serializing_if = "is_one")]
        side: f64,
        /// Briefs: how much of the seat the back covers, 1 full .. 0 a
        /// narrow strip up from the crotch to a small triangle under the top
        /// edge (a thong's).
        #[serde(default = "one", skip_serializing_if = "is_one")]
        back: f64,
    },
    /// From the waist down: `length` 0.25 mini .. 0.5 knee .. 0.75 midi .. 1
    /// ankle; `flare` 0 straight .. 1 full.
    Skirt { length: f64, flare: f64 },
    /// Neck to ankles and wrists.
    Bodysuit,
    /// A dress: a bodice (`sleeve`, `neck`, `strap` as a top's) and a skirt
    /// from the waist (`length`, `flare` as a skirt's), one piece.
    Dress {
        sleeve: f64,
        neck: f64,
        length: f64,
        flare: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strap: Option<f64>,
    },
    /// A leotard or swimsuit: the torso from the neckline through the crotch,
    /// legs bare from a high-cut opening, arms to `sleeve` (0 sleeveless ..
    /// 1 wrist); `neck`, `strap` as a top's.
    Leotard {
        sleeve: f64,
        neck: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strap: Option<f64>,
    },
    /// Overalls: trousers (`leg`, `ease` as a bottom's) with a bib up the
    /// front of the chest, a low back panel and two straps over the
    /// shoulders; the rest of the torso and the arms bare.
    Overalls {
        leg: f64,
        #[serde(default)]
        ease: f64,
    },
    /// A bra or bikini top: a band under the bust, a cup over each breast
    /// reaching `cup` of the way from its apex to its top (0 a demi cup's,
    /// level with the apex .. 1 a full cup's), shaped `shape` 0 round .. 1
    /// a triangle (its point at the top), and straps (`strap` 0 a string ..
    /// 1 wide) from the cups' tops over the shoulders to the band behind,
    /// or with `halter` around the back of the neck. `band` 0 a string ..
    /// 1 a bra's band.
    Bra {
        cup: f64,
        strap: f64,
        #[serde(default, skip_serializing_if = "is_zero")]
        shape: f64,
        #[serde(default = "one", skip_serializing_if = "is_one")]
        band: f64,
        #[serde(default, skip_serializing_if = "is_false")]
        halter: bool,
    },
    /// Feet and up the leg: `height` 0 ankle socks .. 1 knee .. 1.75
    /// thigh-high stockings.
    Socks { height: f64 },
    /// Footwear: `height` 0 shoes .. 0.5 ankle boots .. 1 knee boots.
    Shoes { height: f64 },
    /// Hair: `length` 0 cropped .. 0.4 chin .. 0.7 shoulder .. 1 chest.
    Hair { length: f64 },
}

/// A garment: its cut and how far it stands off the skin (meters).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Garment {
    pub name: String,
    pub cut: Cut,
    pub offset: f64,
    /// Its cloth's areal density (kg/m^2): the weight the wind's push on
    /// it is set against (chiffon flutters where denim hardly stirs).
    #[serde(default = "light_fabric")]
    pub areal: f64,
    /// Its cloth's bending rigidity (N m): against its weight, how broad the
    /// folds it hangs in.
    #[serde(default = "lawn_bend")]
    pub bend: f64,
}

fn light_fabric() -> f64 {
    crate::character::wind::LIGHT_FABRIC
}

fn lawn_bend() -> f64 {
    crate::character::cloth::LAWN_BEND
}

/// Body measurements on the shaped rest body (Anny frame, Z up).
struct Frame {
    /// The skirt helper's waistband at its lowest ([`Measure::skirt_top_low`]).
    skirt_low: f64,
    hips_z: f64,
    waist_z: f64,
    chest_z: f64,
    /// The left breast's apex: its most forward skin over the chest,
    /// between a quarter and three quarters of the way out to the shoulder
    /// joint, below the armpits and above the waist.
    bust: V3,
    /// The armpit's height: the shoulder joint less the upper arm's radius
    /// (where the arm meets the side of the chest).
    armpit_z: f64,
    /// The cut mesh's mean edge (m) over the shoulders (the helper's, split
    /// once): a strap narrower than this falls between its vertices and
    /// breaks up.
    shoulder_edge: f64,
    neck_z: f64,
    /// The neck's mean radius about its axis.
    neck_radius: f64,
    /// The top of the shoulders across (|x| from the middle out to the
    /// shoulder joint in [`SHOULDER_BINS`] bins): the highest torso or arm
    /// skin over each.
    shoulder: Vec<f64>,
    /// The crotch's height: the lowest skin on the middle line between the
    /// legs.
    crotch_z: f64,
    /// The pelvis at the hip joints' height: its half width (|x|) and half
    /// depth (|y| about the joints).
    hip_half: f64,
    hip_depth: f64,
    head: V3,
    knee_z: f64,
    ankle_z: f64,
}

/// Where a vertex sits on the body.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Region {
    Torso,
    /// Along shoulder joint -> wrist: <0 shoulder cap, 1 wrist, >1 hand.
    Arm(f64),
    /// Along hip joint -> ankle: 0 hip, 1 ankle, >1 foot.
    Leg(f64),
    Foot,
    Head,
}

struct Measure<'a> {
    data: &'a AnnyData,
    body: &'a Body,
    frame: Frame,
}

/// The mean edge (m) of the tops' helper mesh above `z` on `body`.
fn shoulder_edge(data: &AnnyData, body: &Body, z: f64) -> f64 {
    let Some(g) = data.base.group("helper-tights") else {
        return 0.0;
    };
    let (mut sum, mut n) = (0.0, 0);
    for f in &g.faces {
        for k in 0..f.len() {
            let (a, b) = (
                body.vertices[f[k] as usize],
                body.vertices[f[(k + 1) % f.len()] as usize],
            );
            if a[2] > z && b[2] > z {
                sum += norm(sub(a, b));
                n += 1;
            }
        }
    }
    if n == 0 { 0.0 } else { sum / n as f64 }
}

/// The armpit's height on `body`: the left shoulder joint less the upper
/// arm's mean radius (over its middle, the vertices the upper arm moves
/// alone).
fn armpit_z(data: &AnnyData, body: &Body) -> f64 {
    let bone = |n: &str| data.bone_labels.iter().position(|b| b == n);
    let (Some(arm), Some(fore)) = (bone("LeftArm"), bone("LeftForeArm")) else {
        return 0.0;
    };
    let (a, b) = (body.heads[arm], body.heads[fore]);
    let (mut sum, mut count) = (0.0, 0);
    for (v, p) in body.vertices.iter().enumerate() {
        let own = data.skin[v]
            .iter()
            .find(|&&(k, _)| k as usize == arm)
            .map_or(0.0, |&(_, w)| w);
        let t = seg_t(*p, a, b);
        if own > 0.9 && (0.3..0.7).contains(&t) {
            let on = add(a, scale(sub(b, a), t));
            sum += norm(sub(*p, on));
            count += 1;
        }
    }
    a[2] - sum / count.max(1) as f64
}

/// The neck's mean radius on `body`: its skin's distance from the
/// Neck1 -> Head axis (the vertices the neck bones move most: none moves
/// with them alone, at most about 0.9).
fn neck_radius(data: &AnnyData, body: &Body) -> f64 {
    let bone = |n: &str| data.bone_labels.iter().position(|b| b == n);
    let (Some(neck), Some(head)) = (bone("Neck1"), bone("Head")) else {
        return 0.0;
    };
    let (a, b) = (body.heads[neck], body.heads[head]);
    let (mut sum, mut count) = (0.0, 0);
    for (v, p) in body.vertices.iter().enumerate() {
        let own: f32 = data.skin[v]
            .iter()
            .filter(|&&(k, _)| data.bone_labels[k as usize].starts_with("Neck"))
            .map(|&(_, w)| w)
            .sum();
        let t = seg_t(*p, a, b);
        if own > 0.5 && (0.0..1.0).contains(&t) {
            let on = add(a, scale(sub(b, a), t));
            sum += norm(sub(*p, on));
            count += 1;
        }
    }
    sum / count.max(1) as f64
}

fn seg_t(p: V3, a: V3, b: V3) -> f64 {
    let ab = sub(b, a);
    dot(sub(p, a), ab) / dot(ab, ab).max(1e-12)
}

impl<'a> Measure<'a> {
    fn new(data: &'a AnnyData, body: &'a Body) -> Self {
        let h = |n: &str| body.heads[data.bone_labels.iter().position(|b| b == n).unwrap_or(0)];
        let frame = Frame {
            skirt_low: 0.0,
            hips_z: h("Hips")[2],
            waist_z: h("Spine1")[2] + 0.35 * (h("Spine2")[2] - h("Spine1")[2]),
            chest_z: h("Chest")[2],
            bust: h("Chest"),
            armpit_z: armpit_z(data, body),
            shoulder_edge: 0.5 * shoulder_edge(data, body, armpit_z(data, body)),
            neck_z: h("Neck1")[2],
            neck_radius: neck_radius(data, body),
            head: h("Head"),
            knee_z: h("LeftShin")[2],
            ankle_z: h("LeftFoot")[2],
            shoulder: Vec::new(),
            crotch_z: h("Hips")[2],
            hip_half: 0.0,
            hip_depth: 0.0,
        };
        let mut m = Self { data, body, frame };
        m.frame.shoulder = m.shoulder_line();
        m.pelvis();
        m.bust();
        m.frame.skirt_low = m.skirt_top_low();
        m
    }

    /// [`Frame::crotch_z`], [`Frame::hip_half`] and [`Frame::hip_depth`].
    fn pelvis(&mut self) {
        let hip = self.head("LeftLeg");
        let (mut crotch, mut half, mut depth) = (f64::INFINITY, 0.0f64, 0.0f64);
        // The crotch: the lowest the skin crosses the middle plane (x = 0)
        // between the knees and the hips (a band about it took the inner
        // thighs' skin, lower beside the middle, and cloth hung there).
        let skin: std::collections::HashSet<u32> =
            super::skin_vertices(self.data).into_iter().collect();
        for t in &self.data.tris {
            if !t.iter().all(|v| skin.contains(v)) {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (
                    self.body.vertices[t[k] as usize],
                    self.body.vertices[t[(k + 1) % 3] as usize],
                );
                if (a[0] <= 0.0) != (b[0] <= 0.0) {
                    let u = a[0] / (a[0] - b[0]);
                    let z = a[2] + u * (b[2] - a[2]);
                    if z > self.frame.knee_z && z < self.frame.hips_z {
                        crotch = crotch.min(z);
                    }
                }
            }
        }
        for v in super::skin_vertices(self.data) {
            let p = self.body.vertices[v as usize];
            // Torso and leg skin only (the hands hang at this height).
            if (p[2] - hip[2]).abs() < MIDLINE
                && matches!(self.region(v as usize), Region::Torso | Region::Leg(_))
            {
                half = half.max(p[0].abs());
                depth = depth.max((p[1] - hip[1]).abs());
            }
        }
        if crotch.is_finite() {
            self.frame.crotch_z = crotch;
        }
        self.frame.hip_half = half.max(hip[0].abs());
        self.frame.hip_depth = depth.max(1e-3);
    }

    /// [`Frame::bust`]: the nipple, the front-most point of the template
    /// given Anny's largest, firmest breast target (where such a breast
    /// stands out the most; one vertex of the one topology, on every
    /// body); without one, the torso's front-most skin beside the middle
    /// (on a small bust that was the ribs under it, and the cups sat low).
    fn bust(&mut self) {
        let nv = self.data.vertex_count();
        // The young adult's, else any age's.
        let firm = |l: &&String| l.starts_with("breast:") && l.ends_with("-maxcup-maxfirmness");
        let labels = &self.data.labels;
        let target = labels
            .iter()
            .position(|l| firm(&l) && l.contains("-young-averagemuscle-averageweight-"))
            .or_else(|| labels.iter().position(|l| firm(&l)));
        if let Some(k) = target {
            let row = &self.data.blendshapes[k * nv * 3..(k + 1) * nv * 3];
            let half = self.head("LeftArm")[0].abs();
            let front = |v: usize| self.data.template[v][1] + row[v * 3 + 1] as f64;
            let nipple = super::skin_vertices(self.data)
                .into_iter()
                .map(|v| v as usize)
                .filter(|&v| {
                    let t = self.data.template[v];
                    t[0] > 0.0
                        && t[0] < half
                        && row[v * 3 + 1] < 0.0
                        && matches!(self.region(v), Region::Torso)
                })
                .min_by(|&a, &b| front(a).total_cmp(&front(b)));
            if let Some(v) = nipple {
                self.frame.bust = self.body.vertices[v];
                tracing::debug!(
                    target: thinfer_core::trace::DIAG,
                    vertex = v,
                    label = %labels[k],
                    bust = ?self.frame.bust,
                    "bust apex"
                );
                return;
            }
        }
        let half = self.head("LeftArm")[0].abs();
        let (lo, hi) = (self.frame.waist_z, self.frame.armpit_z);
        let mut best: Option<V3> = None;
        for v in super::skin_vertices(self.data) {
            let p = self.body.vertices[v as usize];
            if p[0] > 0.25 * half
                && p[0] < 0.75 * half
                && p[2] > lo
                && p[2] < hi
                && matches!(self.region(v as usize), Region::Torso)
                && best.is_none_or(|b| p[1] < b[1])
            {
                best = Some(p);
            }
        }
        if let Some(b) = best {
            self.frame.bust = b;
        }
    }

    /// A bra's cups at `cup` (see [`Cut::Bra`]).
    fn cups(&self, cup: f64) -> Cups {
        let (x, z) = (self.frame.bust[0].abs(), self.frame.bust[2]);
        let r = (x - 0.5 * GORE).max(1e-3);
        Cups {
            x,
            z,
            r,
            under: z - r,
            top: z + cup.clamp(0.0, 1.0) * r,
        }
    }

    /// The torso's skin (with the neck, and the collarbones and the chest
    /// beside the armpits the arm's bones carry) from `below` up: what a
    /// strap over the shoulders runs on.
    fn upper_skin(&self, below: f64) -> Vec<usize> {
        let half = self.head("LeftArm")[0].abs();
        super::skin_vertices(self.data)
            .into_iter()
            .map(|v| v as usize)
            .filter(|&v| {
                let p = self.body.vertices[v];
                p[2] > below
                    && match self.region(v) {
                        Region::Torso | Region::Head => true,
                        Region::Arm(_) => p[0].abs() < half * ARM_MEDIAL,
                        _ => false,
                    }
            })
            .collect()
    }

    /// The skin point of `skin` at (`x`, `z`) most to the front (or the
    /// back), within a cut-mesh edge.
    fn surface(&self, skin: &[usize], x: f64, z: f64, front: bool) -> Option<usize> {
        let near = |v: &&usize| {
            let p = self.body.vertices[**v];
            (p[0] - x).abs() < CORD_MAX && (p[2] - z).abs() < CORD_MAX
        };
        let y = |v: &&usize| self.body.vertices[**v][1] * if front { -1.0 } else { 1.0 };
        skin.iter()
            .filter(near)
            .max_by(|a, b| y(a).total_cmp(&y(b)))
            .copied()
    }

    /// The torso's and legs' section at height `z` (the arms and hands,
    /// hanging at the hips' height, left out): where it cuts the body's
    /// triangles' edges.
    fn section(&self, z: f64) -> Vec<[f64; 2]> {
        self.sections(&[z]).swap_remove(0)
    }

    /// [`Measure::section`] at each of `zs`.
    fn sections(&self, zs: &[f64]) -> Vec<Vec<[f64; 2]>> {
        let keep: Vec<bool> = (0..self.data.vertex_count())
            .map(|v| matches!(self.region(v), Region::Torso | Region::Leg(_)))
            .collect();
        let skin: std::collections::HashSet<u32> =
            super::skin_vertices(self.data).into_iter().collect();
        let mut out = vec![Vec::new(); zs.len()];
        for t in &self.data.tris {
            if !t.iter().all(|&v| keep[v as usize] && skin.contains(&v)) {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (
                    self.body.vertices[t[k] as usize],
                    self.body.vertices[t[(k + 1) % 3] as usize],
                );
                for (pts, &z) in out.iter_mut().zip(zs) {
                    if (a[2] - z) * (b[2] - z) < 0.0 {
                        let u = (z - a[2]) / (b[2] - a[2]);
                        pts.push([a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])]);
                    }
                }
            }
        }
        out
    }

    /// The cords and narrow bands of a garment, as [`cords::Path`]s with
    /// their width and rise (see [`cords::ribbon`]) and, per path point,
    /// the skin vertex under it.
    fn cords(&self, g: &Garment) -> Vec<Cord> {
        let f = &self.frame;
        let normals = vertex_normals(&self.body.vertices, &self.data.tris);
        let mut out = Vec::new();
        let near = |pts: &[V3], skin: &[usize]| -> Vec<usize> {
            pts.iter()
                .map(|q| {
                    *skin
                        .iter()
                        .min_by(|a, b| {
                            let (da, db) = (
                                sub(*q, self.body.vertices[**a]),
                                sub(*q, self.body.vertices[**b]),
                            );
                            dot(da, da).total_cmp(&dot(db, db))
                        })
                        .unwrap_or(&0)
                })
                .collect()
        };
        let mut around = |z: f64| {
            let path = cords::around(&self.section(z), z, g.offset, CORD_STEP);
            if path.points.len() > 2 {
                let skin: Vec<usize> = super::skin_vertices(self.data)
                    .into_iter()
                    .map(|v| v as usize)
                    .filter(|&v| {
                        (self.body.vertices[v][2] - z).abs() < 0.03
                            && matches!(self.region(v), Region::Torso | Region::Leg(_))
                    })
                    .collect();
                let under = near(&path.points, &skin);
                out.push(Cord {
                    path,
                    width: STRING,
                    rise: 0.5 * STRING,
                    under,
                });
            }
        };
        match g.cut {
            Cut::Bottom { leg, low, side, .. } if leg < BRIEFS && side < 1.0 => {
                around(f.waist_z - low.clamp(0.0, 1.0) * (f.waist_z - f.crotch_z));
            }
            Cut::Bra {
                cup,
                strap,
                band,
                halter,
                ..
            } => {
                let c = self.cups(cup);
                if BRA_BAND * band.clamp(0.0, 1.0) < CORD_MAX {
                    around(c.under);
                }
                let width = STRING + strap.clamp(0.0, 1.0) * (STRAP_WIDE - STRING);
                let rise = if width < CORD_MAX {
                    0.5 * width
                } else {
                    STRAP_RISE
                };
                let skin = self.upper_skin(c.under - 2.0 * CORD_MAX);
                let neck = self.head("Neck1");
                let lift = |v: usize| add(self.body.vertices[v], scale(normals[v], g.offset));
                for side in [-1.0, 1.0] {
                    let Some(a) = self.surface(&skin, side * c.x, c.top, true) else {
                        continue;
                    };
                    // Over the shoulder above the cup, down to the band;
                    // or around the side of the neck to its back.
                    let (via, end) = if halter {
                        (
                            vec![[side * (f.neck_radius + 0.01), neck[1], neck[2] + 0.01]],
                            self.surface(&skin, 0.0, neck[2], false),
                        )
                    } else {
                        (
                            vec![[side * c.x, neck[1], self.shoulder_at(c.x) + 2.0 * CORD_MAX]],
                            self.surface(&skin, side * c.x, c.under, false),
                        )
                    };
                    let Some(b) = end else { continue };
                    let mut pts = vec![lift(a)];
                    pts.extend(via);
                    pts.push(lift(b));
                    let cloud: Vec<V3> = skin.iter().map(|&v| self.body.vertices[v]).collect();
                    let ns: Vec<V3> = skin.iter().map(|&v| normals[v]).collect();
                    let path = cords::taut(&pts, &cloud, &ns, g.offset, CORD_STEP);
                    if path.points.len() > 2 {
                        let under = near(&path.points, &skin);
                        out.push(Cord {
                            path,
                            width,
                            rise,
                            under,
                        });
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// [`Frame::shoulder`].
    fn shoulder_line(&self) -> Vec<f64> {
        let half = self.head("LeftArm")[0].abs().max(1e-3);
        let mut top = vec![f64::NEG_INFINITY; SHOULDER_BINS];
        for v in super::skin_vertices(self.data) {
            let v = v as usize;
            if !matches!(self.region(v), Region::Torso | Region::Arm(_)) {
                continue;
            }
            let p = self.body.vertices[v];
            let k = (p[0].abs() / half * SHOULDER_BINS as f64) as usize;
            if k < SHOULDER_BINS {
                top[k] = top[k].max(p[2]);
            }
        }
        top
    }

    /// The top of the shoulder `x` (m) out from the middle.
    fn shoulder_at(&self, x: f64) -> f64 {
        let half = self.head("LeftArm")[0].abs().max(1e-3);
        let f =
            (x.abs() / half * SHOULDER_BINS as f64 - 0.5).clamp(0.0, (SHOULDER_BINS - 1) as f64);
        let k = (f.floor() as usize).min(SHOULDER_BINS - 2);
        let (a, b) = (self.frame.shoulder[k], self.frame.shoulder[k + 1]);
        if a.is_finite() && b.is_finite() {
            a + (f - k as f64) * (b - a)
        } else {
            self.frame.neck_z + NECK_RISE
        }
    }

    fn head(&self, n: &str) -> V3 {
        self.body.heads[self
            .data
            .bone_labels
            .iter()
            .position(|b| b == n)
            .unwrap_or(0)]
    }

    /// Region of a vertex from its dominant bone family.
    fn region(&self, v: usize) -> Region {
        self.region_at(self.body.vertices[v], &self.data.skin[v])
    }

    /// Region of a surface point `p` with skin weights `skin`.
    fn region_at(&self, p: V3, skin: &[(u32, f32)]) -> Region {
        let mut fam = [0f32; 5]; // torso, arm L/R, leg L/R are merged by side below
        let mut side_left = 0f32;
        for &(b, w) in skin {
            let n = self.data.bone_labels[b as usize].as_str();
            let i = if n.contains("Hand") || n.contains("Arm") || n.contains("Shoulder") {
                1
            } else if n.contains("Foot") || n.contains("Toe") {
                3
            } else if n.contains("Leg") || n.contains("Shin") {
                2
            } else if n.contains("Head")
                || n.contains("Jaw")
                || n.contains("Eye")
                || n.starts_with("Neck2")
            {
                4
            } else {
                0
            };
            fam[i] += w;
            if n.starts_with("Left") {
                side_left += w;
            }
        }
        let best = (0..5).max_by(|&a, &b| fam[a].total_cmp(&fam[b])).unwrap();
        let side = if side_left > 0.5 * fam[best] {
            "Left"
        } else {
            "Right"
        };
        match best {
            1 => Region::Arm(seg_t(
                p,
                self.head(&format!("{side}Arm")),
                self.head(&format!("{side}Hand")),
            )),
            2 => Region::Leg(seg_t(
                p,
                self.head(&format!("{side}Leg")),
                self.head(&format!("{side}Foot")),
            )),
            3 => Region::Foot,
            4 => Region::Head,
            _ => Region::Torso,
        }
    }

    /// How far inside `cut`'s coverage vertex `v` is (about meters; < 0
    /// outside). Heights are meters; the limb parameter counts
    /// [`LIMB_SCALE`] meters per unit. `margin` > 0 shrinks the coverage (for
    /// hiding the skin underneath).
    fn inside(&self, cut: &Cut, v: usize, margin: f64) -> f64 {
        self.inside_at(cut, self.body.vertices[v], &self.data.skin[v], margin)
    }

    /// [`Self::inside`] at a surface point `p` with skin weights `skin`.
    fn inside_at(&self, cut: &Cut, p: V3, skin: &[(u32, f32)], margin: f64) -> f64 {
        let f = &self.frame;
        let z = p[2];
        let r = self.region_at(p, skin);
        let limb = |limit: f64, t: f64| (limit - margin * 4.0 - t) * LIMB_SCALE;
        // Crew: around the base of the neck. A scoop drops away from the
        // neck's plane (Anny's forward is -Y), fading out toward the
        // shoulders.
        let neck_y = self.head("Neck1")[1];
        // The deepest scoop reaches the upper bust line (the armpits'
        // height, where tailors measure it): deeper bares the bust.
        // A scoop drops front and back alike (a tank's or a leotard's: the
        // straps the same over the shoulder; a back held at the collar
        // capped the shoulders to the arm).
        let half = self.head("LeftArm")[0].abs();
        // A shoulder strap's half width over each side, centered halfway
        // out to the shoulder joint: as said (spaghetti .. wide tank), else
        // narrower as the neckline is deeper. At least two cut-mesh edges
        // across (one wide, a spaghetti strap fell between the vertices and
        // vanished).
        let strap_w = |neck: f64, strap: Option<f64>| {
            match strap {
                Some(s) => 0.5 * (STRAP_THIN + s.clamp(0.0, 1.0) * (STRAP_WIDE - STRAP_THIN)),
                None => 0.025 - 0.013 * neck.clamp(0.0, 1.0),
            }
            .max(f.shoulder_edge)
        };
        let strap_x = half * 0.5;
        // The scoop is a U across the chest: deepest at the middle, rising
        // as an ellipse to the collar at the straps' inner edge. (Its depth
        // the same all across, the neckline was a flat-bottomed box and,
        // beside the straps, a ledge out to the armholes.) Full depth
        // anywhere in front of (or behind) the neck's own surface, none
        // over its middle plane (the shoulder tops): faded out further,
        // over 8 cm, the upper chest got a shallower scoop than the lower
        // and the U pinched to a V.
        // Where the body meets a strap, down from `top` toward the scoop's
        // bottom (`bottom`): a wide tank's on top, a spaghetti strap's at the
        // scoop's depth (a camisole's or a sundress's bodice runs straight
        // across, only its straps over the shoulders); a strap not said
        // meets it on top.
        let attach = |top: f64, bottom: f64, strap: Option<f64>| match strap {
            Some(s) => top - (1.0 - s.clamp(0.0, 1.0)) * (top - bottom).max(0.0),
            None => top,
        };
        let collar = f.neck_z + NECK_RISE;
        let scoop_bottom = |neck: f64| collar - neck * (collar - f.armpit_z).max(0.0);
        // The coverage below the neckline (m).
        let neckline = |neck: f64, strap: Option<f64>| {
            let off = ((neck_y - p[1]).abs() / f.neck_radius.max(1e-3)).clamp(0.0, 1.0);
            let bottom = scoop_bottom(neck);
            let top = attach(collar, bottom, strap);
            let inner = strap_x - strap_w(neck, strap);
            let scoop =
                outside_ellipse(p[0].abs() / inner.max(1e-3), top - z, (top - bottom) * off);
            (top - z).min(scoop) - margin
        };
        // The chest beside the armpit is skinned to the shoulder bones (the
        // arm's family) and, the arm hanging down in the rest pose, reads as
        // partway down the arm: inside the shoulder joints it is torso (a
        // top's or a strap's, it was left bare as an armhole).
        let r = match r {
            Region::Arm(_) if p[0].abs() < half * ARM_MEDIAL => Region::Torso,
            r => r,
        };
        // Before the shoulder joint, an arm-family vertex is the body's
        // (`body`, its torso coverage there); sleeveless, the coverage also
        // runs out evenly at the joint's plane across the arm (a field that
        // stepped from covered to OUTSIDE cut a sawtooth armhole along the
        // helper's triangles).
        let armhole = |sleeve: f64, t: f64, body: f64| {
            if sleeve > 0.0 {
                body
            } else {
                body.min(limb(0.0, t))
            }
        };
        // Sleeveless, the torso's coverage `body` bared past the shoulder
        // joint's plane across the arm, by the arm's share of the skin's
        // weights, faded in across the armhole from the straps to the joint:
        // as smooth as the weights. (Chosen by the bones' family, torso skin
        // stayed covered under the arm beside arm skin bared, and the
        // armhole's lower edge was ragged along the helper's triangles.)
        let bare_arms = |body: f64| {
            let total: f32 = skin.iter().map(|&(_, w)| w).sum();
            let arm: f32 = skin
                .iter()
                .filter(|&&(b, _)| {
                    let n = self.data.bone_labels[b as usize].as_str();
                    n.contains("Hand") || n.contains("Arm") || n.contains("Shoulder")
                })
                .map(|&(_, w)| w)
                .sum();
            let side = if p[0] * self.head("LeftArm")[0] > 0.0 {
                "Left"
            } else {
                "Right"
            };
            let t = seg_t(
                p,
                self.head(&format!("{side}Arm")),
                self.head(&format!("{side}Hand")),
            );
            let fade = ((p[0].abs() - strap_x) / (half - strap_x).max(1e-3)).clamp(0.0, 1.0);
            let a = (arm / total.max(1e-6)) as f64 * fade;
            body - a * (body - limb(0.0, t)).max(0.0)
        };
        // From the chest up, no higher than the top of the shoulder under
        // it (within an edge: the measured top is binned).
        let strap = |neck: f64, strap: Option<f64>| {
            (strap_w(neck, strap) - (p[0].abs() - strap_x).abs())
                .min(z - f.chest_z)
                .min(self.shoulder_at(p[0]) + f.shoulder_edge - z)
                - margin
        };
        // The neck's base is skinned partly to Neck2 (the head's family): a
        // neckline's cut there takes the torso's field, which already ends
        // below the collar. (Left OUTSIDE, the field jumped between
        // neighboring vertices and the strap and neckline edges scalloped
        // along the helper's triangles.)
        let necked = match r {
            Region::Head => Region::Torso,
            r => r,
        };
        // Sleeveless: the armhole leaves the strap's outer edge on top of
        // the shoulder, steeply, and curves level under the arm to the
        // armpit at the shoulder joint (a quarter ellipse); the body (`top`,
        // its neckline) below it, the strap over the shoulder. (Cut level at
        // the armpit, it bared the chest of a crew neck; the collar kept to
        // the arm, it capped the shoulders; a straight ramp met a scoop in a
        // ledge; from the collar's height, the shoulder sloping away below
        // it stayed covered beside the strap, every strap a wide one.)
        let sleeveless = |top: f64, neck: f64, wide: Option<f64>| {
            let outer = strap_x + strap_w(neck, wide);
            let start = attach(self.shoulder_at(outer), scoop_bottom(neck), wide);
            let s = ((half - p[0].abs()) / (half - outer).max(1e-3)).clamp(0.0, 1.0);
            let armhole = (start - z).min(outside_ellipse(s, start - z, start - f.armpit_z));
            top.min(armhole - margin).max(strap(neck, wide))
        };
        let top_bottom = |length: f64| {
            // 0 under the chest .. 0.5 waist .. 1 hips .. 1.4 upper thigh.
            let l = length.clamp(0.0, 1.6);
            let under_chest = f.chest_z - 0.05;
            let z = if l <= 0.5 {
                under_chest + (f.waist_z - under_chest) * (l / 0.5)
            } else if l <= 1.0 {
                f.waist_z + (f.hips_z - 0.06 - f.waist_z) * ((l - 0.5) / 0.5)
            } else {
                f.hips_z - 0.06 - (l - 1.0) * 0.4 * (f.hips_z - f.knee_z)
            };
            z + margin
        };
        // The leg openings: from the crotch's gusset up to the hip
        // bone at the side (halfway from the hip joint up to the
        // waist), steeply up the groin crease in front, low across
        // the seat behind (a full back), blended around the side.
        // Measured on the body, the same for torso and leg skin (cut
        // where the skin's bones changed family, the openings were
        // a ragged hem across the top of the thighs).
        // `high`: how far up the sides the openings run, 1 a leotard's
        // (to the hip bone) .. 0 none (straight across at the crotch).
        // `side`: the sides' height under `top` (1 as above .. 0 the
        // openings reach the top edge). `seat`: the back's cover (1 a full
        // seat .. 0 a thong's strip: the seat's ellipse no deeper than the
        // sides, a strip widening up from the crotch to a small triangle).
        let openings = |high: f64, side: f64, seat: f64, top: f64| {
            let hip = self.head("LeftLeg");
            let apex = f.crotch_z + high * (0.5 * (hip[2] + f.waist_z) - f.crotch_z);
            let apex = apex + (1.0 - side.clamp(0.0, 1.0)) * (top - apex).max(0.0);
            let depth = apex - f.crotch_z;
            let g = 0.5 * GUSSET;
            let u = ((p[0].abs() - g) / (f.hip_half - g).max(1e-3)).clamp(0.0, 1.0);
            let front = outside_ellipse(1.0 - u, z - f.crotch_z, depth);
            let seat = seat.clamp(0.0, 1.0);
            let full = (z - apex).max(-outside_ellipse(u, apex - z, depth * seat));
            let t = ((z - f.crotch_z) / (top - f.crotch_z).max(1e-3)).clamp(0.0, 1.0);
            let lo = THONG_LOW + seat * (g - THONG_LOW);
            let hi = THONG_TOP + seat * (f.hip_half - THONG_TOP);
            let strip = lo + t * (hi - lo) - p[0].abs();
            let back = full.max(strip);
            let w = (0.5 + 0.5 * (p[1] - hip[1]) / f.hip_depth).clamp(0.0, 1.0);
            // Down past the crotch's lowest point by a cut-mesh edge: cut at
            // it, the gusset's row under the crotch was clipped away and
            // the thighs' gap showed through between the panels. Under that
            // point, an arch up to the gusset's edges (the strip's, behind):
            // the inner thighs' skin runs on down beside the middle, and
            // cloth cut level followed it in two tabs.
            let across = g + w * (lo - g);
            let under = z - f.crotch_z + CUT_EDGE * (1.0 - p[0].abs() / across.max(1e-4)).max(0.0);
            (front + w * (back - front)).min(under) - margin
        };
        // A bottom's top edge: `low` of the way down from the waist to the
        // crotch.
        let top_edge = |low: f64| f.waist_z - low.clamp(0.0, 1.0) * (f.waist_z - f.crotch_z);
        match cut {
            Cut::Top {
                sleeve,
                length,
                neck,
                strap: wide,
                ..
            } => {
                let top = neckline(*neck, *wide);
                // Sleeveless: straps over the shoulders, the arms bare.
                let body = if *sleeve > 0.0 {
                    top
                } else {
                    sleeveless(top, *neck, *wide)
                };
                match necked {
                    Region::Torso | Region::Arm(_) if *sleeve <= 0.0 => {
                        bare_arms(body.min(z - top_bottom(*length)))
                    }
                    Region::Torso => body.min(z - top_bottom(*length)),
                    Region::Arm(t) if *sleeve > 0.0 && t >= 0.0 => limb(*sleeve, t).min(top),
                    Region::Arm(t) => armhole(*sleeve, t, body.min(z - top_bottom(*length))),
                    Region::Leg(t) if *length > 1.0 => limb((length - 1.0) * 0.5, t),
                    _ => OUTSIDE,
                }
            }
            Cut::Bottom {
                leg,
                low,
                side,
                back,
                ..
            } => {
                let top = top_edge(*low) - margin - z;
                let hem = match r {
                    Region::Torso => top,
                    // Past the ankle the hem is carried down ([`lengthen_legs`]).
                    Region::Leg(t) => limb(leg.min(1.0), t).min(top),
                    _ => return OUTSIDE,
                };
                // Shorter than briefs' straight hem round the thigh, the
                // legs leave by a leotard's openings (high at the sides, a
                // full seat behind), running further up the sides the
                // shorter the leg: from straight across at BRIEFS to a
                // leotard's at 0.
                if *leg < BRIEFS {
                    top.min(openings(
                        1.0 - (leg / BRIEFS).clamp(0.0, 1.0),
                        *side,
                        *back,
                        top_edge(*low),
                    ))
                } else {
                    hem
                }
            }
            Cut::Bodysuit => match necked {
                Region::Torso => neckline(0.0, None),
                Region::Arm(t) | Region::Leg(t) => limb(1.0, t),
                _ => OUTSIDE,
            },
            Cut::Leotard {
                sleeve,
                neck,
                strap: wide,
            } => {
                let top = neckline(*neck, *wide);
                // The collarbone and the chest beside the armpit belong to the
                // arm's family (Shoulder bones): before the shoulder joint
                // they are torso to a leotard; sleeveless leaves the arm bare.
                let legs = openings(1.0, 1.0, 1.0, f.waist_z);
                let body = if *sleeve > 0.0 {
                    top
                } else {
                    sleeveless(top, *neck, *wide)
                };
                match necked {
                    Region::Torso | Region::Leg(_) | Region::Arm(_) if *sleeve <= 0.0 => {
                        bare_arms(body.min(legs))
                    }
                    Region::Torso | Region::Leg(_) => body.min(legs),
                    Region::Arm(t) if *sleeve > 0.0 && t >= 0.0 => limb(*sleeve, t).min(top),
                    Region::Arm(t) => armhole(*sleeve, t, body.min(legs)),
                    _ => OUTSIDE,
                }
            }
            Cut::Overalls { leg, .. } => {
                // Bib and straps sit on the front / over the shoulders at a
                // share of the shoulder joints' half-width.
                let front = neck_y - p[1];
                let (bib_top, back_top) = self.overall_tops();
                let bib_x = half * 0.55;
                let bib = (bib_top - z).min(bib_x - p[0].abs()).min(front) - margin;
                let back = (back_top - z).min(-front) - margin;
                // The straps run from the bib's top corners over the shoulders
                // down to the back panel.
                let w = OVERALL_STRAP;
                let strap = (w - (p[0].abs() - (bib_x - w)).abs()).min(
                    z - if front > 0.0 {
                        bib_top - 0.02
                    } else {
                        back_top - 0.02
                    },
                ) - margin;
                let trousers = f.waist_z - margin - z;
                match r {
                    Region::Torso => trousers.max(bib).max(back).max(strap),
                    Region::Arm(t) if t < 0.05 => strap,
                    Region::Leg(t) => limb(*leg, t),
                    _ => OUTSIDE,
                }
            }
            Cut::Socks { height } => match r {
                Region::Foot => INSIDE,
                Region::Leg(t) => (t - socks_top(*height) - margin * 4.0) * LIMB_SCALE,
                _ => OUTSIDE,
            },
            Cut::Shoes { height } => match r {
                Region::Foot => INSIDE,
                Region::Leg(t) => (t - (1.0 - (0.04 + height * 0.5)) - margin * 4.0) * LIMB_SCALE,
                _ => OUTSIDE,
            },
            Cut::Dress {
                sleeve,
                neck,
                strap: wide,
                ..
            } => {
                let top = neckline(*neck, *wide);
                // Sleeveless, it hangs from straps: the bodice's edge runs
                // straight across above the bust (a sundress), not over the
                // shoulders (a shell top).
                let body = if *sleeve > 0.0 {
                    top
                } else {
                    sleeveless(top, *neck, *wide)
                };
                // Down under the skirt's waistband: no gap between them.
                let hem = z - (f.skirt_low - DRESS_OVERLAP) - margin;
                match necked {
                    Region::Torso | Region::Arm(_) if *sleeve <= 0.0 => bare_arms(body.min(hem)),
                    Region::Torso => body.min(hem),
                    Region::Arm(t) if *sleeve > 0.0 && t >= 0.0 => limb(*sleeve, t).min(top),
                    Region::Arm(t) => armhole(*sleeve, t, body.min(hem)),
                    _ => OUTSIDE,
                }
            }
            Cut::Bra {
                cup, shape, band, ..
            } => {
                // Each cup about the breast's apex: as wide as from the gore
                // to the apex, as deep below it (a breast's base is about
                // round), `cup` of that above; round, an ellipse, or a
                // triangle from the band up to a point over the apex.
                let c = self.cups(*cup);
                let (ax, az, rx, under) = (c.x, c.z, c.r, c.under);
                let front = neck_y - p[1] > 0.0;
                let bw = BRA_BAND * band.clamp(0.0, 1.0);
                let band = if bw >= CORD_MAX {
                    (under - z).min(z - (under - bw)) - margin
                } else {
                    OUTSIDE
                };
                let up = (c.top - az).max(1e-4);
                let dx = (p[0].abs() - ax) / rx;
                let dz = if z > az { (z - az) / up } else { (az - z) / rx };
                let round = (1.0 - dx.hypot(dz)) * rx;
                let tall = (c.top - under).max(1e-4);
                let triangle = (rx * (c.top - z) / tall - (p[0].abs() - ax).abs())
                    .min(z - under)
                    .min(c.top - z);
                let s = shape.clamp(0.0, 1.0);
                // The frame (the cradle) under round cups, from the band up
                // to the apexes across both cups: the cups' round bottoms sit
                // in it (on the band alone, open gaps showed between them).
                // Triangles stand on the band with flat bottoms: none.
                let (cups, cradle) = if front {
                    (
                        round + s * (triangle - round) - margin,
                        (under + (1.0 - s) * (az - under) - z)
                            .min(z - under)
                            .min(ax + rx - p[0].abs())
                            - margin,
                    )
                } else {
                    (OUTSIDE, OUTSIDE)
                };
                // The straps are cords of their own ([`cords`]).
                match necked {
                    Region::Torso => band.max(cups).max(cradle),
                    _ => OUTSIDE,
                }
            }
            Cut::Skirt { .. } | Cut::Hair { .. } => OUTSIDE,
        }
    }

    /// Overalls' bib top (the armpits' height, over the chest) and back
    /// panel top.
    fn overall_tops(&self) -> (f64, f64) {
        (self.frame.armpit_z, self.frame.waist_z + 0.1)
    }

    /// The skirt helper's top (its waistband's height).
    fn skirt_top(&self) -> f64 {
        self.data
            .base
            .group("helper-skirt")
            .map_or(self.frame.waist_z, |g| {
                g.faces
                    .iter()
                    .flatten()
                    .map(|&i| self.body.vertices[i as usize][2])
                    .fold(f64::NEG_INFINITY, f64::max)
            })
    }

    /// The skirt helper's waistband at its lowest (the band is not level:
    /// it rises behind): a bodice running under the skirt reaches below
    /// this, or the skin showed between them at the sides.
    fn skirt_top_low(&self) -> f64 {
        let Some(g) = self.data.base.group("helper-skirt") else {
            return self.frame.waist_z;
        };
        // The helper's rims: the edges of one face only.
        let mut uses: std::collections::HashMap<(u32, u32), u32> = Default::default();
        for f in &g.faces {
            for k in 0..f.len() {
                let (a, b) = (f[k], f[(k + 1) % f.len()]);
                *uses.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        let z = |i: u32| self.body.vertices[i as usize][2];
        let rim: Vec<f64> = uses
            .iter()
            .filter(|&(_, &n)| n == 1)
            .flat_map(|(&(a, b), _)| [z(a), z(b)])
            .collect();
        let top = self.skirt_top();
        let low = rim.iter().copied().fold(f64::INFINITY, f64::min);
        // The waistband's rim: those in the upper half between the hem and
        // the top.
        rim.into_iter()
            .filter(|&h| h > 0.5 * (top + low))
            .fold(top, f64::min)
    }

    fn covers(&self, cut: &Cut, v: usize, margin: f64) -> bool {
        self.inside(cut, v, margin) > 0.0
    }
}

/// How far (m, vertically) a point is outside an ellipse, its horizontal
/// semi-axis 1 (`u`, the point's distance across in it) and its vertical one
/// `depth` (`dz`, the point's below its top): covered outside it, bare
/// inside. A cut curve written as a height (`top - depth * sqrt(1 - u^2)`)
/// is the same curve, but its slope runs to infinity at the ellipse's side,
/// and the cut, interpolated linearly along the mesh's edges, wobbled there
/// at the edges' period.
fn outside_ellipse(u: f64, dz: f64, depth: f64) -> f64 {
    let depth = depth.max(1e-4);
    (u.hypot(dz / depth) - 1.0) * depth
}

/// A bra's gore (m): the strip of its frame between its cups.
const GORE: f64 = 0.02;
/// A bra's band (m): the strip round the chest under the cups.
const BRA_BAND: f64 = 0.025;
/// Where socks of `height` end up the leg (hip joint 0 .. ankle 1).
fn socks_top(height: f64) -> f64 {
    1.0 - (0.08 + height * 0.45)
}

/// A thigh-high stocking's welt (m): its top band's width.
const WELT: f64 = 0.05;
/// The cut mesh's edge (m): the helper's, subdivided once.
const CUT_EDGE: f64 = 0.01;
/// A string's width (m): a bikini's ties (5 to 8 mm).
const STRING: f64 = 0.006;
/// A strap's thickness (m): elastic strapping.
const STRAP_RISE: f64 = 0.0015;
/// Narrower than this (m, about two cut-mesh edges) a band is a cord of
/// its own, not cut from the shell.
const CORD_MAX: f64 = 0.012;
/// Spacing (m) of a cord's sections.
const CORD_STEP: f64 = 0.006;
/// A thong's back strip: its half width (m) at the crotch and under the
/// top edge.
const THONG_LOW: f64 = 0.008;
const THONG_TOP: f64 = 0.03;
/// A leotard's crotch gusset width (m).
const GUSSET: f64 = 0.06;
/// A bottom's leg below which the hem turns to a leotard's leg openings
/// (the straight hem round the thigh is boy shorts here).
const BRIEFS: f64 = 0.12;
/// Half the band (m) about the body's middle line, or the hip joints'
/// height, a pelvis measure takes its skin from.
const MIDLINE: f64 = 0.01;
/// Bins of [`Frame::shoulder`].
const SHOULDER_BINS: usize = 16;
/// A shoulder strap's width (m): spaghetti, and a wide tank's.
const STRAP_THIN: f64 = 0.01;
/// The widest strap held taut over the shoulder (of 0 spaghetti .. 1 wide
/// tank: 3 cm across); wider ones lie on it.
const TAUT_STRAP_MAX: f64 = 0.5;
const STRAP_WIDE: f64 = 0.05;
/// Meters per unit of a limb parameter (shoulder -> wrist, hip -> ankle) in
/// the coverage field.
const LIMB_SCALE: f64 = 0.25;
/// A crew neckline's height over the neck joint (meters): high enough that
/// the collar closes around the neck instead of cutting across the
/// shoulders.
const NECK_RISE: f64 = 0.025;
/// Skin is hidden only this far inside a cut (m): body triangles near the
/// neck are ~2 cm, and a hidden one must stay under the cloth whole.
const HIDE_MARGIN: f64 = 0.025;
/// Coverage of a region a cut never / always covers (meters).
const OUTSIDE: f64 = -0.05;
const INSIDE: f64 = 0.05;

/// A bra's cups (see [`Measure::cups`]): the apex's distance out from the
/// middle and height, the cups' radius, the band's top and the cups' top.
struct Cups {
    x: f64,
    z: f64,
    r: f64,
    under: f64,
    top: f64,
}

/// A cord of a garment (see [`Measure::cords`]).
struct Cord {
    path: cords::Path,
    width: f64,
    rise: f64,
    under: Vec<usize>,
}

/// A vertex of a cut layer: its blend of body vertices.
#[derive(Clone)]
struct Src {
    of: Stencil,
}

impl Src {
    /// The body vertex it leans on most.
    fn main(&self) -> usize {
        self.of
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |e| e.0 as usize)
    }
}

/// A helper mesh one subdivision step finer: its points (blends of body
/// vertices), UVs and triangles (4 per helper triangle).
struct Fine {
    points: Vec<Stencil>,
    uvs: Vec<[f64; 2]>,
    tris: Vec<[u32; 3]>,
    uv_tris: Vec<[u32; 3]>,
}

impl Fine {
    /// Each triangle split in four at its edges' midpoints: twice the
    /// resolution on the same surface (linear, so it stays on the surface
    /// the skin renders at).
    fn halved(self) -> Fine {
        let mut points = self.points;
        let mut uvs = self.uvs;
        let mut mids: std::collections::HashMap<(u32, u32), u32> = Default::default();
        let mut uv_mids: std::collections::HashMap<(u32, u32), u32> = Default::default();
        let mut mid = |a: u32, b: u32, points: &mut Vec<Stencil>| -> u32 {
            *mids.entry((a.min(b), a.max(b))).or_insert_with(|| {
                points.push(lerp_stencil(&points[a as usize], &points[b as usize], 0.5));
                (points.len() - 1) as u32
            })
        };
        let mut uv_mid = |a: u32, b: u32, uvs: &mut Vec<[f64; 2]>| -> u32 {
            *uv_mids.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let (x, y) = (uvs[a as usize], uvs[b as usize]);
                uvs.push([0.5 * (x[0] + y[0]), 0.5 * (x[1] + y[1])]);
                (uvs.len() - 1) as u32
            })
        };
        let mut tris = Vec::with_capacity(4 * self.tris.len());
        let mut uv_tris = Vec::with_capacity(4 * self.tris.len());
        for (t, u) in self.tris.iter().zip(&self.uv_tris) {
            let [a, b, c] = *t;
            let (ab, bc, ca) = (
                mid(a, b, &mut points),
                mid(b, c, &mut points),
                mid(c, a, &mut points),
            );
            let [ua, ub, uc] = *u;
            let (uab, ubc, uca) = (
                uv_mid(ua, ub, &mut uvs),
                uv_mid(ub, uc, &mut uvs),
                uv_mid(uc, ua, &mut uvs),
            );
            tris.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
            uv_tris.extend([
                [ua, uab, uca],
                [uab, ub, ubc],
                [uca, ubc, uc],
                [uab, ubc, uca],
            ]);
        }
        Fine {
            points,
            uvs,
            tris,
            uv_tris,
        }
    }
}

/// `tris` (body vertex ids) with corner UVs `uv_tris` (ids into `uvs`), one
/// Loop step smoother: the step the skin takes before it renders, so the
/// cloth lies on the same smooth surface. (Split at its edges' midpoints and
/// smoothed only after the cut, the cloth stayed on the helper's chords while
/// the skin's edge points bulged past them: the skin showed through along
/// every opening at the helper's edge period.)
fn smooth_split(n: usize, tris: &[[u32; 3]], uv_tris: &[[u32; 3]], uvs: &[[f64; 2]]) -> Fine {
    let sd = super::subdiv::loop_subdivide(n, tris, uvs.len(), uv_tris);
    Fine {
        points: sd.points,
        uvs: sd
            .attrs
            .iter()
            .map(|st| {
                st.iter().fold([0.0; 2], |o, &(i, w)| {
                    let x = uvs[i as usize];
                    [o[0] + w * x[0], o[1] + w * x[1]]
                })
            })
            .collect(),
        tris: sd.tris,
        uv_tris: sd.attr_tris,
    }
}

/// The blend `t` of the way from `a` to `b`.
fn lerp_stencil(a: &Stencil, b: &Stencil, t: f64) -> Stencil {
    let mut o: Stencil = a.iter().map(|&(i, w)| (i, w * (1.0 - t))).collect();
    for &(i, w) in b {
        match o.iter_mut().find(|e| e.0 == i) {
            Some(e) => e.1 += w * t,
            None => o.push((i, w * t)),
        }
    }
    o.retain(|e| e.1 > 0.0);
    o
}

/// `triangle` (corners `(vertex, uv)`, coverage `s`) clipped to `s >= 0`:
/// the kept polygon's corners as `(a, b, uv_a, uv_b, t)`, 0, 3 or 4 of them.
fn clip(c: [(u32, u32); 3], s: [f64; 3]) -> Vec<(u32, u32, u32, u32, f64)> {
    let mut out = Vec::with_capacity(4);
    for i in 0..3 {
        let j = (i + 1) % 3;
        if s[i] >= 0.0 {
            out.push((c[i].0, c[i].0, c[i].1, c[i].1, 0.0));
        }
        if (s[i] >= 0.0) != (s[j] >= 0.0) {
            // Ordered by vertex id so both triangles sharing the edge agree.
            let (lo, hi, sl, sh) = if c[i].0 < c[j].0 {
                (c[i], c[j], s[i], s[j])
            } else {
                (c[j], c[i], s[j], s[i])
            };
            out.push((lo.0, hi.0, lo.1, hi.1, sl / (sl - sh)));
        }
    }
    out
}

/// Which helper a cut is made from.
fn helper(cut: &Cut) -> &'static str {
    match cut {
        Cut::Skirt { .. } => "helper-skirt",
        Cut::Hair { .. } => "helper-hair",
        _ => "helper-tights",
    }
}

/// The built layer: vertices (Anny frame), UVs, triangles, skin.
#[derive(Clone)]
pub struct Built {
    pub positions: Vec<V3>,
    pub uvs: Vec<[f64; 2]>,
    pub tris: Vec<[u32; 3]>,
    pub skin: Vec<Vec<(u32, f32)>>,
    /// Where each vertex was cut from (weights over Anny vertices).
    pub anchor: Vec<Vec<(u32, f64)>>,
    /// Body triangles (indices into `AnnyData::tris`) this garment hides.
    pub hides: Vec<usize>,
    /// Per vertex: it hangs from the waist (a skirt's, a dress's skirt's)
    /// rather than lying on the body.
    pub hangs: Vec<bool>,
    /// Per vertex, positive on trim (a rim's strip, a cord, a stocking's
    /// welt) and negative on the cloth, a signed distance (m) where the
    /// two meet within a piece (so a split along it is a smooth seam). The
    /// cloth passes leave trim (the rims follow their edges,
    /// [`Built::follow_rims`]).
    pub trim: Vec<f64>,
    /// The cloth's edges' thickness strips.
    pub rims: Vec<Rim>,
}

/// One vertex of a cloth edge's thickness strip: the strip's top (a copy of
/// the edge's vertex `cloth`, its own so the cloth's shading stays its own)
/// and its bottom, `depth` (m) along `down` from it.
#[derive(Clone, Debug)]
pub struct Rim {
    pub cloth: u32,
    pub top: u32,
    pub bottom: u32,
    pub down: V3,
    pub depth: f64,
}

/// Inside this share of the shoulder joints' half-width, arm-skinned
/// vertices are the torso's.
const ARM_MEDIAL: f64 = 0.9;

/// An overall strap's half width (m).
const OVERALL_STRAP: f64 = 0.02;

/// How far (m) a dress's bodice runs on under its skirt's waistband.
const DRESS_OVERLAP: f64 = 0.03;

impl Built {
    /// `self` and `other` as one layer.
    fn join(mut self, other: Built) -> Built {
        let base = self.positions.len() as u32;
        self.positions.extend(other.positions);
        self.uvs.extend(other.uvs);
        self.tris
            .extend(other.tris.into_iter().map(|t| t.map(|i| i + base)));
        self.skin.extend(other.skin);
        self.anchor.extend(other.anchor);
        self.hangs.extend(other.hangs);
        self.trim.extend(other.trim);
        self.rims.extend(other.rims.into_iter().map(|r| Rim {
            cloth: r.cloth + base,
            top: r.top + base,
            bottom: r.bottom + base,
            ..r
        }));
        self.hides.extend(other.hides);
        self.hides.sort_unstable();
        self.hides.dedup();
        self
    }

    /// Per vertex: it moves as cloth (the cloth's own vertices, and each
    /// rim strip's top, one point with its edge's vertex).
    pub fn moves_as_cloth(&self) -> Vec<bool> {
        let mut m: Vec<bool> = self.trim.iter().map(|&t| t <= 0.0).collect();
        for r in &self.rims {
            m[r.top as usize] = true;
        }
        m
    }

    /// Vertex normals, smooth across the grain's seams: the cloth's
    /// vertices split there for their UVs take the faces of both sides (one
    /// side's alone left a crease down every seam). A rim's strip and the
    /// trim keep their own.
    pub fn normals(&self) -> Vec<V3> {
        let mut own = vec![[0.0; 3]; self.positions.len()];
        for t in &self.tris {
            let [a, b, c] = t.map(|i| self.positions[i as usize]);
            let f = cross(sub(b, a), sub(c, a));
            for &i in t {
                own[i as usize] = add(own[i as usize], f);
            }
        }
        let mut alone: Vec<bool> = self.trim.iter().map(|&t| t > 0.0).collect();
        for r in &self.rims {
            alone[r.top as usize] = true;
            alone[r.bottom as usize] = true;
        }
        let mut at: std::collections::HashMap<[u64; 3], V3> = Default::default();
        for (i, p) in self.positions.iter().enumerate() {
            if !alone[i] {
                let s = at.entry(p.map(f64::to_bits)).or_insert([0.0; 3]);
                *s = add(*s, own[i]);
            }
        }
        (0..self.positions.len())
            .map(|i| {
                let n = if alone[i] {
                    own[i]
                } else {
                    at[&self.positions[i].map(f64::to_bits)]
                };
                let l = norm(n);
                if l > 0.0 {
                    scale(n, 1.0 / l)
                } else {
                    [0.0, 0.0, 1.0]
                }
            })
            .collect()
    }

    /// The cloth's own triangles (no trim's).
    pub fn cloth_tris(&self) -> Vec<[u32; 3]> {
        self.tris
            .iter()
            .filter(|t| t.iter().all(|&v| self.trim[v as usize] <= 0.0))
            .copied()
            .collect()
    }

    /// Each rim's strip back on its cloth edge, after a cloth pass moved
    /// the edge.
    pub fn follow_rims(&mut self) {
        for r in &self.rims {
            let p = self.positions[r.cloth as usize];
            self.positions[r.top as usize] = p;
            self.positions[r.bottom as usize] = add(p, scale(r.down, r.depth));
        }
    }

    /// The layer cut in two along `field`'s zero level (one value per
    /// vertex): the pieces where it is positive and where it is not, each
    /// with every vertex (a piece's triangles use some). A cut edge gets a
    /// vertex where the field, linear along it, crosses zero, shared by the
    /// triangles on either side, so the seam is a smooth line rather than
    /// the triangles' steps.
    pub fn split(&self, field: &[f64]) -> (Built, Built) {
        let mut all = self.clone();
        let mut inside = Vec::new();
        let mut outside = Vec::new();
        let mut cuts: std::collections::HashMap<(u32, u32), u32> = Default::default();
        let mut cut = |all: &mut Built, a: u32, b: u32| -> u32 {
            let key = (a.min(b), a.max(b));
            if let Some(&v) = cuts.get(&key) {
                return v;
            }
            let (fa, fb) = (field[key.0 as usize], field[key.1 as usize]);
            let t = (fa / (fa - fb)).clamp(0.0, 1.0);
            let (i, j) = (key.0 as usize, key.1 as usize);
            let lerp = |x: f64, y: f64| x + (y - x) * t;
            let (pi, pj) = (all.positions[i], all.positions[j]);
            all.positions.push([0, 1, 2].map(|k| lerp(pi[k], pj[k])));
            let (ui, uj) = (all.uvs[i], all.uvs[j]);
            all.uvs.push([lerp(ui[0], uj[0]), lerp(ui[1], uj[1])]);
            let hangs = all.hangs[i] && all.hangs[j];
            all.hangs.push(hangs);
            let trim = lerp(all.trim[i], all.trim[j]);
            all.trim.push(trim);
            let mut skin: Vec<(u32, f32)> = Vec::new();
            for (list, w) in [(&all.skin[i], 1.0 - t), (&all.skin[j], t)] {
                for &(b, x) in list {
                    match skin.iter_mut().find(|e| e.0 == b) {
                        Some(e) => e.1 += x * w as f32,
                        None => skin.push((b, x * w as f32)),
                    }
                }
            }
            skin.retain(|e| e.1 > 1e-4);
            all.skin.push(skin);
            let mut anchor: Vec<(u32, f64)> = Vec::new();
            for (list, w) in [(&all.anchor[i], 1.0 - t), (&all.anchor[j], t)] {
                for &(v, x) in list {
                    match anchor.iter_mut().find(|e| e.0 == v) {
                        Some(e) => e.1 += x * w,
                        None => anchor.push((v, x * w)),
                    }
                }
            }
            all.anchor.push(anchor);
            let v = all.positions.len() as u32 - 1;
            cuts.insert(key, v);
            v
        };
        for t in &self.tris {
            let pos = t.map(|v| field[v as usize] > 0.0);
            let n = pos.iter().filter(|&&p| p).count();
            if n == 0 || n == 3 {
                (if n == 3 { &mut inside } else { &mut outside }).push(*t);
                continue;
            }
            // The vertex alone on its side first, the winding kept.
            let k = (0..3).find(|&k| pos[k] == (n == 1)).unwrap_or(0);
            let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            let ab = cut(&mut all, a, b);
            let ac = cut(&mut all, a, c);
            let (lone, rest) = if n == 1 {
                (&mut inside, &mut outside)
            } else {
                (&mut outside, &mut inside)
            };
            lone.push([a, ab, ac]);
            rest.push([ab, b, c]);
            rest.push([ab, c, ac]);
        }
        let mut a = all.clone();
        a.tris = inside;
        all.tris = outside;
        (a, all)
    }
}

/// The waist's height (Anny z) on `body`: its narrowest.
pub fn waist(data: &AnnyData, body: &Body) -> f64 {
    Measure::new(data, body).frame.waist_z
}

/// Whether a point (Anny frame) lies against the neck's base: within
/// [`NECK_HUG`] of the neck's surface, at or above the shoulders. Cloth
/// there follows the skin: taut, a strap's or a collar's edge spanned the
/// slope from the neck down to the shoulder and stood off it as a fin.
pub fn against_neck(data: &AnnyData, body: &Body) -> impl Fn(&V3) -> bool {
    let m = Measure::new(data, body);
    let neck = m.head("Neck1");
    let (r, low) = (m.frame.neck_radius + NECK_HUG, m.frame.armpit_z);
    move |p: &V3| p[2] > low && (p[0] - neck[0]).hypot(p[1] - neck[1]) < r
}

/// How far out from the neck's surface cloth keeps to it (m).
const NECK_HUG: f64 = 0.03;

/// The bust's apex on `body` (Anny frame).
pub fn bust(data: &AnnyData, body: &Body) -> V3 {
    Measure::new(data, body).frame.bust
}

/// The height (Anny z) of a skirt's waistband on `body`.
pub fn waistband(data: &AnnyData, body: &Body) -> f64 {
    Measure::new(data, body).skirt_top()
}

/// Overalls' strap vertices among a layer's `positions` (Anny frame): those
/// a strap alone covers (above the bib in front, above the back panel
/// behind); and the front's bound (a point with y below it is in front).
pub fn straps(data: &AnnyData, body: &Body, positions: &[V3]) -> (Vec<bool>, f64) {
    let m = Measure::new(data, body);
    let (bib_top, back_top) = m.overall_tops();
    let neck_y = m.head("Neck1")[1];
    let on = positions
        .iter()
        .map(|p| p[2] > if p[1] < neck_y { bib_top } else { back_top })
        .collect();
    (on, neck_y)
}

/// A sleeveless top's, dress's or leotard's strap vertices among a layer's
/// `positions` (Anny frame): those above where its straps meet its body
/// (there only straps are left), and the front's bound as [`straps`]'s.
/// None: no straps of their own (sleeves, or a strap not said: it meets the
/// body on top, a tank's shell).
pub fn strap_alone(
    data: &AnnyData,
    body: &Body,
    cut: &Cut,
    positions: &[V3],
) -> Option<(Vec<bool>, f64)> {
    if let Cut::Bra { cup, band, .. } = *cut {
        // Over the cups' tops in front, over the band behind.
        let m = Measure::new(data, body);
        let c = m.cups(cup);
        let band_top = c.under + (BRA_BAND * band.clamp(0.0, 1.0)).max(CORD_MAX);
        let neck_y = m.head("Neck1")[1];
        let on = positions
            .iter()
            .map(|p| p[2] > if p[1] < neck_y { c.top } else { band_top })
            .collect();
        return Some((on, neck_y));
    }
    let (sleeve, neck, wide) = match *cut {
        Cut::Top {
            sleeve,
            neck,
            strap,
            ..
        }
        | Cut::Dress {
            sleeve,
            neck,
            strap,
            ..
        }
        | Cut::Leotard {
            sleeve,
            neck,
            strap,
        } => (sleeve, neck, strap?),
        _ => return None,
    };
    // Sleeved, or a strap wide enough to lie on the shoulder (a tank's or
    // a leotard's: as wide as the shoulder's top, it follows the skin under
    // it; held taut as a band, its width stood off the trapezius as fins
    // and tore at the neck in clips).
    if sleeve > 0.0 || wide >= TAUT_STRAP_MAX {
        return None;
    }
    let m = Measure::new(data, body);
    let f = &m.frame;
    // As the cut's neckline: the collar, the scoop's bottom, and where a
    // strap of this width meets the body between them.
    let collar = f.neck_z + NECK_RISE;
    let bottom = collar - neck.clamp(0.0, 1.0) * (collar - f.armpit_z).max(0.0);
    let meets = collar - (1.0 - wide.clamp(0.0, 1.0)) * (collar - bottom).max(0.0);
    let on = positions.iter().map(|p| p[2] > meets).collect();
    Some((on, m.head("Neck1")[1]))
}

/// The height of one band of a skirt's cross-sections (m).
const BRIDGE_BAND: f64 = 0.02;

/// Push each point below `below` out to the convex hull of its height
/// band's points (in the ground plane, about `axis`): cloth hanging free
/// spans the hollows under it (between the legs) as a skirt does; above,
/// cloth is fitted.
fn bridge(points: &mut [V3], axis: [f64; 2], below: f64) -> Vec<bool> {
    let mut moved = vec![false; points.len()];
    use std::collections::HashMap;
    let band = |p: &V3| (p[2] / BRIDGE_BAND).floor() as i64;
    let mut bands: HashMap<i64, Vec<[f64; 2]>> = HashMap::new();
    for p in points.iter().filter(|p| p[2] < below) {
        bands
            .entry(band(p))
            .or_default()
            .push([p[0] - axis[0], p[1] - axis[1]]);
    }
    let hulls: HashMap<i64, Vec<[f64; 2]>> =
        bands.into_iter().map(|(k, pts)| (k, hull(pts))).collect();
    // Where the ray from the axis along unit `d` leaves band `k`'s hull.
    let exit = |k: i64, d: [f64; 2]| -> Option<f64> {
        let h = hulls.get(&k).filter(|h| h.len() >= 3)?;
        let mut out = None::<f64>;
        for i in 0..h.len() {
            let (a, b) = (h[i], h[(i + 1) % h.len()]);
            let e = [b[0] - a[0], b[1] - a[1]];
            let den = d[0] * e[1] - d[1] * e[0];
            if den.abs() < 1e-12 {
                continue;
            }
            let t = (a[0] * e[1] - a[1] * e[0]) / den;
            let u = (a[0] * d[1] - a[1] * d[0]) / den;
            if t > 0.0 && (-1e-9..=1.0 + 1e-9).contains(&u) {
                out = Some(out.map_or(t, |o: f64| o.max(t)));
            }
        }
        out
    };
    for (p, m) in points
        .iter_mut()
        .zip(moved.iter_mut())
        .filter(|(p, _)| p[2] < below)
    {
        let q = [p[0] - axis[0], p[1] - axis[1]];
        let r = q[0].hypot(q[1]);
        if r < 1e-9 {
            continue;
        }
        let d = [q[0] / r, q[1] / r];
        // Between the two nearest bands' hulls by height: one band's hull
        // alone stepped from band to band (a jagged seam down the gap).
        let x = p[2] / BRIDGE_BAND - 0.5;
        let k = x.floor() as i64;
        let f = x - x.floor();
        let hull_r = match (exit(k, d), exit(k + 1, d)) {
            (Some(a), Some(b)) => a + (b - a) * f,
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => continue,
        };
        if hull_r > r {
            *m = true;
            p[0] = axis[0] + d[0] * hull_r;
            p[1] = axis[1] + d[1] * hull_r;
        }
    }
    moved
}

/// Relaxation passes over a bridge's moved points.
const BRIDGE_RELAX: usize = 8;

/// [`bridge`], then the moved points relaxed toward their neighbours (and
/// bridged again): the legs' inner faces, both pushed out onto one stretch
/// of hull, landed in crossed order and folded (a jagged crease).
fn bridge_relaxed(points: &mut [V3], tris: &[[u32; 3]], axis: [f64; 2], below: f64) {
    let mut moved = bridge(points, axis, below);
    let mut nbrs: Vec<Vec<u32>> = vec![Vec::new(); points.len()];
    let mut edges: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            nbrs[a as usize].push(b);
            nbrs[b as usize].push(a);
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    // An open edge's vertices stay: relaxed, the edge drew in on itself (a
    // dress's bodice hem up off its skirt, the skin between showing).
    for (&(a, b), &n) in &edges {
        if n == 1 {
            moved[a as usize] = false;
            moved[b as usize] = false;
        }
    }
    for _ in 0..BRIDGE_RELAX {
        let before = points.to_vec();
        for (i, p) in points.iter_mut().enumerate() {
            if !moved[i] || nbrs[i].is_empty() {
                continue;
            }
            let n = nbrs[i].len() as f64;
            let mean = nbrs[i]
                .iter()
                .fold([0.0; 3], |s, &j| add(s, scale(before[j as usize], 1.0 / n)));
            *p = mean;
        }
        bridge(points, axis, below);
    }
}

/// The convex hull of points in the plane (Andrew's monotone chain),
/// counter-clockwise.
pub(crate) fn hull(mut pts: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let turn = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut h: Vec<[f64; 2]> = Vec::with_capacity(pts.len() * 2);
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &[f64; 2]>> = if pass == 0 {
            Box::new(pts.iter())
        } else {
            Box::new(pts.iter().rev())
        };
        for &p in it {
            while h.len() >= start + 2 && turn(h[h.len() - 2], h[h.len() - 1], p) <= 0.0 {
                h.pop();
            }
            h.push(p);
        }
        h.pop();
    }
    h
}

pub fn build(data: &AnnyData, body: &Body, g: &Garment, finer: bool) -> Option<Built> {
    if let Cut::Dress { length, flare, .. } = g.cut {
        // Only the skirt hangs: the bodice lies on the body, at the
        // helper's resolution (built finer, its hem bloused into a
        // crumpled ring over the waistband).
        let bodice = build_one(data, body, g, false);
        let skirt = build_one(
            data,
            body,
            &Garment {
                cut: Cut::Skirt { length, flare },
                ..g.clone()
            },
            finer,
        );
        return match (bodice, skirt) {
            (Some(b), Some(s)) => Some(b.join(s)),
            (b, s) => b.or(s),
        };
    }
    build_one(data, body, g, finer)
}

/// [`build`] for one layer (a dress's bodice or skirt, any other cut).
fn build_one(data: &AnnyData, body: &Body, g: &Garment, finer: bool) -> Option<Built> {
    let m = Measure::new(data, body);
    let f = &m.frame;
    let grp = data.base.group(helper(&g.cut))?;
    let (tris, uv_tris) = triangulate(&data.template, &grp.faces, Some(&grp.uv_faces));
    // Vertex selection.
    let lowest = grp
        .faces
        .iter()
        .flatten()
        .map(|&i| body.vertices[i as usize][2])
        .fold(f64::INFINITY, f64::min);
    // Signed coverage at a point of the helper with skin weights `skin`
    // (meters, >= 0 kept).
    let field = |p: V3, skin: &[(u32, f32)]| -> f64 {
        match &g.cut {
            Cut::Skirt { length, .. } => {
                p[2] - (f.waist_z + (f.ankle_z - 0.02 - f.waist_z) * length.clamp(0.1, 1.0) - 0.005)
            }
            Cut::Hair { length } => {
                // 0: above the ears .. 1: the whole shell (chest).
                let ears = f.head[2] + 0.02;
                // Below the chin, only what hangs behind the neck (Anny's
                // forward is -Y): long hair falls behind the shoulders.
                let chin = m.head("Neck2")[2];
                let behind = p[1] - (m.head("Neck2")[1] + 0.01);
                (p[2] - (ears + (lowest - ears) * length.clamp(0.0, 1.0) - 0.005))
                    .min((p[2] - chin).max(behind))
            }
            cut => m.inside_at(cut, p, skin, 0.0),
        }
    };
    // The helper subdivided once before the cut: the cut follows the
    // coverage field at twice the helper's resolution (on the helper's own
    // vertices, a strap narrower than one of its edges fell between them,
    // and the armholes and necklines were its polygon), on the surface the
    // skin renders at. The layer is not subdivided again.
    let fine = smooth_split(data.vertex_count(), &tris, &uv_tris, &data.uvs);
    // Cloth that drapes, finer again: a fold is no narrower than a few
    // edges, and light cloth folds tighter than the helper's resolution
    // draws (lawn's bending length is under the edge: it hung as a stiff
    // A-line).
    let fine = if finer { fine.halved() } else { fine };
    let s: Vec<f64> = fine
        .points
        .iter()
        .map(|st| {
            let p = mix(st, |i| body.vertices[i]);
            field(p, &merge(mix_skin(st, &data.skin)))
        })
        .collect();
    // Normals on the helper surface for inflation.
    let normals = vertex_normals(&body.vertices, &tris);
    let mut index = std::collections::HashMap::new();
    let mut out = Built {
        positions: Vec::new(),
        uvs: Vec::new(),
        tris: Vec::new(),
        skin: Vec::new(),
        anchor: Vec::new(),
        hides: Vec::new(),
        hangs: Vec::new(),
        trim: Vec::new(),
        rims: Vec::new(),
    };
    let mut src: Vec<Src> = Vec::new();
    for (t, ut) in fine.tris.iter().zip(&fine.uv_tris) {
        let corners = [(t[0], ut[0]), (t[1], ut[1]), (t[2], ut[2])];
        let poly = clip(corners, t.map(|v| s[v as usize]));
        let ids: Vec<u32> = poly
            .iter()
            .map(|&(a, b, ua, ub, k)| {
                // A cut point at an end is that vertex (no sliver).
                let (a, b, ua, ub, k) = if k <= 1e-4 {
                    (a, a, ua, ua, 0.0)
                } else if k >= 1.0 - 1e-4 {
                    (b, b, ub, ub, 0.0)
                } else {
                    (a, b, ua, ub, k)
                };
                *index.entry((a, b, ua, ub)).or_insert_with(|| {
                    let (ua, ub) = (fine.uvs[ua as usize], fine.uvs[ub as usize]);
                    src.push(Src {
                        of: lerp_stencil(&fine.points[a as usize], &fine.points[b as usize], k),
                    });
                    out.uvs
                        .push([ua[0] + k * (ub[0] - ua[0]), ua[1] + k * (ub[1] - ua[1])]);
                    (src.len() - 1) as u32
                })
            })
            .collect();
        for i in 1..ids.len().saturating_sub(1) {
            let tri = [ids[0], ids[i], ids[i + 1]];
            if tri[0] != tri[1] && tri[1] != tri[2] && tri[0] != tri[2] {
                out.tris.push(tri);
            }
        }
    }
    if out.tris.is_empty() {
        return None;
    }
    if !matches!(g.cut, Cut::Hair { .. }) {
        let (s, uvs, tris) = grain_uvs(&m, &g.cut, &src, &out.tris);
        (src, out.uvs, out.tris) = (s, uvs, tris);
    }
    // The cut vertices on the body, and their normals.
    let base: Vec<V3> = src
        .iter()
        .map(|s| mix(&s.of, |i| body.vertices[i]))
        .collect();
    out.anchor = src.iter().map(|s| s.of.clone()).collect();
    // Fit: offset along the normal, and the skirt's flare.
    for (s, &b) in src.iter().zip(&base) {
        let n = mix(&s.of, |i| normals[i]);
        let n = scale(n, 1.0 / norm(n).max(1e-12));
        out.positions.push(add(b, scale(n, g.offset)));
    }
    // A gusset spans the gap between the thighs level, under the crotch:
    // it does not follow the inner thighs' skin (or the helper's, across
    // the gap) down beside it (it hung there in two tabs).
    let gusset = match g.cut {
        Cut::Bottom { leg, .. } => leg < BRIEFS,
        Cut::Leotard { .. } => true,
        _ => false,
    };
    if gusset {
        let floor = f.crotch_z - g.offset;
        for p in &mut out.positions {
            if p[0].abs() < 0.5 * GUSSET && p[2] < floor {
                p[2] = floor;
            }
        }
    }
    if let Cut::Skirt { .. } | Cut::Dress { .. } = g.cut {
        // Cloth hangs across the legs, not into the gap between them (a
        // dress's bodice as its skirt: what of it covers the hips, else the
        // petticoat under it bridged out through it).
        bridge_relaxed(
            &mut out.positions,
            &out.tris,
            [m.head("Hips")[0], m.head("Hips")[1]],
            f.waist_z,
        );
    }
    if let Cut::Skirt { length, flare } = &g.cut {
        let axis = [m.head("Hips")[0], m.head("Hips")[1]];
        let hem = f.waist_z + (f.ankle_z - f.waist_z) * length.clamp(0.1, 1.0);
        for p in &mut out.positions {
            let t = ((f.waist_z - p[2]) / (f.waist_z - hem).max(1e-3)).clamp(0.0, 1.0);
            let k = 1.0 + flare * 0.9 * t * t;
            p[0] = axis[0] + (p[0] - axis[0]) * k;
            p[1] = axis[1] + (p[1] - axis[1]) * k;
        }
    }
    if let Cut::Bottom { ease, .. } | Cut::Overalls { ease, .. } = g.cut
        && ease > 0.0
    {
        for side in ["Left", "Right"] {
            straighten(&m, &src, &mut out.positions, side, ease);
        }
    }
    if let Cut::Top { ease, .. } = g.cut
        && ease > 0.0
    {
        hang_torso(&m, &src, &mut out.positions, g.offset, ease);
    }
    // Skin: the projected weights, smoothed for loose cloth; hair follows the head.
    out.skin = src
        .iter()
        .map(|s| merge(mix_skin(&s.of, &data.skin)))
        .collect();
    let bone = |n: &str| data.bone_labels.iter().position(|b| b == n).unwrap_or(0) as u32;
    match &g.cut {
        Cut::Hair { .. } => {
            let (head, neck, chest) = (bone("Head"), bone("Neck2"), bone("Chest"));
            for (i, b) in base.iter().enumerate() {
                let z = b[2];
                let t =
                    ((f.head[2] - z) / (f.head[2] - f.chest_z).max(1e-3)).clamp(0.0, 1.0) as f32;
                out.skin[i] = if t < 0.25 {
                    vec![(head, 1.0)]
                } else {
                    let a = ((t - 0.25) / 0.75).min(1.0);
                    vec![(head, 1.0 - a), (neck, 0.6 * a), (chest, 0.4 * a)]
                };
            }
        }
        Cut::Skirt { .. } => {
            let hips = bone("Hips");
            smooth_skin(&mut out.skin, &out.tris, 40);
            for (i, p) in out.positions.iter().enumerate() {
                // Near the waistband the hips dominate.
                let t =
                    ((f.waist_z - p[2]) / (f.waist_z - f.knee_z).max(1e-3)).clamp(0.0, 1.0) as f32;
                let keep = t.min(1.0);
                let mut s: Vec<(u32, f32)> =
                    out.skin[i].iter().map(|&(b, w)| (b, w * keep)).collect();
                s.push((hips, 1.0 - keep));
                out.skin[i] = merge(s);
            }
        }
        Cut::Dress { .. } => {
            // Under and at the skirt's waistband the bodice moves as the
            // waistband does (the hips), so the two never part; up to the
            // chest it turns back to the body's own weights.
            let hips = bone("Hips");
            let band = m.skirt_top();
            for (i, p) in out.positions.iter().enumerate() {
                let keep = ((p[2] - band) / (f.chest_z - band).max(1e-3)).clamp(0.0, 1.0) as f32;
                let mut s: Vec<(u32, f32)> =
                    out.skin[i].iter().map(|&(b, w)| (b, w * keep)).collect();
                s.push((hips, 1.0 - keep));
                out.skin[i] = merge(s);
            }
        }
        _ => {}
    }
    // Skin hidden under a fitted garment (never under hair or a skirt, nor
    // a dress's bodice below the waistband: the skirt there swings free).
    if !matches!(g.cut, Cut::Skirt { .. } | Cut::Hair { .. }) {
        let band = m.skirt_top();
        let dress = matches!(g.cut, Cut::Dress { .. });
        let covered: Vec<bool> = (0..data.vertex_count())
            .map(|v| {
                let p = body.vertices[v];
                // Nor the inner thighs about a gusset's bottom (it spans
                // the gap level, off the skin there: a cut edge's row up).
                let under_gusset =
                    gusset && p[2] < f.crotch_z + CUT_EDGE && p[0].abs() < 0.5 * GUSSET;
                m.covers(&g.cut, v, HIDE_MARGIN) && !(dress && p[2] < band) && !under_gusset
            })
            .collect();
        out.hides = data
            .tris
            .iter()
            .enumerate()
            .filter(|(_, t)| t.iter().all(|&v| covered[v as usize]))
            .map(|(i, _)| i)
            .collect();
    }
    if !matches!(g.cut, Cut::Hair { .. }) {
        smooth_rim(&mut out.positions, &out.tris);
    }
    out.trim = vec![-1.0; out.positions.len()];
    // A thigh-high's welt: the band round its top, knit solid (it holds the
    // stocking up), trim to the cloth.
    if let Cut::Socks { height } = g.cut
        && height > 1.0
    {
        // Each leg's top edge's height; the welt down WELT from it.
        let mut top = [f64::NEG_INFINITY; 2];
        let side = |p: V3| usize::from(p[0] > 0.0);
        for p in &out.positions {
            top[side(*p)] = top[side(*p)].max(p[2]);
        }
        for (t, p) in out.trim.iter_mut().zip(&out.positions) {
            *t = WELT - (top[side(*p)] - p[2]);
        }
    }
    // The cloth's edges down to the skin: cut from a shell `offset` off the
    // skin, an edge was a sheet's, floating over the skin (by 7 mm a tee's,
    // more a coat's); cloth has a thickness, and a fitted edge lies on the
    // skin. Not where the cloth hangs free (a skirt's hem).
    if !matches!(g.cut, Cut::Skirt { .. } | Cut::Hair { .. }) && g.offset > SKIN_GAP {
        let down: Vec<V3> = src
            .iter()
            .map(|s| {
                let n = mix(&s.of, |i| normals[i]);
                scale(n, -1.0 / norm(n).max(1e-12))
            })
            .collect();
        add_rims(&mut out, &down, g.offset - SKIN_GAP);
    }
    // Cords and narrow bands, their UVs at the cut's scale (the fabric's
    // tile wraps).
    let cords = m.cords(g);
    if !cords.is_empty() {
        let per_uv = uv_scale(&out);
        for c in cords {
            let rib = cords::ribbon(&c.path, c.width, c.rise);
            let first = out.positions.len() as u32;
            for ((p, arc), on) in rib.positions.iter().zip(&rib.arc).zip(&rib.on) {
                let v = c.under[*on];
                out.positions.push(*p);
                out.uvs.push([arc[0] / per_uv, arc[1] / per_uv]);
                out.skin.push(merge(data.skin[v].clone()));
                out.anchor.push(vec![(v as u32, 1.0)]);
            }
            out.trim
                .extend(std::iter::repeat_n(1.0, rib.positions.len()));
            out.tris
                .extend(rib.tris.iter().map(|t| t.map(|i| i + first)));
        }
    }
    out.hangs = vec![matches!(g.cut, Cut::Skirt { .. }); out.positions.len()];
    out.trim.resize(out.positions.len(), 1.0);
    Some(out)
}

/// How far (m) a rim's strip stops short of the skin (it would flicker
/// through it in the depth buffer at the skin itself).
const SKIN_GAP: f64 = 0.0005;

/// A thickness strip down each open edge of `b` (`down` per cut vertex:
/// into the body), `depth` deep. Edges are found on the welded surface (a
/// UV seam splits vertices that are one point, its edges no edge of the
/// cloth). Each strip is wound to face out from the cloth over its edge.
fn add_rims(b: &mut Built, down: &[V3], depth: f64) {
    let mut weld: std::collections::HashMap<[u64; 3], u32> = Default::default();
    let id: Vec<u32> = b
        .positions
        .iter()
        .map(|p| {
            let n = weld.len() as u32;
            *weld.entry(p.map(f64::to_bits)).or_insert(n)
        })
        .collect();
    let mut count: std::collections::HashMap<(u32, u32), u32> = Default::default();
    for t in &b.tris {
        for k in 0..3 {
            let (x, y) = (id[t[k] as usize], id[t[(k + 1) % 3] as usize]);
            *count.entry((x.min(y), x.max(y))).or_insert(0) += 1;
        }
    }
    let per_uv = uv_scale(b);
    let mut pair: std::collections::HashMap<u32, (u32, u32)> = Default::default();
    let cut = down.len();
    let mut strip = Vec::new();
    for t in b.tris.clone() {
        for k in 0..3 {
            let (a, c) = (t[k], t[(k + 1) % 3]);
            let (x, y) = (id[a as usize], id[c as usize]);
            if count[&(x.min(y), x.max(y))] != 1 || a as usize >= cut || c as usize >= cut {
                continue;
            }
            let mut ends = [(0u32, 0u32); 2];
            for (e, v) in [a, c].into_iter().enumerate() {
                ends[e] = *pair.entry(v).or_insert_with(|| {
                    let i = v as usize;
                    let (p, uv) = (b.positions[i], b.uvs[i]);
                    let (skin, anchor) = (b.skin[i].clone(), b.anchor[i].clone());
                    let top = b.positions.len() as u32;
                    b.positions.push(p);
                    b.positions.push(add(p, scale(down[i], depth)));
                    b.uvs.push(uv);
                    b.uvs.push([uv[0], uv[1] + depth / per_uv]);
                    for _ in 0..2 {
                        b.skin.push(skin.clone());
                        b.anchor.push(anchor.clone());
                        b.trim.push(1.0);
                    }
                    b.rims.push(Rim {
                        cloth: v,
                        top,
                        bottom: top + 1,
                        down: down[i],
                        depth,
                    });
                    (top, top + 1)
                });
            }
            // The edge runs a -> c with the cloth on its left seen from
            // outside: the strip (a, a', c') (a, c', c) faces away from it.
            let ([ta, ba], [tc, bc]) = ([ends[0].0, ends[0].1], [ends[1].0, ends[1].1]);
            strip.push([ta, ba, bc]);
            strip.push([ta, bc, tc]);
        }
    }
    b.tris.extend(strip);
}

/// Smooth a cut garment's open edges (neckline, armholes, hems) along
/// themselves. The cut follows its curve across each triangle, but where
/// the curve bends against the mesh (a neckline meeting a strap) it wobbled
/// at the edges' own period, a scallop. Two binomial passes along the edge
/// (each rim vertex to (prev + 2 self + next) / 4) blur over about one edge
/// length, the mesh's own resolution: the scallop goes, a curve of radius R
/// moves in by about edge^2 / 2R (under a millimetre). Corners (a vertex
/// with other than two rim neighbors) stay.
fn smooth_rim(positions: &mut [V3], tris: &[[u32; 3]]) {
    // Weld by position (UV seams split vertices that are one point).
    let mut weld: std::collections::HashMap<[u64; 3], usize> = Default::default();
    let point: Vec<usize> = positions
        .iter()
        .map(|p| {
            let n = weld.len();
            *weld.entry(p.map(f64::to_bits)).or_insert(n)
        })
        .collect();
    let mut edges: std::collections::HashMap<(usize, usize), u32> = Default::default();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (point[t[k] as usize], point[t[(k + 1) % 3] as usize]);
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let mut next: Vec<Vec<usize>> = vec![Vec::new(); weld.len()];
    for (&(a, b), &n) in &edges {
        if n == 1 && a != b {
            next[a].push(b);
            next[b].push(a);
        }
    }
    let mut at = vec![[0.0; 3]; weld.len()];
    for (i, &w) in point.iter().enumerate() {
        at[w] = positions[i];
    }
    for _ in 0..2 {
        let prev = at.clone();
        for (w, nb) in next.iter().enumerate() {
            if let [a, b] = nb[..] {
                at[w] = scale(add(add(prev[a], prev[b]), scale(prev[w], 2.0)), 0.25);
            }
        }
    }
    for (i, &w) in point.iter().enumerate() {
        positions[i] = at[w];
    }
}

/// Leg-parameter bins of the mean garment radius in [`straighten`].
const LEG_BINS: usize = 32;
/// Where the straight lower leg takes its width (leg parameter: hip 0,
/// ankle 1), and where the straightening fades in above it.
const KNEE_T: f64 = 0.48;
const STRAIGHT_FROM: f64 = 0.3;
/// Extra room (radius, m) a fully eased leg gets: a straight trouser's
/// thigh ease, 10 to 12 cm of circumference over the body's.
const EASE_GAP: f64 = 0.018;

/// Hang `side`'s trouser leg straight below the knee: each leg vertex moves
/// radially off the bone axis so the mean radius at its height goes toward
/// the knee's (by `ease`), keeping the cross-section's shape.
fn straighten(m: &Measure, src: &[Src], pos: &mut [V3], side: &str, ease: f64) {
    let other = if side == "Left" { "Right" } else { "Left" };
    let axis = |s: &str| (m.head(&format!("{s}Leg")), m.head(&format!("{s}Foot")));
    let (a, b) = axis(side);
    let (oa, ob) = axis(other);
    let near = |p: V3, a: V3, b: V3| {
        let t = seg_t(p, a, b);
        let c = add(a, scale(sub(b, a), t));
        (t, c, norm(sub(p, c)))
    };
    // This leg's vertices: in a leg region and nearer this bone than the other.
    let members: Vec<(usize, f64, V3, f64)> = src
        .iter()
        .enumerate()
        .filter(|(_, s)| matches!(m.region(s.main()), Region::Leg(_)))
        .filter_map(|(i, _)| {
            let (t, c, r) = near(pos[i], a, b);
            (r <= near(pos[i], oa, ob).2 && r > 1e-6).then_some((i, t, c, r))
        })
        .collect();
    let bin = |t: f64| t.clamp(0.0, 1.0) * (LEG_BINS - 1) as f64;
    let mut sum = [0.0; LEG_BINS];
    let mut cnt = [0.0; LEG_BINS];
    for &(_, t, _, r) in &members {
        let k = bin(t).round() as usize;
        sum[k] += r;
        cnt[k] += 1.0;
    }
    // Empty bins take the nearest filled one.
    let filled: Vec<usize> = (0..LEG_BINS).filter(|&k| cnt[k] > 0.0).collect();
    if filled.is_empty() {
        return;
    }
    let mean: Vec<f64> = (0..LEG_BINS)
        .map(|k| {
            let j = *filled.iter().min_by_key(|&&j| j.abs_diff(k)).unwrap();
            sum[j] / cnt[j]
        })
        .collect();
    let rbar = |t: f64| {
        let x = bin(t);
        let k = (x.floor() as usize).min(LEG_BINS - 2);
        let f = x - k as f64;
        mean[k] + f * (mean[k + 1] - mean[k])
    };
    let smooth = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    let knee = rbar(KNEE_T);
    for (i, t, c, _) in members {
        let rb = rbar(t);
        let w = smooth((t - STRAIGHT_FROM) / (KNEE_T - STRAIGHT_FROM));
        let straight = rb + w * (knee.max(rb) - rb);
        let room = smooth(t / STRAIGHT_FROM) * EASE_GAP;
        let target = rb + ease * (straight - rb + room);
        pos[i] = add(c, scale(sub(pos[i], c), target / rb.max(1e-6)));
    }
}

/// A pattern's semi-fitted ease at the bust: the garment's chest
/// circumference over the body's (m), 10 cm (fitted is under it, loose
/// 13 to 20 cm, oversized past 20 cm).
const CHEST_EASE: f64 = 0.10;

/// Hang a top's body from the bust and shoulder blades: below the armpits
/// each torso vertex moves out from the body's middle toward the convex hull
/// of every section of the body between it and the armpits (cloth falls
/// straight down off what stands out above it, pulled round by its own
/// circumference), all the way at `ease` 1; with the chest ease spread round
/// as room (`ease` times [`CHEST_EASE`]), fading in from the armpits to the
/// bust and out toward the crotch (the legs keep the body's shape).
fn hang_torso(m: &Measure, src: &[Src], pos: &mut [V3], offset: f64, ease: f64) {
    let f = &m.frame;
    let (top, low) = (f.armpit_z, f.crotch_z);
    let members: Vec<usize> = (0..pos.len())
        .filter(|&i| {
            matches!(m.region(src[i].main()), Region::Torso) && pos[i][2] < top && pos[i][2] > low
        })
        .collect();
    let Some(bottom) = members.iter().map(|&i| pos[i][2]).min_by(f64::total_cmp) else {
        return;
    };
    // Sections every cut edge's length down from the armpits.
    let n = ((top - bottom) / CUT_EDGE).ceil() as usize + 2;
    let zs: Vec<f64> = (0..n).map(|k| top - k as f64 * CUT_EDGE).collect();
    let sections = m.sections(&zs);
    let centre = |pts: &[[f64; 2]]| {
        let s = pts.iter().fold([0.0; 2], |s, p| [s[0] + p[0], s[1] + p[1]]);
        [
            s[0] / pts.len().max(1) as f64,
            s[1] / pts.len().max(1) as f64,
        ]
    };
    let mut hulls: Vec<Vec<[f64; 2]>> = Vec::with_capacity(n);
    let mut centres: Vec<[f64; 2]> = Vec::with_capacity(n);
    for sec in &sections {
        let mut pts = hulls.last().cloned().unwrap_or_default();
        pts.extend_from_slice(sec);
        centres.push(if sec.is_empty() {
            centres.last().copied().unwrap_or([0.0; 2])
        } else {
            centre(sec)
        });
        hulls.push(hull(pts));
    }
    // How far along a ray from `c` the hull reaches (its farthest crossing).
    let reach = |h: &[[f64; 2]], c: [f64; 2], d: [f64; 2]| -> Option<f64> {
        let mut best: Option<f64> = None;
        for k in 0..h.len() {
            let (a, b) = (h[k], h[(k + 1) % h.len()]);
            let e = [b[0] - a[0], b[1] - a[1]];
            let den = d[0] * e[1] - d[1] * e[0];
            if den.abs() < 1e-12 {
                continue;
            }
            let w = [a[0] - c[0], a[1] - c[1]];
            let t = (w[0] * e[1] - w[1] * e[0]) / den;
            let u = (w[0] * d[1] - w[1] * d[0]) / den;
            if t > 0.0 && (0.0..=1.0).contains(&u) {
                best = Some(best.map_or(t, |x: f64| x.max(t)));
            }
        }
        best
    };
    let smooth = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    let hang = ease.min(1.0);
    let room = ease * CHEST_EASE / std::f64::consts::TAU;
    for i in members {
        let z = pos[i][2];
        let x = ((top - z) / CUT_EDGE).clamp(0.0, (n - 2) as f64);
        let k = x.floor() as usize;
        let u = x - k as f64;
        let c = [
            centres[k][0] + u * (centres[k + 1][0] - centres[k][0]),
            centres[k][1] + u * (centres[k + 1][1] - centres[k][1]),
        ];
        let v = [pos[i][0] - c[0], pos[i][1] - c[1]];
        let r = (v[0] * v[0] + v[1] * v[1]).sqrt();
        if r < 1e-6 {
            continue;
        }
        let d = [v[0] / r, v[1] / r];
        let (Some(a), Some(b)) = (reach(&hulls[k], c, d), reach(&hulls[k + 1], c, d)) else {
            continue;
        };
        let out = (a + u * (b - a) + offset).max(r);
        let fade = smooth((top - z) / (top - f.bust[2]).max(1e-3))
            * smooth((z - low) / (f.hips_z - low).max(1e-3));
        let target = r + fade * (hang * (out - r) + room);
        pos[i][0] = c[0] + d[0] * target;
        pos[i][1] = c[1] + d[1] * target;
    }
}

/// A piece of cloth's grain: its lengthwise thread runs along `axis`
/// (down the body, down a leg or an arm), wrapped round it from `seam`.
struct Grain {
    origin: V3,
    axis: V3,
    seam: V3,
    across: V3,
}

impl Grain {
    fn new(origin: V3, axis: V3, seam: V3) -> Self {
        let axis = scale(axis, 1.0 / norm(axis).max(1e-12));
        let seam = sub(seam, scale(axis, dot(seam, axis)));
        let seam = scale(seam, 1.0 / norm(seam).max(1e-12));
        let across = crate::anny::geom::cross(axis, seam);
        Grain {
            origin,
            axis,
            seam,
            across,
        }
    }

    /// `p`'s angle round the axis (0 opposite the seam, +-pi on it), its
    /// distance from the axis and its height along it.
    fn polar(&self, p: V3) -> (f64, f64, f64) {
        let w = sub(p, self.origin);
        let h = dot(w, self.axis);
        let q = sub(w, scale(self.axis, h));
        (dot(q, self.across).atan2(-dot(q, self.seam)), norm(q), h)
    }
}

/// The cloth's UVs in meters on its pieces, as a garment is cut: the
/// lengthwise grain down the body and the limbs, the crosswise grain round
/// them (arc length), seamed up the left side, the inside of each leg and
/// under each arm, and where a sleeve meets the body; trousers' legs run
/// up to the waist, seamed at the middle front and back. (The body's own UV
/// atlas turns and scales the fabric's weave and print by its islands.)
/// Vertices on a seam are split, one per piece side. Returns the new
/// sources, UVs and triangles.
fn grain_uvs(
    m: &Measure,
    cut: &Cut,
    src: &[Src],
    tris: &[[u32; 3]],
) -> (Vec<Src>, Vec<[f64; 2]>, Vec<[u32; 3]>) {
    let f = &m.frame;
    let pos: Vec<V3> = src
        .iter()
        .map(|s| mix(&s.of, |i| m.body.vertices[i]))
        .collect();
    let hips = m.head("Hips");
    let limb = |a: &str, b: &str, seam: V3| Grain::new(m.head(a), sub(m.head(b), m.head(a)), seam);
    let grains = [
        Grain::new([hips[0], hips[1], 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]),
        limb("LeftArm", "LeftHand", [0.0, 0.0, -1.0]),
        limb("RightArm", "RightHand", [0.0, 0.0, -1.0]),
        limb("LeftLeg", "LeftFoot", [-1.0, 0.0, 0.0]),
        limb("RightLeg", "RightFoot", [1.0, 0.0, 0.0]),
    ];
    let trousers =
        matches!(*cut, Cut::Bottom { leg, .. } | Cut::Overalls { leg, .. } if leg >= BRIEFS);
    // Cloth round each leg on its own; a skirt, a dress, a top's hem or a
    // brief is one piece round both, on the body's grain.
    let legged = trousers || matches!(*cut, Cut::Socks { .. } | Cut::Shoes { .. } | Cut::Bodysuit);
    let shoulder_x = m.head("LeftArm")[0].abs();
    let piece = |i: usize| -> usize {
        let left = pos[i][0] > 0.0;
        match m.region(src[i].main()) {
            // The sleeve from the armhole: upright through the shoulder
            // joint (the shoulder cap and the chest under it are the body's).
            Region::Arm(_) if pos[i][0].abs() > shoulder_x => {
                if left {
                    1
                } else {
                    2
                }
            }
            Region::Leg(_) | Region::Foot if legged => {
                if left {
                    3
                } else {
                    4
                }
            }
            _ if trousers && pos[i][2] < f.waist_z => {
                if left {
                    3
                } else {
                    4
                }
            }
            _ => 0,
        }
    };
    let pieces: Vec<usize> = (0..pos.len()).map(piece).collect();
    let mut index: std::collections::HashMap<(u32, usize, i32), u32> = Default::default();
    let (mut out_src, mut uvs, mut out_tris) = (Vec::new(), Vec::new(), Vec::new());
    for t in tris {
        let c = t.map(|v| pieces[v as usize]);
        let p = if c[1] == c[2] { c[1] } else { c[0] };
        let g = &grains[p];
        let polar = t.map(|v| g.polar(pos[v as usize]));
        let tri = [0, 1, 2].map(|k| {
            let (th, r, h) = polar[k];
            // Unwrapped to the first corner's side of the seam.
            let turn = ((polar[0].0 - th) / std::f64::consts::TAU).round() as i32;
            *index.entry((t[k], p, turn)).or_insert_with(|| {
                out_src.push(src[t[k] as usize].clone());
                uvs.push([(th + turn as f64 * std::f64::consts::TAU) * r, h]);
                (out_src.len() - 1) as u32
            })
        });
        out_tris.push(tri);
    }
    (out_src, uvs, out_tris)
}

/// The heel girth (m) of the foot on `side` ("Left", "Right"): round the
/// back of the heel and the front of the ankle (the instep), the loop a
/// trouser leg's opening must pass for the foot to go through it.
fn heel_girth(m: &Measure, side: &str) -> Option<f64> {
    let f = &m.frame;
    let sign = if side == "Left" { 1.0 } else { -1.0 };
    let foot: Vec<V3> = super::skin_vertices(m.data)
        .into_iter()
        .map(|v| v as usize)
        .filter(|&v| {
            let p = m.body.vertices[v];
            p[0] * sign > 0.0
                && matches!(m.region(v), Region::Foot | Region::Leg(_))
                && p[2] < f.ankle_z + 0.5 * (f.knee_z - f.ankle_z)
        })
        .map(|v| m.body.vertices[v])
        .collect();
    // Anny faces -Y: the heel's back is the largest y below the ankle, the
    // instep the smallest y at the ankle's height.
    let heel = foot
        .iter()
        .filter(|p| p[2] < f.ankle_z)
        .copied()
        .max_by(|a, b| a[1].total_cmp(&b[1]))?;
    let instep = foot
        .iter()
        .filter(|p| (p[2] - f.ankle_z).abs() < CUT_EDGE)
        .copied()
        .min_by(|a, b| a[1].total_cmp(&b[1]))?;
    let along = sub(instep, heel);
    let up = scale(along, 1.0 / norm(along).max(1e-9));
    let n = cross(up, [1.0, 0.0, 0.0]);
    let n = scale(n, 1.0 / norm(n).max(1e-9));
    let slab: Vec<[f64; 2]> = foot
        .iter()
        .filter(|p| dot(sub(**p, heel), n).abs() < 0.5 * CUT_EDGE)
        .map(|p| {
            let q = sub(*p, heel);
            [q[0], dot(q, up)]
        })
        .collect();
    let h = hull(slab);
    (h.len() >= 3).then(|| {
        (0..h.len())
            .map(|i| {
                let (a, b) = (h[i], h[(i + 1) % h.len()]);
                (b[0] - a[0]).hypot(b[1] - a[1])
            })
            .sum()
    })
}

/// Trousers past the ankle (`leg` over 1): each leg's hem carried straight
/// down `(leg - 1)` of the leg's length (hip joint to ankle), opening out
/// to at least the foot's heel girth (narrower, they would not go on) so
/// the cloth can fall over the foot; the hem's thickness strip moves to the
/// new edge. The added length starts slack, gathered under the hem (laid
/// out it went through the foot), at its full length in the returned rest
/// positions: draped, it falls over the foot, and what the floor stops
/// bunches (the break, a stack). The vertices below the knee, as cloth to
/// drape, the knee's height and the rest positions.
pub fn lengthen_legs(
    data: &AnnyData,
    body: &Body,
    g: &Garment,
    b: &mut Built,
) -> Option<(Vec<bool>, f64, Vec<V3>)> {
    let Cut::Bottom { leg, .. } = g.cut else {
        return None;
    };
    if leg <= 1.0 || b.rims.is_empty() {
        return None;
    }
    let m = Measure::new(data, body);
    let f = &m.frame;
    let extra = (leg - 1.0) * (f.hips_z - f.ankle_z);
    let cloth_tri: Vec<bool> = b
        .tris
        .iter()
        .map(|t| t.iter().all(|&v| b.trim[v as usize] <= 0.0))
        .collect();
    // The hem: rims' edge vertices below the knee.
    let mut hem: std::collections::HashMap<u32, usize> = Default::default();
    for (k, r) in b.rims.iter().enumerate() {
        if b.positions[r.cloth as usize][2] < f.knee_z {
            hem.insert(r.cloth, k);
        }
    }
    if hem.is_empty() {
        return None;
    }
    // Its edges, as the cloth's triangles run them (one triangle each).
    let mut uses: std::collections::HashMap<(u32, u32), (u32, u32, usize)> = Default::default();
    for (t, &c) in b.tris.iter().zip(&cloth_tri) {
        if !c {
            continue;
        }
        for k in 0..3 {
            let (a, bb) = (t[k], t[(k + 1) % 3]);
            let e = uses.entry((a.min(bb), a.max(bb))).or_insert((a, bb, 0));
            e.2 += 1;
        }
    }
    let edges: Vec<(u32, u32)> = uses
        .values()
        .filter(|&&(a, bb, n)| n == 1 && hem.contains_key(&a) && hem.contains_key(&bb))
        .map(|&(a, bb, _)| (a, bb))
        .collect();
    if edges.is_empty() {
        return None;
    }
    let mean_edge = edges
        .iter()
        .map(|&(a, bb)| norm(sub(b.positions[a as usize], b.positions[bb as usize])))
        .sum::<f64>()
        / edges.len() as f64;
    let rings = ((extra / mean_edge.max(1e-3)).ceil() as usize).max(1);
    let opening = |side: &str| heel_girth(&m, side).map_or(0.0, |c| c / std::f64::consts::TAU);
    let open = [opening("Left"), opening("Right")];
    let ankle = [m.head("LeftFoot"), m.head("RightFoot")];
    // Each hem vertex's column down: its rings' vertices.
    let mut column: std::collections::HashMap<u32, Vec<u32>> = Default::default();
    let mut rest = b.positions.clone();
    let mut hem_v: Vec<u32> = hem.keys().copied().collect();
    hem_v.sort_unstable();
    for &c in &hem_v {
        let p = b.positions[c as usize];
        let side = usize::from(p[0] <= 0.0);
        let axis = ankle[side];
        let (dx, dy) = (p[0] - axis[0], p[1] - axis[1]);
        let r = dx.hypot(dy).max(1e-6);
        let wide = open[side].max(r);
        let mut col = Vec::with_capacity(rings);
        for k in 1..=rings {
            let s = k as f64 / rings as f64;
            let rk = r + (wide - r) * s;
            let q = [
                axis[0] + dx / r * rk,
                axis[1] + dy / r * rk,
                p[2] - extra * s,
            ];
            let i = b.positions.len() as u32;
            rest.push(q);
            b.positions.push([p[0], p[1], p[2] - CUT_EDGE * s]);
            let [u, v] = b.uvs[c as usize];
            // The leg's grain runs v down the leg.
            b.uvs.push([u, v + extra * s]);
            b.skin.push(b.skin[c as usize].clone());
            b.anchor.push(b.anchor[c as usize].clone());
            b.hangs.push(b.hangs[c as usize]);
            b.trim.push(b.trim[c as usize]);
            col.push(i);
        }
        column.insert(c, col);
    }
    for &(a, bb) in &edges {
        let (ca, cb) = (&column[&a], &column[&bb]);
        let (mut pa, mut pb) = (a, bb);
        for k in 0..rings {
            let (na, nb) = (ca[k], cb[k]);
            b.tris.push([pb, pa, na]);
            b.tris.push([pb, na, nb]);
            pa = na;
            pb = nb;
        }
    }
    for (&c, &k) in &hem {
        b.rims[k].cloth = *column[&c].last().unwrap_or(&c);
    }
    b.follow_rims();
    let below = b.positions.iter().map(|p| p[2] < f.knee_z).collect();
    Some((below, f.knee_z, rest))
}

/// Combine duplicate bones and renormalize.
fn merge(s: Vec<(u32, f32)>) -> Vec<(u32, f32)> {
    let mut acc: Vec<(u32, f32)> = Vec::new();
    for (b, w) in s {
        if let Some(e) = acc.iter_mut().find(|e| e.0 == b) {
            e.1 += w;
        } else {
            acc.push((b, w));
        }
    }
    acc.retain(|e| e.1 > 1e-4);
    let sum: f32 = acc.iter().map(|e| e.1).sum::<f32>().max(1e-9);
    acc.iter_mut().for_each(|e| e.1 /= sum);
    acc
}

/// Laplacian smoothing of skin weights over a mesh (loose cloth bridges the
/// legs instead of tearing between them).
fn smooth_skin(skin: &mut [Vec<(u32, f32)>], tris: &[[u32; 3]], iters: usize) {
    let n = skin.len();
    let mut nbr: Vec<Vec<u32>> = vec![Vec::new(); n];
    for t in tris {
        for c in 0..3 {
            let (a, b) = (t[c], t[(c + 1) % 3]);
            if !nbr[a as usize].contains(&b) {
                nbr[a as usize].push(b);
                nbr[b as usize].push(a);
            }
        }
    }
    for _ in 0..iters {
        let prev = skin.to_vec();
        for v in 0..n {
            let mut s: Vec<(u32, f32)> = prev[v].iter().map(|&(b, w)| (b, 0.5 * w)).collect();
            let k = nbr[v].len().max(1) as f32;
            for &u in &nbr[v] {
                s.extend(prev[u as usize].iter().map(|&(b, w)| (b, 0.5 * w / k)));
            }
            skin[v] = merge(s);
        }
    }
}

/// Distance helper used by callers to size UV tiling: mean 3D edge length
/// over mean UV edge length of a built layer.
pub fn uv_scale(b: &Built) -> f64 {
    let (mut l3, mut l2) = (0.0, 0.0);
    for t in &b.tris {
        for c in 0..3 {
            let (a, bb) = (t[c] as usize, t[(c + 1) % 3] as usize);
            l3 += norm(sub(b.positions[a], b.positions[bb]));
            let (u, w) = (b.uvs[a], b.uvs[bb]);
            l2 += ((u[0] - w[0]).powi(2) + (u[1] - w[1]).powi(2)).sqrt();
        }
    }
    l3 / l2.max(1e-12)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two legs' circles side by side: a point in the gap between them goes
    /// out to the line across their fronts; points on the outside stay.
    #[test]
    fn bridge_spans_the_gap_between_legs() {
        let mut pts: Vec<V3> = Vec::new();
        for cx in [-0.1, 0.1] {
            for k in 0..32 {
                let a = std::f64::consts::TAU * k as f64 / 32.0;
                pts.push([cx + 0.08 * a.cos(), 0.08 * a.sin(), 0.5]);
            }
        }
        // In the gap, front (-Y) of the axis.
        pts.push([0.0, -0.02, 0.5]);
        // The left leg's outermost point.
        let outside = pts[16];
        bridge(&mut pts, [0.0, 0.0], 1.0);
        let gap = pts[pts.len() - 1];
        assert!((gap[1] + 0.08).abs() < 1e-6, "{gap:?}");
        assert!((pts[16][0] - outside[0]).abs() < 1e-9);
    }
}
