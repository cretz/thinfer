//! Garments and hair cut from MakeHuman's helper shells. The helpers (a full
//! tights suit, a long tube skirt, a long hair shell) are part of the base
//! mesh, so every phenotype and local change already reshapes them: a
//! garment refits any body exactly. Pieces are cut where a signed coverage
//! field (body region, height and a limb parameter measured on the shaped
//! body's bones) crosses zero, so hems run straight across triangles instead
//! of along their edges; then inflated along the normals and skinned from the
//! body's weights (smoothed for loose cloth).

use serde::{Deserialize, Serialize};

use super::vertex_normals;
use crate::anny::AnnyData;
use crate::anny::geom::{V3, add, dot, norm, scale, sub};
use crate::anny::mesh::triangulate;
use crate::anny::model::Body;

/// What a garment is.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Cut {
    /// Upper body. `sleeve`: 0 sleeveless .. 0.3 short .. 0.55 elbow .. 1
    /// wrist. `length`: 0 cropped .. 0.5 waist .. 1 hips .. 1.4 upper thigh.
    /// `neck`: 0 crew .. 1 deep scoop.
    Top { sleeve: f64, length: f64, neck: f64 },
    /// Lower body from the waist. `leg`: 0.12 briefs .. 0.35 shorts .. 0.6
    /// knee .. 1 ankle. `ease`: 0 skin-tight .. 0.6 regular jeans .. 1
    /// straight trousers .. 1.5 baggy (below the knee the leg hangs straight
    /// instead of following the calf).
    Bottom {
        leg: f64,
        #[serde(default)]
        ease: f64,
    },
    /// From the waist down: `length` 0.25 mini .. 0.5 knee .. 0.75 midi .. 1
    /// ankle; `flare` 0 straight .. 1 full.
    Skirt { length: f64, flare: f64 },
    /// Neck to ankles and wrists.
    Bodysuit,
    /// Feet and up the shin: `height` 0 ankle socks .. 1 knee.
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
}

/// Body measurements on the shaped rest body (Anny frame, Z up).
struct Frame {
    hips_z: f64,
    waist_z: f64,
    chest_z: f64,
    neck_z: f64,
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

fn seg_t(p: V3, a: V3, b: V3) -> f64 {
    let ab = sub(b, a);
    dot(sub(p, a), ab) / dot(ab, ab).max(1e-12)
}

impl<'a> Measure<'a> {
    fn new(data: &'a AnnyData, body: &'a Body) -> Self {
        let h = |n: &str| body.heads[data.bone_labels.iter().position(|b| b == n).unwrap_or(0)];
        let frame = Frame {
            hips_z: h("Hips")[2],
            waist_z: h("Spine1")[2] + 0.35 * (h("Spine2")[2] - h("Spine1")[2]),
            chest_z: h("Chest")[2],
            neck_z: h("Neck1")[2],
            head: h("Head"),
            knee_z: h("LeftShin")[2],
            ankle_z: h("LeftFoot")[2],
        };
        Self { data, body, frame }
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
        let p = self.body.vertices[v];
        let mut fam = [0f32; 5]; // torso, arm L/R, leg L/R are merged by side below
        let mut side_left = 0f32;
        for &(b, w) in &self.data.skin[v] {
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
        let f = &self.frame;
        let z = self.body.vertices[v][2];
        let r = self.region(v);
        let limb = |limit: f64, t: f64| (limit - margin * 4.0 - t) * LIMB_SCALE;
        // Crew: around the base of the neck. A scoop drops the front only
        // (Anny's forward is -Y), fading out toward the shoulders.
        let neck_y = self.head("Neck1")[1];
        let p = self.body.vertices[v];
        let neckline = |neck: f64| {
            let front = ((neck_y - p[1]) / 0.08).clamp(0.0, 1.0);
            f.neck_z + NECK_RISE - neck * front * (f.neck_z - f.chest_z) * 0.9 - margin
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
        match cut {
            Cut::Top {
                sleeve,
                length,
                neck,
            } => {
                let top = neckline(*neck) - z;
                match r {
                    Region::Torso => top.min(z - top_bottom(*length)),
                    Region::Arm(t) => {
                        // Sleeveless still covers the shoulder cap.
                        let s = if *sleeve > 0.0 {
                            limb(*sleeve, t)
                        } else {
                            limb(0.08, t)
                        };
                        s.min(top)
                    }
                    Region::Leg(t) if *length > 1.0 => limb((length - 1.0) * 0.5, t),
                    _ => OUTSIDE,
                }
            }
            Cut::Bottom { leg, .. } => match r {
                Region::Torso => f.waist_z - margin - z,
                Region::Leg(t) => limb(*leg, t),
                _ => OUTSIDE,
            },
            Cut::Bodysuit => match r {
                Region::Torso => neckline(0.0) - z,
                Region::Arm(t) | Region::Leg(t) => limb(1.0, t),
                _ => OUTSIDE,
            },
            Cut::Socks { height } => match r {
                Region::Foot => INSIDE,
                Region::Leg(t) => (t - (1.0 - (0.08 + height * 0.45)) - margin * 4.0) * LIMB_SCALE,
                _ => OUTSIDE,
            },
            Cut::Shoes { height } => match r {
                Region::Foot => INSIDE,
                Region::Leg(t) => (t - (1.0 - (0.04 + height * 0.5)) - margin * 4.0) * LIMB_SCALE,
                _ => OUTSIDE,
            },
            Cut::Skirt { .. } | Cut::Hair { .. } => OUTSIDE,
        }
    }

    fn covers(&self, cut: &Cut, v: usize, margin: f64) -> bool {
        self.inside(cut, v, margin) > 0.0
    }
}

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

/// A vertex of a cut layer: helper vertex `a`, or the point `t` of the way
/// from `a` to `b` where the coverage crosses zero.
#[derive(Clone, Copy)]
struct Src {
    a: usize,
    b: usize,
    t: f64,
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
pub struct Built {
    pub positions: Vec<V3>,
    pub uvs: Vec<[f64; 2]>,
    pub tris: Vec<[u32; 3]>,
    pub skin: Vec<Vec<(u32, f32)>>,
    /// Where each vertex was cut from (weights over Anny vertices).
    pub anchor: Vec<Vec<(u32, f64)>>,
    /// Body triangles (indices into `AnnyData::tris`) this garment hides.
    pub hides: Vec<usize>,
}

/// Cut, fit and skin `g` on `body`.
pub fn build(data: &AnnyData, body: &Body, g: &Garment) -> Option<Built> {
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
    // Signed coverage per helper vertex (meters, >= 0 kept).
    let field = |v: usize| -> f64 {
        let p = body.vertices[v];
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
            cut => m.inside(cut, v, 0.0),
        }
    };
    let mut s = vec![OUTSIDE; data.vertex_count()];
    for &v in grp.faces.iter().flatten() {
        s[v as usize] = field(v as usize);
    }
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
    };
    let mut src: Vec<Src> = Vec::new();
    for (t, ut) in tris.iter().zip(&uv_tris) {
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
                    let (ua, ub) = (data.uvs[ua as usize], data.uvs[ub as usize]);
                    src.push(Src {
                        a: a as usize,
                        b: b as usize,
                        t: k,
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
    // The cut vertices on the body, and their normals.
    let lerp = |a: V3, b: V3, t: f64| add(a, scale(sub(b, a), t));
    let base: Vec<V3> = src
        .iter()
        .map(|s| lerp(body.vertices[s.a], body.vertices[s.b], s.t))
        .collect();
    out.anchor = src
        .iter()
        .map(|s| {
            if s.a == s.b {
                vec![(s.a as u32, 1.0)]
            } else {
                vec![(s.a as u32, 1.0 - s.t), (s.b as u32, s.t)]
            }
        })
        .collect();
    // Fit: offset along the normal, and the skirt's flare.
    for (s, &b) in src.iter().zip(&base) {
        let n = lerp(normals[s.a], normals[s.b], s.t);
        let n = scale(n, 1.0 / norm(n).max(1e-12));
        let mut p = add(b, scale(n, g.offset));
        if let Cut::Skirt { length, flare } = &g.cut {
            let hem = f.waist_z + (f.ankle_z - f.waist_z) * length.clamp(0.1, 1.0);
            let t = ((f.waist_z - p[2]) / (f.waist_z - hem).max(1e-3)).clamp(0.0, 1.0);
            let axis = [m.head("Hips")[0], m.head("Hips")[1]];
            let k = 1.0 + flare * 0.9 * t * t;
            p[0] = axis[0] + (p[0] - axis[0]) * k;
            p[1] = axis[1] + (p[1] - axis[1]) * k;
        }
        out.positions.push(p);
    }
    if let Cut::Bottom { ease, .. } = g.cut
        && ease > 0.0
    {
        for side in ["Left", "Right"] {
            straighten(&m, &src, &mut out.positions, side, ease);
        }
    }
    // Skin: the projected weights, smoothed for loose cloth; hair follows the head.
    out.skin = src
        .iter()
        .map(|s| {
            if s.t == 0.0 {
                return data.skin[s.a].clone();
            }
            let w = |v: usize, k: f64| data.skin[v].iter().map(move |&(b, w)| (b, w * k as f32));
            merge(w(s.a, 1.0 - s.t).chain(w(s.b, s.t)).collect())
        })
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
        _ => {}
    }
    // Skin hidden under a fitted garment (never under hair or a skirt).
    if !matches!(g.cut, Cut::Skirt { .. } | Cut::Hair { .. }) {
        let covered: Vec<bool> = (0..data.vertex_count())
            .map(|v| m.covers(&g.cut, v, HIDE_MARGIN))
            .collect();
        out.hides = data
            .tris
            .iter()
            .enumerate()
            .filter(|(_, t)| t.iter().all(|&v| covered[v as usize]))
            .map(|(i, _)| i)
            .collect();
    }
    Some(out)
}

/// Leg-parameter bins of the mean garment radius in [`straighten`].
const LEG_BINS: usize = 32;
/// Where the straight lower leg takes its width (leg parameter: hip 0,
/// ankle 1), and where the straightening fades in above it.
const KNEE_T: f64 = 0.48;
const STRAIGHT_FROM: f64 = 0.3;
/// Extra room a fully eased leg gets (meters).
const EASE_GAP: f64 = 0.012;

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
        .filter(|(_, s)| matches!(m.region(s.a), Region::Leg(_)))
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
