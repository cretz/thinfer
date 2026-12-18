//! Game-ready characters: an Anny body on the SOMA rig, baked to a skinned
//! glTF mesh (UV seams split, 4 influences, ARKit face morph targets), with
//! Kimodo motions retargeted onto it as glTF animations. CPU only.
//!
//! Frames: Anny's rest body lives in its own frame (Z up, -Y forward,
//! meters), but its SOMA rig poses into SOMA's frame (Y up, +Z forward; the
//! T-pose references are SOMA world orientations), which Kimodo and glTF
//! share. Kimodo's local rotations are world-aligned deltas from that T-pose:
//! exactly Anny's `local-ref` deltas, unchanged.

pub mod atlas;
pub mod beard;
pub mod cloth;
pub mod cords;
pub mod correctives;
pub mod definition;
pub mod difflocks;
pub mod dinov2;
pub mod drape;
pub mod duet;
pub mod eye_tissue;
pub mod face;
pub mod garment;
pub mod gltf;
pub mod graph;
pub mod groom;
pub mod hair;
pub mod held;
pub mod jiggle;
pub mod locks;
pub mod proxy;
pub mod safehair;
pub mod safehair_refine;
pub mod skirt;
pub mod stock;
pub mod strand_curl;
pub mod straps;
pub mod subdiv;
pub mod surface;
pub mod tail;
pub mod talk;
pub mod views;
pub mod wind;

use crate::anny::geom::{I3, M3, V3, add, cross, dot, mat_mul, mat_vec, norm, quat, scale, sub};
use crate::anny::model::{Body, Rigid, pose};
use crate::anny::{AnnyData, FACIAL_ACTIONS};
use crate::kimodo::motion::Motion;
use atlas::{Sheet, SkinAtlas};

/// Anny -> SOMA / glTF frame (-90 degrees about X).
pub const ANNY_TO_SOMA: M3 = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]];

/// A shaped character at rest, ready to export or animate.
pub struct Rest<'a> {
    pub data: &'a AnnyData,
    pub body: Body,
    /// Anny-frame height (z) of the soles: the ground plane.
    pub ground: f64,
    /// The body's skin weights as exported: Anny's, plus any rig of the
    /// character's own (a bust's soft tissue).
    pub skin: Vec<Vec<(u32, f32)>>,
}

impl<'a> Rest<'a> {
    pub fn new(data: &'a AnnyData, body: Body) -> Self {
        let skin = skin_vertices(data);
        let ground = skin
            .iter()
            .map(|&v| body.vertices[v as usize][2])
            .fold(f64::INFINITY, f64::min);
        Self {
            data,
            body,
            ground,
            skin: data.skin.clone(),
        }
    }

    fn bone(&self, name: &str) -> usize {
        self.data
            .bone_labels
            .iter()
            .position(|b| b == name)
            .unwrap_or(0)
    }

    /// Anny -> glTF placement (frame change, soles on y = 0).
    fn to_gltf(&self, p: V3) -> V3 {
        let q = mat_vec(&ANNY_TO_SOMA, p);
        [q[0], q[1] - self.ground, q[2]]
    }

    fn rigid_to_gltf(&self, x: &Rigid) -> Rigid {
        Rigid {
            r: mat_mul(&ANNY_TO_SOMA, &x.r),
            t: self.to_gltf(x.t),
        }
    }

    /// Per-frame bone deltas putting `motion` on this body: Kimodo's local
    /// rotations as they are, the hips path scaled by the leg-length ratio to
    /// Kimodo's skeleton, then grounded on the contact frames.
    pub fn retarget(&self, motion: &Motion) -> Vec<Vec<Rigid>> {
        use crate::kimodo::skeleton::{JOINT_NAMES, NEUTRAL77};
        let k = |n: &str| JOINT_NAMES.iter().position(|j| *j == n).unwrap();
        let leg_k = (NEUTRAL77[k("Hips")][1] - NEUTRAL77[k("LeftFoot")][1]
            + NEUTRAL77[k("Hips")][1]
            - NEUTRAL77[k("RightFoot")][1])
            / 2.0;
        let h = &self.body.heads;
        let leg_a = (h[self.bone("Hips")][2] - h[self.bone("LeftFoot")][2]
            + h[self.bone("Hips")][2]
            - h[self.bone("RightFoot")][2])
            / 2.0;
        let s = leg_a / leg_k;
        let nb = self.data.bone_count();
        let mut frames: Vec<Vec<Rigid>> = motion
            .local
            .iter()
            .zip(&motion.root)
            .map(|(local, root)| {
                let mut d = vec![Rigid::IDENTITY; nb];
                d[0].t = scale(*root, s);
                for (j, l) in local.iter().enumerate() {
                    d[j + 1].r = *l;
                }
                d
            })
            .collect();
        // Ground: the soles of contacting feet sit on the floor.
        let feet = [
            (["LeftFoot", "LeftToeBase", "LeftToeEnd"], [0usize, 1]),
            (["RightFoot", "RightToeBase", "RightToeEnd"], [2, 3]),
        ];
        let on_skin = skin_vertex_set(self.data);
        let foot_verts: Vec<Vec<u32>> = feet
            .iter()
            .map(|(bones, _)| {
                let ids: Vec<u32> = bones.iter().map(|b| self.bone(b) as u32).collect();
                (0..self.data.vertex_count() as u32)
                    .filter(|&v| {
                        self.data.skin[v as usize]
                            .iter()
                            .map(|&(b, w)| if ids.contains(&b) { w } else { 0.0 })
                            .sum::<f32>()
                            > 0.5
                    })
                    .filter(|v| on_skin.contains(v))
                    .collect()
            })
            .collect();
        let mut lows = Vec::new();
        for (t, d) in frames.iter().enumerate() {
            let c = motion.contacts[t];
            if !c.iter().any(|&x| x) {
                continue;
            }
            let (_, tr) = pose(self.data, &self.body, d);
            for (f, (_, cidx)) in feet.iter().enumerate() {
                if cidx.iter().any(|&i| c[i]) {
                    let low = foot_verts[f]
                        .iter()
                        .map(|&v| {
                            let p = self.body.vertices[v as usize];
                            let mut o = [0.0; 3];
                            for &(b, w) in &self.data.skin[v as usize] {
                                o = add(o, scale(tr[b as usize].apply(p), w as f64));
                            }
                            o[1]
                        })
                        .fold(f64::INFINITY, f64::min);
                    lows.push(low);
                }
            }
        }
        if !lows.is_empty() {
            lows.sort_by(f64::total_cmp);
            let shift = lows[lows.len() / 2];
            for d in &mut frames {
                d[0].t[1] -= shift;
            }
        }
        frames
    }
}

/// Vertices of the rendered skin (the `body` group).
pub fn skin_vertices(data: &AnnyData) -> Vec<u32> {
    let mut v: Vec<u32> = data
        .base
        .group("body")
        .map(|g| g.faces.iter().flatten().copied().collect())
        .unwrap_or_default();
    v.sort_unstable();
    v.dedup();
    v
}

fn skin_vertex_set(data: &AnnyData) -> std::collections::HashSet<u32> {
    skin_vertices(data).into_iter().collect()
}

/// Column-major 4x4 of a rigid transform.
fn mat4(x: &Rigid) -> [f32; 16] {
    let mut m = [0f32; 16];
    for c in 0..3 {
        for r in 0..3 {
            m[c * 4 + r] = x.r[r][c] as f32;
        }
    }
    for r in 0..3 {
        m[12 + r] = x.t[r] as f32;
    }
    m[15] = 1.0;
    m
}

/// Groups of the base mesh, by material, with skin-binding overrides.
pub struct Part {
    pub name: &'static str,
    pub groups: &'static [&'static str],
    /// Bind every vertex rigidly to this bone (eyes, teeth).
    pub rigid: Option<&'static str>,
    /// The skin triangles of this texture sheet.
    pub sheet: Sheet,
}

/// Template vertices fixed to the skull (the upper teeth): no face unit
/// moves them, nor what is fitted to them. (The face unit targets carry the
/// upper teeth partway with the jaw: open, they sank into the mouth as one
/// wall.)
fn skull_vertices(data: &AnnyData) -> std::collections::HashSet<u32> {
    BODY_PARTS
        .iter()
        .filter(|p| p.rigid == Some("Head"))
        .flat_map(|p| p.groups.iter())
        .filter_map(|g| data.base.group(g))
        .flat_map(|g| g.faces.iter().flatten().copied())
        .collect()
}

/// The body parts every character has.
pub const BODY_PARTS: [Part; 8] = [
    Part {
        name: "skin",
        groups: &["body"],
        rigid: None,
        sheet: Sheet::Body,
    },
    Part {
        name: "head",
        groups: &["body"],
        rigid: None,
        sheet: Sheet::Head,
    },
    Part {
        name: "eye_l",
        groups: &["helper-l-eye"],
        rigid: Some("LeftEye"),
        sheet: Sheet::Body,
    },
    Part {
        name: "eye_r",
        groups: &["helper-r-eye"],
        rigid: Some("RightEye"),
        sheet: Sheet::Body,
    },
    Part {
        name: "teeth_upper",
        groups: &["helper-upper-teeth"],
        rigid: Some("Head"),
        sheet: Sheet::Body,
    },
    Part {
        name: "teeth_lower",
        groups: &["helper-lower-teeth"],
        rigid: Some("Jaw"),
        sheet: Sheet::Body,
    },
    Part {
        name: "tongue",
        groups: &["helper-tongue"],
        rigid: None,
        sheet: Sheet::Body,
    },
    Part {
        name: "eyelashes",
        groups: &[
            "helper-l-eyelashes-1",
            "helper-l-eyelashes-2",
            "helper-r-eyelashes-1",
            "helper-r-eyelashes-2",
        ],
        rigid: None,
        sheet: Sheet::Body,
    },
];

/// A material slot's texture and look, supplied by the caller.
pub struct Look {
    pub material: gltf::Material,
    /// PNG/JPEG bytes of the base color texture, if any.
    pub texture: Option<Vec<u8>>,
    /// PNG/JPEG bytes of a tangent-space normal map, if any.
    pub normal: Option<Vec<u8>>,
    /// PNG/JPEG bytes of a glTF metallic-roughness map (roughness in G).
    pub roughness: Option<Vec<u8>>,
}

impl Look {
    /// The glTF material, its textures embedded in `g`.
    fn emit(&self, g: &mut gltf::Gltf, name: &str) -> usize {
        let mut m = self.material.clone();
        if let Some(png) = &self.texture {
            m.texture = Some(g.png_texture(png, name));
        }
        if let Some(png) = &self.normal {
            m.normal = Some(g.png_texture(png, &format!("{name} normal")));
        }
        if let Some(png) = &self.roughness {
            m.roughness_map = Some(g.png_texture(png, &format!("{name} roughness")));
        }
        g.material(&m)
    }
}

/// Extra geometry layered on the body (a garment, hair): its own triangles
/// over base-mesh vertices and optional per-vertex positions/weights.
pub struct Layer {
    pub name: String,
    /// Rest positions in Anny's frame, one per layer vertex.
    pub positions: Vec<V3>,
    pub uvs: Vec<[f64; 2]>,
    /// Linear RGB per vertex, multiplying the material's base color (glTF
    /// `COLOR_0`); empty: none.
    pub colors: Vec<[f32; 3]>,
    pub tris: Vec<[u32; 3]>,
    pub skin: Vec<Vec<(u32, f32)>>,
    /// Shading normals, one per vertex; empty: from the triangles.
    pub normals: Vec<V3>,
    /// Surface tangents along the UVs' u, one per vertex (hair cards: across
    /// the strand, the direction their anisotropic highlight spreads); empty:
    /// none exported.
    pub tangents: Vec<V3>,
    /// Where each vertex sits on the body (weights over Anny vertices), so
    /// body-surface effects (pose correctives) carry over; empty: rigid.
    pub anchor: Vec<Vec<(u32, f64)>>,
    /// Body triangles (into [`AnnyData::tris`]) this layer covers.
    pub hides: Vec<usize>,
    pub look: Look,
    /// Its own motion beyond its skinning; `None`: skinned only.
    pub motion: Option<LayerMotion>,
}

/// A layer's own motion in the clips beyond its skinning (cloth simulated
/// through them): morph targets, per vertex rest-space (Anny frame)
/// position and normal deltas, and per clip, per frame, their weights.
#[derive(Clone)]
pub struct LayerMotion {
    pub targets: Vec<(Vec<V3>, Vec<V3>)>,
    pub weights: Vec<Vec<Vec<f32>>>,
}

/// A layer mesh's animated morph weights: its face units (left at rest),
/// correctives and own motion, in that order.
struct LayerMorphs<'a> {
    node: usize,
    face: usize,
    correctives: usize,
    motion: Option<&'a LayerMotion>,
}

impl Layer {
    /// One Loop step: vertices at the same position are one surface point
    /// (so UV seams stay closed); UVs follow linearly, skin weights with the
    /// surface.
    pub fn subdivided(self) -> Layer {
        let mut weld: std::collections::HashMap<[u64; 3], u32> = std::collections::HashMap::new();
        let mut rep: Vec<usize> = Vec::new();
        let topo: Vec<u32> = self
            .positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                *weld.entry(p.map(f64::to_bits)).or_insert_with(|| {
                    rep.push(i);
                    (rep.len() - 1) as u32
                })
            })
            .collect();
        let topo_tris: Vec<[u32; 3]> = self
            .tris
            .iter()
            .map(|t| t.map(|v| topo[v as usize]))
            .collect();
        let sd = subdiv::loop_subdivide(rep.len(), &topo_tris, self.positions.len(), &self.tris);
        let mut index = std::collections::HashMap::new();
        let (mut positions, mut uvs, mut skin) = (Vec::new(), Vec::new(), Vec::new());
        let mut colors = Vec::new();
        let rep_skin: Vec<Vec<(u32, f32)>> = rep.iter().map(|&i| self.skin[i].clone()).collect();
        let rep_anchor: Vec<Vec<(u32, f64)>> = if self.anchor.is_empty() {
            Vec::new()
        } else {
            rep.iter().map(|&i| self.anchor[i].clone()).collect()
        };
        let mut anchor = Vec::new();
        let tris = sd
            .tris
            .iter()
            .zip(&sd.attr_tris)
            .map(|(t, a)| {
                [0, 1, 2].map(|c| {
                    *index.entry((t[c], a[c])).or_insert_with(|| {
                        let s = &sd.points[t[c] as usize];
                        positions.push(subdiv::mix(s, |i| self.positions[rep[i]]));
                        skin.push(subdiv::mix_skin(s, &rep_skin));
                        if !self.colors.is_empty() {
                            let c = subdiv::mix(s, |i| self.colors[rep[i]].map(f64::from));
                            colors.push(c.map(|v| v as f32));
                        }
                        if !rep_anchor.is_empty() {
                            anchor.push(subdiv::mix_sparse(s, &rep_anchor));
                        }
                        let u = subdiv::mix(&sd.attrs[a[c] as usize], |i| {
                            self.uvs.get(i).map_or([0.0; 3], |u| [u[0], u[1], 0.0])
                        });
                        uvs.push([u[0], u[1]]);
                        (positions.len() - 1) as u32
                    })
                })
            })
            .collect();
        Layer {
            positions,
            uvs: if self.uvs.is_empty() { Vec::new() } else { uvs },
            colors,
            tris,
            skin,
            normals: Vec::new(),
            tangents: Vec::new(),
            anchor,
            // Its motion's targets are per vertex of the old mesh.
            motion: None,
            ..self
        }
    }
}

/// Smoothing passes of the correctives a layer carries.
const CLOTH_SMOOTHING: usize = 12;
/// Face-unit offsets (m) a layer keeps per vertex: smaller is invisible and
/// only grows the file.
const LAYER_MORPH_MIN: f64 = 1e-4;

/// Neighbour averaging over a layer's surface (vertices at the same position
/// are one point, so UV seams do not split it).
struct LayerSmoother {
    point: Vec<u32>,
    neighbours: Vec<Vec<u32>>,
}

impl LayerSmoother {
    fn new(layer: &Layer) -> Self {
        let mut weld: std::collections::HashMap<[u64; 3], u32> = Default::default();
        let point: Vec<u32> = layer
            .positions
            .iter()
            .map(|p| {
                let n = weld.len() as u32;
                *weld.entry(p.map(f64::to_bits)).or_insert(n)
            })
            .collect();
        let mut neighbours = vec![Vec::new(); weld.len()];
        for t in &layer.tris {
            for k in 0..3 {
                let (a, b) = (point[t[k] as usize], point[t[(k + 1) % 3] as usize]);
                neighbours[a as usize].push(b);
                neighbours[b as usize].push(a);
            }
        }
        for n in &mut neighbours {
            n.sort_unstable();
            n.dedup();
        }
        Self { point, neighbours }
    }

    fn run(&self, vals: &[V3], iters: usize) -> Vec<V3> {
        let np = self.neighbours.len();
        let (mut acc, mut cnt) = (vec![[0.0; 3]; np], vec![0.0; np]);
        for (v, &p) in self.point.iter().enumerate() {
            acc[p as usize] = add(acc[p as usize], vals[v]);
            cnt[p as usize] += 1.0;
        }
        let mut cur: Vec<V3> = acc
            .iter()
            .zip(&cnt)
            .map(|(a, &c)| scale(*a, 1.0 / f64::max(c, 1.0)))
            .collect();
        for _ in 0..iters {
            cur = (0..np)
                .map(|i| {
                    let n = &self.neighbours[i];
                    if n.is_empty() {
                        return cur[i];
                    }
                    let m = n.iter().fold([0.0; 3], |s, &j| add(s, cur[j as usize]));
                    add(scale(cur[i], 0.5), scale(m, 0.5 / n.len() as f64))
                })
                .collect();
        }
        self.point.iter().map(|&p| cur[p as usize]).collect()
    }
}

/// Skin whose cloth is this close to an opening (m) stays in [`covered`].
const NEAR_OPENING: f64 = 0.03;

/// Cloth this close to the skin (m) touches it: no gap to see skin down.
const TOUCHING: f64 = 0.002;

/// The skin a clothing layer hides: the body's rendered skin triangles
/// whose corners all have the layer just outside them (within `gap`, out
/// along their normal), plus the layer's own `hides` (its cut's rule, which
/// also catches cloth sunk under the skin), never skin by an opening (seen
/// down the gap between cloth and body). Hidden, skin cannot poke through.
pub fn covered(data: &AnnyData, body: &Body, layer: &Layer, gap: f64) -> Vec<usize> {
    if layer.tris.is_empty() {
        return Vec::new();
    }
    let bvh = crate::anny::geom::TriBvh::new(&layer.positions, &layer.tris);
    let normals = vertex_normals(&body.vertices, &data.tris);
    // The cloth's openings: vertices on edges only one triangle uses (welded
    // by position, so UV seams are not edges).
    let mut weld: std::collections::HashMap<[u64; 3], u32> = Default::default();
    let point: Vec<u32> = layer
        .positions
        .iter()
        .map(|p| {
            let n = weld.len() as u32;
            *weld.entry(p.map(f64::to_bits)).or_insert(n)
        })
        .collect();
    let mut edges: std::collections::HashMap<(u32, u32), u32> = Default::default();
    for t in &layer.tris {
        for k in 0..3 {
            let (a, b) = (point[t[k] as usize], point[t[(k + 1) % 3] as usize]);
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let mut rim = vec![false; weld.len()];
    for (&(a, b), &n) in &edges {
        if n == 1 {
            rim[a as usize] = true;
            rim[b as usize] = true;
        }
    }
    // Rim points, for "near an opening" by distance (a subdivided layer's
    // triangles next to the rim do not touch it).
    let rim_points: Vec<V3> = layer
        .positions
        .iter()
        .zip(&point)
        .filter(|(_, w)| rim[**w as usize])
        .map(|(p, _)| *p)
        .collect();
    // Per body vertex: (under the cloth, by an opening).
    let mut state = vec![None::<(bool, bool)>; data.vertex_count()];
    let mut classify = |v: u32| -> (bool, bool) {
        *state[v as usize].get_or_insert_with(|| {
            let p = body.vertices[v as usize];
            let h = bvh.nearest(p);
            let t = layer.tris[h.tri as usize];
            let mut q = [0.0; 3];
            for (&c, &b) in t.iter().zip(&h.bary) {
                q = add(q, scale(layer.positions[c as usize], b));
            }
            // Covered: under the cloth's interior, anything outward within
            // `gap` (loose creases such as the armpit).
            let d = sub(q, p);
            let n = normals[v as usize];
            let (l, along) = (norm(d), d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
            let touching = l < TOUCHING;
            // Skin by an opening (collar, cuff, hem) stays where the cloth
            // stands off it: it is seen down the gap. Skin the cloth touches
            // shows no gap; kept, it poked through near the edge wherever
            // the pose moved cloth and skin apart (a leotard's back edge
            // in teeth along the skin's triangles, arms overhead).
            let at_rim = !touching && rim_points.iter().any(|r| norm(sub(*r, q)) < NEAR_OPENING);
            let under = !at_rim && (touching || (l < gap && along > -0.2 * l));
            (under, at_rim)
        })
    };
    let ruled: std::collections::HashSet<usize> = layer.hides.iter().copied().collect();
    (0..data.tris.len())
        .filter(|&i| {
            let c = data.tris[i].map(&mut classify);
            data.tri_group[i] == 0
                && (c.iter().all(|s| s.0) || (ruled.contains(&i) && c.iter().all(|s| !s.1)))
        })
        .collect()
}

/// A joint added to Anny's skeleton (a skirt's hinge): its parent bone, its
/// rest pose (Anny frame) and, per clip in order, its posed world pose per
/// frame ([`pose`]'s space). Layers skin to it as bone `bone_count() + i`
/// for the `i`th added joint.
pub struct AddedJoint {
    pub name: String,
    pub parent: usize,
    pub rest: Rigid,
    pub frames: Vec<Vec<Rigid>>,
}

/// The ground a clip stands on ([`pose`]'s space, Y up): the lowest the
/// toes reach over the whole clip. (Each frame's lower toe was no floor: a
/// cartwheel lifts both feet above the head, and what kept off that floor
/// was flung up past the feet.)
pub fn clip_ground(data: &AnnyData, body: &Body, frames: &[Vec<Rigid>]) -> f64 {
    let toes: Vec<usize> = ["LeftToeBase", "RightToeBase"]
        .iter()
        .filter_map(|n| data.bone_labels.iter().position(|b| b == n))
        .collect();
    frames
        .iter()
        .flat_map(|d| {
            let (world, _) = pose(data, body, d);
            toes.iter().map(move |&t| world[t].t[1]).collect::<Vec<_>>()
        })
        .fold(f64::INFINITY, f64::min)
}

/// A clip as exported: the skeleton's posed frames and, per frame, the
/// face's ARKit units ([`FACIAL_ACTIONS`] order; empty: the face at rest).
#[derive(Clone, Debug)]
pub struct ClipFrames {
    pub name: String,
    pub fps: f32,
    pub frames: Vec<Vec<Rigid>>,
    pub face: Vec<[f32; talk::UNITS]>,
}

impl ClipFrames {
    /// The face's units at frame `t` (rest past the track's end).
    pub fn face_at(&self, t: usize) -> [f32; talk::UNITS] {
        self.face.get(t).copied().unwrap_or([0.0; talk::UNITS])
    }
}

/// Export the character (and optional retargeted clips) as GLB. With
/// `correctives` (baked for `clips`, in their order), the body and every
/// layer carry the corrective morph targets and each clip animates their
/// weights. `added` joints extend the skeleton.
pub fn export_glb(
    rest: &Rest,
    looks: &[(&str, Look)],
    layers: &[Layer],
    clips: &[ClipFrames],
    correctives: Option<&correctives::Baked>,
    added: &[AddedJoint],
    extras: serde_json::Value,
) -> Vec<u8> {
    let data = rest.data;
    let nb = data.bone_count();
    let talking = clips.iter().any(|c| !c.face.is_empty());
    let mut g = gltf::Gltf::default();

    // Skeleton: joint nodes with constant local translations; the root
    // carries the Anny -> glTF placement.
    let parent = |b: usize| data.bone_parents[b];
    let rest_g: Vec<Rigid> = rest
        .body
        .rest
        .iter()
        .map(|x| rest.rigid_to_gltf(x))
        .collect();
    let mut joints = Vec::with_capacity(nb);
    for b in 0..nb {
        let local = if parent(b) < 0 {
            rest_g[b]
        } else {
            rest_g[parent(b) as usize].inverse().then(&rest_g[b])
        };
        let q = quat(&local.r);
        joints.push(g.node(
            &data.bone_labels[b],
            local.t.map(|x| x as f32),
            q.map(|x| x as f32),
        ));
    }
    let added_g: Vec<Rigid> = added.iter().map(|a| rest.rigid_to_gltf(&a.rest)).collect();
    for (a, ag) in added.iter().zip(&added_g) {
        let local = rest_g[a.parent].inverse().then(ag);
        let q = quat(&local.r);
        joints.push(g.node(&a.name, local.t.map(|x| x as f32), q.map(|x| x as f32)));
    }
    for b in 0..nb {
        let kids: Vec<usize> = (0..nb)
            .filter(|&c| parent(c) == b as i32)
            .map(|c| joints[c])
            .chain(
                added
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| a.parent == b)
                    .map(|(i, _)| joints[nb + i]),
            )
            .collect();
        g.set_children(joints[b], &kids);
    }
    let inv: Vec<[f32; 16]> = rest_g
        .iter()
        .chain(&added_g)
        .map(|x| mat4(&x.inverse()))
        .collect();
    let skin = g.skin(&joints, &inv, joints[0]);

    // Materials.
    let mut mat_of = std::collections::HashMap::new();
    for (name, look) in looks {
        mat_of.insert(*name, look.emit(&mut g, name));
    }

    // Body mesh: the skin one Loop step smoother (positions, skin weights and
    // morph targets through the same stencils), split at UV seams, minus the
    // skin the layers cover.
    let hidden: std::collections::HashSet<usize> = layers
        .iter()
        .flat_map(|l| l.hides.iter().copied())
        .collect();
    let groups = &crate::anny::build::BODY_GROUPS;
    let skin_group = groups.iter().position(|b| *b == "body");
    let skin_ids: Vec<usize> = (0..data.tris.len())
        .filter(|&i| Some(data.tri_group[i] as usize) == skin_group)
        .collect();
    let sd = subdiv::loop_subdivide(
        data.vertex_count(),
        &skin_ids.iter().map(|&i| data.tris[i]).collect::<Vec<_>>(),
        data.uvs.len(),
        &skin_ids
            .iter()
            .map(|&i| data.uv_tris[i])
            .collect::<Vec<_>>(),
    );
    let points: Vec<V3> = sd
        .points
        .iter()
        .map(|s| subdiv::mix(s, |i| rest.body.vertices[i]))
        .collect();
    // Attribute ids below `data.uvs.len()` are the base UVs themselves (on
    // their atlas sheet).
    let atlas = SkinAtlas::new(data);
    let uvs: Vec<[f64; 2]> = sd
        .attrs
        .iter()
        .map(|s| {
            let v = subdiv::mix(s, |i| [atlas.uv[i][0], atlas.uv[i][1], 0.0]);
            [v[0], v[1]]
        })
        .collect();
    let mut shade_tris = sd.tris.clone();
    shade_tris.extend(
        (0..data.tris.len())
            .filter(|&i| Some(data.tri_group[i] as usize) != skin_group)
            .map(|i| data.tris[i]),
    );
    let normals = vertex_normals(&points, &shade_tris);
    let mut out_pos: Vec<f32> = Vec::new();
    let mut out_nrm: Vec<f32> = Vec::new();
    let mut out_uv: Vec<f32> = Vec::new();
    let mut out_j: Vec<[u16; 4]> = Vec::new();
    let mut out_w: Vec<f32> = Vec::new();
    let mut src: Vec<u32> = Vec::new();
    let skull = skull_vertices(data);
    let mut prims = Vec::new();
    for part in &BODY_PARTS {
        let Some(&mat) = mat_of.get(part.name) else {
            continue;
        };
        let mut index = std::collections::HashMap::new();
        let mut idx = Vec::new();
        let rigid = part.rigid.map(|b| rest.bone(b) as u32);
        for grp in part.groups {
            // Rendered groups come from the model's own triangles (so layers
            // can hide what they cover); the other helpers from the base mesh.
            let (tris, uvt): (Vec<[u32; 3]>, Vec<[u32; 3]>) = match groups
                .iter()
                .position(|b| b == grp)
            {
                Some(gi) if Some(gi) == skin_group => skin_ids
                    .iter()
                    .enumerate()
                    .filter(|(_, i)| !hidden.contains(i) && atlas.tri_sheet[**i] == part.sheet)
                    .flat_map(|(j, _)| (4 * j..4 * j + 4).map(|c| (sd.tris[c], sd.attr_tris[c])))
                    .unzip(),
                Some(gi) => (0..data.tris.len())
                    .filter(|&i| data.tri_group[i] as usize == gi && !hidden.contains(&i))
                    .map(|i| (data.tris[i], data.uv_tris[i]))
                    .unzip(),
                None => {
                    let Some(gr) = data.base.group(grp) else {
                        continue;
                    };
                    crate::anny::mesh::triangulate(&data.template, &gr.faces, Some(&gr.uv_faces))
                }
            };
            for (t, ut) in tris.iter().zip(&uvt) {
                for c in 0..3 {
                    let key = (t[c], ut[c]);
                    let i = *index.entry(key).or_insert_with(|| {
                        let p = t[c] as usize;
                        out_pos.extend(rest.to_gltf(points[p]).map(|x| x as f32));
                        out_nrm.extend(mat_vec(&ANNY_TO_SOMA, normals[p]).map(|x| x as f32));
                        let uv = uvs[ut[c] as usize];
                        out_uv.extend([uv[0] as f32, (1.0 - uv[1]) as f32]);
                        let (j, w) = top4(&subdiv::mix_skin(&sd.points[p], &rest.skin), rigid);
                        out_j.push(j);
                        out_w.extend(w);
                        src.push(p as u32);
                        (src.len() - 1) as u32
                    });
                    idx.push(i);
                }
            }
        }
        if !idx.is_empty() {
            prims.push((mat, idx));
        }
    }
    let nvo = src.len();
    let pa = g.floats(&out_pos, 3, true, true);
    let na = g.floats(&out_nrm, 3, true, false);
    let ua = g.floats(&out_uv, 2, true, false);
    let ja = g.joints4(&out_j);
    let wa = g.floats(&out_w, 4, true, false);
    // ARKit face units as morph targets (rest-space deltas, glTF frame).
    let nv = data.vertex_count();
    let face0 = data
        .labels
        .iter()
        .position(|l| l.starts_with("facial_action:"))
        .unwrap_or(0);
    let mut targets = Vec::new();
    for f in 0..FACIAL_ACTIONS.len() {
        let row = &data.blendshapes[(face0 + f) * nv * 3..(face0 + f + 1) * nv * 3];
        let mut idx = Vec::new();
        let mut val = Vec::new();
        for (o, &p) in src.iter().enumerate() {
            if skull.contains(&p) {
                continue;
            }
            let d = subdiv::mix(&sd.points[p as usize], |v| {
                [0, 1, 2].map(|k| row[v * 3 + k] as f64)
            });
            if d.iter().any(|x| x.abs() > 1e-7) {
                idx.push(o as u32);
                val.push(mat_vec(&ANNY_TO_SOMA, d).map(|x| x as f32));
            }
        }
        targets.push(gltf::Target::positions(g.sparse_vec3(nvo, &idx, &val)));
    }
    let mut target_names: Vec<String> = FACIAL_ACTIONS.iter().map(|s| s.to_string()).collect();
    // Pose correctives: rest-space Anny vertex offsets, dense per target so
    // the subdivision stencils can mix them.
    let corrective_fields: Vec<Vec<V3>> = correctives
        .map(|c| {
            c.targets
                .iter()
                .map(|t| {
                    let mut f = vec![[0.0; 3]; nv];
                    for &(v, o) in t {
                        f[v as usize] = o;
                    }
                    f
                })
                .collect()
        })
        .unwrap_or_default();
    for (i, field) in corrective_fields.iter().enumerate() {
        let mut idx = Vec::new();
        let mut val = Vec::new();
        for (o, &p) in src.iter().enumerate() {
            let d = subdiv::mix(&sd.points[p as usize], |v| field[v]);
            if d.iter().any(|x| x.abs() > 1e-7) {
                idx.push(o as u32);
                val.push(mat_vec(&ANNY_TO_SOMA, d).map(|x| x as f32));
            }
        }
        targets.push(gltf::Target::positions(g.sparse_vec3(nvo, &idx, &val)));
        target_names.push(format!("corrective {i}"));
    }
    let primitives: Vec<gltf::Primitive> = prims
        .iter()
        .map(|(mat, idx)| gltf::Primitive {
            positions: pa,
            normals: Some(na),
            uvs: Some(ua),
            tangents: None,
            colors: None,
            joints: Some(ja),
            weights: Some(wa),
            indices: g.indices(idx),
            material: *mat,
            targets: targets.clone(),
        })
        .collect();
    let body_mesh = g.mesh("body", &primitives, &target_names);
    let body_node = g.mesh_node("body", body_mesh, Some(skin));

    // Layers (garments, hair): their own skinned meshes on the same skeleton,
    // carrying the correctives of the body surface beneath them.
    let mut layer_nodes = Vec::new();
    let mut layer_morphs = Vec::new();
    for layer in layers {
        let mat = layer.look.emit(&mut g, &layer.name);
        let ln = if layer.normals.len() == layer.positions.len() {
            layer.normals.clone()
        } else {
            vertex_normals(&layer.positions, &layer.tris)
        };
        let pos: Vec<f32> = layer
            .positions
            .iter()
            .flat_map(|&p| rest.to_gltf(p).map(|x| x as f32))
            .collect();
        let nrm: Vec<f32> = ln
            .iter()
            .flat_map(|&n| mat_vec(&ANNY_TO_SOMA, n).map(|x| x as f32))
            .collect();
        let uv: Vec<f32> = layer
            .uvs
            .iter()
            .flat_map(|u| [u[0] as f32, (1.0 - u[1]) as f32])
            .collect();
        let (j, w): (Vec<[u16; 4]>, Vec<[f32; 4]>) =
            layer.skin.iter().map(|s| top4(s, None)).unzip();
        let wf: Vec<f32> = w.into_iter().flatten().collect();
        let idx: Vec<u32> = layer.tris.iter().flatten().copied().collect();
        let mut ltargets = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let anchored = layer.anchor.len() == layer.positions.len();
        if anchored {
            // The face units, so lashes, brows and beards move with the face
            // (named like the body's: apps drive them by name on every mesh).
            let nl = layer.positions.len();
            for (f, name) in FACIAL_ACTIONS.iter().enumerate() {
                let row = &data.blendshapes[(face0 + f) * nv * 3..(face0 + f + 1) * nv * 3];
                let mut li = Vec::new();
                let mut lv = Vec::new();
                for (o, anchor) in layer.anchor.iter().enumerate() {
                    let mut d = [0.0; 3];
                    for &(v, w) in anchor.iter().filter(|(v, _)| !skull.contains(v)) {
                        for a in 0..3 {
                            d[a] += w * row[v as usize * 3 + a] as f64;
                        }
                    }
                    if d.iter().any(|x| x.abs() > LAYER_MORPH_MIN) {
                        li.push(o as u32);
                        lv.push(mat_vec(&ANNY_TO_SOMA, d).map(|x| x as f32));
                    }
                }
                ltargets.push(gltf::Target::positions(g.sparse_vec3(nl, &li, &lv)));
                names.push(name.to_string());
            }
        }
        if anchored && !corrective_fields.is_empty() {
            let nl = layer.positions.len();
            let smooth = LayerSmoother::new(layer);
            for (i, field) in corrective_fields.iter().enumerate() {
                names.push(format!("corrective {i}"));
                let mut li = Vec::new();
                let mut lv = Vec::new();
                let raw: Vec<V3> = layer
                    .anchor
                    .iter()
                    .map(|anchor| {
                        let mut d = [0.0; 3];
                        for &(v, w) in anchor {
                            for a in 0..3 {
                                d[a] += w * field[v as usize][a];
                            }
                        }
                        d
                    })
                    .collect();
                // Cloth cannot follow sharp differences between the parts it
                // spans (arm vs torso at the armpit): smoothed, it never folds.
                for (o, d) in smooth.run(&raw, CLOTH_SMOOTHING).into_iter().enumerate() {
                    if d.iter().any(|x| x.abs() > 1e-7) {
                        li.push(o as u32);
                        lv.push(mat_vec(&ANNY_TO_SOMA, d).map(|x| x as f32));
                    }
                }
                ltargets.push(gltf::Target::positions(g.sparse_vec3(nl, &li, &lv)));
            }
        }
        // Its own motion beyond its skinning (cloth simulated through the
        // clips): position and normal deltas. Normals given for one target
        // are given for all (zero for the others).
        let own_from = ltargets.len();
        if let Some(m) = &layer.motion {
            let nl = layer.positions.len();
            for (k, (dp, dn)) in m.targets.iter().enumerate() {
                let mut li = Vec::new();
                let mut lp = Vec::new();
                let mut lq = Vec::new();
                for (o, (p, n)) in dp.iter().zip(dn).enumerate() {
                    if p.iter().chain(n).any(|x| x.abs() > 1e-7) {
                        li.push(o as u32);
                        lp.push(mat_vec(&ANNY_TO_SOMA, *p).map(|x| x as f32));
                        lq.push(mat_vec(&ANNY_TO_SOMA, *n).map(|x| x as f32));
                    }
                }
                let position = g.sparse_vec3(nl, &li, &lp);
                let normal = g.sparse_vec3(nl, &li, &lq);
                ltargets.push(gltf::Target {
                    position,
                    normal: Some(normal),
                });
                names.push(format!("cloth {k}"));
            }
            if own_from > 0 {
                let zero = g.sparse_vec3(nl, &[], &[]);
                for t in &mut ltargets[..own_from] {
                    t.normal = Some(zero);
                }
            }
        }
        // An anisotropic material's highlight runs by the tangent: one
        // along its UV u, smooth across the mesh (renderers otherwise take
        // it per triangle, and the highlight breaks into facets).
        let tangents = if layer.tangents.len() == layer.positions.len() {
            layer.tangents.clone()
        } else if layer.look.material.anisotropy.is_some()
            && layer.uvs.len() == layer.positions.len()
        {
            uv_tangents(&layer.positions, &layer.uvs, &layer.tris)
        } else {
            Vec::new()
        };
        let prim = gltf::Primitive {
            positions: g.floats(&pos, 3, true, true),
            normals: Some(g.floats(&nrm, 3, true, false)),
            uvs: (!uv.is_empty()).then(|| g.floats(&uv, 2, true, false)),
            tangents: (tangents.len() == layer.positions.len()).then(|| {
                // glTF TANGENT: xyz unit and orthogonal to the normal, w the
                // bitangent's handedness.
                let t: Vec<f32> = tangents
                    .iter()
                    .zip(&ln)
                    .flat_map(|(&t, &n)| {
                        let normalize = |v: V3| scale(v, 1.0 / norm(v).max(1e-12));
                        let n = normalize(n);
                        let t = sub(t, scale(n, dot(t, n)));
                        // Degenerate (along the normal): any direction across it.
                        let t = if norm(t) > 1e-9 {
                            t
                        } else {
                            cross(
                                n,
                                if n[2].abs() < 0.9 {
                                    [0.0, 0.0, 1.0]
                                } else {
                                    [1.0, 0.0, 0.0]
                                },
                            )
                        };
                        let t = normalize(t);
                        let [x, y, z] = mat_vec(&ANNY_TO_SOMA, t).map(|x| x as f32);
                        [x, y, z, 1.0]
                    })
                    .collect();
                g.floats(&t, 4, true, false)
            }),
            colors: (!layer.colors.is_empty()).then(|| {
                let c: Vec<f32> = layer.colors.iter().flatten().copied().collect();
                g.floats(&c, 3, true, false)
            }),
            joints: Some(g.joints4(&j)),
            weights: Some(g.floats(&wf, 4, true, false)),
            indices: g.indices(&idx),
            material: mat,
            targets: ltargets.clone(),
        };
        let mesh = g.mesh(&layer.name, &[prim], &names);
        let node = g.mesh_node(&layer.name, mesh, Some(skin));
        layer_nodes.push(node);
        // Animated: the face units (a talking clip's), its correctives'
        // weights and its own motion's.
        let corrected = anchored && !corrective_fields.is_empty();
        if corrected || (anchored && talking) || layer.motion.is_some() {
            layer_morphs.push(LayerMorphs {
                node,
                face: if anchored { FACIAL_ACTIONS.len() } else { 0 },
                correctives: if corrected {
                    corrective_fields.len()
                } else {
                    0
                },
                motion: layer.motion.as_ref(),
            });
        }
    }

    // Animations: local rotations of every joint, root translation too, and
    // the face's and the correctives' weights.
    for (ci, clip) in clips.iter().enumerate() {
        let (name, fps, frames) = (&clip.name, clip.fps, &clip.frames);
        let times: Vec<f32> = (0..frames.len()).map(|t| t as f32 / fps).collect();
        let mut rot = vec![Vec::with_capacity(frames.len() * 4); nb + added.len()];
        let mut root_t = Vec::with_capacity(frames.len() * 3);
        let mut added_t = vec![Vec::with_capacity(frames.len() * 3); added.len()];
        let mut prev = vec![[0.0f64; 4]; nb + added.len()];
        for (t, d) in frames.iter().enumerate() {
            // The rig poses straight into SOMA's (= glTF's) frame.
            let (wg, _) = pose(data, &rest.body, d);
            for b in 0..nb {
                let local = if parent(b) < 0 {
                    wg[b]
                } else {
                    wg[parent(b) as usize].inverse().then(&wg[b])
                };
                let mut q = quat(&local.r);
                // Keep successive keys in one hemisphere for clean slerps.
                if t > 0 && q.iter().zip(&prev[b]).map(|(a, b)| a * b).sum::<f64>() < 0.0 {
                    q = q.map(|x| -x);
                }
                prev[b] = q;
                rot[b].extend(q.map(|x| x as f32));
                if b == 0 {
                    root_t.extend(local.t.map(|x| x as f32));
                }
            }
            for (i, a) in added.iter().enumerate() {
                let Some(w) = a.frames.get(ci).and_then(|f| f.get(t)) else {
                    continue;
                };
                let local = wg[a.parent].inverse().then(w);
                let mut q = quat(&local.r);
                let b = nb + i;
                if t > 0 && q.iter().zip(&prev[b]).map(|(a, b)| a * b).sum::<f64>() < 0.0 {
                    q = q.map(|x| -x);
                }
                prev[b] = q;
                rot[b].extend(q.map(|x| x as f32));
                added_t[i].extend(local.t.map(|x| x as f32));
            }
        }
        let mut channels: Vec<(usize, &str, Vec<f32>)> = Vec::with_capacity(nb + 2);
        channels.push((joints[0], "translation", root_t));
        for (b, r) in rot.into_iter().enumerate() {
            if r.len() == frames.len() * 4 {
                channels.push((joints[b], "rotation", r));
            }
        }
        for (i, t) in added_t.into_iter().enumerate() {
            if t.len() == frames.len() * 3 {
                channels.push((joints[nb + i], "translation", t));
            }
        }
        let corr = correctives.and_then(|c| c.weights.get(ci));
        if corr.is_some() || talking {
            let n = corrective_fields.len();
            let mut body_w = Vec::with_capacity(frames.len() * (FACIAL_ACTIONS.len() + n));
            for t in 0..frames.len() {
                body_w.extend(clip.face_at(t));
                match corr.and_then(|c| c.get(t)) {
                    Some(wt) => body_w.extend(wt),
                    None => body_w.extend(std::iter::repeat_n(0.0f32, n)),
                }
            }
            channels.push((body_node, "weights", body_w));
        }
        for m in &layer_morphs {
            let own = m.motion.map_or(0, |o| o.targets.len());
            let mut w = Vec::with_capacity(frames.len() * (m.face + m.correctives + own));
            for t in 0..frames.len() {
                w.extend(&clip.face_at(t)[..m.face]);
                let corr = correctives
                    .and_then(|c| c.weights.get(ci))
                    .and_then(|c| c.get(t))
                    .filter(|_| m.correctives > 0);
                match corr {
                    Some(c) => w.extend(c),
                    None => w.extend(std::iter::repeat_n(0.0f32, m.correctives)),
                }
                match m
                    .motion
                    .and_then(|o| o.weights.get(ci))
                    .and_then(|c| c.get(t))
                {
                    Some(o) => w.extend(o),
                    None => w.extend(std::iter::repeat_n(0.0f32, own)),
                }
            }
            channels.push((m.node, "weights", w));
        }
        g.animation(name, &times, &channels);
    }

    let character = g.node("character", [0.0; 3], [0.0, 0.0, 0.0, 1.0]);
    let mut kids = vec![joints[0], body_node];
    kids.extend(layer_nodes);
    g.set_children(character, &kids);
    g.root(character);
    g.set_extras(extras);
    g.glb("thinfer character")
}

/// The four strongest influences, renormalized; `rigid` overrides with one bone.
pub fn top4(s: &[(u32, f32)], rigid: Option<u32>) -> ([u16; 4], [f32; 4]) {
    if let Some(b) = rigid {
        return ([b as u16, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    let mut v: Vec<(u32, f32)> = s.iter().copied().filter(|x| x.1 > 0.0).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(4);
    let sum: f32 = v.iter().map(|x| x.1).sum::<f32>().max(1e-12);
    let mut j = [0u16; 4];
    let mut w = [0f32; 4];
    for (k, (b, x)) in v.into_iter().enumerate() {
        j[k] = b as u16;
        w[k] = x / sum;
    }
    (j, w)
}

/// Area-weighted vertex normals.
/// Per-vertex tangents along UV u (the direction u grows in on the
/// surface), each triangle's weighted by its UV area.
pub fn uv_tangents(verts: &[V3], uvs: &[[f64; 2]], tris: &[[u32; 3]]) -> Vec<V3> {
    let mut t = vec![[0.0; 3]; verts.len()];
    for tri in tris {
        let [a, b, c] = tri.map(|i| verts[i as usize]);
        let [ua, ub, uc] = tri.map(|i| uvs[i as usize]);
        let (e1, e2) = (sub(b, a), sub(c, a));
        let (d1, d2) = (
            [ub[0] - ua[0], ub[1] - ua[1]],
            [uc[0] - ua[0], uc[1] - ua[1]],
        );
        let det = d1[0] * d2[1] - d2[0] * d1[1];
        if det.abs() < 1e-14 {
            continue;
        }
        // dP/du times the UV area (det): sign(det) keeps it pointing along u.
        let f = sub(scale(e1, d2[1]), scale(e2, d1[1]));
        let f = scale(f, det.signum());
        for &i in tri {
            t[i as usize] = add(t[i as usize], f);
        }
    }
    t
}

pub fn vertex_normals(verts: &[V3], tris: &[[u32; 3]]) -> Vec<V3> {
    let mut n = vec![[0.0; 3]; verts.len()];
    for t in tris {
        let [a, b, c] = t.map(|i| verts[i as usize]);
        let f = cross(sub(b, a), sub(c, a));
        for &i in t {
            n[i as usize] = add(n[i as usize], f);
        }
    }
    n.into_iter()
        .map(|v| {
            let l = norm(v);
            if l > 0.0 {
                scale(v, 1.0 / l)
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

/// Identity deltas: the SOMA T-pose.
pub fn t_pose(data: &AnnyData) -> Vec<Rigid> {
    vec![Rigid { r: I3, t: [0.0; 3] }; data.bone_count()]
}

/// The rest frames of every bone in glTF placement (for previews/tests).
pub fn rest_frames(rest: &Rest) -> Vec<Rigid> {
    rest.body
        .rest
        .iter()
        .map(|x| rest.rigid_to_gltf(x))
        .collect()
}
