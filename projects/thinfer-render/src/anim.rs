//! Skeletal animation of a loaded character: the node tree, its skins and
//! its glTF clips, sampled to world matrices and skinned (linear blend) on
//! the CPU, so every surface (body, garments, eyes) and the hair guides move
//! with the clip.

use glam::{Mat4, Quat, Vec3, Vec4};

/// A vertex's joints and their weights (glTF JOINTS_0 / WEIGHTS_0).
pub type Influence = ([u16; 4], [f32; 4]);

/// One morph target of a primitive, sparse: the vertices it moves and by
/// how much (glTF targets are dense; a face expression moves only the
/// face, and 179 dense targets on a body were hundreds of MB).
#[derive(Clone, Debug, Default)]
pub struct Morph {
    pub vertices: Vec<u32>,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
}

impl Morph {
    /// The sparse form of dense position and normal offsets.
    pub fn sparse(positions: &[Vec3], normals: &[Vec3]) -> Morph {
        let mut m = Morph::default();
        for (i, p) in positions.iter().enumerate() {
            let n = normals.get(i).copied().unwrap_or(Vec3::ZERO);
            if p.length_squared() > 0.0 || n.length_squared() > 0.0 {
                m.vertices.push(i as u32);
                m.positions.push(*p);
                m.normals.push(n);
            }
        }
        m
    }
}

/// Morph weights per mesh node (a clip's `weights` channels, by node).
pub type Weights = std::collections::HashMap<usize, Vec<f32>>;

/// A skinned primitive's bind-space data, kept to re-skin it each frame.
#[derive(Clone, Debug)]
pub struct Bind {
    pub skin: usize,
    /// The node holding the mesh (its morph weights are animated by node).
    pub node: usize,
    /// Morph targets and the mesh's own weights for them.
    pub morphs: Vec<Morph>,
    pub morph_weights: Vec<f32>,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tangents: Vec<Vec4>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

/// One node's rest transform and parent.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub parent: Option<usize>,
    pub t: Vec3,
    pub r: Quat,
    pub s: Vec3,
}

#[derive(Clone, Debug)]
pub struct Skin {
    /// Node index of each joint.
    pub joints: Vec<usize>,
    pub inverse_bind: Vec<Mat4>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Translation,
    Rotation,
    Scale,
    /// Morph target weights, this many per key.
    Weights(usize),
}

#[derive(Clone, Debug)]
pub struct Channel {
    pub node: usize,
    pub path: Path,
    /// STEP (else LINEAR; CUBICSPLINE is read as LINEAR on its values).
    pub step: bool,
    pub times: Vec<f32>,
    /// 3 (translation, scale) or 4 (rotation xyzw) floats per key.
    pub values: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Clip {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<Channel>,
}

/// The skeleton and its clips. Nodes are in an order where every parent
/// comes before its children (see [`Rig::order`]).
#[derive(Clone, Debug, Default)]
pub struct Rig {
    /// World matrices of the pose the meshes were loaded in (at ease or
    /// rest): what the hair guides were built on.
    pub posed: Vec<Mat4>,
    pub nodes: Vec<Node>,
    pub order: Vec<usize>,
    pub skins: Vec<Skin>,
    pub clips: Vec<Clip>,
}

impl Channel {
    /// A `Weights` channel's weights at `t` (linear between keys).
    fn sample_weights(&self, t: f32) -> Vec<f32> {
        let Path::Weights(w) = self.path else {
            return Vec::new();
        };
        let n = self.times.len();
        if n == 0 || w == 0 {
            return vec![0.0; w];
        }
        let stride = self.values.len() / (n * w).max(1);
        let key = |i: usize| -> &[f32] {
            let k = if stride == 3 { i * 3 + 1 } else { i };
            &self.values[k * w..k * w + w]
        };
        if t <= self.times[0] {
            return key(0).to_vec();
        }
        if t >= self.times[n - 1] {
            return key(n - 1).to_vec();
        }
        let i = self.times.partition_point(|&k| k <= t) - 1;
        if self.step {
            return key(i).to_vec();
        }
        let (t0, t1) = (self.times[i], self.times[i + 1]);
        let f = ((t - t0) / (t1 - t0).max(1e-9)).clamp(0.0, 1.0);
        key(i)
            .iter()
            .zip(key(i + 1))
            .map(|(a, b)| a + (b - a) * f)
            .collect()
    }

    fn sample(&self, t: f32) -> Vec4 {
        let w = if self.path == Path::Rotation { 4 } else { 3 };
        let key = |i: usize| {
            let v = &self.values[i * w..i * w + w];
            Vec4::new(v[0], v[1], v[2], if w == 4 { v[3] } else { 0.0 })
        };
        let n = self.times.len();
        // CUBICSPLINE stores in-tangent, value, out-tangent per key.
        let stride = self.values.len() / (n * w).max(1);
        let key = |i: usize| if stride == 3 { key(i * 3 + 1) } else { key(i) };
        if n == 0 {
            return Vec4::ZERO;
        }
        if t <= self.times[0] {
            return key(0);
        }
        if t >= self.times[n - 1] {
            return key(n - 1);
        }
        let i = self.times.partition_point(|&k| k <= t) - 1;
        if self.step {
            return key(i);
        }
        let (t0, t1) = (self.times[i], self.times[i + 1]);
        let f = ((t - t0) / (t1 - t0).max(1e-9)).clamp(0.0, 1.0);
        let (a, b) = (key(i), key(i + 1));
        if self.path == Path::Rotation {
            let qa = Quat::from_vec4(a);
            let mut qb = Quat::from_vec4(b);
            if qa.dot(qb) < 0.0 {
                qb = -qb;
            }
            Vec4::from(qa.slerp(qb, f))
        } else {
            a.lerp(b, f)
        }
    }
}

impl Rig {
    /// World matrices of every node: at rest, or `clip` at `t` seconds.
    pub fn world(&self, clip: Option<(usize, f32)>) -> Vec<Mat4> {
        let mut local: Vec<(Vec3, Quat, Vec3)> =
            self.nodes.iter().map(|n| (n.t, n.r, n.s)).collect();
        if let Some(c) = clip.and_then(|(i, t)| self.clips.get(i).map(|c| (c, t))) {
            let (clip, t) = c;
            for ch in clip
                .channels
                .iter()
                .filter(|c| !matches!(c.path, Path::Weights(_)))
            {
                let v = ch.sample(t);
                let l = &mut local[ch.node];
                match ch.path {
                    Path::Translation => l.0 = v.truncate(),
                    Path::Rotation => l.1 = Quat::from_vec4(v).normalize(),
                    Path::Scale => l.2 = v.truncate(),
                    Path::Weights(_) => {}
                }
            }
        }
        let mut world = vec![Mat4::IDENTITY; self.nodes.len()];
        for &i in &self.order {
            let (t, r, s) = local[i];
            let m = Mat4::from_scale_rotation_translation(s, r, t);
            world[i] = match self.nodes[i].parent {
                Some(p) => world[p] * m,
                None => m,
            };
        }
        world
    }

    /// Morph weights `clip` sets at `t` seconds, by mesh node (none: the
    /// meshes' own).
    pub fn weights(&self, clip: Option<(usize, f32)>) -> Weights {
        let Some((clip, t)) = clip.and_then(|(i, t)| self.clips.get(i).map(|c| (c, t))) else {
            return Weights::new();
        };
        clip.channels
            .iter()
            .filter(|c| matches!(c.path, Path::Weights(_)))
            .map(|c| (c.node, c.sample_weights(t)))
            .collect()
    }

    /// Joint matrices of `skin` (world x inverse bind) for these world matrices.
    /// How far `world` carries the skeleton's root joint across the floor
    /// (glTF Y up) from where it stands as loaded: a camera following the
    /// motion moves by it (a cartwheel or a jump does not bob it).
    pub fn travel(&self, world: &[Mat4]) -> Vec3 {
        self.skins
            .first()
            .and_then(|s| s.joints.first())
            .map_or(Vec3::ZERO, |&j| {
                let d = world[j].w_axis.truncate() - self.posed[j].w_axis.truncate();
                Vec3::new(d.x, 0.0, d.z)
            })
    }

    pub fn joint_matrices(&self, skin: usize, world: &[Mat4]) -> Vec<Mat4> {
        let s = &self.skins[skin];
        s.joints
            .iter()
            .enumerate()
            .map(|(i, &j)| world[j] * s.inverse_bind.get(i).copied().unwrap_or(Mat4::IDENTITY))
            .collect()
    }
}

/// The blended joint matrix of one vertex.
pub fn blend(joints: &[Mat4], j: [u16; 4], w: [f32; 4]) -> Mat4 {
    let mut m = Mat4::ZERO;
    for k in 0..4 {
        if w[k] > 0.0 {
            m += joints[j[k] as usize] * w[k];
        }
    }
    m
}

impl Bind {
    /// Positions, normals and tangents morphed by `weights` (none: the
    /// mesh's own), then skinned by `joints`.
    pub fn skin(
        &self,
        joints: &[Mat4],
        weights: Option<&[f32]>,
    ) -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec4>) {
        let n = self.positions.len();
        let (mut pos, mut nrm) = (self.positions.clone(), self.normals.clone());
        let weights = weights.unwrap_or(&self.morph_weights);
        for (m, &w) in self.morphs.iter().zip(weights) {
            if w == 0.0 {
                continue;
            }
            for ((&v, dp), dn) in m.vertices.iter().zip(&m.positions).zip(&m.normals) {
                pos[v as usize] += *dp * w;
                nrm[v as usize] += *dn * w;
            }
        }
        let (mut p, mut nr, mut tg) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for i in 0..n {
            let m = blend(joints, self.joints[i], self.weights[i]);
            p.push(m.transform_point3(pos[i]));
            nr.push(m.transform_vector3(nrm[i]).normalize_or(Vec3::Y));
            let t = self.tangents.get(i).copied().unwrap_or(Vec4::ZERO);
            tg.push(
                m.transform_vector3(t.truncate())
                    .normalize_or_zero()
                    .extend(t.w),
            );
        }
        (p, nr, tg)
    }
}

/// The rig of a glTF document (None without skins).
pub fn rig(doc: &gltf::Document, blob: &[u8]) -> Option<Rig> {
    if doc.skins().len() == 0 {
        return None;
    }
    let mut nodes: Vec<Node> = doc
        .nodes()
        .map(|n| {
            let (t, r, s) = n.transform().decomposed();
            Node {
                parent: None,
                t: Vec3::from(t),
                r: Quat::from_array(r),
                s: Vec3::from(s),
            }
        })
        .collect();
    for n in doc.nodes() {
        for c in n.children() {
            nodes[c.index()].parent = Some(n.index());
        }
    }
    // Parents before children: walk the scenes' trees.
    let mut order = Vec::with_capacity(nodes.len());
    fn walk(n: gltf::Node, order: &mut Vec<usize>) {
        order.push(n.index());
        for c in n.children() {
            walk(c, order);
        }
    }
    for s in doc.scenes() {
        for n in s.nodes() {
            walk(n, &mut order);
        }
    }
    let skins = doc
        .skins()
        .map(|s| {
            let r = s.reader(|_| Some(blob));
            Skin {
                joints: s.joints().map(|j| j.index()).collect(),
                inverse_bind: r
                    .read_inverse_bind_matrices()
                    .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                    .unwrap_or_default(),
            }
        })
        .collect();
    let clips = doc
        .animations()
        .enumerate()
        .map(|(i, a)| {
            let mut duration = 0.0f32;
            let channels = a
                .channels()
                .filter_map(|c| {
                    let r = c.reader(|_| Some(blob));
                    let times: Vec<f32> = r.read_inputs()?.collect();
                    use gltf::animation::util::ReadOutputs;
                    let (path, values): (Path, Vec<f32>) = match r.read_outputs()? {
                        ReadOutputs::Translations(it) => {
                            (Path::Translation, it.flatten().collect())
                        }
                        ReadOutputs::Rotations(it) => {
                            (Path::Rotation, it.into_f32().flatten().collect())
                        }
                        ReadOutputs::Scales(it) => (Path::Scale, it.flatten().collect()),
                        ReadOutputs::MorphTargetWeights(it) => {
                            let v: Vec<f32> = it.into_f32().collect();
                            let w = c
                                .target()
                                .node()
                                .mesh()
                                .and_then(|m| m.primitives().next())
                                .map_or(0, |p| p.morph_targets().len());
                            if w == 0 {
                                return None;
                            }
                            (Path::Weights(w), v)
                        }
                    };
                    duration = duration.max(times.last().copied().unwrap_or(0.0));
                    Some(Channel {
                        node: c.target().node().index(),
                        path,
                        step: c.sampler().interpolation() == gltf::animation::Interpolation::Step,
                        times,
                        values,
                    })
                })
                .collect();
            Clip {
                name: a
                    .name()
                    .map_or_else(|| format!("motion {}", i + 1), String::from),
                duration,
                channels,
            }
        })
        .collect();
    Some(Rig {
        posed: Vec::new(),
        nodes,
        order,
        skins,
        clips,
    })
}

/// Per guide: the joints and weights of the skin vertex nearest its root
/// (the whole guide follows its root: hair rides the scalp).
pub fn follow_roots(roots: &[Vec3], skin: &[(Vec3, Influence)]) -> Vec<Influence> {
    // A uniform grid over the skin vertices (2 cm cells), rings searched
    // outward until a hit.
    const CELL: f32 = 0.02;
    let key = |p: Vec3| (p / CELL).floor().as_ivec3();
    let mut grid: std::collections::HashMap<glam::IVec3, Vec<usize>> =
        std::collections::HashMap::new();
    for (i, s) in skin.iter().enumerate() {
        grid.entry(key(s.0)).or_default().push(i);
    }
    roots
        .iter()
        .map(|&r| {
            let k = key(r);
            let mut best = (f32::MAX, None);
            for ring in 0i32..16 {
                for dx in -ring..=ring {
                    for dy in -ring..=ring {
                        for dz in -ring..=ring {
                            if dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                                continue;
                            }
                            for &i in grid
                                .get(&(k + glam::IVec3::new(dx, dy, dz)))
                                .into_iter()
                                .flatten()
                            {
                                let d = skin[i].0.distance_squared(r);
                                if d < best.0 {
                                    best = (d, Some(i));
                                }
                            }
                        }
                    }
                }
                if best.1.is_some() {
                    break;
                }
            }
            best.1.map_or(([0; 4], [0.0; 4]), |i| skin[i].1)
        })
        .collect()
}
