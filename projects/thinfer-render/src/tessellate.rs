//! Phong tessellation (Boubekeur & Alexa 2008): each triangle splits in four;
//! new edge points are pulled toward the tangent planes of the edge's
//! endpoints, so silhouettes curve along the shading normals while the
//! original vertices stay put (no shrinkage of lips, lids or nose).

use std::collections::HashMap;

use glam::{Vec3, Vec4};

use crate::glb::Mesh;

/// Shape factor: 0 = flat midpoints, 1 = full projection. 3/4 is the
/// paper's recommended value.
const ALPHA: f32 = 0.75;

fn project(p: Vec3, v: Vec3, n: Vec3) -> Vec3 {
    p - n * (p - v).dot(n)
}

/// One level of Phong tessellation.
pub fn phong(m: &Mesh) -> Mesh {
    let mut out = Mesh {
        name: m.name.clone(),
        material: m.material,
        positions: m.positions.clone(),
        normals: m.normals.clone(),
        uvs: m.uvs.clone(),
        tangents: m.tangents.clone(),
        colors: m.colors.clone(),
        indices: Vec::with_capacity(m.indices.len() * 4),
        // Tessellated meshes are drawn still (animated ones upload untessellated).
        bind: None,
    };
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut edge = |a: u32, b: u32, out: &mut Mesh| -> u32 {
        let key = (a.min(b), a.max(b));
        if let Some(&i) = mid.get(&key) {
            return i;
        }
        let (ia, ib) = (a as usize, b as usize);
        let (pa, pb) = (m.positions[ia], m.positions[ib]);
        let (na, nb) = (m.normals[ia], m.normals[ib]);
        let c = 0.5 * (pa + pb);
        let curved = 0.5 * (project(c, pa, na) + project(c, pb, nb));
        let i = out.positions.len() as u32;
        out.positions.push(c.lerp(curved, ALPHA));
        out.normals.push((na + nb).normalize_or(na));
        out.uvs.push(0.5 * (m.uvs[ia] + m.uvs[ib]));
        let (ta, tb): (Vec4, Vec4) = (m.tangents[ia], m.tangents[ib]);
        let t: Vec3 = (ta.truncate() + tb.truncate()).normalize_or_zero();
        out.tangents
            .push(t.extend(if ta.w != 0.0 { ta.w } else { tb.w }));
        if !m.colors.is_empty() {
            out.colors.push(0.5 * (m.colors[ia] + m.colors[ib]));
        }
        mid.insert(key, i);
        i
    };
    for t in m.indices.chunks_exact(3) {
        let (a, b, c) = (t[0], t[1], t[2]);
        let ab = edge(a, b, &mut out);
        let bc = edge(b, c, &mut out);
        let ca = edge(c, a, &mut out);
        out.indices
            .extend([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca]);
    }
    out
}
