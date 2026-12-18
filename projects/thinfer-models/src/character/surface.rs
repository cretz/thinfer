//! The skin surface in texture space: every texel of the body texture that a
//! skin triangle covers, with its rest position and normal. Paints anything
//! defined in 3D (eyebrows, scalp shading, projected photos) into the UV
//! layout. Also builds the eyeballs.

use super::atlas::{Sheet, SkinAtlas};
use super::{Layer, Look, vertex_normals};
use crate::anny::AnnyData;
use crate::anny::geom::{TriBvh, V3, add, cross, dot, norm, scale, sub};
use crate::anny::model::Body;

/// One covered texel: pixel `(x, y)` of its sheet (row 0 at the top, glTF
/// convention), its rest position and normal (Anny frame).
pub struct Texel {
    pub sheet: Sheet,
    pub x: u32,
    pub y: u32,
    pub p: V3,
    pub n: V3,
    /// The triangle (index into `data.tris`) and barycentrics, so any other
    /// vertex field (an expression, a pose) maps to this texel.
    pub tri: u32,
    pub w: [f64; 3],
}

/// Every skin texel (rendered skin triangles, group 0) on its atlas sheet,
/// each pixel once: where triangles' slack overlaps (their shared edges), the
/// triangle it lies most inside owns it. Emitted once per triangle, a pixel
/// on an edge took every in-place blend twice (a paint, a photo, a tint):
/// the mesh's wireframe drawn into the skin.
pub fn skin_texels(data: &AnnyData, body: &Body, atlas: &SkinAtlas) -> Vec<Texel> {
    let normals = vertex_normals(&body.vertices, &data.tris);
    let mut out: Vec<Texel> = Vec::new();
    // Per sheet pixel: the owning texel's index in `out` and how far inside
    // its triangle it lies (least barycentric).
    let mut owner: Vec<Vec<(u32, f64)>> = [Sheet::Body, Sheet::Head]
        .map(|sh| {
            let (w, h) = atlas.size(sh);
            vec![(u32::MAX, f64::NEG_INFINITY); w as usize * h as usize]
        })
        .into();
    let slot = |sh: Sheet| match sh {
        Sheet::Body => 0,
        Sheet::Head => 1,
    };
    for (i, t) in data.tris.iter().enumerate() {
        if data.tri_group[i] != 0 {
            continue;
        }
        let sheet = atlas.tri_sheet[i];
        let (sw, sh) = atlas.size(sheet);
        let (sw, sh) = (sw as f64, sh as f64);
        let ut = data.uv_tris[i];
        let uv: [[f64; 2]; 3] = ut.map(|k| {
            let u = atlas.uv[k as usize];
            [u[0] * sw, (1.0 - u[1]) * sh]
        });
        let (x0, x1) = (
            uv.iter().map(|q| q[0]).fold(f64::INFINITY, f64::min),
            uv.iter().map(|q| q[0]).fold(f64::NEG_INFINITY, f64::max),
        );
        let (y0, y1) = (
            uv.iter().map(|q| q[1]).fold(f64::INFINITY, f64::min),
            uv.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max),
        );
        let det = (uv[1][1] - uv[2][1]) * (uv[0][0] - uv[2][0])
            + (uv[2][0] - uv[1][0]) * (uv[0][1] - uv[2][1]);
        if det.abs() < 1e-12 {
            continue;
        }
        for y in (y0.floor().max(0.0) as u32)..=(y1.ceil().min(sh - 1.0) as u32) {
            for x in (x0.floor().max(0.0) as u32)..=(x1.ceil().min(sw - 1.0) as u32) {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let a = ((uv[1][1] - uv[2][1]) * (px - uv[2][0])
                    + (uv[2][0] - uv[1][0]) * (py - uv[2][1]))
                    / det;
                let b = ((uv[2][1] - uv[0][1]) * (px - uv[2][0])
                    + (uv[0][0] - uv[2][0]) * (py - uv[2][1]))
                    / det;
                let c = 1.0 - a - b;
                // Half-texel slack so seams are filled on both sides.
                let e = -0.75 / (x1 - x0 + y1 - y0 + 1.0);
                if a < e || b < e || c < e {
                    continue;
                }
                let w = [a, b, c];
                let mut p = [0.0; 3];
                let mut n = [0.0; 3];
                for k in 0..3 {
                    p = add(p, scale(body.vertices[t[k] as usize], w[k]));
                    n = add(n, scale(normals[t[k] as usize], w[k]));
                }
                let l = norm(n).max(1e-12);
                let texel = Texel {
                    sheet,
                    x,
                    y,
                    p,
                    n: scale(n, 1.0 / l),
                    tri: i as u32,
                    w,
                };
                let inside = a.min(b).min(c);
                let cell = &mut owner[slot(sheet)][y as usize * sw as usize + x as usize];
                if cell.0 == u32::MAX {
                    *cell = (out.len() as u32, inside);
                    out.push(texel);
                } else if inside > cell.1 {
                    cell.1 = inside;
                    out[cell.0 as usize] = texel;
                }
            }
        }
    }
    out
}

/// An eye: center and radius of the helper eyeball, and its bone.
pub struct Eye {
    pub center: V3,
    pub radius: f64,
    pub bone: u32,
}

/// The two eyes, measured from the helper eyeballs.
pub fn eyes(data: &AnnyData, body: &Body) -> Vec<Eye> {
    let bone = |n: &str| data.bone_labels.iter().position(|b| b == n).unwrap_or(0) as u32;
    [("helper-l-eye", "LeftEye"), ("helper-r-eye", "RightEye")]
        .iter()
        .filter_map(|(g, b)| {
            let vs: Vec<usize> = data
                .base
                .group(g)?
                .faces
                .iter()
                .flatten()
                .map(|&v| v as usize)
                .collect();
            let c = scale(
                vs.iter().fold([0.0; 3], |a, &v| add(a, body.vertices[v])),
                1.0 / vs.len() as f64,
            );
            let r = vs
                .iter()
                .map(|&v| norm(sub(body.vertices[v], c)))
                .sum::<f64>()
                / vs.len() as f64;
            Some(Eye {
                center: c,
                radius: r,
                bone: bone(b),
            })
        })
        .collect()
}

/// A human eyeball's radius (m): 24 mm across, the size the eye texture
/// is painted for (its iris ~11.7 mm).
pub const EYEBALL_RADIUS: f64 = 0.012;

/// Smooth eyeballs replacing the low-poly helpers: UVs polar around the
/// gaze (Anny's -Y), the texture center at the pupil, its edge the back.
/// The helpers are larger than an eye (Anny's are ~31 mm across), so the
/// texture is laid by arc length from the pupil as on a real eyeball: the
/// iris keeps its size (laid by angle it was 1.3x too wide, measured on
/// renders against their photos: iris over eye width 0.52 vs 0.40). Each
/// eye has its own square of the texture, side by side in `eyes`' order
/// (a photo's eyes differ: gaze, catchlights).
pub fn eyeballs(eyes: &[Eye], look: Look) -> Layer {
    let (rings, segs) = (24u32, 32u32);
    let mut l = Layer {
        motion: None,
        name: "eyes".into(),
        positions: Vec::new(),
        uvs: Vec::new(),
        colors: Vec::new(),
        tris: Vec::new(),
        skin: Vec::new(),
        normals: Vec::new(),
        tangents: Vec::new(),
        anchor: Vec::new(),
        hides: Vec::new(),
        look,
    };
    let tiles = eyes.len() as f64;
    for (k, e) in eyes.iter().enumerate() {
        let base = l.positions.len() as u32;
        for i in 0..=rings {
            let th = std::f64::consts::PI * i as f64 / rings as f64; // 0 = front
            for j in 0..=segs {
                let ph = 2.0 * std::f64::consts::PI * j as f64 / segs as f64;
                let d = [th.sin() * ph.cos(), -th.cos(), th.sin() * ph.sin()];
                l.positions.push(add(e.center, scale(d, e.radius)));
                let r = (th * e.radius / EYEBALL_RADIUS / std::f64::consts::PI).min(1.0);
                l.uvs.push([
                    (k as f64 + 0.5 + 0.5 * r * ph.cos()) / tiles,
                    0.5 - 0.5 * r * ph.sin(),
                ]);
                l.skin.push(vec![(e.bone, 1.0)]);
            }
        }
        for i in 0..rings {
            for j in 0..segs {
                let a = base + i * (segs + 1) + j;
                let b = a + segs + 1;
                l.tris.push([a, b, a + 1]);
                l.tris.push([a + 1, b, b + 1]);
            }
        }
    }
    l
}

/// Ambient occlusion: rays per texel, how far they look (m), and the floor
/// (fully enclosed skin keeps some light).
pub const AO_RAYS: usize = 24;
pub const AO_REACH: f64 = 0.06;
pub const AO_FLOOR: f32 = 0.3;

/// One texel's openness (0 enclosed .. 1 open): cosine-weighted rays over
/// its hemisphere, a pattern rotated per texel.
pub fn texel_ao(t: &Texel, occluder: &TriBvh) -> f32 {
    point_ao(t.p, t.n, (t.x as u64, t.y as u64), occluder)
}

/// [`texel_ao`] at any surface point (`p`, normal `n`), its ray pattern
/// rotated by `seed`.
pub fn point_ao(p: V3, n: V3, seed: (u64, u64), occluder: &TriBvh) -> f32 {
    let len = dot(n, n).sqrt().max(1e-12);
    let n = n.map(|v| v / len);
    let helper = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = {
        let c = cross(helper, n);
        let l = dot(c, c).sqrt();
        c.map(|v| v / l)
    };
    let v = cross(n, u);
    let o = add(p, scale(n, 0.0006));
    let spin = super::hair::rnd(seed.0, seed.1) * std::f64::consts::TAU;
    let mut blocked = 0.0;
    for k in 0..AO_RAYS {
        // Fibonacci disk mapped up onto the hemisphere (cosine-weighted).
        let r = ((k as f64 + 0.5) / AO_RAYS as f64).sqrt();
        let phi = k as f64 * 2.399_963 + spin;
        let (x, y) = (r * phi.cos(), r * phi.sin());
        let z = (1.0 - r * r).max(0.0).sqrt();
        let d = add(add(scale(u, x), scale(v, y)), scale(n, z));
        if let Some(h) = occluder.ray(o, d, AO_REACH) {
            blocked += 1.0 - h / AO_REACH;
        }
    }
    let open = 1.0 - blocked / AO_RAYS as f64;
    (AO_FLOOR + (1.0 - AO_FLOOR) * open as f32).clamp(0.0, 1.0)
}
