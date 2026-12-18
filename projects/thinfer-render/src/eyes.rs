//! Eyeball geometry recovered from an eye mesh: per eyeball the center, radius,
//! front axis and how its texture square is laid out (texture radius grows with
//! the angle from the pupil; azimuth around the axis). The eye shader inverts
//! this to look up the iris through a refracting cornea.

use glam::{Vec2, Vec3};

use crate::glb::{Image, Mesh};

/// One eyeball. `uv(dir)` = `center_uv + (r cos ph * half.x, r sin ph * half.y)`
/// with `r = k * angle(dir, axis)` and `cos ph, sin ph` from `dir`'s components
/// along `e1`, `e2` (unnormalized basis fitted to the mesh).
#[derive(Clone, Copy, Debug)]
pub struct Eyeball {
    pub center: Vec3,
    pub radius: f32,
    pub axis: Vec3,
    pub e1: Vec3,
    pub e2: Vec3,
    pub k: f32,
    pub center_uv: Vec2,
    pub half_uv: Vec2,
}

/// Connected components of a mesh's triangles (vertex lists).
fn components(m: &Mesh) -> Vec<Vec<usize>> {
    let n = m.positions.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for t in m.indices.chunks_exact(3) {
        let a = find(&mut parent, t[0] as usize);
        for &b in &t[1..] {
            let b = find(&mut parent, b as usize);
            parent[b] = a;
        }
    }
    // Welded-by-position seams: vertices at the same spot join too.
    let mut by_pos: std::collections::HashMap<[i32; 3], usize> = Default::default();
    for i in 0..n {
        let p = m.positions[i] * 1e5;
        let key = [p.x as i32, p.y as i32, p.z as i32];
        if let Some(&j) = by_pos.get(&key) {
            let (a, b) = (find(&mut parent, i), find(&mut parent, j));
            parent[a] = b;
        } else {
            by_pos.insert(key, i);
        }
    }
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for i in 0..n {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    groups.into_values().filter(|g| g.len() >= 16).collect()
}

/// Fit every eyeball in `m`.
pub fn fit(m: &Mesh) -> Vec<Eyeball> {
    components(m).iter().filter_map(|g| fit_one(m, g)).collect()
}

/// Turn every eyeball in `m` about its center to look at `target` (the
/// pupil's axis through it): a gaze, as a portrait's subject looks into
/// the lens.
pub fn aim(m: &mut Mesh, target: Vec3) {
    for g in components(m) {
        let Some(e) = fit_one(m, &g) else { continue };
        let to = (target - e.center).normalize_or(e.axis);
        let q = glam::Quat::from_rotation_arc(e.axis, to);
        for &i in &g {
            m.positions[i] = e.center + q * (m.positions[i] - e.center);
            if let Some(n) = m.normals.get_mut(i) {
                *n = q * *n;
            }
            if let Some(t) = m.tangents.get_mut(i) {
                *t = (q * t.truncate()).extend(t.w);
            }
        }
    }
}

/// The eyeball of one connected component's vertices `g`.
fn fit_one(m: &Mesh, g: &[usize]) -> Option<Eyeball> {
    let inv = 1.0 / g.len() as f32;
    let center = g.iter().map(|&i| m.positions[i]).sum::<Vec3>() * inv;
    let radius = g
        .iter()
        .map(|&i| (m.positions[i] - center).length())
        .sum::<f32>()
        * inv;
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    for &i in g {
        lo = lo.min(m.uvs[i]);
        hi = hi.max(m.uvs[i]);
    }
    let center_uv = 0.5 * (lo + hi);
    let half_uv = (0.5 * (hi - lo)).max(Vec2::splat(1e-6));
    // The pupil: the vertex whose UV sits at the square's center.
    let front = g
        .iter()
        .copied()
        .min_by(|&a, &b| {
            let da = (m.uvs[a] - center_uv).length_squared();
            let db = (m.uvs[b] - center_uv).length_squared();
            da.total_cmp(&db)
        })
        .unwrap_or(g[0]);
    let axis = (m.positions[front] - center).normalize_or(Vec3::Z);
    // Texture radius per radian (median over the vertices off the pole).
    let mut ks = Vec::new();
    let (mut e1, mut e2, mut cnt) = (Vec3::ZERO, Vec3::ZERO, 0.0f32);
    for &i in g {
        let d = (m.positions[i] - center).normalize_or_zero();
        let th = d.dot(axis).clamp(-1.0, 1.0).acos();
        let q = (m.uvs[i] - center_uv) / half_uv;
        let r = q.length();
        if th > 0.1 && r < 0.98 {
            ks.push(r / th);
        }
        let perp = d - axis * d.dot(axis);
        if r > 0.05 && r < 0.98 && perp.length() > 0.2 {
            let p = perp.normalize();
            e1 += p * (q.x / r);
            e2 += p * (q.y / r);
            cnt += 1.0;
        }
    }
    if ks.is_empty() || cnt == 0.0 {
        return None;
    }
    ks.sort_by(f32::total_cmp);
    Some(Eyeball {
        center,
        radius,
        axis,
        e1: e1 * (2.0 / cnt),
        e2: e2 * (2.0 / cnt),
        k: ks[ks.len() / 2],
        center_uv,
        half_uv,
    })
}

/// The anatomical iris radius in texture-radius units (`r` of [`Eyeball`]):
/// 5.85 mm on a 12 mm eye, for a texture whose iris cannot be read.
pub const LIMBUS: f32 = 0.155;

/// The iris radius painted on `e`'s texture `img`, in texture-radius units:
/// rings of texels about the pupil, the outermost still clearly unlike the
/// white (half its difference from the iris's middle). A photo's iris may be
/// drawn larger than the anatomical average; the cornea must cover it.
pub fn limbus(e: &Eyeball, img: &Image) -> Option<f32> {
    const RINGS: usize = 100;
    const ANGLES: usize = 48;
    let (w, h) = (img.width as f32, img.height as f32);
    let ring = |r: f32| -> Vec3 {
        let mut acc = Vec3::ZERO;
        for a in 0..ANGLES {
            let ph = a as f32 / ANGLES as f32 * std::f32::consts::TAU;
            let uv = e.center_uv + Vec2::new(ph.cos(), ph.sin()) * r * e.half_uv;
            let (x, y) = (
                ((uv.x.rem_euclid(1.0)) * w) as u32,
                ((uv.y.rem_euclid(1.0)) * h) as u32,
            );
            let i = ((y.min(img.height - 1) * img.width + x.min(img.width - 1)) * 4) as usize;
            acc += Vec3::new(
                img.rgba[i] as f32,
                img.rgba[i + 1] as f32,
                img.rgba[i + 2] as f32,
            ) / 255.0;
        }
        acc / ANGLES as f32
    };
    // Texture radius 0..0.5 (the white well past any iris at 0.35..0.45).
    let rs: Vec<f32> = (0..RINGS).map(|k| 0.5 * k as f32 / RINGS as f32).collect();
    let cols: Vec<Vec3> = rs.iter().map(|&r| ring(r)).collect();
    let white = cols[(RINGS * 7 / 10)..(RINGS * 9 / 10)]
        .iter()
        .sum::<Vec3>()
        / (RINGS / 5) as f32;
    // The iris's middle: halfway from the pupil to the anatomical limbus.
    let mid = cols[((LIMBUS * 0.6 / 0.5) * RINGS as f32) as usize];
    let full = (mid - white).length();
    if full < 0.1 {
        return None;
    }
    (0..RINGS * 7 / 10)
        .rev()
        .find(|&k| (cols[k] - white).length() > 0.5 * full)
        .map(|k| rs[k])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An iris painted larger than the anatomical average is read at its
    /// own radius.
    #[test]
    fn limbus_reads_the_painted_iris() {
        let n = 256u32;
        let painted = 0.19f32;
        let mut rgba = vec![0u8; (n * n * 4) as usize];
        for y in 0..n {
            for x in 0..n {
                let uv = Vec2::new((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32);
                let r = (uv - Vec2::splat(0.5)).length() / 0.5;
                let c = if r < painted {
                    [70, 90, 80]
                } else {
                    [200, 180, 175]
                };
                let i = ((y * n + x) * 4) as usize;
                rgba[i..i + 4].copy_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        let img = Image {
            width: n,
            height: n,
            rgba,
        };
        let e = Eyeball {
            center: Vec3::ZERO,
            radius: 0.012,
            axis: Vec3::Z,
            e1: Vec3::X,
            e2: Vec3::Y,
            k: 0.4,
            center_uv: Vec2::splat(0.5),
            half_uv: Vec2::splat(0.5),
        };
        let r = limbus(&e, &img).expect("an iris");
        assert!((r - painted).abs() < 0.01, "read {r}, painted {painted}");
    }
}
