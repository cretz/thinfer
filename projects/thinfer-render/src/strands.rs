//! Hair guides from ribbon strands: each connected ribbon (two vertices per
//! point, `v` along the strand from the root) becomes a polyline resampled to
//! [`Guides::points`] points carrying the ribbon's width, its across
//! direction and the texture column it was colored from. The GPU grows child
//! fibers around each guide; curly hair's fibers coil around it on their own
//! (the guide is the strand's centerline, its drawn curls smoothed out).

use glam::Vec3;

use crate::glb::{Image, Mesh};

/// Points per resampled guide: straight hair's, and the most a curly
/// strand gets.
pub const POINTS: usize = 40;
const MAX_POINTS: usize = 160;
/// Points per curl period of a curly strand (a coil drawn as a hexagon or
/// finer; fewer turned it into a zigzag, or straight once a period fell
/// under a point's spacing: 13 cm strands of 4.6 mm coils at 40 points).
const CURL_POINTS: f32 = 6.0;

/// Scalp hair density (hairs per m^2): ~200 per cm^2 on a full scalp
/// (trichoscopy norms for adults, 150-250; ~100k-150k hairs on a head).
pub const FOLLICLES: f32 = 2.0e6;
/// Hair fiber diameter (m): 50-100 um across people, ~70 um typical.
pub const FIBER_WIDTH: f32 = 7.0e-5;
/// Neighbors the root density is read over.
const DENSITY_NEIGHBORS: usize = 8;
/// Roots the density is read at (a stride sample: the median settles long
/// before every root).
const DENSITY_QUERIES: usize = 2000;

/// How many real hairs each guide stands for: the scalp's hair density over
/// the guides' own root density (the median, over roots, of `k` neighbors
/// per the disc reaching the `k`th). Guides spread thin stand for more hairs,
/// so a head of a few guides and one of many grow the same amount of hair.
pub fn fibers_per_guide(pts: &[Point], per: usize) -> f32 {
    let roots: Vec<Vec3> = pts
        .chunks_exact(per)
        .map(|g| Vec3::from_slice(&g[0].pos[..3]))
        .collect();
    let k = DENSITY_NEIGHBORS;
    if roots.len() <= k {
        return 1.0;
    }
    let stride = roots.len().div_ceil(DENSITY_QUERIES);
    let mut dens: Vec<f32> = roots
        .iter()
        .step_by(stride)
        .map(|q| {
            // The k smallest squared distances to the other roots.
            let mut near = [f32::MAX; DENSITY_NEIGHBORS + 1];
            for r in &roots {
                let d = q.distance_squared(*r);
                if d < near[k] {
                    near[k] = d;
                    near.sort_unstable_by(f32::total_cmp);
                }
            }
            // near[0] is the root itself.
            k as f32 / (std::f32::consts::PI * near[k].max(1e-12))
        })
        .collect();
    dens.sort_unstable_by(f32::total_cmp);
    (FOLLICLES / dens[dens.len() / 2]).max(1.0)
}

/// A ribbon mesh's guides: `points` per guide, root first.
pub struct Guides {
    pub points: usize,
    pub pts: Vec<Point>,
}

/// One resampled guide point (std430 layout: two vec4).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Point {
    /// xyz, ribbon width (m).
    pub pos: [f32; 4],
    /// Unit across-ribbon direction, texture column u.
    pub side: [f32; 4],
    /// Linear fiber color (texture column average x material color),
    /// ambient visibility (filled by [`occlusion`]).
    pub color: [f32; 4],
    /// Bent normal: mean unoccluded direction (filled by [`occlusion`]),
    /// the guide's length (m, a curl's phase runs along it).
    pub bent: [f32; 4],
}

fn srgb(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Sum of the linear color of the opaque texels in a texture band `u0..u1` x
/// `v0..v1`, and their count.
fn band_color(img: &Image, u0: f32, u1: f32, v0: f32, v1: f32) -> (Vec3, f32) {
    let (w, h) = (img.width as f32, img.height as f32);
    let (x0, x1) = (
        (u0.min(u1) * w) as u32,
        ((u0.max(u1) * w) as u32).max((u0.min(u1) * w) as u32 + 1),
    );
    let (y0, y1) = (
        (v0.min(v1) * h) as u32,
        ((v0.max(v1) * h) as u32).max((v0.min(v1) * h) as u32 + 1),
    );
    let (mut acc, mut n) = (Vec3::ZERO, 0.0);
    for y in y0.min(img.height - 1)..y1.min(img.height) {
        for x in (x0.min(img.width - 1)..x1.min(img.width)).step_by(2) {
            let i = ((y * img.width + x) * 4) as usize;
            if img.rgba[i + 3] > 128 {
                acc += Vec3::new(
                    srgb(img.rgba[i]),
                    srgb(img.rgba[i + 1]),
                    srgb(img.rgba[i + 2]),
                );
                n += 1.0;
            }
        }
    }
    (acc, n)
}

/// Texels a band's color needs before it outweighs its strand's mean: a
/// tip's band holds a few drawn hairs, and one dark one turned the lock's
/// end brown-black.
const BAND_PRIOR: f32 = 64.0;

/// Guides of a ribbon mesh. With `curl` (period, radius; m) each guide is
/// its strand's centerline: the strand's positions averaged over one
/// period, which takes out its drawn turns.
pub fn guides(m: &Mesh, base: Option<&Image>, tint: Vec3, curl: Option<(f32, f32)>) -> Guides {
    let n = m.positions.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            p[i as usize] = p[p[i as usize] as usize];
            i = p[i as usize];
        }
        i
    }
    for t in m.indices.chunks_exact(3) {
        let a = find(&mut parent, t[0]);
        for &b in &t[1..] {
            let b = find(&mut parent, b);
            parent[b as usize] = a;
        }
    }
    let mut groups: std::collections::HashMap<u32, Vec<u32>> = Default::default();
    for i in 0..n as u32 {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    // Strands share texture columns: one sum per distinct band.
    let mut bands: std::collections::HashMap<[i32; 4], (Vec3, f32)> = Default::default();
    let mut band = |lo: f32, hi: f32, va: f32, vb: f32| -> (Vec3, f32) {
        let key = [lo, hi, va, vb].map(|x| (x * 4096.0).round() as i32);
        *bands.entry(key).or_insert_with(|| {
            base.map_or((Vec3::ZERO, 0.0), |img| band_color(img, lo, hi, va, vb))
        })
    };
    let mut roots: Vec<u32> = groups.keys().copied().collect();
    roots.sort_unstable();
    struct Strand {
        rows: Vec<Row>,
        colors: Vec<Vec3>,
        len: f32,
    }
    let mut strands: Vec<Strand> = Vec::with_capacity(roots.len());
    for r in roots {
        let g = &groups[&r];
        // Rows of equal v: one point each (position = mean, width = extent).
        let mut rows: std::collections::BTreeMap<i64, Vec<u32>> = Default::default();
        for &i in g {
            rows.entry((m.uvs[i as usize].y * 1e5).round() as i64)
                .or_default()
                .push(i);
        }
        if rows.len() < 2 {
            continue;
        }
        let mut rows: Vec<Row> = rows
            .into_iter()
            .map(|(k, vs)| {
                let inv = 1.0 / vs.len() as f32;
                let p = vs.iter().map(|&i| m.positions[i as usize]).sum::<Vec3>() * inv;
                let u = vs.iter().map(|&i| m.uvs[i as usize].x).sum::<f32>() * inv;
                let ulo = vs
                    .iter()
                    .map(|&i| m.uvs[i as usize].x)
                    .fold(f32::MAX, f32::min);
                let uhi = vs
                    .iter()
                    .map(|&i| m.uvs[i as usize].x)
                    .fold(f32::MIN, f32::max);
                let (a, b) = (
                    m.positions[vs[0] as usize],
                    m.positions[*vs.last().unwrap_or(&vs[0]) as usize],
                );
                // glTF multiplies COLOR_0 into the base color (a beard's
                // cards carry the photo's color per card, on a neutral
                // texture).
                let tint = if m.colors.is_empty() {
                    Vec3::ONE
                } else {
                    vs.iter().map(|&i| m.colors[i as usize]).sum::<Vec3>() * inv
                };
                Row {
                    v: k as f32 * 1e-5,
                    tint,
                    p,
                    side: (b - a).normalize_or(Vec3::X),
                    width: (b - a).length(),
                    u,
                    u_span: (ulo, uhi),
                }
            })
            .collect();
        // Color per row band, drawn toward the strand's mean as far as the
        // band is thin (falls back to the mean, then the tint).
        let sums: Vec<(Vec3, f32)> = (0..rows.len())
            .map(|r| {
                let (lo, hi) = rows[r].u_span;
                let va = rows[r.saturating_sub(1)].v;
                let vb = rows[(r + 1).min(rows.len() - 1)].v;
                band(lo, hi, va, vb)
            })
            .collect();
        let (all, count) = sums
            .iter()
            .fold((Vec3::ZERO, 0.0), |(a, n), (s, c)| (a + *s, n + c));
        let mean = if count > 0.0 { all / count } else { Vec3::ONE };
        let colors: Vec<Vec3> = sums
            .iter()
            .zip(&rows)
            .map(|((s, c), row)| (*s + mean * BAND_PRIOR) / (c + BAND_PRIOR) * row.tint)
            .collect();
        // Arc length along the drawn strand.
        let mut arc = vec![0.0f32; rows.len()];
        for k in 1..rows.len() {
            arc[k] = arc[k - 1] + rows[k].p.distance(rows[k - 1].p);
        }
        if let Some((period, _)) = curl {
            // The centerline: each point the mean of the strand within half
            // a period each way (by arc length), the ends' windows shrunk to
            // stay on the strand so the root stays at the root.
            let ps: Vec<Vec3> = rows.iter().map(|r| r.p).collect();
            let total = arc[arc.len() - 1];
            for (k, row) in rows.iter_mut().enumerate() {
                let half = (0.5 * period).min(arc[k]).min(total - arc[k]);
                let (mut acc, mut n) = (Vec3::ZERO, 0.0);
                for (q, &a) in ps.iter().zip(&arc) {
                    if (a - arc[k]).abs() <= half {
                        acc += *q;
                        n += 1.0;
                    }
                }
                row.p = if n > 0.0 { acc / n } else { ps[k] };
            }
        }
        let mut len = 0.0;
        for k in 1..rows.len() {
            len += rows[k].p.distance(rows[k - 1].p);
        }
        strands.push(Strand { rows, colors, len });
    }
    // Enough points for the longest strand's coils.
    let points = match curl {
        Some((period, _)) => {
            let longest = strands.iter().map(|s| s.len).fold(0.0, f32::max);
            ((longest / period * CURL_POINTS).ceil() as usize + 1).clamp(POINTS, MAX_POINTS)
        }
        None => POINTS,
    };
    let mut out = Vec::with_capacity(strands.len() * points);
    for st in &strands {
        let rows = &st.rows;
        let (v0, v1) = (rows[0].v, rows[rows.len() - 1].v);
        let mut j = 0;
        for k in 0..points {
            let v = v0 + (v1 - v0) * k as f32 / (points - 1) as f32;
            while j + 2 < rows.len() && rows[j + 1].v < v {
                j += 1;
            }
            let (a, b) = (&rows[j], &rows[j + 1]);
            let t = ((v - a.v) / (b.v - a.v).max(1e-9)).clamp(0.0, 1.0);
            let p = a.p.lerp(b.p, t);
            let side = a.side.lerp(b.side, t).normalize_or(a.side);
            let w = a.width + (b.width - a.width) * t;
            out.push(Point {
                pos: p.extend(w).into(),
                side: side.extend(a.u).into(),
                color: (st.colors[j].lerp(st.colors[j + 1], t) * tint)
                    .extend(1.0)
                    .into(),
                bent: [0.0, 1.0, 0.0, st.len],
            });
        }
    }
    Guides { points, pts: out }
}

/// A ribbon row: one point of a strand.
struct Row {
    v: f32,
    /// The row's vertex color (white when the mesh has none).
    tint: Vec3,
    p: Vec3,
    side: Vec3,
    width: f32,
    u: f32,
    /// Texture u extent of the row.
    u_span: (f32, f32),
}

/// Ambient visibility of every guide point (into `color.w`) and its bent
/// normal (`bent.xyz`): fibers and
/// skin voxelized into an extinction grid (fiber projected area per volume;
/// skin opaque), transmittance averaged over directions around each point.
/// `section` = a guide's fibers' summed width (m). Returns the hair's
/// extinction (1/m): the median over the volume's cells holding hair.
pub fn occlusion(points: &mut [Point], per: usize, skin: &[Vec3], section: f32) -> f32 {
    if points.is_empty() {
        return 0.0;
    }
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in points.iter() {
        let v = Vec3::from_slice(&p.pos[..3]);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let margin = 0.12;
    lo -= Vec3::splat(margin);
    hi += Vec3::splat(margin);
    let n = 96usize;
    let cell = ((hi - lo) / n as f32).max_element();
    let dims = ((hi - lo) / cell)
        .ceil()
        .as_uvec3()
        .min(glam::UVec3::splat(n as u32 * 2));
    let (nx, ny, nz) = (dims.x as usize, dims.y as usize, dims.z as usize);
    let idx = |p: Vec3| -> Option<usize> {
        let q = (p - lo) / cell;
        if q.min_element() < 0.0 || q.x >= nx as f32 || q.y >= ny as f32 || q.z >= nz as f32 {
            return None;
        }
        Some((q.z as usize * ny + q.y as usize) * nx + q.x as usize)
    };
    let mut sigma = vec![0.0f32; nx * ny * nz];
    let vol = cell * cell * cell;
    for g in points.chunks_exact(per) {
        for k in 0..per - 1 {
            let a = Vec3::from_slice(&g[k].pos[..3]);
            let b = Vec3::from_slice(&g[k + 1].pos[..3]);
            if let Some(i) = idx(0.5 * (a + b)) {
                sigma[i] += section * (b - a).length() / vol;
            }
        }
    }
    let density = {
        let mut held: Vec<f32> = sigma.iter().copied().filter(|&s| s > 0.0).collect();
        held.sort_unstable_by(f32::total_cmp);
        held.get(held.len() / 2).copied().unwrap_or(0.0)
    };
    for &s in skin {
        if let Some(i) = idx(s) {
            sigma[i] = sigma[i].max(2.0 / cell);
        }
    }
    // Directions: Fibonacci sphere.
    let dirs: Vec<Vec3> = (0..16)
        .map(|i| {
            let y = 1.0 - (i as f32 + 0.5) / 8.0;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let a = i as f32 * 2.399_963;
            Vec3::new(r * a.cos(), y, r * a.sin())
        })
        .collect();
    let steps = (0.1 / cell).ceil() as usize;
    let ao = |p: Vec3| -> (f32, Vec3) {
        let mut acc = 0.0;
        let mut bent = Vec3::ZERO;
        for d in &dirs {
            let mut tau = 0.0;
            for s in 1..=steps {
                match idx(p + *d * (s as f32 * cell)) {
                    Some(i) => tau += sigma[i] * cell,
                    None => break,
                }
                if tau > 6.0 {
                    break;
                }
            }
            let tr = (-tau).exp();
            acc += tr;
            bent += *d * tr;
        }
        (acc / dirs.len() as f32, bent.normalize_or(Vec3::Y))
    };
    let apply = |chunk: &mut [Point]| {
        for p in chunk {
            let (a, b) = ao(Vec3::from_slice(&p.pos[..3]));
            p.color[3] = a;
            p.bent = b.extend(p.bent[3]).into();
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = points.len().div_ceil(threads).max(per);
        std::thread::scope(|s| {
            for c in points.chunks_mut(per) {
                s.spawn(|| apply(c));
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    apply(points);
    density
}
