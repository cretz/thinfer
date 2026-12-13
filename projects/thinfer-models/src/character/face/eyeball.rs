//! The eyeballs as the front photo shows them. Each texel of an eye's
//! texture (the layout [`surface::eyeballs`] lays) is placed on its sphere;
//! where it faces the photo's camera and lands on the photo's eye (the face
//! parse's eye class, its edge pixels excepted: they mix in the lashes and
//! lids), it takes the photo's pixel there. The procedural eye drew its own
//! iris and sclera, and those were the largest part of what kept the eyes
//! from the person's (identity of renders with the photo's eyeball pasted
//! in, 6 subjects: .918 of the whole).
//!
//! The photo's pixels carry its light; the skin texture does not (its
//! photos are delit). The skin around the eye, the texture's color over
//! the photo's at the same points, brings the eye into the texture's terms,
//! so the eye keeps its brightness against the skin.

use super::fit::Camera;
use super::project::{AO_REMOVE, FaceLayer};
use super::{Photo, class};
use crate::anny::geom::{TriBvh, add, dot, norm, scale, sub};
use crate::character::atlas::Sheet;
use crate::character::surface::{EYEBALL_RADIUS, Eye, Texel, eyeball_dir, point_ao, texel_ao};

/// The skin read for the color gain: within this many eyeball radii of the
/// eye's center (the lids and the skin next to them, lit as the eye is).
const AROUND: f64 = 1.5;

/// Each eye's texture square (`n x n`, side by side in `eyes`' order, RGBA:
/// alpha 255 over the texture's disk, 0 outside it and for an eye the
/// photo does not show), or None when the photo shows no eye.
pub fn photo_texture(
    eyes: &[Eye],
    cam: &Camera,
    ph: &Photo,
    texels: &[Texel],
    layer: &FaceLayer,
    occluder: &TriBvh,
    n: usize,
) -> Option<Vec<[u8; 4]>> {
    let (gain, skin, skin_ao) = skin_gain(eyes, cam, ph, texels, layer, occluder)?;
    let (w, h) = (ph.img.w, ph.img.h);
    let is_eye = |x: isize, y: isize| {
        x >= 0
            && y >= 0
            && (x as usize) < w
            && (y as usize) < h
            && matches!(
                ph.classes[y as usize * w + x as usize],
                class::L_EYE | class::R_EYE
            )
    };
    // The parse's edge is as uncertain as one of its pixels: a texel counts
    // when every image pixel within that of it is eye.
    let rad = ph.parse_px.max(1.0);
    let span = rad.ceil() as isize;
    let reach: Vec<(isize, isize)> = (-span..=span)
        .flat_map(|dy| (-span..=span).map(move |dx| (dx, dy)))
        .filter(|&(dx, dy)| ((dx * dx + dy * dy) as f64).sqrt() <= rad)
        .collect();
    let f = cam.forward();
    let stride = n * eyes.len();
    let mut out = vec![[0u8; 4]; stride * n];
    let mut seen = 0usize;
    let mut irises = Vec::new();
    for (k, e) in eyes.iter().enumerate() {
        let mut tile: Vec<Option<[u8; 3]>> = vec![None; n * n];
        for j in 0..n {
            for i in 0..n {
                // Layer UVs are v-up (flipped on export): row j is v = 1 - j / n.
                let (u, v) = (
                    (i as f64 + 0.5) / n as f64,
                    1.0 - (j as f64 + 0.5) / n as f64,
                );
                let Some(d) = eyeball_dir(e, u, v) else {
                    continue;
                };
                if dot(d, f) >= 0.0 {
                    continue;
                }
                let p = add(e.center, scale(d, e.radius));
                let q = cam.project(p);
                let (x, y) = (q[0].floor() as isize, q[1].floor() as isize);
                let inside = reach.iter().all(|(dx, dy)| is_eye(x + dx, y + dy));
                if !inside {
                    continue;
                }
                let c = ph.img.sample(q[0] as f32 - 0.5, q[1] as f32 - 0.5);
                // Delit as the skin is ([`AO_REMOVE`]): the lids' shade on the
                // eye comes out against the skin's around it.
                let ao = point_ao(p, d, (i as u64, (k * n + j) as u64), occluder) as f64;
                let delit = (skin_ao / ao).powf(AO_REMOVE);
                let px = [0, 1, 2].map(|ch| {
                    let lin = to_linear(c[ch] as f64 / 255.0) * gain[ch] * delit;
                    (to_gamma(lin) * 255.0).round() as u8
                });
                tile[j * n + i] = Some(px);
                seen += 1;
            }
        }
        if tile.iter().all(Option::is_none) {
            continue;
        }
        // The iris's size on this eyeball's texture (arc from the pupil,
        // laid as [`surface::eyeballs`] lays it), in texels.
        let arc = e.radius * (IRIS_RADIUS / e.radius).asin();
        let expect = 0.5 * arc / (EYEBALL_RADIUS * std::f64::consts::PI) * n as f64;
        let iris = iris(&tile, n, expect, skin);
        irises.push(iris);
        for (j, row) in extend(&tile, n, iris, skin).chunks(n).enumerate() {
            for (i, c) in row.iter().enumerate() {
                if let Some(c) = c {
                    out[j * stride + k * n + i] = [c[0], c[1], c[2], 255];
                }
            }
        }
    }
    tracing::info!(target: "thinfer::diag", ?gain, ?skin, skin_ao, texels = seen, ?irises, parse_px = ph.parse_px, "photo eyeballs");
    (seen > 0).then_some(out)
}

/// A human iris's radius (m): about 11.7 mm across, as the painted eye.
const IRIS_RADIUS: f64 = 0.00585;
/// Radii tried around the expected one (faces and fits vary).
const IRIS_SCALES: [f64; 4] = [0.85, 0.95, 1.05, 1.15];

fn lum(c: &[u8; 3]) -> f64 {
    (c[0] as f64 * 299.0 + c[1] as f64 * 587.0 + c[2] as f64 * 114.0) / 1000.0
}

/// The iris in a tile (center x, y and radius, texels): the disk about the
/// expected radius whose seen texels are darkest against the ring around
/// it (half its radius wide): its white ([`white`]), which an iris has on
/// both sides (a lash line or a lid's corner has skin). At least a third
/// of the disk must be seen (lids cover an iris's top, rarely more).
fn iris(tile: &[Option<[u8; 3]>], n: usize, expect: f64, skin: [u8; 3]) -> [f64; 3] {
    let seen: Vec<(f64, f64, f64, bool)> = (0..n * n)
        .filter_map(|o| {
            tile[o].map(|c| {
                let (x, y) = ((o % n) as f64 + 0.5, (o / n) as f64 + 0.5);
                (x, y, lum(&c), white(&c, skin))
            })
        })
        .collect();
    let (x0, x1) = seen
        .iter()
        .fold((f64::MAX, f64::MIN), |a, s| (a.0.min(s.0), a.1.max(s.0)));
    let (y0, y1) = seen
        .iter()
        .fold((f64::MAX, f64::MIN), |a, s| (a.0.min(s.1), a.1.max(s.1)));
    let mut best = (f64::MAX, [n as f64 / 2.0, n as f64 / 2.0, expect]);
    for r in IRIS_SCALES.map(|s| s * expect) {
        let need = std::f64::consts::PI * r * r / 3.0;
        let mut cy = y0;
        while cy <= y1 {
            let mut cx = x0;
            while cx <= x1 {
                let (mut din, mut nin, mut dout, mut nout) = (0.0, 0.0, 0.0, 0.0);
                let (mut left, mut right) = (false, false);
                for &(x, y, l, w) in &seen {
                    let d2 = (x - cx).powi(2) + (y - cy).powi(2);
                    if d2 < r * r {
                        (din, nin) = (din + l, nin + 1.0);
                    } else if w && d2 < 2.25 * r * r {
                        (dout, nout) = (dout + l, nout + 1.0);
                        (left, right) = (left || x < cx, right || x > cx);
                    }
                }
                if nin >= need && left && right {
                    let score = din / nin - dout / nout;
                    if score < best.0 {
                        best = (score, [cx, cy, r]);
                    }
                }
                cx += 2.0;
            }
            cy += 2.0;
        }
    }
    best.1
}

/// Angular bins of [`extend`]'s polar table.
const ANGLES: usize = 180;

/// Every texel of the tile inside the texture's disk. In the iris: seen
/// texels as they are, the rest (under a lid) the iris's color at the same
/// distance from its center at the nearest seen angle. Outside it: the
/// white ([`white`]) as seen; the rest (lid margin and lashes the parse
/// called eye, under the lids, the back) the seen white's median.
fn extend(
    tile: &[Option<[u8; 3]>],
    n: usize,
    iris: [f64; 3],
    skin: [u8; 3],
) -> Vec<Option<[u8; 3]>> {
    let polar = |i: usize, j: usize| {
        let (dx, dy) = (i as f64 + 0.5 - iris[0], j as f64 + 0.5 - iris[1]);
        let a = (dy.atan2(dx) / std::f64::consts::TAU).rem_euclid(1.0);
        (dx.hypot(dy), ((a * ANGLES as f64) as usize).min(ANGLES - 1))
    };
    let radii = iris[2].ceil() as usize + 1;
    let mut acc = vec![([0.0f64; 3], 0usize); radii * ANGLES];
    let mut outside: Vec<[u8; 3]> = Vec::new();
    for j in 0..n {
        for i in 0..n {
            let Some(c) = tile[j * n + i] else { continue };
            let (r, a) = polar(i, j);
            if r < iris[2] {
                let cell = &mut acc[r as usize * ANGLES + a];
                for (s, v) in cell.0.iter_mut().zip(c) {
                    *s += v as f64;
                }
                cell.1 += 1;
            } else {
                outside.push(c);
            }
        }
    }
    let mut whites: Vec<[u8; 3]> = outside.into_iter().filter(|c| white(c, skin)).collect();
    let white_median = (!whites.is_empty()).then(|| {
        [0, 1, 2].map(|ch| {
            whites.sort_by_key(|c| c[ch]);
            whites[whites.len() / 2][ch]
        })
    });
    let at = |r: usize, a: usize| {
        let (s, k) = acc[r * ANGLES + a];
        (k > 0).then(|| s.map(|v| (v / k as f64).round() as u8))
    };
    // Per distance, every angle's nearest seen color; a distance with none
    // takes the one inside it.
    let mut table: Vec<Option<[u8; 3]>> = vec![None; radii * ANGLES];
    for r in 0..radii {
        let any = (0..ANGLES).any(|a| at(r, a).is_some());
        for a in 0..ANGLES {
            table[r * ANGLES + a] = if any {
                (0..=ANGLES / 2).find_map(|d| {
                    at(r, (a + d) % ANGLES).or_else(|| at(r, (a + ANGLES - d) % ANGLES))
                })
            } else if r > 0 {
                table[(r - 1) * ANGLES + a]
            } else {
                None
            };
        }
    }
    (0..n * n)
        .map(|o| {
            let (i, j) = (o % n, o / n);
            let (dx, dy) = (
                (i as f64 + 0.5) / n as f64 - 0.5,
                (j as f64 + 0.5) / n as f64 - 0.5,
            );
            if 2.0 * dx.hypot(dy) >= 1.0 {
                return None;
            }
            let (r, a) = polar(i, j);
            if r < iris[2] {
                tile[o].or(table[r as usize * ANGLES + a]).or(white_median)
            } else {
                tile[o].filter(|c| white(c, skin)).or(white_median)
            }
        })
        .collect()
}

/// The eye's white, told from skin by color: a color whose chromaticity
/// is nearer neutral than the person's skin around the eye (`skin`).
fn white(c: &[u8; 3], skin: [u8; 3]) -> bool {
    let chroma = |c: [u8; 3]| {
        let t = (c[0] as f64 + c[1] as f64 + c[2] as f64).max(1.0);
        c.map(|v| v as f64 / t)
    };
    let d2 = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>();
    let x = chroma(*c);
    d2(x, [1.0 / 3.0; 3]) < d2(x, chroma(skin))
}

/// Per channel, the skin texture's linear color over the photo's at the
/// skin around the eyes (medians), on the head texels the photo sees; and
/// that skin's color in the texture and its occlusion (median).
fn skin_gain(
    eyes: &[Eye],
    cam: &Camera,
    ph: &Photo,
    texels: &[Texel],
    layer: &FaceLayer,
    occluder: &TriBvh,
) -> Option<([f64; 3], [u8; 3], f64)> {
    let f = cam.forward();
    let (w, h) = (ph.img.w, ph.img.h);
    let (mut tex, mut photo): (Vec<[f64; 3]>, Vec<[f64; 3]>) = (Vec::new(), Vec::new());
    let mut aos: Vec<f64> = Vec::new();
    for t in texels.iter().filter(|t| t.sheet == Sheet::Head) {
        if !eyes
            .iter()
            .any(|e| norm(sub(t.p, e.center)) < AROUND * e.radius)
        {
            continue;
        }
        if dot(t.n, f) >= 0.0 {
            continue;
        }
        let c = layer.rgba[(t.y * layer.w + t.x) as usize];
        if c[3] < 255 {
            continue;
        }
        let q = cam.project(t.p);
        let (x, y) = (q[0].floor(), q[1].floor());
        if x < 0.0 || y < 0.0 || x as usize >= w || y as usize >= h {
            continue;
        }
        if ph.classes[y as usize * w + x as usize] != class::SKIN {
            continue;
        }
        let p = ph.img.sample(q[0] as f32 - 0.5, q[1] as f32 - 0.5);
        tex.push([0, 1, 2].map(|ch| to_linear(c[ch] as f64 / 255.0)));
        aos.push(texel_ao(t, occluder) as f64);
        photo.push([0, 1, 2].map(|ch| to_linear(p[ch] as f64 / 255.0)));
    }
    if tex.is_empty() {
        return None;
    }
    let median = |v: &mut Vec<[f64; 3]>, ch: usize| {
        v.sort_by(|a, b| a[ch].total_cmp(&b[ch]));
        v[v.len() / 2][ch]
    };
    let t = [0, 1, 2].map(|ch| median(&mut tex, ch));
    let gain = [0, 1, 2].map(|ch| t[ch] / median(&mut photo, ch).max(1e-6));
    aos.sort_by(f64::total_cmp);
    Some((
        gain,
        t.map(|v| (to_gamma(v) * 255.0).round() as u8),
        aos[aos.len() / 2],
    ))
}

fn to_linear(v: f64) -> f64 {
    v.max(0.0).powf(2.2)
}

fn to_gamma(v: f64) -> f64 {
    v.clamp(0.0, 1.0).powf(1.0 / 2.2)
}
