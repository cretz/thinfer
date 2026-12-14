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
use super::project::FaceLayer;
use super::{Photo, class};
use crate::anny::geom::{TriBvh, add, dot, norm, scale, sub};
use crate::character::atlas::Sheet;
use crate::character::surface::{EYEBALL_RADIUS, Eye, Texel, eyeball_dir, texel_ao};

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
    let mut tiles = Vec::new();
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
                // The socket's shade stays in: no renderer puts the lids' and
                // lashes' shade back on an eyeball (taken out as the skin's
                // is, the whites rendered at 1.85x their photo brightness
                // against the skin, near paper white).
                let px = [0, 1, 2].map(|ch| {
                    let lin = to_linear(c[ch] as f64 / 255.0) * gain[ch];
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
        let found = iris(&tile, n, expect, skin);
        irises.push(found);
        tiles.push((k, tile, found, expect));
    }
    // One iris for both eyes: the photos' iris colors pooled into a radial
    // profile (catchlights, lid and lash pixels dropped), then drawn
    // centered on each eyeball's axis (gaze is the eye's rotation, not
    // paint) with one pupil size and one white.
    let (profile, white) = iris_profile(&tiles, n, skin)?;
    for (k, _, _, expect) in &tiles {
        for (j, row) in draw_eye(n, *expect, &profile, white, *k as u64)
            .chunks(n)
            .enumerate()
        {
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

/// One eye's seen tile: its index, texels, found iris (center x, y, radius)
/// and the anatomical iris radius (texels).
type EyeTile = (usize, Vec<Option<[u8; 3]>>, [f64; 3], f64);

/// Pupil over iris diameter (studio light).
const PUPIL: f64 = 0.34;
/// Radial bins of the pooled iris profile (pupil edge to limbus).
const BINS: usize = 12;

/// The pooled iris: per radial bin (pupil edge to limbus) the median linear
/// color of the seen iris texels of every eye, without catchlights (far
/// brighter than the iris's median), lashes/shadow (far darker) and lid
/// skin ([`skin_like`]); and the median white of all eyes.
fn iris_profile(tiles: &[EyeTile], n: usize, skin: [u8; 3]) -> Option<(Vec<[f64; 3]>, [u8; 3])> {
    let mut samples: Vec<(f64, [f64; 3], f64)> = Vec::new();
    let mut whites: Vec<[u8; 3]> = Vec::new();
    for (_, tile, iris, _) in tiles {
        for (o, c) in tile.iter().enumerate() {
            let Some(c) = *c else { continue };
            let (dx, dy) = (
                (o % n) as f64 + 0.5 - iris[0],
                (o / n) as f64 + 0.5 - iris[1],
            );
            let rho = dx.hypot(dy) / iris[2];
            if rho >= 1.15 && white(&c, skin) {
                whites.push(c);
            } else if (PUPIL * 1.1..0.97).contains(&rho) && !skin_like(&c, skin) {
                samples.push((rho, c.map(|v| to_linear(v as f64 / 255.0)), lum(&c)));
            }
        }
    }
    if samples.is_empty() {
        return None;
    }
    let mut ls: Vec<f64> = samples.iter().map(|s| s.2).collect();
    ls.sort_by(f64::total_cmp);
    let med = ls[ls.len() / 2];
    let lo = PUPIL * 1.1;
    let mut bins: Vec<Vec<[f64; 3]>> = vec![Vec::new(); BINS];
    for (rho, c, l) in samples {
        if l > med * 1.6 || l < med * 0.4 {
            continue;
        }
        let b = (((rho - lo) / (0.97 - lo)) * BINS as f64) as usize;
        bins[b.min(BINS - 1)].push(c);
    }
    let medians: Vec<Option<[f64; 3]>> = bins
        .iter_mut()
        .map(|v| {
            (v.len() >= 3).then(|| {
                [0, 1, 2].map(|ch| {
                    v.sort_by(|a, b| a[ch].total_cmp(&b[ch]));
                    v[v.len() / 2][ch]
                })
            })
        })
        .collect();
    // Empty bins take their nearest filled neighbor.
    let filled: Vec<usize> = (0..BINS).filter(|&b| medians[b].is_some()).collect();
    if filled.is_empty() {
        return None;
    }
    let profile = (0..BINS)
        .map(|b| {
            let near = filled
                .iter()
                .min_by_key(|&&f| f.abs_diff(b))
                .copied()
                .unwrap_or(0);
            medians[near].unwrap_or([0.1; 3])
        })
        .collect();
    let white = if whites.is_empty() {
        [225, 220, 215]
    } else {
        [0, 1, 2].map(|ch| {
            whites.sort_by_key(|c| c[ch]);
            whites[whites.len() / 2][ch]
        })
    };
    Some((profile, white))
}

fn hash(a: u64, b: u64) -> f64 {
    let mut x = a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 31;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Periodic value noise around the iris (`a` in turns, `f` cells around).
fn ring_noise(a: f64, f: u64, seed: u64) -> f64 {
    let x = a.rem_euclid(1.0) * f as f64;
    let (i, t) = (x.floor() as u64, x.fract());
    let t = t * t * (3.0 - 2.0 * t);
    hash(i % f, seed) * (1.0 - t) + hash((i + 1) % f, seed) * t
}

/// An eye's texture square: the pooled iris profile drawn about the tile's
/// center (the eyeball's axis) with fibers, crypts, collarette, limbal ring
/// and a soft pupil; the shared white elsewhere in the disk.
fn draw_eye(
    n: usize,
    radius: f64,
    profile: &[[f64; 3]],
    white: [u8; 3],
    seed: u64,
) -> Vec<Option<[u8; 3]>> {
    let white_lin = white.map(|v| to_linear(v as f64 / 255.0));
    let smooth = |e0: f64, e1: f64, x: f64| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let lo = PUPIL * 1.1;
    (0..n * n)
        .map(|o| {
            let (fx, fy) = (
                (o % n) as f64 + 0.5 - n as f64 / 2.0,
                (o / n) as f64 + 0.5 - n as f64 / 2.0,
            );
            if 2.0 * fx.hypot(fy) >= n as f64 {
                return None;
            }
            let rho = fx.hypot(fy) / radius;
            let a = fy.atan2(fx) / std::f64::consts::TAU;
            // Radial profile (linear interpolation between bins).
            let x = ((rho - lo) / (0.97 - lo) * BINS as f64 - 0.5).clamp(0.0, (BINS - 1) as f64);
            let (b, t) = (x.floor() as usize, x.fract());
            let base: [f64; 3] = std::array::from_fn(|c| {
                profile[b][c] * (1.0 - t) + profile[(b + 1).min(BINS - 1)][c] * t
            });
            // Fibers: streaks around the iris, finer toward the pupil.
            let fib = 0.55 * ring_noise(a, 90, seed * 7 + 1)
                + 0.3 * ring_noise(a, 210, seed * 7 + 2)
                + 0.15 * ring_noise(a + rho * 0.05, 400, seed * 7 + 3);
            let mut g = 0.78 + 0.44 * fib;
            // Crypts: darker pits between collarette and mid iris.
            let crypt = ring_noise(a + 0.37 * (rho * 6.0).floor(), 26, seed * 7 + 4);
            g *= 1.0
                - 0.3
                    * smooth(0.72, 0.9, crypt)
                    * smooth(0.42, 0.5, rho)
                    * (1.0 - smooth(0.7, 0.8, rho));
            // Collarette: a lighter wavy ring a third of the way out.
            let cr = 0.44 + 0.03 * (ring_noise(a, 14, seed * 7 + 5) - 0.5);
            g *= 1.0 + 0.18 * (1.0 - smooth(0.0, 0.05, (rho - cr).abs()));
            // Limbal ring: the iris darkens into its edge.
            g *= 1.0 - 0.55 * smooth(0.82, 1.0, rho);
            let iris: [f64; 3] = base.map(|v| v * g);
            // Pupil and iris edge, both soft.
            let pupil = 1.0 - smooth(PUPIL - 0.03, PUPIL + 0.02, rho);
            let edge = smooth(0.98, 1.04, rho);
            let c: [f64; 3] = std::array::from_fn(|k| {
                let in_iris = iris[k] * (1.0 - pupil) + 0.012 * pupil;
                in_iris * (1.0 - edge) + white_lin[k] * edge
            });
            Some(c.map(|v| (to_gamma(v) * 255.0).round() as u8))
        })
        .collect()
}

/// Lid or lash-line skin the parse called eye: skin's chroma at skin's
/// brightness (an iris is darker than skin, or nearer neutral: grey, green
/// and blue eyes stay, and so do dark brown ones).
fn skin_like(c: &[u8; 3], skin: [u8; 3]) -> bool {
    !white(c, skin) && lum(c) >= 0.75 * lum(&skin)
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
    let p = [0, 1, 2].map(|ch| median(&mut photo, ch));
    // Brightness only: the eye keeps its own color. Per channel, the skin
    // texture's tone over the photo's tinted the whites (pink against a
    // warmer skin texture).
    let lum = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let g = lum(t) / lum(p).max(1e-6);
    let gain = [g; 3];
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
