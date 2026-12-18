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
use super::lids::{self, PhotoEye};
use super::project::FaceLayer;
use super::{Photo, class};
use crate::anny::geom::{TriBvh, add, dot, norm, sub};
use crate::character::atlas::Sheet;
use crate::character::surface::{EYEBALL_RADIUS, Eye, Texel, texel_ao};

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
    let stride = n * eyes.len();
    let mut out = vec![[0u8; 4]; stride * n];
    let mut seen = 0usize;
    let mut patches = Vec::new();
    // The iris's radius in photo pixels.
    let photo_eyes = PhotoEye::from_mesh(&ph.mesh);
    for (k, e) in eyes.iter().enumerate() {
        // The photo's iris (Face Mesh V2) on this eye.
        let Some((_, _, q)) = lids::matched(e, cam, &photo_eyes) else {
            continue;
        };
        // The photo's eye pixels about this eye's pupil (the face looks
        // along -Y): its opening reaches ~1.25 eyeball radii to the side.
        let pupil = cam.project(add(e.center, [0.0, -e.radius, 0.0]));
        let reach_px = PATCH * e.radius * cam.s;
        let (x0, x1) = (
            (pupil[0] - reach_px).floor().max(0.0) as isize,
            (pupil[0] + reach_px).ceil().min(w as f64 - 1.0) as isize,
        );
        let (y0, y1) = (
            (pupil[1] - reach_px).floor().max(0.0) as isize,
            (pupil[1] + reach_px).ceil().min(h as f64 - 1.0) as isize,
        );
        let mut px = Vec::new();
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (cx, cy) = (x as f64 + 0.5, y as f64 + 0.5);
                if (cx - pupil[0]).hypot(cy - pupil[1]) > reach_px
                    || !reach.iter().all(|(dx, dy)| is_eye(x + dx, y + dy))
                {
                    continue;
                }
                let c = ph.img.sample(x as f32, y as f32);
                // In the texture's terms (its brightness against the skin);
                // the whites' color is read where they are unshaded
                // ([`sclera`]).
                let c = [0, 1, 2].map(|ch| {
                    let lin = to_linear(c[ch] as f64 / 255.0) * gain[ch];
                    (to_gamma(lin) * 255.0).round() as u8
                });
                px.push((cx, cy, c));
            }
        }
        if px.is_empty() {
            continue;
        }
        seen += px.len();
        let found = [q.iris[0], q.iris[1], q.radius];
        // Where the model's pupil lands against the photo's iris (px): the
        // eye's placement (its gaze moves the iris by up to ~0.2 iris radii).
        tracing::info!(target: "thinfer::diag", eye = k, pupil_x = pupil[0], pupil_y = pupil[1], iris_x = found[0], iris_y = found[1], "photo eyeball placement");
        // The iris's size on this eyeball's texture (arc from the pupil,
        // laid as [`surface::eyeballs`] lays it), in texels.
        let arc = e.radius * (IRIS_RADIUS / e.radius).asin();
        let expect = 0.5 * arc / (EYEBALL_RADIUS * std::f64::consts::PI) * n as f64;
        patches.push(EyePatch {
            k,
            px,
            iris: found,
            expect,
        });
    }
    // One iris for both eyes: the photos' iris colors pooled (catchlights,
    // lid and lash pixels dropped), then drawn centered on each eyeball's
    // axis (gaze is the eye's rotation, not paint) with one pupil size and
    // one white.
    // The photo's iris radius (px), both eyes' mean.
    let iris_px = patches.iter().map(|p| p.iris[2]).sum::<f64>() / patches.len().max(1) as f64;
    let blur = PHOTO_BLUR_PX / iris_px;
    let pupil = pupil_share(&patches).unwrap_or(PUPIL);
    let (iris_lin, white) = iris_color(&patches, skin, blur, pupil)?;
    let irises: Vec<[f64; 3]> = patches.iter().map(|p| p.iris).collect();
    for p in &patches {
        let (k, expect) = (p.k, p.expect);
        for (j, row) in draw_eye(n, expect, pupil, iris_lin, white, k as u64)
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
    let iris_rgb = iris_lin.map(|v| (to_gamma(v) * 255.0).round() as u8);
    tracing::info!(target: "thinfer::diag", ?gain, ?skin, skin_ao, pixels = seen, iris_px, ?irises, ?iris_rgb, blur, pupil, ?white, parse_px = ph.parse_px, "photo eyeballs");
    (seen > 0).then_some(out)
}

/// The photo's eye pixels read for an eye: within this many eyeball radii
/// of its pupil.
const PATCH: f64 = 1.6;

/// A human iris's radius (m): about 11.7 mm across, as the painted eye.
pub(crate) const IRIS_RADIUS: f64 = 0.00585;
fn lum(c: &[u8; 3]) -> f64 {
    (c[0] as f64 * 299.0 + c[1] as f64 * 587.0 + c[2] as f64 * 114.0) / 1000.0
}

/// One eye as the photo shows it: the eye's index, its photo pixels
/// (center x, y and color in the texture's terms), the iris found among
/// them (center x, y and radius, photo pixels) and the anatomical iris
/// radius on its texture (texels).
struct EyePatch {
    k: usize,
    px: Vec<(f64, f64, [u8; 3])>,
    iris: [f64; 3],
    expect: f64,
}

/// Pupil over iris diameter when the photo's cannot be read (studio light).
const PUPIL: f64 = 0.34;
/// The pupil's share of the iris a photo may be read as (bright light
/// narrows it to ~2 mm of 11.7, dim widens it to ~5).
const PUPIL_RANGE: (f64, f64) = (0.17, 0.45);
/// Ring width (photo pixels) of the pupil's radial profile.
const PUPIL_RING_PX: f64 = 0.5;

/// The pupil's share of the iris's radius in the photo, pooled over the
/// eyes: per eye, the median brightness of each thin ring about the iris's
/// center (a catchlight is a few of a ring's pixels), and the first radius
/// where it passes halfway from the pupil's to the iris's (a blurred edge
/// passes half its step where the edge is).
fn pupil_share(patches: &[EyePatch]) -> Option<f64> {
    let mut shares: Vec<f64> = patches
        .iter()
        .filter_map(|p| {
            let r = p.iris[2];
            let rings = (r / PUPIL_RING_PX).ceil() as usize;
            let mut by_ring: Vec<Vec<f64>> = vec![Vec::new(); rings];
            for &(x, y, c) in &p.px {
                let d = (x - p.iris[0]).hypot(y - p.iris[1]);
                if d < r {
                    by_ring[((d / PUPIL_RING_PX) as usize).min(rings - 1)].push(lum(&c));
                }
            }
            let med: Vec<Option<f64>> = by_ring
                .iter_mut()
                .map(|v| {
                    (!v.is_empty()).then(|| {
                        v.sort_by(f64::total_cmp);
                        v[v.len() / 2]
                    })
                })
                .collect();
            let dark = med.iter().take(2).flatten().copied().reduce(f64::min)?;
            let mid = med[rings / 2..rings * 9 / 10].iter().flatten().copied();
            let mut mids: Vec<f64> = mid.collect();
            mids.sort_by(f64::total_cmp);
            let level = *mids.get(mids.len() / 2)?;
            let half = 0.5 * (dark + level);
            let ring = med.iter().position(|m| m.is_some_and(|m| m > half))?;
            Some((ring as f64 * PUPIL_RING_PX / r).clamp(PUPIL_RANGE.0, PUPIL_RANGE.1))
        })
        .collect();
    shares.sort_by(f64::total_cmp);
    shares.get(shares.len() / 2).copied()
}
/// The iris is pooled below this share of its radius under its center.
const LOWER: f64 = 0.3;
/// How far (photo pixels) the photo's blur carries the pupil's black and
/// the limbus's ring into the iris: its pooled color is read past them.
const PHOTO_BLUR_PX: f64 = 1.5;

/// The pooled iris: the median linear color of the seen iris pixels of
/// every eye, past the pupil and short of the limbus by the photo's blur
/// (`blur`, iris radii), without catchlights (far brighter than the iris's
/// median), lashes/shadow (far darker) and lid skin ([`skin_like`]); and
/// the median white of all eyes. One color: a photo's iris is ~13 px in
/// radius, and a radial profile of it (12 bins) read the blurred pupil into
/// its inner half (sE: 33-44 of 255 against the photo's 60-90).
fn iris_color(
    patches: &[EyePatch],
    skin: [u8; 3],
    blur: f64,
    pupil: f64,
) -> Option<([f64; 3], [u8; 3])> {
    let mut samples: Vec<(f64, [f64; 3], f64)> = Vec::new();
    let mut whites: Vec<[u8; 3]> = Vec::new();
    for p in patches {
        let iris = p.iris;
        for &(x, y, c) in &p.px {
            let (dx, dy) = (x - iris[0], y - iris[1]);
            let rho = dx.hypot(dy) / iris[2];
            // The iris's lower part (image rows grow downward): the upper
            // lid and its lashes cover and shade the top, darker and warmer
            // than the iris (pooled whole, a grey iris went brown; read off
            // the photos, the lower part's color is the closest to the
            // iris's own on grey, green and brown eyes alike).
            let lower = dy > LOWER * iris[2];
            if rho >= 1.15 && white(&c, skin) {
                whites.push(c);
            } else if lower && (pupil + blur..1.0 - blur).contains(&rho) && !skin_like(&c, skin) {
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
    let mut kept: Vec<[f64; 3]> = samples
        .into_iter()
        .filter(|s| (med * 0.4..=med * 1.6).contains(&s.2))
        .map(|s| s.1)
        .collect();
    if kept.len() < 3 {
        return None;
    }
    let iris = [0, 1, 2].map(|ch| {
        kept.sort_by(|a, b| a[ch].total_cmp(&b[ch]));
        kept[kept.len() / 2][ch]
    });
    let white = if whites.is_empty() {
        [225, 220, 215]
    } else {
        sclera(&mut whites)
    };
    Some((iris, white))
}

/// Brightest share of the whites whose color is the sclera's own.
const UNSHADED: f64 = 0.25;

/// The sclera's albedo: the unshaded whites', the brightest of them, in
/// color and brightness; the renderer shades it under the lids. Shaded
/// whites take the lids' color by interreflection: their median was pink
/// (sD r/g 1.43 linear) where the open sclera reads near neutral
/// (1.06-1.12). Their median brightness (the lids' shade taken in, then
/// the renderer's added) rendered 0.43-0.90x the photos' whites (sB, sD,
/// sP, sE), once the renderer's eye shading darkened.
fn sclera(whites: &mut [[u8; 3]]) -> [u8; 3] {
    let lin = |c: &[u8; 3]| c.map(|v| to_linear(v as f64 / 255.0));
    let y = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    whites.sort_by(|a, b| y(lin(a)).total_cmp(&y(lin(b))));
    let top = &whites[((whites.len() as f64 * (1.0 - UNSHADED)) as usize).min(whites.len() - 1)..];
    let level = y(lin(&top[top.len() / 2]));
    let mut chroma: Vec<[f64; 3]> = top
        .iter()
        .map(|c| {
            let l = lin(c);
            let s = y(l).max(1e-6);
            l.map(|v| v / s)
        })
        .collect();
    [0, 1, 2].map(|ch| {
        chroma.sort_by(|a, b| a[ch].total_cmp(&b[ch]));
        (to_gamma(chroma[chroma.len() / 2][ch] * level) * 255.0).round() as u8
    })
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

/// The limbus's width past the iris (iris radii): ~1.5 mm of translucent
/// cornea-sclera junction over a 5.85 mm iris radius.
const LIMBUS: f64 = 0.25;
/// How much the limbus greys the white at the iris's edge.
const LIMBUS_SHADE: f64 = 0.12;
/// Conjunctival vessels: from this many iris radii out (the white next to
/// the limbus is near vessel-free) to full density at the second.
const VESSELS: (f64, f64) = (1.4, 2.6);
/// A vessel's color over the white: blood absorbs green and blue.
const VESSEL_TINT: [f64; 3] = [0.75, 0.35, 0.33];
/// A full-density vessel's share of its texel.
const VESSEL_SHARE: f64 = 0.5;

/// The white at `rho` iris radii from the axis, `a` turns around it: the
/// measured white, greyed by the limbus at the iris and veined by
/// conjunctival vessels toward the corners (most in the exposed horizontal
/// sectors, fine and wandering, mostly radial).
fn sclera_at(white: [f64; 3], rho: f64, a: f64, seed: u64) -> [f64; 3] {
    let smooth = |e0: f64, e1: f64, x: f64| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let limbus = 1.0 - LIMBUS_SHADE * (1.0 - smooth(1.0, 1.0 + LIMBUS, rho));
    let wander = 0.004 * (rho * 9.0 + seed as f64).sin();
    let line = smooth(0.88, 0.95, ring_noise(a + wander, 240, seed * 7 + 6));
    let horizontal = (std::f64::consts::TAU * a).cos().powi(2);
    let vessel = VESSEL_SHARE * line * horizontal * smooth(VESSELS.0, VESSELS.1, rho);
    std::array::from_fn(|k| white[k] * limbus * (1.0 - vessel + vessel * VESSEL_TINT[k]))
}

/// An eye's texture square: the pooled iris color (linear) drawn about the
/// tile's center (the eyeball's axis) with fibers, crypts, collarette,
/// limbal ring and a soft pupil (`pupil_share` of the iris's radius); the
/// shared white elsewhere in the disk.
fn draw_eye(
    n: usize,
    radius: f64,
    pupil_share: f64,
    base: [f64; 3],
    white: [u8; 3],
    seed: u64,
) -> Vec<Option<[u8; 3]>> {
    let white_lin = white.map(|v| to_linear(v as f64 / 255.0));
    let smooth = |e0: f64, e1: f64, x: f64| {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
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
            let pupil = 1.0 - smooth(pupil_share - 0.03, pupil_share + 0.02, rho);
            let edge = smooth(0.98, 1.04, rho);
            let white = sclera_at(white_lin, rho, a, seed);
            let c: [f64; 3] = std::array::from_fn(|k| {
                let in_iris = iris[k] * (1.0 - pupil) + 0.012 * pupil;
                in_iris * (1.0 - edge) + white[k] * edge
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
