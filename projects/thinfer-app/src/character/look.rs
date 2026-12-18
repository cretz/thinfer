//! Character textures. Skin on two sheets (the body in the MakeHuman UV
//! layout, the head's islands repacked denser): tone x the full-body detail
//! map, the packaged region masks (lips, eyelids, nails),
//! then features painted by 3D position on the shaped body (eyebrows).
//! Eyes: a polar texture for the generated eyeballs (pupil at the center).

use image::{GrayImage, ImageBuffer, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use thinfer_models::anny::AnnyData;
use thinfer_models::anny::geom::{TriBvh, V3, norm, sub};
use thinfer_models::character::atlas::{BODY_SIZE, Sheet, SkinAtlas};
use thinfer_models::character::eye_tissue::LID_MARGIN;
use thinfer_models::character::surface::{Eye, Texel, texel_ao};

use super::asset::Skin;

/// The character's colors (sRGB).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Look {
    pub skin: [u8; 3],
    /// Lip tint; `None` derives it from the skin.
    pub lips: Option<[u8; 3]>,
    pub iris: [u8; 3],
    pub hair: [u8; 3],
    /// Eyebrow fullness 0..1.
    #[serde(default = "default_brows")]
    pub brows: f32,
    /// Eyebrow color (from photos); `None` derives it from the hair.
    #[serde(default)]
    pub brow_color: Option<[u8; 3]>,
    /// Eyelash color (from photos); `None` takes the brows'.
    #[serde(default)]
    pub lash_color: Option<[u8; 3]>,
    /// The hair's spread of strand colors (from photos, dark to light):
    /// strands take colors from it (grey mixes, highlights). Empty: every
    /// strand is `hair`.
    #[serde(default)]
    pub hair_palette: Vec<[u8; 3]>,
    /// The hair's locks' brightness against the hair around them (from
    /// photos, dark to light): each lock of the cards takes one. Empty:
    /// locks vary as painted.
    #[serde(default)]
    pub hair_locks: Vec<f32>,
    /// The hair fiber's color against how the hair looks (`hair`), solved
    /// by rendering the hair ([`super::hair_color`]). `None`: not solved yet
    /// (the fiber takes `hair` as is).
    #[serde(default)]
    pub hair_gain: Option<HairGain>,
}

/// A fiber gain and the hair it was solved for.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct HairGain {
    /// Per linear channel.
    pub gain: [f32; 3],
    /// [`super::hair_color::key`] of the hair it was solved on.
    pub key: u64,
}

impl Look {
    /// The eyebrows' color, sRGB.
    pub fn brow(&self) -> [u8; 3] {
        self.brow_color
            .unwrap_or_else(|| self.hair.map(|v| (v as f32 * 0.75) as u8))
    }
}

fn default_brows() -> f32 {
    0.7
}

impl Default for Look {
    fn default() -> Self {
        Self {
            skin: [205, 160, 130],
            lips: None,
            iris: [92, 64, 42],
            hair: [60, 42, 30],
            brows: default_brows(),
            brow_color: None,
            lash_color: None,
            hair_palette: Vec::new(),
            hair_locks: Vec::new(),
            hair_gain: None,
        }
    }
}

/// Encoded textures.
pub struct Textures {
    pub skin: Vec<u8>,
    pub head: Vec<u8>,
    /// Normal maps: the body's from a worn skin; the head's carries pores
    /// (over the worn skin's, if any).
    pub skin_normal: Option<Vec<u8>>,
    pub head_normal: Vec<u8>,
    /// glTF metallic-roughness maps (roughness in G): oily T-zone, glossy
    /// lips, drier body.
    pub skin_roughness: Vec<u8>,
    pub head_roughness: Vec<u8>,
    pub eyes: Vec<u8>,
}

/// A packaged grayscale map at its own resolution, sampled by UV.
struct Map(GrayImage);

impl Map {
    fn load(wheel: &[u8], path: &str) -> Result<Self, String> {
        let bytes = thinfer_models::anny::build::asset(wheel, path).map_err(|e| e.to_string())?;
        let img = image::load_from_memory(&bytes).map_err(|e| format!("{path}: {e}"))?;
        Ok(Self(img.to_luma8()))
    }

    /// Bilinear at `uv` (MakeHuman layout, v up), 0..1.
    fn at(&self, uv: [f64; 2]) -> f32 {
        let (w, h) = self.0.dimensions();
        let x = (uv[0] * w as f64 - 0.5).clamp(0.0, w as f64 - 1.0);
        let y = ((1.0 - uv[1]) * h as f64 - 0.5).clamp(0.0, h as f64 - 1.0);
        let (x0, y0) = (x.floor() as u32, y.floor() as u32);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let p = |x, y| self.0.get_pixel(x, y).0[0] as f32 / 255.0;
        let top = p(x0, y0) * (1.0 - fx) + p(x1, y0) * fx;
        let bot = p(x0, y1) * (1.0 - fx) + p(x1, y1) * fx;
        top * (1.0 - fy) + bot * fy
    }
}

/// JPEG (quality 92): textures dominate the GLB and a character GLB travels
/// back as input to every later part.
pub fn jpeg(img: &RgbImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 92);
    img.write_with_encoder(enc)
        .map_err(|e| format!("jpeg: {e}"))?;
    Ok(out)
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t)
}

fn mul(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|k| a[k] * b[k])
}

fn rgb(c: [u8; 3]) -> [f32; 3] {
    c.map(|x| x as f32 / 255.0)
}

/// The lips' color (sRGB, 0..1): measured, or derived from the skin.
pub fn lip_color(look: &Look) -> [f32; 3] {
    look.lips
        .map(rgb)
        .unwrap_or_else(|| mul(rgb(look.skin), [0.86, 0.58, 0.58]))
}

fn px(c: [f32; 3]) -> Rgb<u8> {
    Rgb(c.map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8))
}

fn hash(a: i64, b: i64) -> f32 {
    let mut h = (a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (b as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
    h ^= h >> 31;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    ((h >> 40) & 0xffff) as f32 / 65536.0
}

/// Eyebrow coverage (0..1) at a skin point: an arched band above each eye,
/// thinning outward, broken into hair-like strokes. Anny frame (Z up, -Y
/// forward); `eyes` from the shaped body.
fn brow(p: V3, n: V3, eyes: &[Eye], fullness: f32) -> f32 {
    if n[1] > -0.15 {
        return 0.0; // only the front of the face
    }
    let mut best = 0.0f32;
    for e in eyes {
        let r = e.radius;
        let d = sub(p, e.center);
        // Lateral position: -1 inner end (toward the nose) .. 1 outer end.
        let inward = if e.center[0] > 0.0 { -1.0 } else { 1.0 };
        let s = (d[0] * -inward) / (1.35 * r);
        if !(-1.0..=1.15).contains(&s) {
            continue;
        }
        // Arch: highest a little outward of the middle.
        let arch = 1.55 * r + 0.35 * r * (1.0 - ((s - 0.25) / 0.9).powi(2)).max(0.0);
        let half = (0.30 * r) * (1.15 - 0.55 * ((s + 1.0) / 2.15)) * (0.6 + 0.4 * fullness as f64);
        let dz = (d[2] - arch).abs();
        if dz > half {
            continue;
        }
        let core = 1.0 - (dz / half).powi(2);
        // Strokes along the brow direction.
        let stroke = hash((s * 40.0).floor() as i64, (d[2] * 2000.0).floor() as i64);
        let ends = (1.0 - ((s - 0.05) / 1.1).abs().powi(4)).max(0.0);
        best = best.max(
            (core as f32 * (0.55 + 0.45 * stroke) * ends as f32 * (0.55 + 0.45 * fullness))
                .min(1.0),
        );
    }
    best
}

/// A face painted from photos: a crop of the head sheet at `(x, y)`.
pub struct Face<'a> {
    pub x: u32,
    pub y: u32,
    pub color: &'a RgbImage,
    pub alpha: &'a GrayImage,
    /// The eyeballs as the photo shows them (see [`paint_eyes`]).
    pub eyes: Option<&'a image::RgbaImage>,
    /// How glossy the photos showed the skin (same crop as `alpha`).
    pub gloss: Option<&'a GrayImage>,
}

impl Face<'_> {
    fn alpha_at(&self, x: u32, y: u32) -> f32 {
        let (w, h) = self.alpha.dimensions();
        if x < self.x || y < self.y || x >= self.x + w || y >= self.y + h {
            return 0.0;
        }
        self.alpha.get_pixel(x - self.x, y - self.y).0[0] as f32 / 255.0
    }

    /// Measured gloss (0..1) at a head texel, where the photo covers it.
    fn gloss_at(&self, x: u32, y: u32) -> f32 {
        let Some(g) = self.gloss else { return 0.0 };
        let (w, h) = g.dimensions();
        if x < self.x || y < self.y || x >= self.x + w || y >= self.y + h {
            return 0.0;
        }
        g.get_pixel(x - self.x, y - self.y).0[0] as f32 / 255.0 * self.alpha_at(x, y)
    }
}

/// Paint the skin sheets (body and head, from their texels on the shaped
/// body) and the eyes; a photo `face` goes over the head sheet (its brows
/// replace painted ones); `scalp` is the hair's coverage (0..1) at a texel,
/// `streak` the length (m) of the hairs painted along its line;
/// `fat` per vertex the fat (m) over an average body's (the body relief map
/// blurs under it); `rims` the points of the lids' rims (their inner margins are
/// painted as wet mucosa).
#[allow(clippy::too_many_arguments)]
pub fn paint(
    wheel: &[u8],
    look: &Look,
    data: &AnnyData,
    atlas: &SkinAtlas,
    texels: &[Texel],
    eyes: &[Eye],
    face: Option<Face>,
    scalp: Option<&dyn Fn(&Texel) -> f64>,
    streak: f64,
    worn: Option<&Skin>,
    relief: Option<&RgbImage>,
    fat: &[f64],
    occluder: &TriBvh,
    rims: &[V3],
) -> Result<Textures, String> {
    // The skin's own normal map, or the body relief map: the latter not on
    // the face (generic folds over a fitted face would not be the person's).
    let own_normal = worn.and_then(|w| w.normal.as_ref());
    let normal_src = own_normal.or(relief);
    let tone = rgb(look.skin);
    let lips = lip_color(look);
    // Only the detail map's local variation: its UV islands differ in mean
    // level, which would show as seams (head vs neck) on the body.
    let detail = Map::load(wheel, "mpfb2/textures/sss.png")?;
    let local = Map(image::imageops::fast_blur(
        &detail.0,
        detail.0.width() as f32 / 96.0,
    ));
    let layers = [
        ("mpfb2/textures/mpfb_lips.jpg", lips),
        (
            "mpfb2/textures/mpfb_eyelids.jpg",
            mul(tone, [0.86, 0.74, 0.72]),
        ),
        (
            "mpfb2/textures/mpfb_fingernails.jpg",
            mix(tone, [0.95, 0.82, 0.8], 0.6),
        ),
        (
            "mpfb2/textures/mpfb_toenails.jpg",
            mix(tone, [0.95, 0.82, 0.8], 0.6),
        ),
        (
            "mpfb2/textures/mpfb_aureolae.jpg",
            mul(tone, [0.78, 0.6, 0.56]),
        ),
    ];
    let masks: Vec<(Map, [f32; 3])> = layers
        .iter()
        .map(|(p, c)| Ok((Map::load(wheel, p)?, *c)))
        .collect::<Result<_, String>>()?;
    // A worn skin keeps its own tone, unless a photo set the face's: then it
    // is matched to the photo where the photo covers the face (the same
    // texels on both: a mean over the whole skin would take in the worn
    // texture's painted scalp hair, and brighten the body past the face).
    let gain = match (worn, &face) {
        (Some(w), Some(f)) => {
            let (mut mine, mut photo) = ([0.0f64; 3], [0.0f64; 3]);
            for t in texels.iter().filter(|t| t.sheet == Sheet::Head) {
                if f.alpha_at(t.x, t.y) < 0.9 {
                    continue;
                }
                let c = sample_rgb(&w.diffuse, texel_uv(data, t));
                let p = f.color.get_pixel(t.x - f.x, t.y - f.y).0;
                for k in 0..3 {
                    mine[k] += c[k] as f64;
                    photo[k] += p[k] as f64 / 255.0;
                }
            }
            [0, 1, 2].map(|k| (photo[k] / mine[k].max(1e-3)).clamp(0.3, 2.5) as f32)
        }
        _ => [1.0; 3],
    };
    // The skin at a MakeHuman UV: the worn skin, or painted.
    let base = |uv: [f64; 2]| -> [f32; 3] {
        if let Some(w) = worn {
            let c = sample_rgb(&w.diffuse, uv);
            return [0, 1, 2].map(|k| c[k] * gain[k]);
        }
        let d = 1.0 + 0.25 * (detail.at(uv) - local.at(uv));
        let mut c = tone.map(|v| v * d);
        for (m, col) in &masks {
            let t = m.at(uv);
            if t > 0.0 {
                c = mix(c, col.map(|v| v * d), t);
            }
        }
        c
    };
    let size = BODY_SIZE;
    let mut skin: RgbImage = ImageBuffer::from_fn(size, size, |x, y| {
        px(base([
            (x as f64 + 0.5) / size as f64,
            1.0 - (y as f64 + 0.5) / size as f64,
        ]))
    });
    // The worn skin's UV islands differ in broad color where they meet (a
    // hand's island paler than the forearm's at the wrist): level them.
    if worn.is_some() {
        level_seams(&mut skin, texels, Sheet::Body);
    }
    let (hw, hh) = atlas.size(Sheet::Head);
    let mut head = RgbImage::new(hw, hh);
    let mut painted = vec![false; (hw * hh) as usize];
    // The normal map on both sheets (the head's resampled from the
    // MakeHuman layout).
    let mut head_normal = RgbImage::from_pixel(hw, hh, Rgb([128, 128, 255]));
    let mut pore = vec![0.0f32; (hw * hh) as usize];
    // Hair coverage of each head texel (the scalp under the hair).
    let mut under_hair = vec![0.0f32; (hw * hh) as usize];
    for t in texels.iter().filter(|t| t.sheet == Sheet::Head) {
        let uv = texel_uv(data, t);
        // The lids' inner margin (no photo sees it; the stock lid texture
        // there drew orange lash stripes along the opening): wet mucosa
        // toward the rim.
        let to_rim = rims
            .iter()
            .map(|r| norm(sub(t.p, *r)))
            .fold(f64::MAX, f64::min);
        let margin = (1.0 - to_rim / LID_MARGIN).max(0.0) as f32;
        head.put_pixel(t.x, t.y, px(mix(base(uv), lips, margin)));
        if let Some(n) = normal_src {
            let keep = if own_normal.is_some() {
                1.0
            } else {
                1.0 - face_weight(t.p, t.n, eyes)
            };
            let flat = [0.5, 0.5, 1.0];
            head_normal.put_pixel(t.x, t.y, px(mix(flat, sample_rgb(n, uv), keep)));
        }
        pore[(t.y * hw + t.x) as usize] = pores(t.p, eyes);
        painted[(t.y * hw + t.x) as usize] = true;
    }
    if let Some(f) = &face {
        for (x, y, g) in seam_gains(&head, f, texels) {
            let c = head.get_pixel(x, y).0;
            head.put_pixel(
                x,
                y,
                Rgb([0, 1, 2].map(|k| (c[k] as f32 * g[k]).round().clamp(0.0, 255.0) as u8)),
            );
        }
    }
    // Per-texel features (hairline, brows) on whichever sheet holds them.
    let hair = rgb(look.hair);
    let brow_col = rgb(look.brow());
    for t in texels {
        let img = match t.sheet {
            Sheet::Body => &mut skin,
            Sheet::Head => &mut head,
        };
        let mut c = img.get_pixel(t.x, t.y).0.map(|v| v as f32 / 255.0);
        let covered = match (&face, t.sheet) {
            (Some(f), Sheet::Head) => f.alpha_at(t.x, t.y),
            _ => 0.0,
        };
        if let Some(scalp) = scalp {
            // Skin under the hair takes its color (short streaks), so gaps
            // between strands read as hair and the hairline blends. A photo
            // face goes over it (its own hairline fades into this).
            let cov = scalp(t) as f32;
            if t.sheet == Sheet::Head {
                under_hair[(t.y * hw + t.x) as usize] = cov;
            }
            if cov > 0.0 {
                // By density, not opacity: toward the hairline fewer texels
                // take the hair (short streaks), the skin between them its
                // own, so the edge thins out instead of fading as a tint.
                // Streaks shaped like hairs at the hairline: thin across
                // (side to side), `streak` long up and back (the way front
                // hair runs; the face looks along -y), from the texel's own
                // position (texture rows run every way on the head sheet).
                // Cells indexed along up-and-front (z - y) instead ran
                // unbounded up and back: the forehead's hairline curves that
                // way, so every hairline became long comb teeth.
                let streak = hash(
                    (t.p[0] / HAIR_STREAK).floor() as i64,
                    ((t.p[1] + t.p[2]) * std::f64::consts::FRAC_1_SQRT_2 / streak).floor() as i64,
                );
                // The sparse streaks past the hairline are its fine hairs
                // (painting only from mid coverage left a hard edge).
                let s = cov * cov * (3.0 - 2.0 * cov);
                // A fade, the streaks only varying it: a texel taking the
                // hair or not drew blocks where the head sheet's texels are
                // coarse (comb teeth at the temples). The cards' sparse
                // roots are the hairline's single hairs.
                let a = 0.85 * s * (0.75 + 0.25 * streak);
                // Streaks vary only toward the hairline: under full cover the
                // scalp is one root color (the streaks' blocks showed
                // between the strands as a checkered patch).
                let shade = 0.7 + 0.3 * (streak + (0.5 - streak) * s);
                c = mix(c, hair.map(|v| v * shade), a);
            }
        }
        let b = brow(t.p, t.n, eyes, look.brows) * (1.0 - covered);
        if b > 0.0 {
            c = mix(c, brow_col, b * 0.9);
        }
        img.put_pixel(t.x, t.y, px(c));
    }
    if let Some(f) = &face {
        let (w, h) = f.color.dimensions();
        for y in 0..h.min(hh.saturating_sub(f.y)) {
            for x in 0..w.min(hw.saturating_sub(f.x)) {
                let (sx, sy) = (f.x + x, f.y + y);
                // Inside the hair its paint wins (a parting, or forehead the
                // photos saw above where this hair starts, would show as a
                // patch of skin in it: the photo's hair texels hold its
                // blurred skin fill).
                let cov = under_hair[(sy * hw + sx) as usize] as f64;
                let deep = smooth(PHOTO_YIELD.0, PHOTO_YIELD.1, cov) as f32;
                let a = f.alpha.get_pixel(x, y).0[0] as f32 / 255.0 * (1.0 - deep);
                if a > 0.0 {
                    let base = head.get_pixel(sx, sy).0.map(|v| v as f32 / 255.0);
                    let c = f.color.get_pixel(x, y).0.map(|v| v as f32 / 255.0);
                    head.put_pixel(sx, sy, px(mix(base, c, a)));
                }
            }
        }
    }
    // Pores darken the skin a touch too (a photo projected from a few views
    // is smoother than skin up close).
    for t in texels.iter().filter(|t| t.sheet == Sheet::Head) {
        let h = pore[(t.y * hw + t.x) as usize];
        let c = head.get_pixel(t.x, t.y).0.map(|v| v as f32 / 255.0);
        head.put_pixel(t.x, t.y, px(c.map(|v| v * (1.0 + PORE_SHADE * h))));
    }
    // The neck and scalp's generic relief under this body's fat, too (the
    // pores, the skin's own, stay sharp).
    if own_normal.is_none() {
        head_normal = under_fat(&head_normal, data, texels, fat, Sheet::Head);
    }
    add_relief(&mut head_normal, &pore, &painted, PORE_DEPTH);
    bleed(&mut head_normal, &mut painted.clone(), 12);
    // Roughness by region, on both sheets.
    let (bw, bh) = skin.dimensions();
    let mut rough = [GrayImage::new(bw, bh), GrayImage::new(hw, hh)];
    for t in texels {
        let mut lip = masks[0].0.at(texel_uv(data, t));
        // Where the photos showed the skin glossy (dewy makeup, an oily
        // T-zone), smoother: the highlight the photo had comes back in light.
        // The photo measured the lips' gloss too, so their glossy prior
        // gives way under it (both: matte lips rendered 1.48x their photo's
        // brightness, greyed by the sheen).
        let photo = match (&face, t.sheet) {
            (Some(f), Sheet::Head) => Some(f),
            _ => None,
        };
        if let Some(f) = photo {
            lip *= 1.0 - f.alpha_at(t.x, t.y);
        }
        let mut r = roughness(t.p, t.n, eyes, lip);
        if let Some(f) = photo {
            r -= GLOSS_SMOOTHER * f.gloss_at(t.x, t.y);
        }
        let i = (t.sheet == Sheet::Head) as usize;
        rough[i].put_pixel(t.x, t.y, image::Luma([(r * 255.0).round() as u8]));
    }
    let ao = occlusion(texels, occluder, [(bw, bh), (hw, hh)]);
    let [skin_roughness, head_roughness] = {
        let [rb, rh] = rough;
        let [ab, ah] = ao;
        [
            roughness_png(rb, SKIN_ROUGHNESS, ab),
            roughness_png(rh, SKIN_ROUGHNESS, ah),
        ]
    };
    bleed(&mut head, &mut painted, 12);
    let skin_normal = normal_src
        .map(|n| {
            let n = image::imageops::resize(n, size, size, image::imageops::FilterType::Triangle);
            let n = match own_normal {
                Some(_) => n,
                None => under_fat(&n, data, texels, fat, Sheet::Body),
            };
            jpeg(&n)
        })
        .transpose()?;
    Ok(Textures {
        skin: jpeg(&skin)?,
        head: jpeg(&head)?,
        eyes: jpeg(&paint_eyes(
            look,
            eyes.len().max(1) as u32,
            face.as_ref().and_then(|f| f.eyes),
        ))?,
        skin_normal,
        head_normal: jpeg(&head_normal)?,
        skin_roughness: skin_roughness?,
        head_roughness: head_roughness?,
    })
}

/// The photo face's broad color carried onto the skin around it: per head
/// texel, a gain for the painted skin. Under the face it is the face over
/// the skin (a smooth ratio, its detail left out); outside, the nearest
/// face's, fading to none over [`SEAM_REACH`]. The worn skin is matched to
/// the face on average, but its own neck is paler than its face: the face
/// ended in a line at the jaw and the hairline. With this the face's broad
/// color runs on into the neck and fades there, where the eye follows no
/// edge.
fn seam_gains(head: &RgbImage, face: &Face, texels: &[Texel]) -> Vec<(u32, u32, [f32; 3])> {
    use std::collections::HashMap;
    let cell = |p: V3| p.map(|x| (x / SEAM_CELL).floor() as i64);
    let ratio = |t: &Texel| -> Option<[f64; 3]> {
        if face.alpha_at(t.x, t.y) < 0.9 {
            return None;
        }
        let b = head.get_pixel(t.x, t.y).0;
        let f = face.color.get_pixel(t.x - face.x, t.y - face.y).0;
        Some([0, 1, 2].map(|c| ((f[c] as f64 + 1.0) / (b[c] as f64 + 1.0)).ln()))
    };
    // Per cell under the face: the mean log ratio and the mean position.
    let mut inside: HashMap<[i64; 3], ([f64; 3], V3, f64)> = HashMap::new();
    let on_head: Vec<&Texel> = texels.iter().filter(|t| t.sheet == Sheet::Head).collect();
    for t in &on_head {
        if let Some(r) = ratio(t) {
            let e = inside.entry(cell(t.p)).or_insert(([0.0; 3], [0.0; 3], 0.0));
            e.0 = [0, 1, 2].map(|c| e.0[c] + r[c]);
            e.1 = [0, 1, 2].map(|c| e.1[c] + t.p[c]);
            e.2 += 1.0;
        }
    }
    let inside: Vec<([f64; 3], V3)> = inside
        .into_values()
        .filter(|e| e.2 >= 4.0)
        .map(|(r, p, n)| (r.map(|v| v / n), p.map(|v| v / n)))
        .collect();
    if inside.is_empty() {
        return Vec::new();
    }
    // Per cell of the head: the nearest face cell's ratio, faded by its
    // distance (cells, then a 3x3x3 smoothing so no cell edge shows).
    let mut cells: HashMap<[i64; 3], [f64; 3]> = HashMap::new();
    for t in &on_head {
        cells.entry(cell(t.p)).or_insert([0.0; 3]);
    }
    let keys: Vec<[i64; 3]> = cells.keys().copied().collect();
    for k in &keys {
        let c = k.map(|v| (v as f64 + 0.5) * SEAM_CELL);
        let (d, r) = inside
            .iter()
            .map(|(r, p)| (thinfer_models::anny::geom::norm(sub(*p, c)), r))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("non-empty");
        let w = (1.0 - d / SEAM_REACH).clamp(0.0, 1.0);
        cells.insert(*k, r.map(|v| v * w * w * (3.0 - 2.0 * w)));
    }
    let smooth: HashMap<[i64; 3], [f64; 3]> = keys
        .iter()
        .map(|k| {
            let (mut s, mut n) = ([0.0; 3], 0.0);
            for d in [-1i64, 0, 1] {
                for e in [-1i64, 0, 1] {
                    for f in [-1i64, 0, 1] {
                        if let Some(v) = cells.get(&[k[0] + d, k[1] + e, k[2] + f]) {
                            for c in 0..3 {
                                s[c] += v[c];
                            }
                            n += 1.0;
                        }
                    }
                }
            }
            (*k, s.map(|v| v / n))
        })
        .collect();
    // Trilinear between cell centers.
    let at = |p: V3| -> [f64; 3] {
        let q = p.map(|x| x / SEAM_CELL - 0.5);
        let b = q.map(|x| x.floor() as i64);
        let f = [q[0] - b[0] as f64, q[1] - b[1] as f64, q[2] - b[2] as f64];
        let (mut s, mut wsum) = ([0.0; 3], 0.0);
        for i in 0..8usize {
            let o = [(i & 1) as i64, ((i >> 1) & 1) as i64, ((i >> 2) & 1) as i64];
            let w = (0..3)
                .map(|a| if o[a] == 1 { f[a] } else { 1.0 - f[a] })
                .product::<f64>();
            if let Some(v) = smooth.get(&[b[0] + o[0], b[1] + o[1], b[2] + o[2]]) {
                for c in 0..3 {
                    s[c] += w * v[c];
                }
                wsum += w;
            }
        }
        if wsum > 0.0 {
            s.map(|v| v / wsum)
        } else {
            [0.0; 3]
        }
    };
    on_head
        .iter()
        .map(|t| (t.x, t.y, at(t.p).map(|v| v.exp() as f32)))
        .collect()
}

/// Level a sheet's UV seams (seam leveling): where texels lie side by side
/// on the body ([`SEAM_PAIR`]) but apart on the sheet, a seam runs between
/// them. At each seam point each side moves halfway to the other's color
/// there (each side's mean over [`SEAM_SIDE`] about it, so the skin's own
/// detail does not count), and a texel takes the corrections of the seam
/// points on its own side (near it on the sheet as on the body), the nearer
/// the more, fading to none over [`SEAM_REACH`]. Color away from the seams
/// stays.
fn level_seams(img: &mut RgbImage, texels: &[Texel], sheet: Sheet) {
    use std::collections::HashMap;
    let on: Vec<&Texel> = texels.iter().filter(|t| t.sheet == sheet).collect();
    if on.is_empty() {
        return;
    }
    let colors: Vec<[f64; 3]> = on
        .iter()
        .map(|t| {
            img.get_pixel(t.x, t.y)
                .0
                .map(|v| ((v as f64 + 1.0) / 256.0).ln())
        })
        .collect();
    let grid = |size: f64| {
        let mut g: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        for (i, t) in on.iter().enumerate() {
            g.entry(t.p.map(|x| (x / size).floor() as i64))
                .or_default()
                .push(i);
        }
        g
    };
    let near = |g: &HashMap<[i64; 3], Vec<usize>>, size: f64, p: V3, r: f64| -> Vec<usize> {
        let k = p.map(|x| (x / size).floor() as i64);
        let n = (r / size).ceil() as i64;
        let mut out = Vec::new();
        for dx in -n..=n {
            for dy in -n..=n {
                for dz in -n..=n {
                    if let Some(v) = g.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                        out.extend(v.iter().copied().filter(|&j| norm(sub(on[j].p, p)) <= r));
                    }
                }
            }
        }
        out
    };
    let px = |i: usize, j: usize| {
        let (a, b) = (on[i], on[j]);
        ((a.x as f64 - b.x as f64).powi(2) + (a.y as f64 - b.y as f64).powi(2)).sqrt()
    };
    // The sheet's scale (m per texel): side-by-side texels' distance.
    let fine = grid(SEAM_PAIR);
    let mut steps: Vec<f64> = on
        .iter()
        .enumerate()
        .step_by(97)
        .filter_map(|(i, t)| {
            near(&fine, SEAM_PAIR, t.p, SEAM_PAIR)
                .into_iter()
                .filter(|&j| px(i, j) > 0.5 && px(i, j) < 1.5)
                .map(|j| norm(sub(on[j].p, t.p)) / px(i, j))
                .reduce(f64::min)
        })
        .collect();
    steps.sort_by(f64::total_cmp);
    let Some(&scale) = steps.get(steps.len() / 2) else {
        return;
    };
    // On one side: as near on the sheet as on the body (with slack).
    let same_side =
        |i: usize, j: usize| px(i, j) * scale <= 2.0 * norm(sub(on[i].p, on[j].p)) + SEAM_PAIR;
    // Seam points: texels with a texel of another side beside them, one per
    // SEAM_PAIR cell and side.
    use thinfer_models::anny::build::parallel_map;
    let across: Vec<Option<usize>> = parallel_map(on.len(), |i| {
        near(&fine, SEAM_PAIR, on[i].p, SEAM_PAIR)
            .into_iter()
            .find(|&j| !same_side(i, j))
    });
    // One point per cell and side (the side told by its sheet region).
    let mut seen: HashMap<([i64; 3], u32, u32), ()> = HashMap::new();
    let mut seams: Vec<(usize, usize)> = Vec::new();
    for (i, o) in across.iter().enumerate() {
        let Some(o) = *o else { continue };
        let t = on[i];
        let key = (
            t.p.map(|x| (x / SEAM_PAIR).floor() as i64),
            t.x / 64,
            t.y / 64,
        );
        if seen.insert(key, ()).is_none() {
            seams.push((i, o));
        }
    }
    let wide = grid(SEAM_SIDE);
    let measured: Vec<Option<(usize, [f64; 3])>> = parallel_map(seams.len(), |n| {
        let (i, o) = seams[n];
        let t = on[i];
        let around = near(&wide, SEAM_SIDE, t.p, SEAM_SIDE);
        let (mut mine, mut nm, mut other, mut no) = ([0.0; 3], 0.0, [0.0; 3], 0.0);
        for j in around {
            let c = colors[j];
            if same_side(i, j) {
                mine = [0, 1, 2].map(|k| mine[k] + c[k]);
                nm += 1.0;
            } else if same_side(o, j) {
                other = [0, 1, 2].map(|k| other[k] + c[k]);
                no += 1.0;
            }
        }
        if nm < SEAM_SAMPLES || no < SEAM_SAMPLES {
            return None;
        }
        Some((i, [0, 1, 2].map(|k| 0.5 * (other[k] / no - mine[k] / nm))))
    });
    let points: Vec<(usize, [f64; 3])> = measured.into_iter().flatten().collect();
    if points.is_empty() {
        return;
    }
    let mut by_cell: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for (n, (i, _)) in points.iter().enumerate() {
        by_cell
            .entry(on[*i].p.map(|x| (x / SEAM_REACH).floor() as i64))
            .or_default()
            .push(n);
    }
    let gains: Vec<Option<[f64; 3]>> = parallel_map(on.len(), |i| {
        let t = on[i];
        let k = t.p.map(|x| (x / SEAM_REACH).floor() as i64);
        let (mut sum, mut wsum, mut nearest) = ([0.0; 3], 0.0, f64::INFINITY);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(v) = by_cell.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) else {
                        continue;
                    };
                    for &n in v {
                        let (s, c) = points[n];
                        let d = norm(sub(on[s].p, t.p));
                        if d > SEAM_REACH || !same_side(i, s) {
                            continue;
                        }
                        nearest = nearest.min(d);
                        let w = 1.0 / (d * d + SEAM_PAIR * SEAM_PAIR);
                        sum = [0, 1, 2].map(|j| sum[j] + w * c[j]);
                        wsum += w;
                    }
                }
            }
        }
        if wsum <= 0.0 {
            return None;
        }
        let f = (1.0 - nearest / SEAM_REACH).clamp(0.0, 1.0);
        let fade = f * f * (3.0 - 2.0 * f);
        Some([0, 1, 2].map(|j| (fade * sum[j] / wsum).exp()))
    });
    let mut most = 0.0f64;
    for (t, g) in on.iter().zip(gains) {
        let Some(g) = g else { continue };
        most = most.max(g.iter().map(|v| v.ln().abs()).fold(0.0, f64::max));
        let c = img.get_pixel(t.x, t.y).0;
        img.put_pixel(
            t.x,
            t.y,
            Rgb([0, 1, 2].map(|j| (c[j] as f64 * g[j]).round().clamp(0.0, 255.0) as u8)),
        );
    }
    tracing::info!(target: thinfer_core::trace::DIAG, scale, points = points.len(), most, "look: seams leveled");
}

/// Texels this near (m) on the body are side by side: apart on the sheet,
/// a seam runs between them.
const SEAM_PAIR: f64 = 0.003;
/// How far (m) about a seam point each side's color is measured.
const SEAM_SIDE: f64 = 0.01;
/// The fewest texels of each side a seam point is measured from.
const SEAM_SAMPLES: f64 = 4.0;
/// [`seam_gains`]' grid (m) and how far past the face its color carries.
const SEAM_CELL: f64 = 0.01;
const SEAM_REACH: f64 = 0.06;

/// Ambient occlusion of the skin sheets (body, head) at a quarter of their
/// size: the share of a texel's hemisphere the body leaves open within
/// `AO_REACH` (surface) (nearer blockers count more). Eye sockets, nostrils, lips,
/// ears, the neck under the jaw: the contact shading a basic renderer
/// cannot compute and every glTF renderer applies from the occlusion map.
fn occlusion(texels: &[Texel], occluder: &TriBvh, sizes: [(u32, u32); 2]) -> [GrayImage; 2] {
    let at: Vec<&Texel> = texels
        .iter()
        .filter(|t| t.x % 4 == 0 && t.y % 4 == 0)
        .collect();
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 8);
    let chunk = at.len().div_ceil(threads).max(1);
    let values: Vec<f32> = std::thread::scope(|sc| {
        let jobs: Vec<_> = at
            .chunks(chunk)
            .map(|part| {
                sc.spawn(move || {
                    part.iter()
                        .map(|t| texel_ao(t, occluder))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        jobs.into_iter()
            .flat_map(|j| j.join().unwrap_or_default())
            .collect()
    });
    let mut out = sizes.map(|(w, h)| GrayImage::from_pixel(w / 4, h / 4, image::Luma([255])));
    let mut set = sizes.map(|(w, h)| vec![false; ((w / 4) * (h / 4)) as usize]);
    for (t, v) in at.iter().zip(values) {
        let i = (t.sheet == Sheet::Head) as usize;
        let (x, y) = (t.x / 4, t.y / 4);
        if x < out[i].width() && y < out[i].height() {
            out[i].put_pixel(x, y, image::Luma([(v * 255.0).round() as u8]));
            set[i][(y * out[i].width() + x) as usize] = true;
        }
    }
    // Grow a couple of texels past the islands so filtering at their edges
    // does not pick up the unoccluded fill.
    for (img, set) in out.iter_mut().zip(set.iter_mut()) {
        let (w, h) = img.dimensions();
        for _ in 0..2 {
            let mut next = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    if set[(y * w + x) as usize] {
                        continue;
                    }
                    let n = [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)]
                        .iter()
                        .map(|(dx, dy)| (x as i32 + dx, y as i32 + dy))
                        .filter(|(a, b)| *a >= 0 && *b >= 0 && *a < w as i32 && *b < h as i32)
                        .find(|(a, b)| set[(*b as u32 * w + *a as u32) as usize]);
                    if let Some((a, b)) = n {
                        next.push((x, y, *img.get_pixel(a as u32, b as u32)));
                    }
                }
            }
            for (x, y, v) in next {
                img.put_pixel(x, y, v);
                set[(y * w + x) as usize] = true;
            }
        }
    }
    out
}

/// How much smoother fully glossy skin is (roughness): dry skin about 0.55,
/// dewy or oily skin about 0.3.
const GLOSS_SMOOTHER: f32 = 0.25;

/// Roughness where no region applies (the body).
const SKIN_ROUGHNESS: f32 = 0.58;
/// Pore relief strength in the head normal map.
const PORE_DEPTH: f32 = 0.5;
/// How much a pore's pit darkens the skin color.
const PORE_SHADE: f32 = 0.05;
/// A painted hair streak's width (m) on the scalp (its length: `paint`'s
/// `streak`).
const HAIR_STREAK: f64 = 0.00035;
/// Scalp coverage over which the photo face gives way to the hair's paint.
const PHOTO_YIELD: (f64, f64) = (0.3, 0.9);

fn smooth(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Face coordinates of `p` (Anny frame, Z up, -Y forward): lateral and
/// vertical offset from between the eyes in units of the eye spacing, and
/// whether the point faces forward.
fn face_coords(p: V3, n: V3, eyes: &[Eye]) -> Option<(f64, f64, f64)> {
    let [a, b] = eyes else { return None };
    let mid = [0, 1, 2].map(|k| 0.5 * (a.center[k] + b.center[k]));
    let span = (a.center[0] - b.center[0]).abs().max(1e-3);
    let d = sub(p, mid);
    Some((d[0] / span, d[2] / span, (-n[1]).max(0.0)))
}

/// Skin roughness: oilier forehead, nose and chin (T-zone), glossy lips,
/// the rest of the face a little smoother than the body.
/// How much `p` is face (0..1): the head's front, from chin to hairline.
fn face_weight(p: V3, n: V3, eyes: &[Eye]) -> f32 {
    face_coords(p, n, eyes).map_or(0.0, |(_, z, front)| {
        (smooth(-2.1, -1.5, z) * (1.0 - smooth(1.4, 2.0, z)) * smooth(0.1, 0.5, front)) as f32
    })
}

fn roughness(p: V3, n: V3, eyes: &[Eye], lips: f32) -> f32 {
    let Some((x, z, front)) = face_coords(p, n, eyes) else {
        return SKIN_ROUGHNESS;
    };
    let face = face_weight(p, n, eyes) as f64;
    let forehead = smooth(0.35, 0.7, z) * (1.0 - smooth(0.6, 1.0, x.abs()));
    let nose =
        (1.0 - smooth(0.0, 0.25, z)) * smooth(-1.05, -0.8, z) * (1.0 - smooth(0.12, 0.3, x.abs()));
    let chin = (1.0 - smooth(-1.45, -1.25, z)) * (1.0 - smooth(0.25, 0.45, x.abs()));
    let tzone = forehead.max(nose).max(chin);
    let r = SKIN_ROUGHNESS as f64 - face * (0.04 + 0.06 * tzone);
    let r = r + (0.3 - r) * (lips as f64 * front.min(1.0) * 1.2).min(1.0);
    r as f32
}

/// Pore relief at a skin point (0 flat, -1 a pore's center): pores on a
/// jittered 3D grid (continuous across UV seams), denser and larger on the
/// nose and cheeks, faint elsewhere.
fn pores(p: V3, eyes: &[Eye]) -> f32 {
    // Pore spacing (m): a few head-sheet texels (~0.33 mm each).
    const CELL: f64 = 0.0011;
    let strength = match face_coords(p, [0.0, -1.0, 0.0], eyes) {
        Some((x, z, _)) => {
            let cheeks =
                (1.0 - smooth(-0.2, 0.2, z)) * smooth(-1.3, -0.9, z) * smooth(0.35, 0.6, x.abs());
            let nose = (1.0 - smooth(-0.1, 0.25, z))
                * smooth(-1.0, -0.75, z)
                * (1.0 - smooth(0.2, 0.35, x.abs()));
            0.45 + 0.55 * cheeks.max(nose)
        }
        None => 0.45,
    };
    let g = p.map(|v| v / CELL);
    let c = g.map(|v| v.floor() as i64);
    let mut h = 0.0f64;
    for dx in -1..=1 {
        for dy in -1..=1 {
            for dz in -1..=1 {
                let cell = [c[0] + dx, c[1] + dy, c[2] + dz];
                let k = cell[0].wrapping_mul(73_856_093) ^ cell[1].wrapping_mul(19_349_663);
                let jit = [hash(k, cell[2]), hash(k, cell[2] + 1), hash(k, cell[2] + 2)];
                let size = 0.3 + 0.2 * hash(k, cell[2] + 3) as f64;
                let q = [0, 1, 2].map(|i| cell[i] as f64 + jit[i] as f64);
                let d2 = (0..3).map(|i| (g[i] - q[i]).powi(2)).sum::<f64>();
                h = h.min(-(-d2 / (size * size)).exp());
            }
        }
    }
    // Fine grain between pores.
    let grain = hash(
        (g[0] * 3.0) as i64 ^ ((g[1] * 3.0) as i64) << 20,
        (g[2] * 3.0) as i64,
    ) as f64
        - 0.5;
    ((h + 0.15 * grain) * strength) as f32
}

/// Perturb a tangent-space normal map by a height field (texel units;
/// glTF: +X right, +Y up the image) where `painted`.
fn add_relief(normal: &mut RgbImage, height: &[f32], painted: &[bool], depth: f32) {
    let (w, h) = normal.dimensions();
    let at = |x: i64, y: i64, fallback: f32| -> f32 {
        if x < 0
            || y < 0
            || x >= w as i64
            || y >= h as i64
            || !painted[(y as u32 * w + x as u32) as usize]
        {
            fallback
        } else {
            height[(y as u32 * w + x as u32) as usize]
        }
    };
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            if !painted[i] {
                continue;
            }
            let c = height[i];
            let (xi, yi) = (x as i64, y as i64);
            let dx = 0.5 * (at(xi + 1, yi, c) - at(xi - 1, yi, c));
            // Image rows grow downward; tangent-space +Y is up.
            let dy = 0.5 * (at(xi, yi - 1, c) - at(xi, yi + 1, c));
            let n = normal.get_pixel(x, y).0.map(|v| v as f32 / 127.5 - 1.0);
            let v = [n[0] - depth * dx, n[1] - depth * dy, n[2].max(0.05)];
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            normal.put_pixel(
                x,
                y,
                Rgb(v.map(|c| ((c / l * 0.5 + 0.5) * 255.0).round() as u8)),
            );
        }
    }
}

/// A roughness map (glTF: G channel, B metal 0) at a quarter of the sheet's
/// resolution; unpainted texels take `fill`.
fn roughness_png(g: GrayImage, fill: f32, ao: GrayImage) -> Result<Vec<u8>, String> {
    let (w, h) = g.dimensions();
    let mut rgb = RgbImage::from_fn(w, h, |x, y| {
        let v = g.get_pixel(x, y).0[0];
        Rgb([255, if v == 0 { (fill * 255.0) as u8 } else { v }, 0])
    });
    rgb = image::imageops::resize(&rgb, w / 4, h / 4, image::imageops::FilterType::Triangle);
    // Ambient occlusion in red (glTF's occlusion channel of an ORM texture).
    for (x, y, p) in rgb.enumerate_pixels_mut() {
        if x < ao.width() && y < ao.height() {
            p.0[0] = ao.get_pixel(x, y).0[0];
        }
    }
    let mut out = Vec::new();
    rgb.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .map_err(|e| format!("roughness: {e}"))?;
    Ok(out)
}

/// A texel's MakeHuman UV (its triangle's base UVs at its barycentrics).
fn texel_uv(data: &AnnyData, t: &Texel) -> [f64; 2] {
    let ut = data.uv_tris[t.tri as usize];
    let mut uv = [0.0; 2];
    for (k, &u) in ut.iter().enumerate() {
        uv[0] += t.w[k] * data.uvs[u as usize][0];
        uv[1] += t.w[k] * data.uvs[u as usize][1];
    }
    uv
}

/// Bilinear RGB (0..1) at `uv` (v up).
/// The generic body relief `n` (on `sheet`) under this body's fat:
/// per texel, blurred by the fat over an average body's there (`fat`, per
/// vertex). A muscle or tendon buried that much deeper shows through as a
/// broader, fainter swell: a heavy neck took the average body's tendons as
/// sharp straps (sE).
fn under_fat(
    n: &RgbImage,
    data: &AnnyData,
    texels: &[Texel],
    fat: &[f64],
    sheet: Sheet,
) -> RgbImage {
    let (w, h) = n.dimensions();
    if fat.is_empty() {
        return n.clone();
    }
    let body: Vec<&Texel> = texels.iter().filter(|t| t.sheet == sheet).collect();
    // Texel size (m): the distance to the next texel on the row.
    let mut at = vec![None; (w * h) as usize];
    for t in &body {
        if t.x < w && t.y < h {
            at[(t.y * w + t.x) as usize] = Some(t.p);
        }
    }
    let texel_m = |t: &Texel| {
        let i = (t.y * w + t.x) as usize;
        let next = (t.x + 1 < w).then(|| at[i + 1]).flatten();
        let prev = (t.x > 0).then(|| at[i - 1]).flatten();
        next.or(prev).map(|q| norm(sub(q, t.p)))
    };
    // Blur levels: sigma 0, 1, 2, 4, .. 64 texels.
    let levels: Vec<RgbImage> = std::iter::once(n.clone())
        .chain((0..7).map(|k| image::imageops::blur(n, (1u32 << k) as f32)))
        .collect();
    let mut out = n.clone();
    let mut sigmas: Vec<f64> = Vec::new();
    for t in body {
        let tri = data.tris[t.tri as usize];
        let excess: f64 = (0..3).map(|c| t.w[c] * fat[tri[c] as usize]).sum();
        let Some(m) = texel_m(t).filter(|&m| m > 1e-6) else {
            continue;
        };
        let sigma = excess / m;
        sigmas.push(sigma);
        if sigma < 0.5 || t.x >= w || t.y >= h {
            continue;
        }
        // Level k blurs by 2^(k-1) texels (level 0: none).
        let l = (sigma.log2() + 1.0).clamp(0.0, (levels.len() - 1) as f64);
        let (k0, f) = (l.floor() as usize, (l - l.floor()) as f32);
        let k1 = (k0 + 1).min(levels.len() - 1);
        let a = levels[k0].get_pixel(t.x, t.y).0;
        let b = levels[k1].get_pixel(t.x, t.y).0;
        out.put_pixel(
            t.x,
            t.y,
            Rgb([0, 1, 2].map(|c| (a[c] as f32 * (1.0 - f) + b[c] as f32 * f).round() as u8)),
        );
    }
    sigmas.sort_by(f64::total_cmp);
    let pct = |p: usize| sigmas.get(sigmas.len() * p / 100).copied().unwrap_or(0.0);
    tracing::info!(
        target: "thinfer::diag",
        sheet = ?sheet,
        texels = sigmas.len(),
        fat_max_mm = fat.iter().copied().fold(0.0, f64::max) * 1000.0,
        p50 = pct(50),
        p90 = pct(90),
        p99 = pct(99),
        "relief under fat (blur texels)"
    );
    out
}

/// The scale (share of the texture's width) past which a stock skin's own
/// color variation is its painting, not the skin's: MakeHuman's body sheet
/// holds a 1.2 m torso in ~0.7 of its height, so 2.5% is ~4 cm, an
/// areola's width. Finer stays (pores, creases, nails, veins).
const STOCK_TONE_SCALE: f32 = 0.025;

/// A stock skin's texture at one even tone: each texel's color over its
/// neighborhood's ([`STOCK_TONE_SCALE`]) times the sheet's median color.
/// MakeHuman's stock skins are painted photos: their broad tone wanders
/// (a yellow torso, pink legs, a darker back, blotches), which a photo's
/// single color match carried onto the body as splotches.
pub fn even_tone(img: &RgbImage) -> RgbImage {
    let broad = image::imageops::blur(img, img.width() as f32 * STOCK_TONE_SCALE);
    let median: [f32; 3] = [0, 1, 2].map(|k| {
        let mut v: Vec<u8> = img.pixels().map(|p| p.0[k]).collect();
        let mid = v.len() / 2;
        *v.select_nth_unstable(mid).1 as f32
    });
    ImageBuffer::from_fn(img.width(), img.height(), |x, y| {
        let (c, b) = (img.get_pixel(x, y).0, broad.get_pixel(x, y).0);
        Rgb([0, 1, 2].map(|k| {
            (c[k] as f32 / (b[k] as f32).max(1.0) * median[k])
                .round()
                .clamp(0.0, 255.0) as u8
        }))
    })
}

fn sample_rgb(img: &RgbImage, uv: [f64; 2]) -> [f32; 3] {
    let (w, h) = img.dimensions();
    let x = (uv[0] * w as f64 - 0.5).clamp(0.0, w as f64 - 1.0);
    let y = ((1.0 - uv[1]) * h as f64 - 0.5).clamp(0.0, h as f64 - 1.0);
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    let p = |x, y| img.get_pixel(x, y).0.map(|v| v as f32 / 255.0);
    let (a, b, c, d) = (p(x0, y0), p(x1, y0), p(x0, y1), p(x1, y1));
    [0, 1, 2].map(|k| {
        let top = a[k] * (1.0 - fx) + b[k] * fx;
        let bot = c[k] * (1.0 - fx) + d[k] * fx;
        top * (1.0 - fy) + bot * fy
    })
}

/// Grow painted pixels into the unpainted gaps (`steps` rings), so
/// filtering at island edges never pulls in the background.
fn bleed(img: &mut RgbImage, painted: &mut [bool], steps: u32) {
    let (w, h) = img.dimensions();
    for _ in 0..steps {
        let mut next = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if painted[(y * w + x) as usize] {
                    continue;
                }
                let (mut acc, mut n) = ([0u32; 3], 0u32);
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    if painted[(ny as u32 * w + nx as u32) as usize] {
                        let p = img.get_pixel(nx as u32, ny as u32).0;
                        for k in 0..3 {
                            acc[k] += p[k] as u32;
                        }
                        n += 1;
                    }
                }
                if n > 0 {
                    next.push((x, y, acc.map(|v| (v / n) as u8)));
                }
            }
        }
        for (x, y, c) in next {
            img.put_pixel(x, y, Rgb(c));
            painted[(y * w + x) as usize] = true;
        }
    }
}

/// Eyelashes: the lash strips sit in a small island of the skin UV layout;
/// paint that island with thin dark strands (alpha-masked), so the strip
/// reads as lashes instead of a solid band.
pub fn eyelashes(hair: [u8; 3], size: u32) -> Result<Vec<u8>, String> {
    // The island (u 0.65..0.77, v 0.005..0.085), with a margin.
    let (u0, u1, v0, v1) = (0.65, 0.77, 0.005, 0.085);
    let col = rgb(hair).map(|v| v * 0.35);
    let img = image::RgbaImage::from_fn(size, size, |x, y| {
        let (u, v) = (x as f32 / size as f32, 1.0 - y as f32 / size as f32);
        if !(u0..u1).contains(&u) || !(v0..v1).contains(&v) {
            return image::Rgba([0, 0, 0, 0]);
        }
        // One strand per ~3 texels, some missing, varying darkness.
        let k = x as i64 / 3;
        let on = x % 3 != 2 && hash(k, 7) > 0.2;
        let shade = 0.7 + 0.3 * hash(k, 11);
        let c = px(col.map(|v| v * shade));
        image::Rgba([c.0[0], c.0[1], c.0[2], if on { 255 } else { 0 }])
    });
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .map_err(|e| format!("eyelashes: {e}"))?;
    Ok(out)
}

/// `base` (PNG) with `region` (PNG, same size) wherever `tris` cover it
/// in UV space (glTF UVs: v up from the bottom).
pub fn by_uv_region(
    base: &[u8],
    region: &[u8],
    uvs: &[[f64; 2]],
    tris: &[[u32; 3]],
) -> Result<Vec<u8>, String> {
    let load = |png: &[u8]| {
        image::load_from_memory(png)
            .map(|i| i.to_rgba8())
            .map_err(|e| format!("lash texture: {e}"))
    };
    let (mut out, region) = (load(base)?, load(region)?);
    let (w, h) = out.dimensions();
    if region.dimensions() != (w, h) {
        return Err("lash texture: region size differs".into());
    }
    let px = |uv: [f64; 2]| [uv[0] * w as f64, (1.0 - uv[1]) * h as f64];
    for t in tris {
        let [a, b, c] = t.map(|v| px(uvs[v as usize]));
        let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if det.abs() < 1e-12 {
            continue;
        }
        let (x0, x1) = (
            a[0].min(b[0]).min(c[0]).floor().max(0.0) as u32,
            a[0].max(b[0]).max(c[0]).ceil().min(w as f64) as u32,
        );
        let (y0, y1) = (
            a[1].min(b[1]).min(c[1]).floor().max(0.0) as u32,
            a[1].max(b[1]).max(c[1]).ceil().min(h as f64) as u32,
        );
        for y in y0..y1 {
            for x in x0..x1 {
                let (qx, qy) = (x as f64 + 0.5, y as f64 + 0.5);
                let s = ((qx - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (qy - a[1])) / det;
                let r = ((b[0] - a[0]) * (qy - a[1]) - (qx - a[0]) * (b[1] - a[1])) / det;
                if s >= 0.0 && r >= 0.0 && s + r <= 1.0 {
                    out.put_pixel(x, y, *region.get_pixel(x, y));
                }
            }
        }
    }
    let mut bytes = Vec::new();
    out.write_to(
        &mut std::io::Cursor::new(&mut bytes),
        image::ImageFormat::Png,
    )
    .map_err(|e| format!("lash texture: {e}"))?;
    Ok(bytes)
}

/// Finer strands from a lash texture: the alpha half eroded (each texel
/// toward the least covered of its four neighbours), so clumped stylized
/// lashes thin out and their edges stay soft.
pub fn thin_strands(png: &[u8]) -> Result<Vec<u8>, String> {
    let img = image::load_from_memory(png)
        .map_err(|e| format!("lash texture: {e}"))?
        .to_rgba8();
    let (w, h) = img.dimensions();
    let a = |x: i64, y: i64| -> u16 {
        if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
            0
        } else {
            img.get_pixel(x as u32, y as u32).0[3] as u16
        }
    };
    let out = image::RgbaImage::from_fn(w, h, |x, y| {
        let (xi, yi) = (x as i64, y as i64);
        let low = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            .iter()
            .map(|(dx, dy)| a(xi + dx, yi + dy))
            .min()
            .unwrap_or(0);
        let mut p = *img.get_pixel(x, y);
        p.0[3] = ((a(xi, yi) + low) / 2) as u8;
        p
    });
    let mut bytes = Vec::new();
    out.write_to(
        &mut std::io::Cursor::new(&mut bytes),
        image::ImageFormat::Png,
    )
    .map_err(|e| format!("lash texture: {e}"))?;
    Ok(bytes)
}

/// Pixels per eye's square of the eyeball texture.
pub const EYE_TEXTURE: u32 = 512;

/// The eyeball texture, one square per eye side by side, polar: radius 0
/// the pupil center, 1 the back. An eye the photo showed (`photo`, the same
/// size, alpha) is the photo's ([`thinfer_models::character::face::eyeball`]);
/// any other is painted.
fn paint_eyes(look: &Look, tiles: u32, photo: Option<&image::RgbaImage>) -> RgbImage {
    const N: u32 = EYE_TEXTURE;
    let one = paint_eye(look);
    let photo = photo.filter(|p| p.dimensions() == (N * tiles, N));
    RgbImage::from_fn(N * tiles, N, |x, y| {
        match photo.map(|p| p.get_pixel(x, y).0) {
            Some([r, g, b, a]) if a > 0 => Rgb([r, g, b]),
            _ => *one.get_pixel(x % N, y),
        }
    })
}

/// The painted iris's radius and its blend into the sclera (polar radius,
/// see [`paint_eye`]).
const IRIS: f32 = 0.15;
const IRIS_EDGE: f32 = 0.02;

/// One eye's painted texture.
fn paint_eye(look: &Look) -> RgbImage {
    const N: u32 = EYE_TEXTURE;
    // The photo's iris color is its average look, fibers, collar and
    // limbal ring included: the base is brighter by what those take off on
    // average (about 0.76), so the painted iris averages to it.
    let iris = rgb(look.iris).map(|v| (v / 0.76).min(1.0));
    // Sclera is never paper white: off-white, shaded toward the corners;
    // in photos it sits well under the skin's highlights (0.84 read as bright
    // white against photographed eyes).
    let sclera = [0.74, 0.7, 0.66];
    ImageBuffer::from_fn(N, N, |x, y| {
        let (dx, dy) = (x as f32 / N as f32 - 0.5, y as f32 / N as f32 - 0.5);
        let r = 2.0 * (dx * dx + dy * dy).sqrt(); // polar angle / pi
        let ang = dy.atan2(dx);
        // Iris ~ 29 degrees (11.7 mm on a 24 mm eye), pupil ~ 8 degrees
        // (about 3 mm: a lit face, as photographed).
        // Measured on renders against their photos (iris width over the
        // eye's, 18 faces), 0.165 drew it about 12% too wide.
        let (ri, rp) = (IRIS, 0.041f32);
        let c = if r < rp {
            [0.02, 0.02, 0.025]
        } else if r < ri {
            let t = (r - rp) / (ri - rp);
            let fib = 0.85 + 0.15 * (ang * 41.0).sin() * (ang * 13.0 + t * 7.0).cos();
            let collar = if t < 0.25 { 0.72 + t } else { 1.0 };
            let limbal = 1.0 - 0.45 * ((t - 0.7) / 0.3).max(0.0);
            iris.map(|v| v * fib * collar * limbal)
        } else if r < ri + IRIS_EDGE {
            let t = (r - ri) / IRIS_EDGE;
            mix(iris.map(|v| v * 0.4), sclera, t)
        } else {
            // Faint vessels toward the corners, pinker at the back.
            let back = ((r - 0.35) / 0.65).clamp(0.0, 1.0);
            let v = (0.5 + 0.5 * (ang * 9.0 + r * 30.0).sin()).powi(20) * 0.08;
            // The lids shade the sclera toward the corners.
            let shade = 1.0 - 0.4 * ((r - 0.22) / 0.25).clamp(0.0, 1.0);
            mix(sclera, [0.9, 0.62, 0.6], back * 0.6 + v).map(|c| c * shade)
        };
        px(c)
    })
}
