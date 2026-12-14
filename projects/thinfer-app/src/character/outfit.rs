//! Clothing worn (garments the text model read from a description, see
//! [`super::describe`]) and the fabric textures they wear: procedural,
//! tileable, sized to the garment so a weave reads at a physical scale.

use image::{ImageBuffer, Rgb, RgbImage, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use thinfer_models::character::garment::Garment;
use thinfer_models::character::gltf::Material;

/// A woven or knitted surface.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Pattern {
    Plain,
    Denim,
    Knit,
    Leather,
    Satin,
    Stripes,
    Plaid,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Fabric {
    pub color: [u8; 3],
    /// Stripe / plaid second color.
    pub accent: [u8; 3],
    pub pattern: Pattern,
}

/// One garment worn, and its fabric.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Worn {
    pub garment: Garment,
    pub fabric: Fabric,
}

fn hash(x: i32, y: i32, s: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ s.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0xffff) as f32 / 65536.0
}

fn noise(x: f32, y: f32, period: i32, s: u32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let w = |i: i32| i.rem_euclid(period);
    let (a, b) = (hash(w(xi), w(yi), s), hash(w(xi + 1), w(yi), s));
    let (c, d) = (hash(w(xi), w(yi + 1), s), hash(w(xi + 1), w(yi + 1), s));
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy
}

/// A tileable texture and material for `f`. `uv_scale` is meters per UV unit
/// on the garment: the texture is painted so one weave repeat keeps its
/// physical size.
pub fn texture(f: &Fabric, uv_scale: f64, name: &str) -> Result<(Vec<u8>, Material), String> {
    const N: u32 = 1024;
    // Physical size of the texture (m): the garment's whole UV square.
    let meters = uv_scale.clamp(0.2, 8.0) as f32;
    let c = f.color.map(|v| v as f32 / 255.0);
    let a = f.accent.map(|v| v as f32 / 255.0);
    let per = |m: f32| ((meters / m).round() as i32).max(1) as f32;
    // Contrast a pattern of `k` repeats across the texture can keep: none
    // below 2 texels per repeat (it would alias into moire bands), full from
    // 6. Unresolved weave shows as its average tone.
    let resolved = |k: f32| ((N as f32 / k - 2.0) / 4.0).clamp(0.0, 1.0);
    let img: RgbImage = ImageBuffer::from_fn(N, N, |x, y| {
        let (u, v) = (x as f32 / N as f32, y as f32 / N as f32);
        let mut col = c;
        match f.pattern {
            Pattern::Plain => {
                let n = noise(u * per(0.01), v * per(0.01), per(0.01) as i32, 1);
                col = c.map(|k| k * (0.94 + 0.08 * n));
            }
            Pattern::Denim => {
                // 3/1 twill diagonal + weft speckle.
                let k = per(0.0025);
                let tw = 0.75 + ((((u + v) * k).fract() < 0.75) as i32 as f32 - 0.75) * resolved(k);
                let n = noise(u * per(0.02), v * per(0.02), per(0.02) as i32, 2);
                let white = [0.85, 0.86, 0.9];
                col = [0, 1, 2].map(|i| {
                    c[i] * (0.8 + 0.25 * n) * tw + white[i] * 0.55 * (1.0 - tw) * (0.6 + 0.3 * n)
                });
            }
            Pattern::Knit => {
                let k = per(0.004);
                let rib = 0.925 + 0.075 * (u * k * std::f32::consts::TAU).sin() * resolved(k);
                col = c.map(|q| q * rib);
            }
            Pattern::Leather => {
                let n = noise(u * per(0.006), v * per(0.006), per(0.006) as i32, 3);
                col = c.map(|q| q * (0.88 + 0.16 * n));
            }
            Pattern::Satin => {
                let n = noise(u * per(0.05), v * per(0.05), per(0.05) as i32, 4);
                col = c.map(|q| q * (0.9 + 0.2 * n));
            }
            Pattern::Stripes => {
                let k = per(0.03);
                if (v * k).fract() < 0.35 {
                    col = a;
                }
            }
            Pattern::Plaid => {
                let k = per(0.08);
                let (su, sv) = ((u * k).fract(), (v * k).fract());
                let band = |s: f32| {
                    ((s < 0.18) as i32 as f32) + 0.5 * (((s - 0.5).abs() < 0.04) as i32 as f32)
                };
                let t = (0.5 * (band(su) + band(sv))).min(1.0);
                col = [0, 1, 2].map(|i| c[i] + (a[i] - c[i]) * t);
            }
        }
        Rgb(col.map(|q| (q.clamp(0.0, 1.0) * 255.0).round() as u8))
    });
    let bytes = super::look::jpeg(&img)?;
    let (roughness, metallic) = match f.pattern {
        Pattern::Leather => (0.45, 0.0),
        Pattern::Satin => (0.3, 0.0),
        Pattern::Denim | Pattern::Knit => (0.92, 0.0),
        _ => (0.85, 0.0),
    };
    Ok((
        bytes,
        Material {
            name: name.into(),
            roughness,
            metallic,
            double_sided: true,
            // Woven and knit cloth catch grazing light (fiber sheen);
            // leather and satin read through their specular instead.
            sheen: (!matches!(f.pattern, Pattern::Leather | Pattern::Satin)).then(|| {
                // Fibers scatter the fabric's own color, faintly.
                let c = f.color.map(|v| 0.3 * (v as f32 / 255.0).powf(2.2) + 0.03);
                (c, 0.8)
            }),
            ..Material::default()
        },
    ))
}

/// The hair card texture: eight strand-lock columns with alpha, thinning
/// toward the tips. Strands take their colors from `palette` (the photos'
/// spread: grey among dark, lighter strands in blonde), else all `color`.
pub fn hair_card_texture(color: [u8; 3], palette: &[[u8; 3]]) -> Result<Vec<u8>, String> {
    // Eight locks side by side (a card samples one), each many fine strands
    // of their own length, waviness, thickness and shade; band 0 is a dense
    // under-layer (strands packed, a ragged tip).
    const W: u32 = 1024;
    const H: u32 = 2048;
    const BANDS: u32 = 8;
    const STRANDS: i32 = 72;
    let bw = (W / BANDS) as f32;
    let c = color.map(|v| v as f32 / 255.0);
    struct Strand {
        tint: [f32; 3],
        x: f32,
        len: f32,
        width: f32,
        amp: f32,
        freq: f32,
        phase: f32,
        shade: f32,
        alpha: f32,
        /// Where the strand emerges (0 = the card's root edge).
        start: f32,
    }
    let locks: Vec<Vec<Strand>> = (0..BANDS as i32)
        .map(|band| {
            let dense = band == 0;
            (0..STRANDS)
                .map(|k| {
                    let h = |salt| hash(band, k, salt);
                    Strand {
                        tint: if palette.is_empty() {
                            c
                        } else {
                            let i =
                                ((h(11) * palette.len() as f32) as usize).min(palette.len() - 1);
                            palette[i].map(|v| v as f32 / 255.0)
                        },
                        // Strands bunch toward the middle of the lock.
                        x: bw * (0.5 + 0.45 * (2.0 * h(1) - 1.0) * (0.6 + 0.4 * h(2))),
                        len: if dense {
                            0.85 + 0.15 * h(3)
                        } else {
                            0.55 + 0.45 * h(3)
                        },
                        width: 1.0 + 1.6 * h(4),
                        amp: 1.5 + 4.0 * h(5),
                        freq: 3.0 + 5.0 * h(6),
                        phase: std::f32::consts::TAU * h(7),
                        shade: 0.62 + 0.55 * h(8),
                        alpha: if dense { 1.0 } else { 0.55 + 0.45 * h(9) },
                        start: 0.1 * h(10),
                    }
                })
                .collect()
        })
        .collect();
    let img: RgbaImage = ImageBuffer::from_fn(W, H, |x, y| {
        let band = (x / (W / BANDS)) as usize;
        let lx = (x % (W / BANDS)) as f32 + 0.5;
        let v = (y as f32 + 0.5) / H as f32;
        // Over-compositing the strands that cover this texel.
        let (mut cover, mut col) = (0.0f32, [0.0f32; 3]);
        for s in &locks[band] {
            if v > s.len {
                continue;
            }
            let t = v / s.len;
            let cx = s.x + s.amp * (std::f32::consts::TAU * s.freq * v + s.phase).sin();
            // Tapering to a fine tip.
            let half = 0.5 * s.width * (1.0 - 0.7 * t * t);
            let d = (lx - cx).abs();
            if d > half + 1.0 {
                continue;
            }
            // Strands emerge one by one, not along the card's root edge (a row
            // of cards would show a hard line where they all start).
            let rise = ((v - s.start) / 0.06).clamp(0.0, 1.0);
            let a = s.alpha * (half + 0.5 - d).clamp(0.0, 1.0) * (1.0 - t.powi(3)) * rise;
            // Darker roots, a lighter mid-length band where light catches.
            let shade = s.shade
                * (0.72 + 0.28 * (v / 0.2).min(1.0))
                * (1.0 + 0.12 * (-(t - 0.45).powi(2) / 0.02).exp());
            let w = a * (1.0 - cover);
            for (c, t) in col.iter_mut().zip(s.tint) {
                *c += w * t * shade;
            }
            cover += w;
            if cover > 0.995 {
                break;
            }
        }
        let rgb = if cover > 0.0 {
            col.map(|q| q / cover)
        } else {
            c
        };
        Rgba([rgb[0], rgb[1], rgb[2], cover].map(|q| (q.clamp(0.0, 1.0) * 255.0).round() as u8))
    });
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png)
        .map_err(|e| format!("hair texture: {e}"))?;
    Ok(png.into_inner())
}

/// A luminance + alpha PNG (`w x h`).
pub fn luma_alpha_png(w: u32, h: u32, la: &[[u8; 2]]) -> Result<Vec<u8>, String> {
    let img = image::GrayAlphaImage::from_fn(w, h, |x, y| image::LumaA(la[(y * w + x) as usize]));
    let mut png = std::io::Cursor::new(Vec::new());
    img.write_to(&mut png, image::ImageFormat::Png)
        .map_err(|e| format!("hair shell texture: {e}"))?;
    Ok(png.into_inner())
}
