//! Clothing from words ("a red t-shirt, blue jeans and white sneakers") and
//! the fabric textures they wear: procedural, tileable, sized to the garment
//! so a weave reads at a physical scale.

use image::{ImageBuffer, Rgb, RgbImage, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use thinfer_models::character::garment::{Cut, Garment};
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

const COLORS: &[(&str, [u8; 3])] = &[
    ("black", [22, 22, 24]),
    ("white", [236, 236, 232]),
    ("ivory", [236, 230, 212]),
    ("cream", [234, 224, 196]),
    ("beige", [214, 196, 160]),
    ("khaki", [190, 172, 128]),
    ("tan", [180, 140, 98]),
    ("camel", [190, 146, 96]),
    ("brown", [110, 72, 44]),
    ("chocolate", [80, 50, 32]),
    ("gray", [128, 128, 130]),
    ("grey", [128, 128, 130]),
    ("charcoal", [60, 62, 66]),
    ("silver", [190, 192, 196]),
    ("red", [178, 28, 34]),
    ("crimson", [160, 20, 40]),
    ("burgundy", [110, 24, 40]),
    ("maroon", [104, 28, 34]),
    ("pink", [230, 150, 176]),
    ("magenta", [196, 40, 140]),
    ("purple", [104, 52, 140]),
    ("violet", [130, 80, 180]),
    ("lavender", [184, 164, 214]),
    ("navy", [28, 36, 76]),
    ("blue", [40, 80, 170]),
    ("royal", [40, 70, 190]),
    ("sky", [130, 180, 226]),
    ("teal", [24, 120, 124]),
    ("turquoise", [40, 180, 180]),
    ("green", [40, 120, 60]),
    ("olive", [100, 104, 50]),
    ("mint", [160, 220, 190]),
    ("yellow", [226, 196, 40]),
    ("mustard", [196, 154, 40]),
    ("gold", [200, 160, 60]),
    ("orange", [226, 112, 30]),
    ("coral", [236, 120, 100]),
];

/// Garment nouns: the cut, default stand-off, default color and fabric.
fn garment_of(word: &str, prev: &[&str]) -> Option<(Cut, f64, [u8; 3], Pattern)> {
    let has = |w: &str| prev.contains(&w);
    let sleeve = if has("sleeveless") {
        Some(0.0)
    } else if has("short-sleeve") || has("short-sleeved") {
        Some(0.3)
    } else if has("long-sleeve") || has("long-sleeved") {
        Some(1.0)
    } else {
        None
    };
    // Trouser fit (see `Cut::Bottom::ease`); None = the garment's usual.
    let ease = if has("skinny") {
        Some(0.1)
    } else if has("slim") || has("tapered") {
        Some(0.35)
    } else if has("straight") {
        Some(0.9)
    } else if has("wide") || has("baggy") || has("loose") || has("wide-leg") || has("relaxed") {
        Some(1.4)
    } else {
        None
    };
    let skirt_len = if has("mini") {
        0.25
    } else if has("midi") {
        0.75
    } else if has("maxi") || has("long") || has("floor-length") {
        1.0
    } else {
        0.5
    };
    let gray = [128, 128, 130];
    Some(match word {
        "t-shirt" | "tshirt" | "tee" => (
            Cut::Top {
                sleeve: sleeve.unwrap_or(0.3),
                length: 1.0,
                neck: 0.0,
            },
            0.004,
            [236, 236, 232],
            Pattern::Plain,
        ),
        "shirt" | "blouse" | "button-up" | "button-down" => (
            Cut::Top {
                sleeve: sleeve.unwrap_or(1.0),
                length: 1.05,
                neck: 0.2,
            },
            0.005,
            [236, 236, 232],
            Pattern::Plain,
        ),
        "polo" => (
            Cut::Top {
                sleeve: 0.3,
                length: 1.0,
                neck: 0.1,
            },
            0.004,
            gray,
            Pattern::Knit,
        ),
        "tank" | "camisole" | "singlet" => (
            Cut::Top {
                sleeve: 0.0,
                length: 0.95,
                neck: 0.5,
            },
            0.003,
            [236, 236, 232],
            Pattern::Plain,
        ),
        "crop" | "crop-top" => (
            Cut::Top {
                sleeve: sleeve.unwrap_or(0.3),
                length: 0.2,
                neck: 0.3,
            },
            0.003,
            [236, 236, 232],
            Pattern::Plain,
        ),
        "sweater" | "jumper" | "pullover" | "cardigan" => (
            Cut::Top {
                sleeve: 1.0,
                length: 1.05,
                neck: 0.05,
            },
            0.012,
            gray,
            Pattern::Knit,
        ),
        "hoodie" | "sweatshirt" => (
            Cut::Top {
                sleeve: 1.0,
                length: 1.05,
                neck: 0.0,
            },
            0.012,
            gray,
            Pattern::Knit,
        ),
        "jacket" | "blazer" | "windbreaker" | "bomber" => (
            Cut::Top {
                sleeve: 1.0,
                length: 1.1,
                neck: 0.4,
            },
            0.02,
            [40, 40, 44],
            Pattern::Plain,
        ),
        "coat" | "trenchcoat" | "overcoat" | "parka" => (
            Cut::Top {
                sleeve: 1.0,
                length: 1.5,
                neck: 0.3,
            },
            0.025,
            [120, 96, 70],
            Pattern::Plain,
        ),
        "vest" | "waistcoat" => (
            Cut::Top {
                sleeve: 0.0,
                length: 0.95,
                neck: 0.6,
            },
            0.012,
            [40, 40, 44],
            Pattern::Plain,
        ),
        "bra" | "bikini" | "bandeau" => (
            Cut::Top {
                sleeve: 0.0,
                length: 0.02,
                neck: 0.55,
            },
            0.003,
            [22, 22, 24],
            Pattern::Satin,
        ),
        "dress" | "gown" | "sundress" => (
            Cut::Top {
                sleeve: sleeve.unwrap_or(0.0),
                length: 0.55,
                neck: 0.4,
            },
            0.004,
            [178, 28, 34],
            Pattern::Plain,
        ),
        "skirt" => (
            Cut::Skirt {
                length: skirt_len,
                flare: if has("pencil") {
                    0.0
                } else if has("full") || has("pleated") || has("flared") {
                    0.8
                } else {
                    0.35
                },
            },
            0.004,
            [28, 36, 76],
            Pattern::Plain,
        ),
        "jeans" => (
            Cut::Bottom {
                leg: 1.0,
                ease: ease.unwrap_or(0.6),
            },
            0.005,
            [52, 78, 120],
            Pattern::Denim,
        ),
        "pants" | "trousers" | "slacks" | "chinos" | "joggers" | "sweatpants" => (
            Cut::Bottom {
                leg: 1.0,
                ease: ease.unwrap_or(0.9),
            },
            0.006,
            [60, 62, 66],
            Pattern::Plain,
        ),
        "leggings" | "tights" => (
            Cut::Bottom {
                leg: 1.0,
                ease: 0.0,
            },
            0.002,
            [22, 22, 24],
            Pattern::Knit,
        ),
        "shorts" => (
            Cut::Bottom {
                leg: if has("bermuda") { 0.5 } else { 0.33 },
                ease: 0.0,
            },
            0.006,
            [190, 172, 128],
            Pattern::Plain,
        ),
        "capris" | "capri" => (
            Cut::Bottom {
                leg: 0.8,
                ease: ease.unwrap_or(0.4),
            },
            0.005,
            [236, 236, 232],
            Pattern::Plain,
        ),
        "briefs" | "underwear" | "panties" | "boxers" | "trunks" => (
            Cut::Bottom {
                leg: if word == "boxers" || word == "trunks" {
                    0.22
                } else {
                    0.08
                },
                ease: 0.0,
            },
            0.003,
            [22, 22, 24],
            Pattern::Knit,
        ),
        "bodysuit" | "leotard" | "catsuit" | "wetsuit" | "jumpsuit" | "overalls" | "unitard" => (
            Cut::Bodysuit,
            if word == "jumpsuit" || word == "overalls" {
                0.01
            } else {
                0.003
            },
            [22, 22, 24],
            Pattern::Knit,
        ),
        "socks" | "stockings" => (
            Cut::Socks {
                height: if has("knee") || word == "stockings" {
                    1.0
                } else {
                    0.3
                },
            },
            0.003,
            [236, 236, 232],
            Pattern::Knit,
        ),
        "shoes" | "sneakers" | "trainers" | "loafers" | "heels" | "flats" | "sandals"
        | "oxfords" => (
            Cut::Shoes { height: 0.0 },
            0.012,
            [236, 236, 232],
            Pattern::Leather,
        ),
        "boots" => (
            Cut::Shoes {
                height: if has("knee") || has("knee-high") || has("tall") {
                    1.0
                } else if has("ankle") {
                    0.3
                } else {
                    0.55
                },
            },
            0.014,
            [60, 40, 28],
            Pattern::Leather,
        ),
        _ => return None,
    })
}

fn fabric_word(w: &str) -> Option<Pattern> {
    Some(match w {
        "denim" => Pattern::Denim,
        "knit" | "knitted" | "wool" | "woolen" | "woollen" | "cashmere" => Pattern::Knit,
        "leather" | "vinyl" | "latex" | "pvc" => Pattern::Leather,
        "silk" | "satin" | "silky" => Pattern::Satin,
        "striped" | "stripes" | "pinstripe" => Pattern::Stripes,
        "plaid" | "tartan" | "checkered" | "checked" | "flannel" | "gingham" => Pattern::Plaid,
        "cotton" | "linen" => Pattern::Plain,
        _ => return None,
    })
}

/// The garments a description names, each with the color and fabric words
/// just before it ("a dark red silk dress").
pub fn read(text: &str) -> Vec<Worn> {
    let ws: Vec<String> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '-')
        .filter(|w| !w.is_empty())
        .map(|w| w.trim_matches('-').to_string())
        .collect();
    let mut out: Vec<Worn> = Vec::new();
    let mut start = 0;
    for (i, w) in ws.iter().enumerate() {
        let prev: Vec<&str> = ws[start..i].iter().map(String::as_str).collect();
        // "crop top" is one garment; a bare "top" is a regular one.
        if w == "crop" && ws.get(i + 1).map(String::as_str) == Some("top") {
            continue;
        }
        let noun = match w.as_str() {
            "top" if prev.last() == Some(&"crop") => "crop",
            "top" => "tee",
            w => w,
        };
        let Some((cut, offset, default_color, default_pattern)) = garment_of(noun, &prev) else {
            continue;
        };
        let colors: Vec<[u8; 3]> = prev
            .iter()
            .filter_map(|p| COLORS.iter().find(|(n, _)| n == p).map(|(_, c)| *c))
            .collect();
        let dark = prev.contains(&"dark");
        let light = prev.contains(&"light") || prev.contains(&"pale");
        let mut color = colors.first().copied().unwrap_or(default_color);
        if dark {
            color = color.map(|c| (c as f32 * 0.6) as u8);
        }
        if light {
            color = color.map(|c| (c as f32 + (255.0 - c as f32) * 0.45) as u8);
        }
        let accent = colors
            .get(1)
            .copied()
            .unwrap_or_else(|| color.map(|c| (c as f32 * 0.55) as u8));
        let pattern = prev
            .iter()
            .rev()
            .find_map(|p| fabric_word(p))
            .unwrap_or(default_pattern);
        let name = match &cut {
            Cut::Top { .. } => "top",
            Cut::Bottom { .. } => "bottom",
            Cut::Skirt { .. } => "skirt",
            Cut::Bodysuit => "bodysuit",
            Cut::Socks { .. } => "socks",
            Cut::Shoes { .. } => "shoes",
            Cut::Hair { .. } => "hair",
        };
        let is_dress = matches!(noun, "dress" | "gown" | "sundress");
        out.push(Worn {
            garment: Garment {
                name: name.into(),
                cut,
                offset,
            },
            fabric: Fabric {
                color,
                accent,
                pattern,
            },
        });
        if is_dress {
            let len = if prev.contains(&"mini") {
                0.25
            } else if prev.contains(&"midi") {
                0.75
            } else if prev.contains(&"maxi")
                || prev.contains(&"long")
                || prev.contains(&"gown")
                || noun == "gown"
            {
                1.0
            } else {
                0.5
            };
            let fabric = out.last().unwrap().fabric.clone();
            out.push(Worn {
                garment: Garment {
                    name: "skirt".into(),
                    cut: Cut::Skirt {
                        length: len,
                        flare: 0.45,
                    },
                    offset: 0.004,
                },
                fabric,
            });
        }
        start = i + 1;
    }
    out
}

/// Deterministic value noise in [0, 1).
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_an_outfit() {
        let w = read("a red t-shirt, dark blue jeans and white sneakers");
        assert_eq!(w.len(), 3);
        assert!(matches!(w[0].garment.cut, Cut::Top { .. }));
        assert_eq!(w[0].fabric.color, [178, 28, 34]);
        assert_eq!(w[1].fabric.pattern, Pattern::Denim);
        assert!(matches!(w[2].garment.cut, Cut::Shoes { .. }));
        assert_eq!(read("a white crop top").len(), 1);
        let d = read("a long black silk dress");
        assert_eq!(d.len(), 2);
        assert!(matches!(d[1].garment.cut, Cut::Skirt { length, .. } if length == 1.0));
        assert_eq!(d[0].fabric.pattern, Pattern::Satin);
    }
}
