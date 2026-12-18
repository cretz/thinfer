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
    /// Stretch knit of smooth filament yarn (nylon or polyester with
    /// elastane: leotards, swimwear, leggings, cycling wear): even in tone,
    /// a soft gloss all round (no grain to its highlight, as satin's has).
    Spandex,
    Stripes,
    Plaid,
    /// A print of small flowers in the accent color.
    Floral,
    /// Faux fur or plush: a short pile, its fibers' tips catching grazing
    /// light (sheen) over a tone that varies in fine tufts.
    Fur,
    /// An open diamond net of yarn (fishnet): open between its yarns.
    Fishnet,
    /// Lace: solid motifs, pierced by eyelets, on an open net ground.
    Lace,
}

impl Pattern {
    /// The pattern is open: holes through it, in its texture's alpha.
    pub fn open(self) -> bool {
        matches!(self, Pattern::Fishnet | Pattern::Lace)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Fabric {
    pub color: [u8; 3],
    /// Stripe / plaid second color.
    pub accent: [u8; 3],
    pub pattern: Pattern,
    /// A front panel in the accent color down the chest and belly, sewn in
    /// as a piece of its own.
    #[serde(default)]
    pub panel: bool,
    /// How much light passes between its yarns, seen square on (0 opaque).
    #[serde(default)]
    pub sheer: f32,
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
    noise2(x, y, [period, period], s)
}

/// Value noise tiling every `period[0]` cells in x and `period[1]` in y.
fn noise2(x: f32, y: f32, period: [i32; 2], s: u32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let wx = |i: i32| i.rem_euclid(period[0]);
    let wy = |i: i32| i.rem_euclid(period[1]);
    let (a, b) = (hash(wx(xi), wy(yi), s), hash(wx(xi + 1), wy(yi), s));
    let (c, d) = (hash(wx(xi), wy(yi + 1), s), hash(wx(xi + 1), wy(yi + 1), s));
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy
}

/// A floral print's flower spacing (m).
const FLOWER_CELL: f32 = 0.045;
/// A fishnet's diamond (m, corner to corner across) and yarn (m): a classic
/// fishnet stocking's.
const FISHNET_CELL: f32 = 0.009;
const FISHNET_YARN: f32 = 0.0012;
/// Lace (Leavers / Chantilly-like): its flowers' spacing (m), its raised
/// cord's and its threads' width (m), its net ground's mesh (m, a tulle's
/// ~1.5 mm), and how much of the light its cloth stitch stops.
const LACE_MOTIF: f32 = 0.035;
const LACE_CORD: f32 = 0.0007;
const LACE_THREAD: f32 = 0.0002;
const LACE_NET: f32 = 0.0015;
const LACE_STITCH: f32 = 0.85;

/// A single jersey's wale spacing (m): a tee's 24 to 28 gauge knit (needles
/// per inch).
const JERSEY_WALE: f32 = 0.0254 / 26.0;

/// A cotton yarn's diameter (m), about: a shirting's 0.2 mm to a
/// jersey's 0.5 mm.
const YARN: f32 = 0.0005;

/// The share of a texel `texel` wide, its middle `d` from a thread's, that
/// the thread (`w` wide) covers: the two spans' overlap over the texel's.
/// A thread finer than a texel covers w / texel of it wherever it falls
/// (a ramp of the distance gave up to 0.91 for a 0.82 texel thread, more
/// or less by its phase against the texels: a regular net beat into
/// bands).
fn band_cover(d: f32, w: f32, texel: f32) -> f32 {
    let d = d.abs();
    ((d + 0.5 * texel).min(0.5 * w) - (d - 0.5 * texel).max(-0.5 * w)).max(0.0) / texel
}

/// The physical size (m) of one fabric texture tile.
pub const TILE: f64 = 0.5;

/// A tileable texture and material for `f`, [`TILE`] meters square: the
/// garment's UVs repeat it at that size.
pub fn texture(f: &Fabric, name: &str) -> Result<(Vec<u8>, Material), String> {
    // Open cloth's threads are under a millimeter: a finer texture.
    let n_px: u32 = if f.pattern.open() { 2048 } else { 1024 };
    let meters = TILE as f32;
    let c = f.color.map(|v| v as f32 / 255.0);
    let a = f.accent.map(|v| v as f32 / 255.0);
    let per = |m: f32| ((meters / m).round() as i32).max(1) as f32;
    // Contrast a pattern of `k` repeats across the texture can keep: none
    // below 2 texels per repeat (it would alias into moire bands), full from
    // 6. Unresolved weave shows as its average tone.
    let resolved = |k: f32| ((n_px as f32 / k - 2.0) / 4.0).clamp(0.0, 1.0);
    // The yarn's own unevenness, at its scale (under the texel at a
    // tile's size: its average tone, not centimeter blotches).
    let yarn = |u: f32, v: f32| {
        let k = per(YARN);
        0.5 + (noise(u * k, v * k, k as i32, 1) - 0.5) * resolved(k)
    };
    let img: RgbaImage = ImageBuffer::from_fn(n_px, n_px, |x, y| {
        let (u, v) = (x as f32 / n_px as f32, y as f32 / n_px as f32);
        let mut col = c;
        let mut alpha = 1.0f32;
        match f.pattern {
            Pattern::Plain => {
                let n = yarn(u, v);
                col = c.map(|k| k * (0.94 + 0.08 * n));
            }
            Pattern::Denim => {
                // 3/1 twill diagonal; the dyed warp's yarns vary in long
                // streaks along it (slub), under a broad, faint fade.
                let k = per(0.0025);
                let tw = 0.75 + ((((u + v) * k).fract() < 0.75) as i32 as f32 - 0.75) * resolved(k);
                let (across, along) = (per(0.004), per(0.15));
                let streak = noise2(u * across, v * along, [across as i32, along as i32], 2);
                let fade = noise(u * per(0.12), v * per(0.12), per(0.12) as i32, 9);
                let white = [0.85, 0.86, 0.9];
                col = [0, 1, 2].map(|i| {
                    c[i] * (0.93 + 0.08 * streak) * (0.96 + 0.08 * fade) * tw
                        + white[i] * 0.35 * (1.0 - tw) * (0.8 + 0.2 * streak)
                });
            }
            Pattern::Knit => {
                // Single jersey: wales a gauge apart, under the texel at a
                // tile's size, so they show as the yarn's own unevenness.
                let k = per(JERSEY_WALE);
                let wale = 0.925 + 0.075 * (u * k * std::f32::consts::TAU).sin() * resolved(k);
                let n = yarn(u, v);
                col = c.map(|q| q * wale * (0.94 + 0.08 * n));
            }
            Pattern::Leather => {
                let n = noise(u * per(0.006), v * per(0.006), per(0.006) as i32, 3);
                col = c.map(|q| q * (0.88 + 0.16 * n));
            }
            Pattern::Satin | Pattern::Spandex => {
                // Long floats (or tight loops) of smooth filament: the tone
                // barely varies (its look is the highlight, below), by the yarn.
                let n = yarn(u, v);
                col = c.map(|q| q * (0.96 + 0.04 * n));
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
            Pattern::Floral => {
                // One flower per cell, jittered, sized and turned by its
                // hash; five rounded petals and a center, the edges
                // antialiased over a texel.
                let k = per(FLOWER_CELL);
                let (fu, fv) = (u * k, v * k);
                let texel = k / n_px as f32;
                let mut cover = 0.0f32;
                let mut center = 0.0f32;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (cx, cy) = (fu.floor() as i32 + dx, fv.floor() as i32 + dy);
                        let (wx, wy) = (cx.rem_euclid(k as i32), cy.rem_euclid(k as i32));
                        let jx = cx as f32 + 0.2 + 0.6 * hash(wx, wy, 5);
                        let jy = cy as f32 + 0.2 + 0.6 * hash(wx, wy, 6);
                        let size = 0.22 + 0.12 * hash(wx, wy, 7);
                        let turn = std::f32::consts::TAU * hash(wx, wy, 8);
                        let (px, py) = (fu - jx, fv - jy);
                        let r = (px * px + py * py).sqrt();
                        let petal =
                            size * (0.55 + 0.45 * (5.0 * (py.atan2(px) + turn)).cos().abs());
                        cover = cover.max(((petal - r) / texel + 0.5).clamp(0.0, 1.0));
                        center = center.max(((size * 0.28 - r) / texel + 0.5).clamp(0.0, 1.0));
                    }
                }
                let n = yarn(u, v);
                let base = c.map(|q| q * (0.94 + 0.08 * n));
                // The center a warm yellow, as most printed flowers have.
                let eye = [0.95, 0.78, 0.25];
                col = [0, 1, 2].map(|i| {
                    let p = base[i] + (a[i] - base[i]) * cover;
                    p + (eye[i] - p) * center
                });
            }
            Pattern::Fur => {
                // Tufts a few millimetres across, the pile's fibers streaked
                // finer along them.
                let tuft = noise(u * per(0.004), v * per(0.004), per(0.004) as i32, 11);
                let (across, along) = (per(0.0008), per(0.003));
                let fiber = noise2(u * across, v * along, [across as i32, along as i32], 12);
                col = c.map(|q| q * (0.8 + 0.2 * tuft) * (0.88 + 0.12 * fiber));
            }
            Pattern::Fishnet => {
                // Yarn along both diagonals, each line's coverage its
                // width over the distance to it, antialiased over a texel;
                // a knot where they cross, the yarn's shade rounder there.
                let k = per(FISHNET_CELL);
                let texel = TILE as f32 / n_px as f32;
                let spacing = TILE as f32 / (k * std::f32::consts::SQRT_2);
                let line = |s: f32| {
                    let d = (s.fract() - 0.5).abs();
                    band_cover((0.5 - d) * spacing, FISHNET_YARN, texel)
                };
                let (a1, a2) = (line((u + v) * k), line((u - v) * k + 8.0 * k));
                alpha = a1.max(a2);
                let knot = a1 * a2;
                col = c.map(|q| q * (0.82 + 0.18 * alpha.min(1.0 - 0.3 * knot)));
            }
            Pattern::Lace => {
                // Flowers of five petals each (and smaller ones between
                // them), outlined by a raised cord, veined, a ring of cord
                // round an eyelet at the center, filled with dense cloth
                // stitch; between them a fine diamond net (the ground).
                let texel = TILE as f32 / n_px as f32;
                let thread = |d: f32, w: f32| band_cover(d, w, texel);
                let kg = per(LACE_NET);
                let spacing = TILE as f32 / (kg * std::f32::consts::SQRT_2);
                let line = |s: f32| thread((0.5 - (s.fract() - 0.5).abs()) * spacing, LACE_THREAD);
                let ground = line((u + v) * kg).max(line((u - v) * kg + 8.0 * kg));
                let k = per(LACE_MOTIF);
                let cell = TILE as f32 / k;
                let (fu, fv) = (u * k, v * k);
                let (mut fill, mut cord, mut hole) = (0.0f32, 0.0f32, 0.0f32);
                for (layer, (off, scale)) in [(0.0f32, 1.0f32), (0.5, 0.5)].into_iter().enumerate()
                {
                    let seed = 31 + 4 * layer as u32;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let cx = (fu - off).floor() as i32 + dx;
                            let cy = (fv - off).floor() as i32 + dy;
                            let (wx, wy) = (cx.rem_euclid(k as i32), cy.rem_euclid(k as i32));
                            let jx = cx as f32 + off + 0.35 + 0.3 * hash(wx, wy, seed);
                            let jy = cy as f32 + off + 0.35 + 0.3 * hash(wx, wy, seed + 1);
                            let size = scale * (0.3 + 0.08 * hash(wx, wy, seed + 2));
                            let turn = std::f32::consts::TAU * hash(wx, wy, seed + 3);
                            let (px, py) = (fu - jx, fv - jy);
                            let r = (px * px + py * py).sqrt();
                            let a = py.atan2(px) + turn;
                            let petal = size * (0.45 + 0.55 * (2.5 * a).cos().abs());
                            let edge = (petal - r) * cell;
                            fill = fill.max((edge / texel + 0.5).clamp(0.0, 1.0));
                            cord = cord.max(thread(edge, LACE_CORD));
                            // The eyelet and its ring.
                            let ring = 0.18 * size * cell;
                            let rd = r * cell;
                            hole = hole
                                .max(((ring - 0.5 * LACE_CORD - rd) / texel + 0.5).clamp(0.0, 1.0));
                            cord = cord.max(thread(rd - ring, LACE_CORD));
                            // A vein along each petal, center to tip.
                            let t = 2.5 * a / std::f32::consts::PI;
                            let off_axis = (t - t.round()) * std::f32::consts::PI / 2.5 * rd;
                            if rd > ring && r < 0.8 * petal {
                                cord = cord.max(thread(off_axis, LACE_THREAD));
                            }
                        }
                    }
                }
                let stitch = LACE_STITCH * fill * (1.0 - hole);
                alpha = ground.max(stitch).max(cord);
                // The raised cord catches the light; the ground's thread
                // is finer and darker for it.
                let tone = 0.85 + 0.1 * stitch + 0.15 * cord;
                col = c.map(|q| q * tone + 0.04 * cord);
            }
        }
        Rgba([col[0], col[1], col[2], alpha].map(|q| (q.clamp(0.0, 1.0) * 255.0).round() as u8))
    });
    let bytes = if f.pattern.open() {
        let mut png = std::io::Cursor::new(Vec::new());
        img.write_to(&mut png, image::ImageFormat::Png)
            .map_err(|e| format!("fabric texture: {e}"))?;
        png.into_inner()
    } else {
        let rgb: RgbImage = ImageBuffer::from_fn(n_px, n_px, |x, y| {
            let p = img.get_pixel(x, y).0;
            Rgb([p[0], p[1], p[2]])
        });
        super::look::jpeg(&rgb)?
    };
    let (roughness, metallic) = match f.pattern {
        Pattern::Leather => (0.45, 0.0),
        Pattern::Satin => (0.3, 0.0),
        // Filament loops gloss as a whole surface, softer than satin's
        // aligned floats: leather's spread.
        Pattern::Spandex => (0.45, 0.0),
        Pattern::Denim | Pattern::Knit => (0.92, 0.0),
        Pattern::Fur => (1.0, 0.0),
        _ => (0.85, 0.0),
    };
    Ok((
        bytes,
        Material {
            name: name.into(),
            roughness,
            metallic,
            double_sided: true,
            // Sheer cloth: the light between its yarns passes (renderers
            // blend, or keep that share of its texels stochastically).
            color: [1.0, 1.0, 1.0, 1.0 - f.sheer.clamp(0.0, 1.0)],
            alpha: if f.sheer > 0.0 || f.pattern.open() {
                "BLEND"
            } else {
                "OPAQUE"
            },
            // Woven and knit cloth catch grazing light (fiber sheen);
            // leather and satin read through their specular instead.
            sheen: match f.pattern {
                Pattern::Leather | Pattern::Satin | Pattern::Spandex => None,
                // A pile's fiber tips stand toward the light at grazing
                // angles: the sheen of velvet, bright and in its own
                // color, over a tighter lobe.
                Pattern::Fur => {
                    let c = f.color.map(|v| 0.6 * (v as f32 / 255.0).powf(2.2) + 0.15);
                    Some((c, 0.5))
                }
                // Fibers scatter the fabric's own color, faintly.
                _ => {
                    let c = f.color.map(|v| 0.3 * (v as f32 / 255.0).powf(2.2) + 0.03);
                    Some((c, 0.8))
                }
            },
            // Satin's floats lie along the grain (UV v): across them, each
            // float's round surface turns its normal through the whole arc,
            // so its roughness there is full (strength 1, rotation 0: along
            // the tangent, UV u); along them, the filament's own.
            anisotropy: (f.pattern == Pattern::Satin).then_some((1.0, 0.0)),
            ..Material::default()
        },
    ))
}

/// The hair card texture: eight strand-lock columns with alpha, thinning
/// toward the tips. Strands take their colors from `palette` (the photos'
/// strand to strand spread: grey among dark, lighter strands in blonde),
/// else all `color`; each lock its shade from `locks` (the photos' lock to
/// lock spread), else a painted one per strand.
pub fn hair_card_texture(
    color: [u8; 3],
    palette: &[[u8; 3]],
    locks: &[f32],
) -> Result<Vec<u8>, String> {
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
                        // Measured, the lock's own shade (the strands'
                        // spread is the palette's: a shade per strand on
                        // top doubled it, drawing noodles).
                        shade: match locks.get(band as usize % locks.len().max(1)) {
                            Some(&s) => s,
                            None if palette.is_empty() => 0.62 + 0.55 * h(8),
                            None => 1.0,
                        },
                        alpha: if dense { 1.0 } else { 0.55 + 0.45 * h(9) },
                        start: thinfer_models::character::hair::CARD_EMERGE as f32 * h(10),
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
            let rise =
                ((v - s.start) / thinfer_models::character::hair::CARD_RISE as f32).clamp(0.0, 1.0);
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
