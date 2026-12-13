//! Character assets from the vault: a zip of MakeHuman / MPFB2 assets (one
//! asset or a whole pack). A `.mhclo` is a mesh bound to the body (clothes,
//! hair, body parts); a `.mhmat` with no mesh beside it is a skin (full-body
//! maps in the body's UV layout). The vault holds the zip encrypted; jobs
//! open it to RAM, fit what the character references and drop it. Stock
//! assets (MakeHuman's own CC0 set, see [`super::stock`]) take the same path
//! from the model cache.

use image::{DynamicImage, RgbImage, imageops::FilterType};
use serde::{Deserialize, Serialize};
use thinfer_core::format::zip::ZipArchive;
use thinfer_models::anny::AnnyData;
use thinfer_models::anny::mesh::parse_obj;
use thinfer_models::anny::model::Body;
use thinfer_models::character::gltf::Material;
use thinfer_models::character::proxy::{Proxy, parse_mhclo};
use thinfer_models::character::{Layer, Look as Slot};

/// Asset textures are kept at most this large (longer side, px).
const MAX_TEXTURE: u32 = 2048;
/// Skin maps are resampled into the body sheets, so they keep more.
const MAX_SKIN: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Kind {
    /// A mesh fitted to the body (`.mhclo`).
    Mesh,
    /// A skin (`.mhmat` maps in the body's UV layout).
    Skin,
}

/// One asset in a zip.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    /// Its file in the zip (`.mhclo` or `.mhmat`).
    pub path: String,
    pub kind: Kind,
}

impl Item {
    /// A display name: the file stem.
    pub fn name(&self) -> &str {
        let file = self.path.rsplit('/').next().unwrap_or(&self.path);
        file.rsplit_once('.').map_or(file, |(s, _)| s)
    }
}

fn dir_of(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(d, _)| d)
}

pub fn open(zip: &[u8]) -> Result<ZipArchive<'_>, String> {
    ZipArchive::new(zip).map_err(|e| format!("asset is not a zip: {e}"))
}

/// Where an asset's files come from, by their path in MakeHuman's layout.
pub trait Files {
    fn contains(&self, path: &str) -> bool;
    fn read(&self, path: &str) -> Result<Vec<u8>, String>;
}

impl Files for ZipArchive<'_> {
    fn contains(&self, path: &str) -> bool {
        ZipArchive::contains(self, path)
    }
    fn read(&self, path: &str) -> Result<Vec<u8>, String> {
        ZipArchive::read(self, path).map_err(|e| format!("{path}: {e}"))
    }
}

/// The assets in `zip`: every `.mhclo`, and every `.mhmat` in a folder
/// without a mesh (a skin).
pub fn items(zip: &[u8]) -> Result<Vec<Item>, String> {
    let z = open(zip)?;
    let names: Vec<String> = z.names().map(str::to_string).collect();
    let lower = |n: &str| n.to_ascii_lowercase();
    let mesh_dirs: std::collections::HashSet<&str> = names
        .iter()
        .filter(|n| {
            let l = lower(n);
            l.ends_with(".mhclo") || l.ends_with(".proxy") || l.ends_with(".obj")
        })
        .map(|n| dir_of(n))
        .collect();
    let mut out: Vec<Item> = names
        .iter()
        .filter_map(|n| {
            let l = lower(n);
            if l.ends_with(".mhclo") {
                Some(Item {
                    path: n.clone(),
                    kind: Kind::Mesh,
                })
            } else if l.ends_with(".mhmat") && !mesh_dirs.contains(dir_of(n)) {
                Some(Item {
                    path: n.clone(),
                    kind: Kind::Skin,
                })
            } else {
                None
            }
        })
        .collect();
    out.sort_by(|a, b| a.path.cmp(&b.path));
    if out.is_empty() {
        return Err(
            "no MakeHuman assets in the zip (expected .mhclo meshes or .mhmat skins)".into(),
        );
    }
    Ok(out)
}

/// The item `wanted` (a path, or a name) of `zip`; with none, its only item.
pub fn find(zip: &[u8], wanted: Option<&str>) -> Result<Item, String> {
    let all = items(zip)?;
    match wanted {
        Some(w) => all
            .into_iter()
            .find(|i| i.path == w || i.name() == w)
            .ok_or_else(|| format!("no asset '{w}' in this vault entry")),
        None if all.len() == 1 => Ok(all.into_iter().next().expect("one item")),
        None => Err(format!(
            "this vault entry holds {} assets: name one (e.g. '{}')",
            all.len(),
            all[0].name()
        )),
    }
}

/// The parts of a `.mhmat` we use.
#[derive(Debug, Default)]
struct Mhmat {
    color: Option<[f32; 3]>,
    diffuse: Option<String>,
    normal: Option<String>,
    transparent: bool,
    backface_cull: bool,
    shininess: Option<f32>,
}

fn parse_mhmat(text: &str) -> Mhmat {
    let mut m = Mhmat {
        backface_cull: true,
        ..Default::default()
    };
    for line in text.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        let (Some(&k), rest) = (w.first(), w.get(1..).unwrap_or(&[])) else {
            continue;
        };
        let flag = || rest.first().is_some_and(|v| v.eq_ignore_ascii_case("true"));
        match k {
            "diffuseColor" if rest.len() >= 3 => {
                let c: Vec<f32> = rest[..3].iter().filter_map(|v| v.parse().ok()).collect();
                if c.len() == 3 {
                    m.color = Some([c[0], c[1], c[2]]);
                }
            }
            "diffuseTexture" => m.diffuse = rest.first().map(|s| s.to_string()),
            "normalmapTexture" => m.normal = rest.first().map(|s| s.to_string()),
            "transparent" => m.transparent = flag(),
            "backfaceCull" => m.backface_cull = flag(),
            "shininess" => m.shininess = rest.first().and_then(|v| v.parse().ok()),
            _ => {}
        }
    }
    m
}

/// A file referenced from `base` (the asset's folder): the path as given,
/// else the same file name in that folder (asset files often carry stale
/// folder prefixes).
fn read_rel(z: &dyn Files, base: &str, rel: &str) -> Result<Vec<u8>, String> {
    let rel = rel.replace('\\', "/");
    let join = |d: &str, f: &str| {
        if d.is_empty() {
            f.to_string()
        } else {
            format!("{d}/{f}")
        }
    };
    let file = rel.rsplit('/').next().unwrap_or(&rel);
    for cand in [join(base, &rel), join(base, file), rel.clone()] {
        if z.contains(&cand) {
            return z.read(&cand);
        }
    }
    Err(format!("the asset references {rel}, which is missing"))
}

fn decode(bytes: &[u8], what: &str) -> Result<DynamicImage, String> {
    image::load_from_memory(bytes).map_err(|e| format!("{what}: {e}"))
}

fn shrink(img: DynamicImage, max: u32) -> DynamicImage {
    if img.width().max(img.height()) > max {
        img.resize(max, max, FilterType::Lanczos3)
    } else {
        img
    }
}

/// A texture for the GLB: PNG when the alpha matters, else JPEG.
fn encode(img: DynamicImage, alpha: bool) -> Result<Vec<u8>, String> {
    if alpha {
        let mut png = std::io::Cursor::new(Vec::new());
        img.to_rgba8()
            .write_to(&mut png, image::ImageFormat::Png)
            .map_err(|e| format!("asset texture: {e}"))?;
        Ok(png.into_inner())
    } else {
        super::look::jpeg(&img.to_rgb8())
    }
}

/// Recolor `img` to `color` (sRGB) in linear light, keeping its relative
/// brightness (strand detail) around the coverage-weighted mean.
fn tint(img: DynamicImage, color: [u8; 3]) -> DynamicImage {
    let mut img = img.to_rgba8();
    let lin = |v: u8| (v as f32 / 255.0).powf(2.2);
    let luma = |p: &[u8]| 0.2126 * lin(p[0]) + 0.7152 * lin(p[1]) + 0.0722 * lin(p[2]);
    let (mut sum, mut w) = (0.0f64, 0.0f64);
    for p in img.pixels() {
        let a = p.0[3] as f64 / 255.0;
        sum += a * luma(&p.0) as f64;
        w += a;
    }
    let mean = (sum / w.max(1e-6)).max(1e-4) as f32;
    let target = color.map(lin);
    for p in img.pixels_mut() {
        // Soft-clipped so bright specks of a dark texture stay hair-like.
        let x = luma(&p.0) / mean;
        let r = 1.25 * x / (1.0 + 0.25 * x);
        for (c, t) in p.0.iter_mut().zip(target) {
            *c = ((t * r).clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
        }
    }
    DynamicImage::ImageRgba8(img)
}

/// The mesh asset `item` fitted to `body`, with its material; `color`
/// recolors its texture (hair to the character's hair color).
pub fn mesh(
    z: &dyn Files,
    item: &Item,
    data: &AnnyData,
    body: &Body,
    color: Option<[u8; 3]>,
) -> Result<Layer, String> {
    let base = dir_of(&item.path);
    let text = String::from_utf8_lossy(&z.read(&item.path)?).into_owned();
    let proxy: Proxy = parse_mhclo(&text).map_err(|e| format!("{}: {e}", item.name()))?;
    let obj_file = proxy
        .obj_file
        .clone()
        .ok_or_else(|| format!("{}: no obj_file", item.name()))?;
    let obj = parse_obj(&String::from_utf8_lossy(&read_rel(z, base, &obj_file)?))
        .map_err(|e| format!("{}: {e}", item.name()))?;
    let mat = match &proxy.material {
        Some(f) => parse_mhmat(&String::from_utf8_lossy(&read_rel(z, base, f)?)),
        None => Mhmat::default(),
    };
    let texture = mat
        .diffuse
        .as_deref()
        .map(|f| -> Result<Vec<u8>, String> {
            let img = shrink(decode(&read_rel(z, base, f)?, f)?, MAX_TEXTURE);
            let img = match color {
                Some(c) => tint(img, c),
                None => img,
            };
            encode(img, mat.transparent)
        })
        .transpose()?;
    let normal = mat
        .normal
        .as_deref()
        .map(|f| -> Result<Vec<u8>, String> {
            encode(
                shrink(decode(&read_rel(z, base, f)?, f)?, MAX_TEXTURE),
                false,
            )
        })
        .transpose()?;
    let c = mat.color.unwrap_or([1.0; 3]);
    let name = if proxy.name.is_empty() {
        item.name().to_string()
    } else {
        proxy.name.clone()
    };
    let look = Slot {
        material: Material {
            name: name.clone(),
            color: [c[0], c[1], c[2], 1.0],
            // MakeHuman shininess 0..1 (Phong-like) -> roughness.
            roughness: 1.0 - 0.6 * mat.shininess.unwrap_or(0.3).clamp(0.0, 1.0),
            alpha: if mat.transparent { "MASK" } else { "OPAQUE" },
            cutoff: 0.4,
            double_sided: !mat.backface_cull,
            ..Material::default()
        },
        texture,
        normal,
        roughness: None,
    };
    let mut layer = proxy
        .fit(data, body, &obj, look)
        .map_err(|e| format!("{name}: {e}"))?;
    layer.name = name;
    Ok(layer)
}

/// A skin's maps, in the body's UV layout.
pub struct Skin {
    pub diffuse: RgbImage,
    pub normal: Option<RgbImage>,
}

pub fn skin(z: &dyn Files, item: &Item) -> Result<Skin, String> {
    let base = dir_of(&item.path);
    let mat = parse_mhmat(&String::from_utf8_lossy(&z.read(&item.path)?));
    let f = mat
        .diffuse
        .ok_or_else(|| format!("{}: the skin has no diffuse texture", item.name()))?;
    let diffuse = shrink(decode(&read_rel(z, base, &f)?, &f)?, MAX_SKIN).to_rgb8();
    let normal = mat
        .normal
        .map(|f| -> Result<RgbImage, String> {
            Ok(shrink(decode(&read_rel(z, base, &f)?, &f)?, MAX_SKIN).to_rgb8())
        })
        .transpose()?;
    Ok(Skin { diffuse, normal })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mhmat_reads_maps_and_flags() {
        let m = parse_mhmat(
            "name x\ndiffuseColor 0.5 0.25 1\ndiffuseTexture a.png\nnormalmapTexture textures/n.png\ntransparent True\nbackfaceCull False\nshininess 0.9\n",
        );
        assert_eq!(m.color, Some([0.5, 0.25, 1.0]));
        assert_eq!(m.diffuse.as_deref(), Some("a.png"));
        assert_eq!(m.normal.as_deref(), Some("textures/n.png"));
        assert!(m.transparent && !m.backface_cull);
    }

    #[test]
    fn item_names_are_file_stems() {
        let i = Item {
            path: "hair/short02/short02.mhclo".into(),
            kind: Kind::Mesh,
        };
        assert_eq!(i.name(), "short02");
    }
}
