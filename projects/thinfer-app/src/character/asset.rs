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
    /// An object held in the hands (`.glb`; see [`held`]).
    Held,
    /// An accessory worn on the head (`.glb` with a `wear.head` node: cat
    /// ears, a hat, horns; see [`on_head`]).
    Worn,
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
            } else if l.ends_with(".glb") {
                let worn = z
                    .read(n)
                    .ok()
                    .and_then(|b| node_worlds(&b).ok())
                    .is_some_and(|w| w.iter().any(|(n, _)| n == WEAR_HEAD));
                Some(Item {
                    path: n.clone(),
                    kind: if worn { Kind::Worn } else { Kind::Held },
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
            "no assets in the zip (expected .mhclo meshes, .mhmat skins or .glb held objects)"
                .into(),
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

/// A held object on `body`: its layers (one per material) bound rigidly to
/// the hand holding its first grip, and where its second grip sits on the
/// rest body (a two-handed grip; `None`: one hand).
pub struct Held {
    pub layers: Vec<Layer>,
    pub left: Option<thinfer_models::anny::geom::V3>,
    /// How far (m) the object reaches past the first grip, away from the
    /// second: a tool's working end.
    pub reach: f64,
    /// How far (m) it reaches past the first grip toward the second (a
    /// handle's far end).
    pub upper: f64,
    /// Its handle and head, measured where it is held.
    pub tool: thinfer_models::character::held::Tool,
}

/// The `.glb` object `item`, placed in `side`'s hand of `body`: the GLB's
/// node `grip.R` is where that hand closes on it (its +Y along the handle,
/// toward `grip.L` if there is one, +Z out of the palm), `grip.L` where the
/// other hand does; without `grip.R`, the object's origin with its axes.
/// Glb units are meters (glTF). See [`thinfer_models::character::held`].
pub fn held(
    z: &dyn Files,
    item: &Item,
    data: &AnnyData,
    body: &Body,
    side: thinfer_models::character::held::Side,
) -> Result<Held, String> {
    let bytes = z.read(&item.path)?;
    let name = item.name().to_string();
    let bad = |e: String| format!("{name}: {e}");
    let (grip, left) = grips(&bytes).map_err(bad)?;
    let model = thinfer_render::glb::load(&bytes, thinfer_render::glb::Pose::Rest)
        .map_err(|e| bad(format!("{e:?}")))?;
    let f64s = |v: glam::Vec3| [v.x as f64, v.y as f64, v.z as f64];
    let unplaced = grip.inverse();
    // The object in its first grip's frame.
    let local: Vec<_> = model
        .meshes
        .iter()
        .flat_map(|m| m.positions.iter())
        .map(|&p| unplaced.apply(f64s(p)))
        .collect();
    let reach = local.iter().map(|p| -p[1]).fold(0.0, f64::max);
    let upper = local.iter().map(|p| p[1]).fold(0.0, f64::max);
    let tool = thinfer_models::character::held::tool(&local, upper);
    let placed = thinfer_models::character::held::place(data, body, &grip, side, tool.radius)
        .ok_or_else(|| bad("this body has no hand bones".into()))?;
    let hand_bone = format!("{}Hand", side.name());
    let hand = data
        .bone_labels
        .iter()
        .position(|b| *b == hand_bone)
        .ok_or_else(|| bad("no hand bone".into()))? as u32;
    let layers =
        glb_layers(&bytes, &model, &name, hand, &|p| placed.apply(p), &placed.r).map_err(bad)?;
    Ok(Held {
        layers,
        left: left.map(|l| placed.apply(l)),
        reach,
        upper,
        tool,
    })
}

/// A GLB's meshes as layers, one per material, its points moved into the
/// rest body by `place` (its directions turned by `turn`) and bound rigidly
/// to bone `bone`.
fn glb_layers(
    bytes: &[u8],
    model: &thinfer_render::glb::Model,
    name: &str,
    bone: u32,
    place: &dyn Fn(thinfer_models::anny::geom::V3) -> thinfer_models::anny::geom::V3,
    turn: &thinfer_models::anny::geom::M3,
) -> Result<Vec<Layer>, String> {
    use thinfer_models::anny::geom::mat_vec;
    let f64s = |v: glam::Vec3| [v.x as f64, v.y as f64, v.z as f64];
    let images = glb_images(bytes)?;
    let image = |t: Option<usize>| -> Option<Vec<u8>> {
        let i = *model.texture_image.get(t?)?;
        images.get(i)?.clone()
    };
    let mut layers = Vec::new();
    for (mi, m) in model.materials.iter().enumerate() {
        let (mut positions, mut normals, mut uvs, mut tris) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for mesh in model.meshes.iter().filter(|x| x.material == mi) {
            let base = positions.len() as u32;
            positions.extend(mesh.positions.iter().map(|&p| place(f64s(p))));
            normals.extend(mesh.normals.iter().map(|&n| mat_vec(turn, f64s(n))));
            uvs.extend((0..mesh.positions.len()).map(|k| {
                mesh.uvs
                    .get(k)
                    .map_or([0.0; 2], |u| [u.x as f64, u.y as f64])
            }));
            tris.extend(
                mesh.indices
                    .chunks_exact(3)
                    .map(|t| [t[0] + base, t[1] + base, t[2] + base]),
            );
        }
        if tris.is_empty() {
            continue;
        }
        if normals.len() != positions.len() {
            normals.clear();
        }
        let n = positions.len();
        layers.push(Layer {
            motion: None,
            name: format!("{name} {}", m.name),
            positions,
            uvs,
            colors: Vec::new(),
            tris,
            skin: vec![vec![(bone, 1.0)]; n],
            normals,
            tangents: Vec::new(),
            anchor: Vec::new(),
            hides: Vec::new(),
            look: Slot {
                material: Material {
                    name: if m.name.is_empty() {
                        name.to_string()
                    } else {
                        m.name.clone()
                    },
                    color: m.color.to_array(),
                    roughness: m.roughness,
                    metallic: m.metallic,
                    // A blended material (lace, sheer cloth; read as a cutoff of
                    // 0) stays blended: as a mask of 0 it kept every texel.
                    alpha: match m.alpha_cutoff {
                        Some(c) if c > 0.0 => "MASK",
                        Some(_) => "BLEND",
                        None => "OPAQUE",
                    },
                    cutoff: m.alpha_cutoff.unwrap_or(0.5),
                    double_sided: m.double_sided,
                    ..Material::default()
                },
                texture: image(m.base),
                normal: image(m.normal),
                roughness: image(m.orm),
            },
        });
    }
    if layers.is_empty() {
        return Err("no meshes".into());
    }
    Ok(layers)
}

/// The GLB's JSON chunk.
fn glb_json(glb: &[u8]) -> Result<serde_json::Value, String> {
    if glb.len() < 20 || &glb[0..4] != b"glTF" {
        return Err("not a GLB".into());
    }
    let len = u32::from_le_bytes(glb[12..16].try_into().expect("4 bytes")) as usize;
    serde_json::from_slice(glb.get(20..20 + len).ok_or("truncated GLB")?)
        .map_err(|e| format!("GLB JSON: {e}"))
}

/// Each image's encoded bytes (PNG/JPEG) when stored in the GLB's buffer.
fn glb_images(glb: &[u8]) -> Result<Vec<Option<Vec<u8>>>, String> {
    let json = glb_json(glb)?;
    let len = u32::from_le_bytes(glb[12..16].try_into().expect("4 bytes")) as usize;
    let bin = glb.get(20 + len + 8..).unwrap_or(&[]);
    let views = json["bufferViews"].as_array().cloned().unwrap_or_default();
    Ok(json["images"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|im| {
                    let v = &views[im["bufferView"].as_u64()? as usize];
                    let off = v["byteOffset"].as_u64().unwrap_or(0) as usize;
                    let n = v["byteLength"].as_u64()? as usize;
                    bin.get(off..off + n).map(<[u8]>::to_vec)
                })
                .collect()
        })
        .unwrap_or_default())
}

/// Every named node's world transform in the GLB.
fn node_worlds(glb: &[u8]) -> Result<Vec<(String, glam::Mat4)>, String> {
    let json = glb_json(glb)?;
    let nodes = json["nodes"].as_array().cloned().unwrap_or_default();
    let local = |n: &serde_json::Value| -> glam::Mat4 {
        let f = |k: &str, d: &[f32]| -> Vec<f32> {
            n[k].as_array().map_or(d.to_vec(), |a| {
                a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()
            })
        };
        if let Some(m) = n["matrix"].as_array().filter(|m| m.len() == 16) {
            let v: Vec<f32> = m.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
            return glam::Mat4::from_cols_slice(&v);
        }
        let (t, r, s) = (
            f("translation", &[0.0; 3]),
            f("rotation", &[0.0, 0.0, 0.0, 1.0]),
            f("scale", &[1.0; 3]),
        );
        glam::Mat4::from_scale_rotation_translation(
            glam::Vec3::from_slice(&s),
            glam::Quat::from_slice(&r).normalize(),
            glam::Vec3::from_slice(&t),
        )
    };
    let mut parent = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for c in n["children"].as_array().into_iter().flatten() {
            if let Some(c) = c.as_u64().map(|c| c as usize).filter(|&c| c < nodes.len()) {
                parent[c] = Some(i);
            }
        }
    }
    let world = |mut i: usize| {
        let mut m = local(&nodes[i]);
        let mut guard = 0;
        while let Some(p) = parent[i].filter(|_| guard < nodes.len()) {
            m = local(&nodes[p]) * m;
            i = p;
            guard += 1;
        }
        m
    };
    Ok(nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| Some((n["name"].as_str()?.to_string(), world(i))))
        .collect())
}

/// The node a head accessory marks: its origin goes on top of whatever is on
/// the head (hair included) above the skull's middle, its +Y up and +Z the
/// way the face looks (glTF's forward).
pub const WEAR_HEAD: &str = "wear.head";
/// Optional nodes where a band meets the head's sides (left, right): the
/// accessory is scaled so they land on the head's outline at their height.
const WEAR_EARS: [&str; 2] = ["wear.ear.L", "wear.ear.R"];

/// The `.glb` accessory `item` worn on the head of `body`, rigid on the
/// head bone: its [`WEAR_HEAD`] node on the top of `on_head` (the head's
/// skin and what lies on it: hair), scaled to the head's width there when
/// it marks [`WEAR_EARS`].
pub fn on_head(
    z: &dyn Files,
    item: &Item,
    data: &AnnyData,
    on_head: &[thinfer_models::anny::geom::V3],
) -> Result<Vec<Layer>, String> {
    let bytes = z.read(&item.path)?;
    let name = item.name().to_string();
    let bad = |e: String| format!("{name}: {e}");
    let worlds = node_worlds(&bytes).map_err(bad)?;
    let find = |n: &str| worlds.iter().find(|(k, _)| k == n).map(|(_, m)| *m);
    let mark = find(WEAR_HEAD).ok_or_else(|| bad(format!("no {WEAR_HEAD} node")))?;
    let head = data
        .bone_labels
        .iter()
        .position(|b| b == "Head")
        .ok_or_else(|| bad("no head bone".into()))? as u32;
    if on_head.is_empty() {
        return Err(bad("no head to wear it on".into()));
    }
    // The head's top (Anny frame: z up, the face toward -y) above the middle
    // of what is on it.
    let n = on_head.len() as f64;
    let mid = on_head
        .iter()
        .fold([0.0; 2], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
    let near: Vec<_> = on_head
        .iter()
        .filter(|p| (p[0] - mid[0]).hypot(p[1] - mid[1]) < 0.03)
        .collect();
    let highest = |ps: &mut dyn Iterator<Item = f64>| ps.fold(f64::NEG_INFINITY, f64::max);
    let top = if near.is_empty() {
        highest(&mut on_head.iter().map(|p| p[2]))
    } else {
        highest(&mut near.iter().map(|p| p[2]))
    };
    // The head's width (along x) a band at `drop` below the top spans.
    let width = |drop: f64| {
        let band: Vec<f64> = on_head
            .iter()
            .filter(|p| (p[2] - (top - drop)).abs() < 0.01)
            .map(|p| p[0])
            .collect();
        let lo = band.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = band.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (hi > lo).then_some(hi - lo)
    };
    // The accessory in its mark's frame (glTF: y up, z forward).
    let to_mark = mark.inverse();
    let scale = match (find(WEAR_EARS[0]), find(WEAR_EARS[1])) {
        (Some(l), Some(r)) => {
            let (l, r) = (
                to_mark.transform_point3(l.w_axis.truncate()),
                to_mark.transform_point3(r.w_axis.truncate()),
            );
            let span = (l - r).length() as f64;
            let drop = -0.5 * (l.y + r.y) as f64;
            // Its size sets how far down the band sits: settle both.
            let mut s = 1.0;
            for _ in 0..4 {
                if let Some(w) = width(s * drop).filter(|_| span > 1e-6) {
                    s = w / span;
                }
            }
            s
        }
        _ => 1.0,
    };
    let model = thinfer_render::glb::load(&bytes, thinfer_render::glb::Pose::Rest)
        .map_err(|e| bad(format!("{e:?}")))?;
    // glTF (x, y up, z forward) -> Anny (x, z up, -y forward).
    let at = [mid[0], mid[1], top];
    let place = move |p: thinfer_models::anny::geom::V3| {
        let q = to_mark.transform_point3(glam::Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32));
        let q = [q.x as f64 * scale, q.y as f64 * scale, q.z as f64 * scale];
        [at[0] + q[0], at[1] - q[2], at[2] + q[1]]
    };
    // Directions: the mark's turn undone, then the axes swapped.
    let (_, rot, _) = to_mark.to_scale_rotation_translation();
    let m = glam::DMat3::from_quat(rot.as_dquat());
    let swap = glam::DMat3::from_cols(
        glam::DVec3::new(1.0, 0.0, 0.0),
        glam::DVec3::new(0.0, 0.0, 1.0),
        glam::DVec3::new(0.0, -1.0, 0.0),
    );
    let t = swap * m;
    let turn = [
        [t.x_axis.x, t.y_axis.x, t.z_axis.x],
        [t.x_axis.y, t.y_axis.y, t.z_axis.y],
        [t.x_axis.z, t.y_axis.z, t.z_axis.z],
    ];
    glb_layers(&bytes, &model, &name, head, &place, &turn).map_err(bad)
}

/// The GLB's `grip.R` frame (its world transform; the origin without one)
/// and `grip.L` point.
fn grips(
    glb: &[u8],
) -> Result<
    (
        thinfer_models::anny::model::Rigid,
        Option<thinfer_models::anny::geom::V3>,
    ),
    String,
> {
    use thinfer_models::anny::model::Rigid;
    let worlds = node_worlds(glb)?;
    let find = |name: &str| worlds.iter().find(|(n, _)| n == name).map(|(_, m)| *m);
    let right = find("grip.R").unwrap_or(glam::Mat4::IDENTITY);
    let left = find("grip.L").map(|m| m.w_axis.truncate());
    let (_, rot, t) = right.to_scale_rotation_translation();
    let m = glam::DMat3::from_quat(rot.as_dquat());
    let mut r = [[0.0; 3]; 3];
    for (row, out) in r.iter_mut().enumerate() {
        for (col, v) in out.iter_mut().enumerate() {
            *v = m.col(col)[row];
        }
    }
    // With a left grip the handle runs toward it, whatever the right grip's
    // own rotation says.
    let r = match left {
        Some(l) => {
            let y = (l - t).normalize_or_zero().as_dvec3();
            let z0 = glam::DVec3::new(r[0][2], r[1][2], r[2][2]);
            let z = (z0 - y * z0.dot(y)).normalize_or(y.any_orthonormal_vector());
            let x = y.cross(z);
            [[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]]
        }
        None => r,
    };
    Ok((
        Rigid {
            r,
            t: [t.x as f64, t.y as f64, t.z as f64],
        },
        left.map(|l| [l.x as f64, l.y as f64, l.z as f64]),
    ))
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
