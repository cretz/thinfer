//! glTF/GLB loading into CPU-side meshes posed at rest (skinning applied once),
//! with a shading role per material.

use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use serde_json::Value;

/// How a material is shaded. Chosen from the material's name and extensions
/// ([`Role::guess`]); callers may override it per material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Skin: dual-lobe specular, subsurface scattering, transmission.
    Skin,
    /// Eyeballs: cornea refraction over the iris, wet specular.
    Eye,
    /// Hair strands (ribbons along TANGENT): fiber scattering.
    Strand,
    /// Hair cards/shells (alpha-tested sheets).
    Card,
    /// Eyelashes / brow cards.
    Lash,
    /// Plain glTF PBR (teeth, tongue, garments).
    Pbr,
}

impl Role {
    fn guess(name: &str, m: &Material, has_tangents: bool) -> Role {
        let n = name.to_ascii_lowercase();
        if n.contains("lash") || n.contains("brow") {
            Role::Lash
        } else if n.contains("eye") {
            Role::Eye
        } else if m.anisotropy > 0.0 && has_tangents {
            Role::Strand
        } else if n.contains("hair") || (m.alpha_cutoff.is_some() && m.sheen.is_some()) {
            Role::Card
        } else if m.transmission.is_some() && m.alpha_cutoff.is_none() {
            Role::Skin
        } else {
            Role::Pbr
        }
    }
}

/// Material inputs (glTF metallic-roughness plus the KHR lobes we use).
#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub color: Vec4,
    pub base: Option<usize>,
    pub normal: Option<usize>,
    pub normal_scale: f32,
    /// glTF metallic-roughness texture (G roughness, B metal).
    pub orm: Option<usize>,
    /// Occlusion texture (R) and its strength.
    pub occlusion: Option<(usize, f32)>,
    pub roughness: f32,
    pub metallic: f32,
    /// KHR_materials_specular factor (1 = F0 0.04).
    pub specular: f32,
    /// MASK cutoff; None = opaque.
    pub alpha_cutoff: Option<f32>,
    pub double_sided: bool,
    /// Clearcoat (factor, roughness).
    pub clearcoat: Option<(f32, f32)>,
    /// Sheen (color, roughness).
    pub sheen: Option<(Vec3, f32)>,
    /// Diffuse transmission (factor, color).
    pub transmission: Option<(f32, Vec3)>,
    pub anisotropy: f32,
}

/// One drawable: posed vertices of a primitive and its material.
#[derive(Clone)]
pub struct Mesh {
    pub name: String,
    pub material: usize,
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<Vec2>,
    /// xyz + handedness; zero when the primitive has none.
    pub tangents: Vec<Vec4>,
    pub indices: Vec<u32>,
}

/// Decoded RGBA8 image.
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub struct Model {
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub roles: Vec<Role>,
    /// Textures in glTF texture order (each resolves to its image).
    pub images: Vec<Image>,
    pub texture_image: Vec<usize>,
    /// Images sampled as color (sRGB); the rest are linear data.
    pub srgb: Vec<bool>,
    pub bounds: (Vec3, Vec3),
}

#[derive(Debug)]
pub enum LoadError {
    Gltf(gltf::Error),
    Image(image::ImageError),
    Missing(&'static str),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Gltf(e) => write!(f, "glTF: {e}"),
            LoadError::Image(e) => write!(f, "image: {e}"),
            LoadError::Missing(w) => write!(f, "glTF: missing {w}"),
        }
    }
}

impl std::error::Error for LoadError {}

fn ext<'a>(m: &'a gltf::Material, name: &str) -> Option<&'a Value> {
    m.extensions().and_then(|e| e.get(name))
}

fn f(v: &Value, k: &str, d: f32) -> f32 {
    v.get(k).and_then(Value::as_f64).map_or(d, |x| x as f32)
}

fn v3(v: &Value, k: &str, d: Vec3) -> Vec3 {
    v.get(k)
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .map_or(d, |a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            )
        })
}

fn material(m: &gltf::Material) -> Material {
    let pbr = m.pbr_metallic_roughness();
    let cutoff = match m.alpha_mode() {
        gltf::material::AlphaMode::Opaque => None,
        gltf::material::AlphaMode::Mask => Some(m.alpha_cutoff().unwrap_or(0.5)),
        // Blend is drawn as stochastic transparency: a cutoff of 0 keeps all.
        gltf::material::AlphaMode::Blend => Some(0.0),
    };
    Material {
        name: m.name().unwrap_or("").to_string(),
        color: Vec4::from(pbr.base_color_factor()),
        base: pbr.base_color_texture().map(|t| t.texture().index()),
        normal: m.normal_texture().map(|t| t.texture().index()),
        normal_scale: m.normal_texture().map_or(1.0, |t| t.scale()),
        orm: pbr
            .metallic_roughness_texture()
            .map(|t| t.texture().index()),
        occlusion: m
            .occlusion_texture()
            .map(|t| (t.texture().index(), t.strength())),
        roughness: pbr.roughness_factor(),
        metallic: pbr.metallic_factor(),
        specular: ext(m, "KHR_materials_specular").map_or(1.0, |e| f(e, "specularFactor", 1.0)),
        alpha_cutoff: cutoff,
        double_sided: m.double_sided(),
        clearcoat: ext(m, "KHR_materials_clearcoat").map(|e| {
            (
                f(e, "clearcoatFactor", 0.0),
                f(e, "clearcoatRoughnessFactor", 0.0),
            )
        }),
        sheen: ext(m, "KHR_materials_sheen").map(|e| {
            (
                v3(e, "sheenColorFactor", Vec3::ZERO),
                f(e, "sheenRoughnessFactor", 0.0),
            )
        }),
        transmission: ext(m, "KHR_materials_diffuse_transmission").map(|e| {
            (
                f(e, "diffuseTransmissionFactor", 0.0),
                v3(e, "diffuseTransmissionColorFactor", Vec3::ONE),
            )
        }),
        anisotropy: ext(m, "KHR_materials_anisotropy")
            .map_or(0.0, |e| f(e, "anisotropyStrength", 0.0)),
    }
}

/// World matrices of every node.
fn world_matrices(doc: &gltf::Document) -> Vec<Mat4> {
    let mut world = vec![Mat4::IDENTITY; doc.nodes().len()];
    fn walk(n: gltf::Node, parent: Mat4, world: &mut [Mat4]) {
        let m = parent * Mat4::from_cols_array_2d(&n.transform().matrix());
        world[n.index()] = m;
        for c in n.children() {
            walk(c, m, world);
        }
    }
    for s in doc.scenes() {
        for n in s.nodes() {
            walk(n, Mat4::IDENTITY, &mut world);
        }
    }
    world
}

/// The pose a character is shown in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pose {
    /// As the file has it (characters come in their rigging pose, arms out).
    Rest,
    /// Standing at ease: the upper arms hang beside the torso.
    #[default]
    AtEase,
}

/// How far a relaxed upper arm hangs out from vertical (rad): standing at
/// ease, the upper arm is abducted about 10 degrees (the generator settles
/// hair against the same pose).
const RELAXED_ABDUCTION: f32 = 0.17;

/// Each upper arm's subtree turned about its shoulder joint to hang at ease
/// (glTF: +Y up). Skeletons without SOMA's arm names stay as they are.
fn arms_down(doc: &gltf::Document, world: &mut [Mat4]) {
    let by_name = |n: &str| doc.nodes().find(|x| x.name() == Some(n));
    for (arm, fore) in [("LeftArm", "LeftForeArm"), ("RightArm", "RightForeArm")] {
        let (Some(a), Some(f)) = (by_name(arm), by_name(fore)) else {
            continue;
        };
        let pa = world[a.index()].w_axis.truncate();
        let d = (world[f.index()].w_axis.truncate() - pa).normalize_or_zero();
        if d == Vec3::ZERO {
            continue;
        }
        let want = Vec3::new(
            d.x.signum() * RELAXED_ABDUCTION.sin(),
            -RELAXED_ABDUCTION.cos(),
            0.0,
        );
        let turn = Mat4::from_translation(pa)
            * Mat4::from_quat(glam::Quat::from_rotation_arc(d, want))
            * Mat4::from_translation(-pa);
        fn subtree(n: gltf::Node, turn: Mat4, world: &mut [Mat4]) {
            world[n.index()] = turn * world[n.index()];
            for c in n.children() {
                subtree(c, turn, world);
            }
        }
        subtree(a, turn, world);
    }
}

/// Load a GLB, skinning every mesh once into `pose`.
pub fn load(bytes: &[u8], pose: Pose) -> Result<Model, LoadError> {
    // Unvalidated: all-zero morph targets may be accessors without a buffer
    // view (valid glTF: zeros), which the crate's validator rejects.
    let g = gltf::Gltf::from_slice_without_validation(bytes).map_err(LoadError::Gltf)?;
    let blob = g
        .blob
        .as_deref()
        .ok_or(LoadError::Missing("GLB binary chunk"))?;
    let doc = &g.document;
    let mut world = world_matrices(doc);
    if pose == Pose::AtEase {
        arms_down(doc, &mut world);
    }
    let materials: Vec<Material> = doc.materials().map(|m| material(&m)).collect();

    let mut srgb = vec![false; doc.images().len()];
    for m in &materials {
        if let Some(t) = m.base {
            srgb[doc.textures().nth(t).map_or(0, |t| t.source().index())] = true;
        }
    }
    let texture_image = doc.textures().map(|t| t.source().index()).collect();
    let mut images = Vec::new();
    for im in doc.images() {
        let gltf::image::Source::View { view, .. } = im.source() else {
            return Err(LoadError::Missing(
                "embedded image (external URIs unsupported)",
            ));
        };
        let start = view.offset();
        let data = &blob[start..start + view.length()];
        let img = image::load_from_memory(data)
            .map_err(LoadError::Image)?
            .to_rgba8();
        images.push(Image {
            width: img.width(),
            height: img.height(),
            rgba: img.into_raw(),
        });
    }

    let mut roles = vec![Role::Pbr; materials.len()];
    let mut meshes = Vec::new();
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for node in doc.nodes() {
        let Some(mesh) = node.mesh() else { continue };
        let skin_mats: Option<Vec<Mat4>> = node.skin().map(|skin| {
            let r = skin.reader(|_| Some(blob));
            let inv: Vec<Mat4> = r
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_default();
            skin.joints()
                .enumerate()
                .map(|(i, j)| world[j.index()] * inv.get(i).copied().unwrap_or(Mat4::IDENTITY))
                .collect()
        });
        for prim in mesh.primitives() {
            let r = prim.reader(|_| Some(blob));
            let Some(pos) = r.read_positions() else {
                continue;
            };
            let pos: Vec<Vec3> = pos.map(Vec3::from).collect();
            let n = pos.len();
            let nrm: Vec<Vec3> = r
                .read_normals()
                .map_or(vec![Vec3::Y; n], |it| it.map(Vec3::from).collect());
            let uvs: Vec<Vec2> = r.read_tex_coords(0).map_or(vec![Vec2::ZERO; n], |it| {
                it.into_f32().map(Vec2::from).collect()
            });
            let tan: Option<Vec<Vec4>> = r.read_tangents().map(|it| it.map(Vec4::from).collect());
            let indices: Vec<u32> = r
                .read_indices()
                .map_or((0..n as u32).collect(), |it| it.into_u32().collect());
            let per_vertex: Vec<Mat4> = match (&skin_mats, r.read_joints(0), r.read_weights(0)) {
                (Some(js), Some(j), Some(w)) => j
                    .into_u16()
                    .zip(w.into_f32())
                    .map(|(j, w)| {
                        let mut m = Mat4::ZERO;
                        for k in 0..4 {
                            if w[k] > 0.0 {
                                m += js[j[k] as usize] * w[k];
                            }
                        }
                        m
                    })
                    .collect(),
                _ => vec![world[node.index()]; n],
            };
            let mut out = Mesh {
                name: mesh.name().unwrap_or("").to_string(),
                material: prim.material().index().unwrap_or(0),
                positions: Vec::with_capacity(n),
                normals: Vec::with_capacity(n),
                uvs,
                tangents: Vec::with_capacity(n),
                indices,
            };
            for i in 0..n {
                let m = per_vertex[i];
                let p = m.transform_point3(pos[i]);
                lo = lo.min(p);
                hi = hi.max(p);
                out.positions.push(p);
                let nm = Mat3::from_mat4(m).inverse().transpose();
                out.normals.push((nm * nrm[i]).normalize_or(Vec3::Y));
                out.tangents.push(match &tan {
                    Some(t) => {
                        let d = (Mat3::from_mat4(m) * t[i].truncate()).normalize_or_zero();
                        d.extend(t[i].w)
                    }
                    None => Vec4::ZERO,
                });
            }
            let mi = out.material;
            if mi < roles.len() {
                roles[mi] = Role::guess(&materials[mi].name, &materials[mi], tan.is_some());
            }
            meshes.push(out);
        }
    }
    Ok(Model {
        meshes,
        materials,
        roles,
        images,
        texture_image,
        srgb,
        bounds: (lo, hi),
    })
}
