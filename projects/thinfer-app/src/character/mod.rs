//! 3D characters: a GLB (glTF 2.0) on NVIDIA's SOMA 77-joint skeleton, built
//! in parts. `body` (Anny) makes the person from a description and explicit
//! controls; `outfit` layers clothing; `motion` (Kimodo) adds animation
//! clips. Each part may take a previous character GLB and returns the whole
//! character again: the GLB is the document (its `asset.extras` carry the
//! controls, outfit and source clips), so a server keeps no state between
//! parts and any part re-fits everything to the current body.
//!
//! Prompts are job data: never logged.

pub mod asset;
pub mod describe;
#[cfg(feature = "vault")]
pub mod library;
pub mod likeness;
pub mod look;
pub mod motion;
pub mod outfit;
pub mod shapes;
pub mod stock;
pub mod strand_hair;
pub mod views;

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thinfer_client::wire::{BodyReading, GarmentReading};
use thinfer_core::backend::WgpuBackend;
use thinfer_core::manifest::{FileRef, ModelManifest};
use thinfer_core::policy::ResidencyBudget;
use thinfer_models::anny::geom::{V3, add, quat, quat_mat};
use thinfer_models::anny::model::{Body, Shape, coefficients, rest};
use thinfer_models::anny::{AnnyData, PHENOTYPES, build, manifest as anny_manifest};
use thinfer_models::character::definition;
use thinfer_models::character::face::dense;
use thinfer_models::character::garment::Garment;
use thinfer_models::character::gltf::Material;
use thinfer_models::character::hair::Style as HairStyle;
use thinfer_models::character::{Layer, Look as Slot, Rest, export_glb};
use thinfer_models::kimodo::manifest::{MANIFEST_Q4, MANIFEST_Q8};
use thinfer_models::kimodo::motion::Motion;

use crate::config::random_seed;
use crate::download::resolve_role;
use crate::model::{CharacterModelId, CharacterPart};
use crate::progress::{ProgressSink, Stage};
use crate::request::{ImageBytes, JobSummary, Secret};
use crate::wire::{CharacterExport, Waypoint};
use look::Look;
use outfit::Worn;

/// Hair strand coherence (photo structure tensor) below which hair curls,
/// fully at [`CURL_SPAN`] below (measured: straight 0.63..0.68, ringlets
/// 0.54).
const CURL_COHERENCE: f64 = 0.62;
/// The same for short hair, whose short strands read less coherent even
/// straight (measured: straight 0.58..0.68, curls 0.44, coils 0.33).
const CURL_COHERENCE_SHORT: f64 = 0.56;
const CURL_SPAN: f64 = 0.1;
/// Curl from which short hair's length follows its measured height.
const CURLS_STAND: f64 = 0.5;
/// Short curls' length over the height they stand above the crown.
const CURL_HEIGHT_LENGTH: f64 = 1.5;
/// The shortest curls (m): a close crop still has texture.
const CURL_MIN_LENGTH: f64 = 0.012;
/// Long hair's length (m) from photos is kept within these.
const LONG_HAIR: (f64, f64) = (0.15, 0.6);
/// Skin's subsurface hint: how much light diffuses through, its tint, and
/// the flesh's typical thickness and attenuation color.
const SKIN_SCATTER: thinfer_models::character::gltf::Scatter =
    thinfer_models::character::gltf::Scatter {
        factor: 0.3,
        color: [1.0, 0.38, 0.22],
        thickness: 0.006,
        attenuation: [0.92, 0.45, 0.32],
    };
const NO_DEVICE: &str = "this character part needs the GPU";
/// Skin within `SCALP_NEAR` of worn hair (its scalp-hugging base, not the
/// locks standing off it) takes the hair's color, fading out by `SCALP_FAR`
/// (m).
const SCALP_NEAR: f64 = 0.002;
const SCALP_FAR: f64 = 0.006;
/// Neighbour-averaging passes over the scalp coverage (a soft hairline about
/// a centimetre wide instead of the hair mesh's triangle steps).
const SCALP_SMOOTH: usize = 4;

/// Hair coverage (0..1) per body vertex from `under` (position, normal),
/// smoothed over the skin.
fn scalp_coverage(
    data: &AnnyData,
    body: &thinfer_models::anny::model::Body,
    under: impl Fn(V3, V3) -> f64,
) -> Vec<f64> {
    let normals = thinfer_models::character::vertex_normals(&body.vertices, &data.tris);
    let mut v: Vec<f64> = body
        .vertices
        .iter()
        .zip(&normals)
        .map(|(&p, &n)| {
            let l = thinfer_models::anny::geom::dot(n, n).sqrt().max(1e-12);
            under(p, n.map(|x| x / l))
        })
        .collect();
    let mut nbr: Vec<Vec<u32>> = vec![Vec::new(); v.len()];
    for (t, g) in data.tris.iter().zip(&data.tri_group) {
        if *g != 0 {
            continue;
        }
        for k in 0..3 {
            nbr[t[k] as usize].push(t[(k + 1) % 3]);
            nbr[t[(k + 1) % 3] as usize].push(t[k]);
        }
    }
    for _ in 0..SCALP_SMOOTH {
        v = (0..v.len())
            .map(|i| {
                let n = &nbr[i];
                if n.is_empty() {
                    return v[i];
                }
                0.5 * v[i] + 0.5 * n.iter().map(|&j| v[j as usize]).sum::<f64>() / n.len() as f64
            })
            .collect();
    }
    v
}
/// Skin this close under clothing (m) is hidden.
const COVER_GAP: f64 = 0.04;
/// Extras key of the character document inside the GLB.
const DOC_KEY: &str = "thinferCharacter";
const DOC_VERSION: u32 = 1;
/// Age of a person described without one.
const DEFAULT_YEARS: f64 = 30.0;

/// Generate (or extend) a character.
#[derive(Clone)]
pub struct CharacterRequest {
    pub model: CharacterModelId,
    /// Body / outfit / motion description. Never logged.
    pub prompt: String,
    /// A previous character GLB this job builds on.
    pub base: Option<Vec<u8>>,
    /// Reference photos (body: the person).
    pub refs: Vec<ImageBytes>,
    /// Face views to generate from the first photo (see [`views`]).
    pub face_views: u32,
    /// Face views made beforehand (reviewed by the user), used instead of
    /// generating `face_views`.
    pub views: Vec<ImageBytes>,
    /// Body: the description as already read (and edited by the user).
    pub reading: Option<BodyReading>,
    /// Outfit: the clothing as already read.
    pub garments: Option<Vec<GarmentReading>>,
    /// Only read the description (the result is the reading, as JSON).
    pub describe_only: bool,
    /// The text model that reads descriptions.
    pub describe_model: crate::model::TextModelId,
    /// The face's 3D shape from MICA (else from the landmarks alone).
    pub face_shape: bool,
    /// The head from the sides, drawn from the first photo by the
    /// multi-view head model, taken as more photos (the hair's volume and
    /// outline, the profile).
    pub head_views: bool,
    /// The face refined per vertex against the photos' dense
    /// correspondences, past what the shape model reaches (opt-in while it
    /// is measured).
    pub face_refine: bool,
    /// A groom file ([`thinfer_models::character::groom::Groom`]) for the
    /// hair in place of the procedural strands.
    pub hair_strands: Option<Vec<u8>>,
    /// Body part with photos: the model the hair's strands come from.
    pub hair_model: strand_hair::HairModel,
    /// Without photos, paint a portrait from the description and build the
    /// face from it (see [`views`]).
    pub portrait: bool,
    /// Explicit body controls (`gender`, `age`, ...; local changes by name),
    /// applied over what the description says.
    pub controls: Vec<(String, f64)>,
    /// Outfit: replace the current clothing instead of adding to it.
    pub replace: bool,
    /// Motion clip settings. Seconds per sentence: one value for every
    /// sentence, or one each.
    pub seconds: Vec<f32>,
    /// Motion: ground points the hips pass over.
    pub waypoints: Vec<Waypoint>,
    pub steps: u32,
    pub guidance: f32,
    /// Motion clip name (default `motion N`); with `export`, the clip to
    /// export (default the last).
    pub clip_name: Option<String>,
    /// Write this file from `base` instead of making a part.
    pub export: Option<CharacterExport>,
    /// Asset part: vault assets to add.
    pub assets: Vec<AssetRef>,
    /// Asset part: assets to take off (name or vault id).
    pub remove_assets: Vec<String>,
    /// Required whenever the character uses vault assets (every bake re-fits
    /// them from the vault).
    pub vault_password: Option<Secret>,
    pub vault_dir: std::path::PathBuf,
    pub seed: Option<u64>,
    pub budget: ResidencyBudget,
    pub output: std::path::PathBuf,
}

impl std::fmt::Debug for CharacterRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CharacterRequest")
            .field("model", &self.model)
            .field("base", &self.base.as_ref().map(Vec::len))
            .field("refs", &self.refs.len())
            .field("face_views", &self.face_views)
            .field("views", &self.views.len())
            .field("reading", &self.reading.is_some())
            .field("garments", &self.garments.as_ref().map(Vec::len))
            .field("describe_only", &self.describe_only)
            .field("describe_model", &self.describe_model)
            .field("face_shape", &self.face_shape)
            .field("head_views", &self.head_views)
            .field("face_refine", &self.face_refine)
            .field("hair_strands", &self.hair_strands.as_ref().map(Vec::len))
            .field("hair_model", &self.hair_model)
            .field("controls", &self.controls.len())
            .field("seconds", &self.seconds)
            .field("steps", &self.steps)
            .field("export", &self.export)
            .field("waypoints", &self.waypoints.len())
            .field("assets", &self.assets.len())
            .field("remove_assets", &self.remove_assets.len())
            .finish_non_exhaustive()
    }
}

/// The Kimodo manifest of a motion model.
fn kimodo(m: CharacterModelId) -> Option<&'static ModelManifest> {
    match m {
        CharacterModelId::KimodoQ8 => Some(&MANIFEST_Q8),
        CharacterModelId::KimodoQ4 => Some(&MANIFEST_Q4),
        _ => None,
    }
}

impl CharacterRequest {
    pub fn files_of(model: CharacterModelId) -> Vec<FileRef> {
        let mut files = vec![anny_manifest::WHEEL];
        if let Some(m) = kimodo(model) {
            files.extend(m.iter().map(|(_, f)| *f));
        }
        files
    }

    pub fn required_files(&self) -> Vec<FileRef> {
        if self.export.is_some() {
            return Vec::new();
        }
        let mut files = Self::files_of(self.model);
        let likeness = !self.refs.is_empty() || self.portrait_request().is_some();
        if self.model.part() == CharacterPart::Body && likeness {
            files.extend([
                crate::model::SCRFD,
                crate::model::FAN68,
                crate::model::FACE_PARSER,
            ]);
            if self.face_shape {
                files.extend([crate::model::MICA, crate::model::PIXEL3DMM_UV]);
            }
            if self.head_views && !self.refs.is_empty() {
                files.extend(crate::model::HEAD_VIEWS);
            }
            if !self.refs.is_empty() {
                match self.hair_model {
                    strand_hair::HairModel::Procedural => {}
                    strand_hair::HairModel::SafeHair => {
                        files.extend(crate::model::SAFE_HAIR);
                        files.extend(crate::model::HAIR_TEMPLATE);
                    }
                    strand_hair::HairModel::DiffLocks => {
                        files.extend(crate::model::DIFFLOCKS);
                        files.extend(crate::model::HAIR_TEMPLATE);
                    }
                }
            }
        }
        if self.has_clips() {
            files.extend(anny_manifest::correctives::MANIFEST.iter().map(|(_, f)| *f));
        }
        if let Some(p) = self.portrait_request() {
            files.extend(p.required_files());
        }
        if let Some(v) = self.view_requests().first() {
            files.extend(v.required_files());
        }
        if self.model.part() == CharacterPart::Body {
            files.extend(stock::files());
        } else if let Some(d) = self.base.as_deref().and_then(|b| Doc::from_glb(b).ok()) {
            files.extend(stock::files_of(&d.stock));
        }
        files
    }

    /// Whether the job runs a model on the GPU: photo likeness or motion.
    /// Building, dressing, re-baking and exporting are host-only.
    pub fn needs_device(&self) -> bool {
        self.export.is_none()
            && match self.model.part() {
                // The text model reads a description not given as a reading.
                CharacterPart::Body => {
                    !self.refs.is_empty()
                        || self.portrait_request().is_some()
                        || (self.reading.is_none() && !self.prompt.trim().is_empty())
                }
                CharacterPart::Outfit => self.garments.is_none(),
                CharacterPart::Motion => true,
                CharacterPart::Asset => false,
            }
    }

    /// Whether the result carries motion clips (so pose correctives).
    fn has_clips(&self) -> bool {
        self.model.part() == CharacterPart::Motion
            || self
                .base
                .as_deref()
                .and_then(|b| Doc::from_glb(b).ok())
                .is_some_and(|d| !d.clips.is_empty())
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.export.is_some() {
            return match &self.base {
                Some(_) => Ok(()),
                None => Err("export needs the character (GLB) to export from".into()),
            };
        }
        let part = self.model.part();
        if part == CharacterPart::Asset {
            if self.assets.is_empty() && self.remove_assets.is_empty() {
                return Err("name the vault assets to add or remove".into());
            }
            if !self.assets.is_empty() && self.vault_password.is_none() {
                return Err("a vault password is required to use vault assets".into());
            }
        } else if part != CharacterPart::Body && self.prompt.trim().is_empty() {
            return Err(format!("describe the {part}"));
        }
        if part == CharacterPart::Motion {
            let n = thinfer_models::kimodo::text::sentences(&self.prompt).len();
            if n == 0 {
                return Err("describe the motion".into());
            }
            let seconds = motion::segment_seconds(&self.seconds, n)?;
            motion::check_waypoints(&self.waypoints, &seconds)?;
            if !(1..=1000).contains(&self.steps) {
                return Err("steps must be 1..=1000".into());
            }
            if !(self.guidance.is_finite() && self.guidance >= 0.0) {
                return Err("guidance must be >= 0".into());
            }
        }
        for (k, v) in &self.controls {
            if !v.is_finite() {
                return Err(format!("control {k} must be a number"));
            }
            if PHENOTYPES.contains(&k.as_str()) && !(0.0..=1.0).contains(v) {
                return Err(format!("{k} must be 0..=1"));
            }
        }
        Ok(())
    }
}

/// A motion clip as Kimodo made it (before fitting to a body): base64 f32
/// hips path `[frames, 3]` and local rotations as xyzw quaternions
/// `[frames, 77, 4]`, plus contacts `[frames, 4]` (0/1 bytes).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Clip {
    pub name: String,
    pub fps: f32,
    pub frames: usize,
    pub root: String,
    pub rotations: String,
    pub contacts: String,
}

/// A vault asset to add: the entry id and, in a pack, which asset.
#[derive(Clone, Debug)]
pub struct AssetRef {
    pub id: String,
    pub item: Option<String>,
}

/// An asset the character wears: a vault entry and the asset in it. The
/// bytes stay in the vault; every bake opens and re-fits them.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DocAsset {
    pub id: String,
    /// The asset's file in the entry's zip.
    pub item: String,
    pub name: String,
    pub kind: asset::Kind,
    /// MakeHuman's asset type (its top folder: `hair`, `eyebrows`,
    /// `eyelashes`, `clothes`, ...), when the zip keeps that layout.
    #[serde(default)]
    pub category: String,
}

/// Everything that defines a character besides the shared assets.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Doc {
    pub version: u32,
    /// Anny phenotype controls (`[0, 1]`).
    pub phenotypes: BTreeMap<String, f64>,
    /// Anny local changes (`-1..1`).
    #[serde(default)]
    pub local_changes: BTreeMap<String, f64>,
    pub look: Look,
    #[serde(default)]
    pub hair: Option<HairStyle>,
    #[serde(default)]
    pub outfit: Vec<Worn>,
    #[serde(default)]
    pub clips: Vec<Clip>,
    /// The face painted from reference photos.
    #[serde(default)]
    pub face: Option<likeness::FaceImage>,
    /// The face's 3D shape from photos: per-vertex offsets over the shaped
    /// body ([`likeness::encode_offsets`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_shape: Option<String>,
    /// Vault assets worn, in the order added.
    #[serde(default)]
    pub assets: Vec<DocAsset>,
    /// Stock assets worn (their files in MakeHuman's pack, see
    /// [`stock`]); a vault asset of the same category replaces one.
    #[serde(default)]
    pub stock: Vec<String>,
}

impl Default for Doc {
    fn default() -> Self {
        Self {
            version: DOC_VERSION,
            phenotypes: BTreeMap::new(),
            local_changes: BTreeMap::new(),
            look: Look::default(),
            hair: None,
            outfit: Vec::new(),
            clips: Vec::new(),
            face: None,
            face_shape: None,
            assets: Vec::new(),
            stock: Vec::new(),
        }
    }
}

impl Doc {
    /// The document inside a character GLB.
    pub fn from_glb(glb: &[u8]) -> Result<Self, String> {
        let bad = |w: &str| format!("not a character GLB: {w}");
        if glb.len() < 20 || &glb[0..4] != b"glTF" {
            return Err(bad("no glTF header"));
        }
        let jl = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let json: serde_json::Value =
            serde_json::from_slice(glb.get(20..20 + jl).ok_or_else(|| bad("truncated"))?)
                .map_err(|e| bad(&e.to_string()))?;
        let doc = json
            .pointer(&format!("/asset/extras/{DOC_KEY}"))
            .ok_or_else(|| bad("no character data (make one with the body part first)"))?;
        let d: Doc = serde_json::from_value(doc.clone()).map_err(|e| bad(&e.to_string()))?;
        if d.version != DOC_VERSION {
            return Err(format!(
                "character data version {} (this build reads {DOC_VERSION})",
                d.version
            ));
        }
        Ok(d)
    }

    fn shape(&self) -> Result<Shape, String> {
        let mut s = Shape::default();
        for (k, v) in &self.phenotypes {
            s.set(k, *v).map_err(|e| e.to_string())?;
        }
        s.local_changes = self
            .local_changes
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        Ok(s)
    }

    /// The shaped rest body, with its anatomical definition and the
    /// photos' face shape.
    fn body(&self, data: &AnnyData) -> Result<Body, String> {
        let shape = self.shape()?;
        let mut body = rest(
            data,
            &coefficients(data, &shape).map_err(|e| e.to_string())?,
        );
        for (v, d) in definition::offsets(data, &shape, DEFINITION)? {
            let p = &mut body.vertices[v as usize];
            *p = add(*p, d);
        }
        if let Some(s) = &self.face_shape {
            dense::apply(data, &mut body, &likeness::decode_offsets(s)?);
        }
        Ok(body)
    }

    /// Apply explicit controls: phenotypes by name, anything else a local change.
    fn apply_controls(&mut self, controls: &[(String, f64)]) {
        for (k, v) in controls {
            if PHENOTYPES.contains(&k.as_str()) {
                self.phenotypes.insert(k.clone(), *v);
            } else {
                self.local_changes.insert(k.clone(), *v);
            }
        }
    }
}

mod b64 {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    pub fn encode(b: &[u8]) -> String {
        let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
        for c in b.chunks(3) {
            let n = (c[0] as u32) << 16
                | (*c.get(1).unwrap_or(&0) as u32) << 8
                | *c.get(2).unwrap_or(&0) as u32;
            for k in 0..4 {
                if k <= c.len() {
                    s.push(T[(n >> (18 - 6 * k) & 63) as usize] as char);
                } else {
                    s.push('=');
                }
            }
        }
        s
    }

    pub fn decode(s: &str) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(s.len() / 4 * 3);
        let (mut acc, mut bits) = (0u32, 0u32);
        for ch in s.bytes().filter(|&c| c != b'=') {
            let v = T.iter().position(|&t| t == ch).ok_or("bad base64")? as u32;
            acc = acc << 6 | v;
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push((acc >> bits) as u8);
            }
        }
        Ok(out)
    }
}

fn f32s_b64(v: &[f32]) -> String {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    b64::encode(&bytes)
}

fn b64_f32s(s: &str) -> Result<Vec<f32>, String> {
    let b = b64::decode(s)?;
    if !b.len().is_multiple_of(4) {
        return Err("bad clip data".into());
    }
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

impl Clip {
    fn of(name: String, m: &Motion) -> Self {
        let root: Vec<f32> = m.root.iter().flat_map(|r| r.map(|x| x as f32)).collect();
        let rot: Vec<f32> = m
            .local
            .iter()
            .flat_map(|f| f.iter().flat_map(|r| quat(r).map(|x| x as f32)))
            .collect();
        let contacts: Vec<u8> = m.contacts.iter().flat_map(|c| c.map(u8::from)).collect();
        Self {
            name,
            fps: m.fps,
            frames: m.frames(),
            root: f32s_b64(&root),
            rotations: f32s_b64(&rot),
            contacts: b64::encode(&contacts),
        }
    }

    fn motion(&self) -> Result<Motion, String> {
        let root = b64_f32s(&self.root)?;
        let rot = b64_f32s(&self.rotations)?;
        let contacts = b64::decode(&self.contacts)?;
        let n = self.frames;
        if root.len() != n * 3 || rot.len() != n * 77 * 4 || contacts.len() != n * 4 {
            return Err(format!("clip {}: inconsistent data", self.name));
        }
        let qm = |i: usize| quat_mat(std::array::from_fn(|k| rot[i * 4 + k] as f64));
        Ok(Motion {
            fps: self.fps,
            local: (0..n)
                .map(|t| std::array::from_fn(|j| qm(t * 77 + j)))
                .collect(),
            root: (0..n)
                .map(|t| [0, 1, 2].map(|k| root[t * 3 + k] as f64))
                .collect(),
            contacts: (0..n)
                .map(|t| [0, 1, 2, 3].map(|k| contacts[t * 4 + k] != 0))
                .collect(),
        })
    }
}

/// The hair a description implies (a style word, else a default by sex).
fn hair_for(style: Option<&str>, female: bool) -> Option<HairStyle> {
    match style {
        Some("bald") => None,
        Some(s) => Some(HairStyle::named(s)),
        None if female => Some(HairStyle::named("long")),
        None => Some(HairStyle::named("short")),
    }
}

/// Run a character job. `backend` is needed only by the parts that run
/// models (photo likeness, motion); see [`CharacterRequest::needs_device`].
pub async fn run(
    backend: Option<&Arc<WgpuBackend>>,
    req: &CharacterRequest,
    sink: &dyn ProgressSink,
) -> Result<JobSummary, String> {
    req.validate()?;
    let mut doc = match &req.base {
        Some(glb) => Doc::from_glb(glb)?,
        None => Doc::default(),
    };
    if let Some(format) = req.export {
        let clip = match &req.clip_name {
            Some(n) => doc.clips.iter().find(|c| &c.name == n),
            None => doc.clips.last(),
        }
        .ok_or("the character has no such motion clip")?;
        let bytes = match format {
            CharacterExport::Bvh => thinfer_models::kimodo::bvh::to_bvh(&clip.motion()?),
        };
        crate::progress::write_artifact(sink, &req.output, bytes.into_bytes())?;
        return Ok(JobSummary {
            output: req.output.clone(),
            ..Default::default()
        });
    }
    let seed = req.seed.unwrap_or_else(random_seed);
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        model = %req.model, base = req.base.is_some(), refs = req.refs.len(),
        controls = req.controls.len(), seed, "generate start",
    );
    sink.stage(Stage::Loading);
    let wheel_path = resolve_role(&anny_manifest::MANIFEST, anny_manifest::role::WHEEL)?;
    let wheel = tokio::fs::read(&wheel_path)
        .await
        .map_err(|e| format!("{}: {e}", wheel_path.display()))?;
    let data = build::build(&wheel).map_err(|e| e.to_string())?;
    if req.describe_only {
        // Only the reading, as JSON, for the user to see and edit.
        let json = match req.model.part() {
            CharacterPart::Body => {
                serde_json::to_vec(&body_reading(backend, req, &data, seed, sink).await?)
            }
            CharacterPart::Outfit => {
                let backend = backend.ok_or(NO_DEVICE)?;
                let g = describe::outfit(
                    backend,
                    req.describe_model,
                    &req.prompt,
                    seed,
                    req.budget,
                    sink,
                )
                .await?;
                serde_json::to_vec(&serde_json::json!({ "garments": g }))
            }
            p => return Err(format!("the {p} part has no description to read")),
        }
        .map_err(|e| e.to_string())?;
        crate::progress::write_artifact(sink, &req.output, json)?;
        return Ok(JobSummary {
            output: req.output.clone(),
            ..Default::default()
        });
    }
    match req.model.part() {
        CharacterPart::Body => {
            // The description, read by the text model (or as given, after the
            // user saw and edited it): never matched word by word.
            let r = body_reading(backend, req, &data, seed, sink).await?;
            let unit = [
                ("gender", r.gender),
                ("muscle", r.muscle),
                ("weight", r.weight),
                ("proportions", r.proportions),
                ("cupsize", r.cupsize),
                ("firmness", r.firmness),
                ("african", r.african),
                ("asian", r.asian),
                ("caucasian", r.caucasian),
            ];
            for (k, v) in unit {
                if let Some(v) = v {
                    doc.phenotypes.insert(k.into(), v as f64);
                }
            }
            if let Some(y) = r.age_years {
                doc.phenotypes
                    .insert("age".into(), describe::age_from_years(y as f64));
            }
            // Body parts the description shapes (explicit controls, applied
            // next, override them).
            for c in &r.body_shape {
                doc.local_changes.insert(c.name.clone(), c.amount as f64);
            }
            doc.apply_controls(&req.controls);
            if !doc.phenotypes.contains_key("age") {
                // Anny's default age (0.5) is about 13: a person is an adult unless told.
                doc.phenotypes
                    .insert("age".into(), describe::age_from_years(DEFAULT_YEARS));
            }
            let mut long_hair = None;
            let mut coherence = None;
            let mut hairline = None;
            let mut hairline_curve = Vec::new();
            let mut volume = None;
            let mut drop = None;
            let mut side = None;
            let mut envelope = None;
            let mut ears_shown = None;
            let mut photo_hair = false;
            let mut front = None;
            let mut sweep = None;
            let mut fringe = None;
            if !req.refs.is_empty() {
                let t0 = std::time::Instant::now();
                let backend = backend.ok_or(NO_DEVICE)?;
                // A description saying clean-shaven wins over the photos'
                // dark lower face (shadow, darker skin around the mouth).
                let facial_hair = r.facial_hair != Some(false);
                let l = likeness::fit_photos(
                    backend,
                    &data,
                    &doc,
                    &req.refs,
                    req.face_shape,
                    req.head_views.then_some(seed),
                    facial_hair,
                    req.face_refine,
                    sink,
                )
                .await?;
                doc.local_changes
                    .retain(|k, _| !likeness::is_face_change(k));
                doc.local_changes.extend(l.identity);
                // Explicit controls still win over the fit.
                doc.apply_controls(&req.controls);
                doc.face = l.face;
                doc.face_shape = l.shape;
                front = l.front;
                doc.look.skin = l.colors.skin;
                if let Some(c) = l.colors.iris {
                    doc.look.iris = c;
                }
                if let Some(c) = l.colors.hair {
                    doc.look.hair = c;
                    photo_hair = true;
                }
                doc.look.hair_palette = l.colors.hair_palette;
                doc.look.brow_color = l.colors.brows;
                doc.look.lash_color = l.colors.lashes;
                long_hair = l.colors.long_hair;
                coherence = l.colors.hair_coherence;
                hairline = l.hairline;
                hairline_curve = l.hairline_curve;
                fringe = l.fringe;
                volume = l.colors.hair_volume;
                drop = l.colors.hair_drop;
                side = l.colors.hair_side;
                envelope = l.colors.hair_envelope;
                ears_shown = l.colors.ears_shown;
                if ears_shown == Some(true) {
                    sink.note("the photos show both ears");
                }
                if let Some(s) = side {
                    sink.note(&format!(
                        "hair stands {:+.1} cm past the head at the eyes",
                        s * 100.0
                    ));
                }
                sweep = l.colors.hair_sweep;
                if let Some(s) = sweep {
                    sink.note(&format!("front hair sweeps {s:+.2}"));
                }
                if let Some(d) = drop {
                    sink.note(&format!(
                        "hair falls {}{:.0} cm below the crown",
                        if d.ends_seen { "" } else { "at least " },
                        d.m * 100.0
                    ));
                }
                if let Some(v) = volume {
                    sink.note(&format!("hair stands {:.1} cm over the crown", v * 100.0));
                }
                if let Some(c) = coherence {
                    sink.note(&format!("hair strand coherence {c:.2}"));
                }
                sink.note(&format!(
                    "likeness from {} photo(s) in {:.1} s",
                    req.refs.len(),
                    t0.elapsed().as_secs_f64()
                ));
            }
            let explicit = req.controls.iter().any(|(k, _)| k == "height");
            let height = r.height_cm.map(|cm| cm as f64 / 100.0);
            if !explicit && (req.base.is_none() || height.is_some()) {
                solve_height(&data, &mut doc, height, None)?;
            }
            // A described color wins over the photos.
            if let Some(c) = r.skin_color {
                doc.look.skin = c;
            }
            // A named hair color the photos already show ("blonde" over blonde
            // photos) keeps the photos' exact shade; one far from it is a change
            // (dyed hair) and wins.
            let change = |rgb: &[u8; 3]| {
                let d2: f32 = (0..3)
                    .map(|c| (rgb[c] as f32 - doc.look.hair[c] as f32).powi(2))
                    .sum();
                !photo_hair || d2.sqrt() > NAMED_HAIR_CHANGE
            };
            if let Some(rgb) = r.hair_color.filter(|c| change(c)) {
                // The photos' spread of strand colors, moved onto the described color.
                let gain: [f32; 3] =
                    std::array::from_fn(|c| rgb[c] as f32 / doc.look.hair[c].max(1) as f32);
                for p in &mut doc.look.hair_palette {
                    *p = std::array::from_fn(|c| (p[c] as f32 * gain[c]).min(255.0) as u8);
                }
                doc.look.hair = rgb;
            }
            if let Some(c) = r.eye_color {
                doc.look.iris = c;
            }
            let style = r.hair_style.as_deref();
            if style.is_some() || req.base.is_none() || long_hair.is_some() {
                let female = doc.phenotypes.get("gender").copied().unwrap_or(0.5) > 0.5;
                let seen = long_hair.map(|l| if l { "long" } else { "short" });
                doc.hair = hair_for(style.or(seen), female);
                // The hair takes the photos' curl (short curls too: without
                // it, their volume stands up as straight spikes), unless the
                // named style brings its own ("curly"): a named cut ("short")
                // says nothing of curl.
                if let (Some(c), Some(h), Some(long)) = (coherence, doc.hair.as_mut(), long_hair)
                    && h.curl == 0.0
                {
                    let from = if long {
                        CURL_COHERENCE
                    } else {
                        CURL_COHERENCE_SHORT
                    };
                    h.curl = ((from - c) / CURL_SPAN).clamp(0.0, 1.0);
                }
                // Said beats measured: "wavy" hair waves.
                if let (Some(c), Some(h)) = (r.hair_curl, doc.hair.as_mut()) {
                    h.curl = c as f64;
                }
                // Hair hanging past the chin is cut where theirs ends (every
                // strand, wherever its root), whatever the style is called;
                // loose hair only (gathered hair's fall is not its length).
                // Shorter hair's fall stops at the sideburns (curls' too:
                // their spread beside the jaw is not their length). Hair
                // running out of the photo is at least that long, its ends
                // unseen: the style's own length, no cut (the crop is not
                // where it ends).
                if let (Some(d), Some(h), Some(long)) = (drop, doc.hair.as_mut(), long_hair)
                    && long
                    && !h.ponytail
                    && !h.bun
                {
                    if d.ends_seen {
                        h.length = d.m.clamp(LONG_HAIR.0, LONG_HAIR.1);
                        h.hem = Some(h.length);
                    } else {
                        h.length = h.length.max(d.m).clamp(LONG_HAIR.0, LONG_HAIR.1);
                        h.hem = None;
                    }
                }
                // Loose hanging hair stands as far off the head as theirs.
                if let (Some(s), Some(h), Some(true)) = (side, doc.hair.as_mut(), long_hair)
                    && !h.ponytail
                    && !h.bun
                {
                    h.side = Some(s);
                }
                // Ears the photos show stay out of loose long hair.
                if let (Some(true), Some(h), Some(true)) =
                    (ears_shown, doc.hair.as_mut(), long_hair)
                    && !h.ponytail
                    && !h.bun
                {
                    h.behind_ears = true;
                }
            }
            // The photos' silhouettes bound the hair (any style: it is where
            // their hair is).
            if let (Some(e), Some(h)) = (envelope.take(), doc.hair.as_mut()) {
                h.envelope = Some(e);
            }
            // The hair starts where the photos' forehead ends: a fringe the
            // photos show is that hairline, none is invented over it.
            if let (Some(f), Some(h)) = (hairline, doc.hair.as_mut()) {
                h.hairline = Some(f);
                h.hairline_curve = std::mem::take(&mut hairline_curve);
                h.fringe = 0.0;
            }
            // A fringe the photos show hangs from the usual hairline down to
            // where theirs ends.
            if let (Some(l), Some(h)) = (fringe, doc.hair.as_mut()) {
                h.hairline = None;
                h.fringe = l;
            }
            // And stands as high as theirs; short curls stand about as high
            // as they are long (they do not lie down), so their height is
            // their length: a close-cropped coil is not a 6 cm mop.
            if let (Some(v), Some(h)) = (volume, doc.hair.as_mut()) {
                h.volume = Some(v);
                if long_hair == Some(false) && h.curl >= CURLS_STAND {
                    h.length = (v * CURL_HEIGHT_LENGTH).max(CURL_MIN_LENGTH).min(h.length);
                }
            }
            // And is combed their way. The measured lean is a line's, not a
            // direction: a fringe or long hair falls the way it leans, while
            // short hair rising from a visible hairline leans against the way
            // it goes (rising up-right reads as falling down-left).
            if let Some(h) = doc.hair.as_mut() {
                h.sweep = if fringe.is_some() || long_hair != Some(false) {
                    sweep
                } else {
                    sweep.map(|s| -s)
                };
            }
            // A groom replaces the procedural strands (the style keeps what
            // the photos measured, for the shells and the color).
            if let Some(bytes) = req.hair_strands.as_deref() {
                let groom = thinfer_models::character::groom::Groom::from_safetensors(bytes)?;
                let female = doc.phenotypes.get("gender").copied().unwrap_or(0.5) > 0.5;
                doc.hair
                    .get_or_insert_with(|| hair_for(None, female).expect("a default style"))
                    .groom = Some(Arc::new(groom));
            }
            // A strand model draws the photo's hair: none for a bald head (the
            // style says so), and its groom only where it fits the photo's
            // hair (else the style's own hair stands).
            if let (model, Some(f)) = (req.hair_model, front.as_ref())
                && model != strand_hair::HairModel::Procedural
                && doc.hair.is_some()
            {
                let backend = backend.ok_or(NO_DEVICE)?;
                let groom = match model {
                    strand_hair::HairModel::DiffLocks => {
                        strand_hair::diff_locks(backend, &data, &doc, f, seed, sink).await?
                    }
                    _ => strand_hair::safe_hair(backend, &data, &doc, f, seed).await?,
                };
                if let (Some(groom), Some(h)) = (groom, doc.hair.as_mut()) {
                    h.groom = Some(Arc::new(groom));
                }
            }
            let female = doc.phenotypes.get("gender").copied().unwrap_or(0.5) > 0.5;
            doc.stock = [
                Some(stock::skin(&doc.phenotypes, doc.look.skin)),
                // A photo face brings its own brows.
                doc.face.is_none().then(|| stock::brows(female)),
                Some(stock::lashes(female)),
            ]
            .into_iter()
            .flatten()
            .collect();
        }
        CharacterPart::Outfit => {
            let garments = match &req.garments {
                Some(g) => g.clone(),
                None => {
                    let backend = backend.ok_or(NO_DEVICE)?;
                    describe::outfit(
                        backend,
                        req.describe_model,
                        &req.prompt,
                        seed,
                        req.budget,
                        sink,
                    )
                    .await?
                }
            };
            let worn = garments
                .iter()
                .map(describe::worn)
                .collect::<Result<Vec<_>, _>>()?;
            if worn.is_empty() {
                return Err("the description named no clothing".into());
            }
            if req.replace {
                doc.outfit.clear();
            }
            for w in worn {
                // A new piece replaces the old one of the same kind.
                doc.outfit.retain(|o| {
                    std::mem::discriminant(&o.garment.cut) != std::mem::discriminant(&w.garment.cut)
                });
                doc.outfit.push(w);
            }
        }
        CharacterPart::Asset => {
            doc.assets
                .retain(|a| !req.remove_assets.iter().any(|r| *r == a.name || *r == a.id));
        }
        CharacterPart::Motion => {
            let m = kimodo(req.model).expect("motion model");
            let params = motion::MotionParams {
                seconds: req.seconds.clone(),
                steps: req.steps,
                guidance: [req.guidance, req.guidance],
                seed,
                waypoints: req.waypoints.clone(),
            };
            let t0 = std::time::Instant::now();
            let backend = backend.ok_or(NO_DEVICE)?;
            let clip = motion::generate(backend, m, &req.prompt, &params, req.budget, sink).await?;
            sink.note(&format!(
                "{:.1} s of motion in {:.1} s ({} steps)",
                clip.frames() as f32 / clip.fps,
                t0.elapsed().as_secs_f64(),
                req.steps
            ));
            let name = req
                .clip_name
                .clone()
                .unwrap_or_else(|| format!("motion {}", doc.clips.len() + 1));
            doc.clips.retain(|c| c.name != name);
            doc.clips.push(Clip::of(name, &clip));
        }
    }
    let opened = open_assets(req, &mut doc)?;
    let correctives = if doc.clips.is_empty() {
        None
    } else {
        Some(load_correctives(&data).await?)
    };
    sink.stage(Stage::Bake);
    let t0 = std::time::Instant::now();
    let glb = bake(&data, &wheel, &doc, &opened, correctives.as_ref())?;
    sink.note(&format!(
        "character baked in {:.1} s ({} KB, {} clip(s), {} garment(s))",
        t0.elapsed().as_secs_f64(),
        glb.len() / 1024,
        doc.clips.len(),
        doc.outfit.len()
    ));
    crate::progress::write_artifact(sink, &req.output, glb)?;
    Ok(JobSummary {
        output: req.output.clone(),
        seed: Some(seed),
        ..Default::default()
    })
}

/// Vault entries by id, decrypted for this job only (wiped on drop).
pub type Opened = std::collections::HashMap<String, zeroize::Zeroizing<Vec<u8>>>;

/// Decrypt every vault entry the character uses, adding the request's new
/// assets to `doc` (each checked against its entry) on the way.
#[cfg(feature = "vault")]
fn open_assets(req: &CharacterRequest, doc: &mut Doc) -> Result<Opened, String> {
    let mut opened = Opened::new();
    if doc.assets.is_empty() && req.assets.is_empty() {
        return Ok(opened);
    }
    let password = req
        .vault_password
        .as_ref()
        .ok_or("this character wears vault assets: a vault password is required")?;
    let vault = crate::vault::Vault::new(&req.vault_dir);
    let model = CharacterModelId::MhAsset.to_string();
    let open = |id: &str, opened: &mut Opened| -> Result<(), String> {
        if !opened.contains_key(id) {
            let bytes = vault
                .open(password.expose(), &model, id)
                .map_err(|e| format!("vault asset {id}: {e}"))?;
            opened.insert(id.to_string(), zeroize::Zeroizing::new(bytes));
        }
        Ok(())
    };
    for a in &doc.assets {
        open(&a.id, &mut opened)?;
    }
    for r in &req.assets {
        open(&r.id, &mut opened)?;
        let item = asset::find(&opened[&r.id], r.item.as_deref())?;
        let category = item
            .path
            .split('/')
            .next()
            .filter(|_| item.path.contains('/'))
            .unwrap_or("")
            .to_ascii_lowercase();
        let worn = DocAsset {
            id: r.id.clone(),
            item: item.path.clone(),
            name: item.name().to_string(),
            kind: item.kind,
            category,
        };
        // One skin at a time; a mesh again replaces itself.
        doc.assets.retain(|a| {
            let same = a.id == worn.id && a.item == worn.item;
            let other_skin = worn.kind == asset::Kind::Skin && a.kind == asset::Kind::Skin;
            !(same || other_skin)
        });
        doc.assets.push(worn);
    }
    Ok(opened)
}

#[cfg(not(feature = "vault"))]
fn open_assets(req: &CharacterRequest, doc: &mut Doc) -> Result<Opened, String> {
    if doc.assets.is_empty() && req.assets.is_empty() {
        Ok(Opened::new())
    } else {
        Err("this build has no vault support".into())
    }
}

/// SOMA's pose correctives, mapped onto Anny.
async fn load_correctives(
    data: &AnnyData,
) -> Result<thinfer_models::character::correctives::Correctives, String> {
    use anny_manifest::correctives::{MANIFEST, role};
    let read = |r: &str| -> Result<Vec<u8>, String> {
        let p = resolve_role(&MANIFEST, r)?;
        std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
    };
    let text = |r: &str| -> Result<String, String> {
        String::from_utf8(read(r)?).map_err(|e| format!("{r}: {e}"))
    };
    thinfer_models::character::correctives::Correctives::load(
        data,
        &read(role::NET)?,
        &text(role::WRAP)?,
        &text(role::BASE)?,
    )
}

/// Standing height (m) of the shaped body: crown to soles.
fn stature_of(data: &AnnyData, doc: &Doc) -> Result<f64, String> {
    let body = doc.body(data)?;
    let skin = thinfer_models::character::skin_vertices(data);
    let z = skin.iter().map(|&v| body.vertices[v as usize][2]);
    let (lo, hi) = z.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
        (a.min(x), b.max(x))
    });
    Ok(hi - lo)
}

/// The body description's reading: as given (edited by the user), else the
/// text model's (none for an empty description).
async fn body_reading(
    backend: Option<&Arc<WgpuBackend>>,
    req: &CharacterRequest,
    data: &AnnyData,
    seed: u64,
    sink: &dyn ProgressSink,
) -> Result<BodyReading, String> {
    if let Some(r) = &req.reading {
        return Ok(describe::tidy_body(r.clone(), &data.local_change_labels));
    }
    if req.prompt.trim().is_empty() {
        return Ok(BodyReading::default());
    }
    let backend = backend.ok_or(NO_DEVICE)?;
    describe::body(
        backend,
        req.describe_model,
        &req.prompt,
        &data.local_change_labels,
        seed,
        req.budget,
        sink,
    )
    .await
}

/// Set Anny's height control so the body stands `target` meters tall: an
/// explicit height, else for adults a realistic height for the sex (shifted
/// by `stature`), else (children) a relative nudge. Height is linear in the
/// control, so two evaluations solve it.
fn solve_height(
    data: &AnnyData,
    doc: &mut Doc,
    target: Option<f64>,
    stature: Option<f64>,
) -> Result<(), String> {
    let age = doc.phenotypes.get("age").copied().unwrap_or(0.5);
    let gender = doc.phenotypes.get("gender").copied().unwrap_or(0.5);
    let target = match target {
        Some(t) => t,
        None if age >= describe::age_from_years(18.0) => {
            describe::adult_height(gender, stature.unwrap_or(0.0))
        }
        None => {
            if let Some(s) = stature {
                doc.phenotypes
                    .insert("height".into(), (0.5 + 0.2 * s).clamp(0.0, 1.0));
            }
            return Ok(());
        }
    };
    let mut at = |h: f64| -> Result<f64, String> {
        doc.phenotypes.insert("height".into(), h);
        stature_of(data, doc)
    };
    let (h0, h1) = (at(0.0)?, at(1.0)?);
    let h = ((target - h0) / (h1 - h0)).clamp(0.0, 1.0);
    doc.phenotypes.insert("height".into(), h);
    Ok(())
}

/// An asset the character wears, with where its files come from.
struct Wearing<'a> {
    item: asset::Item,
    category: String,
    stock: bool,
    files: &'a dyn asset::Files,
}

/// Vault assets as zips over their opened bytes.
type Zips<'a> = std::collections::HashMap<&'a str, thinfer_core::format::zip::ZipArchive<'a>>;

/// Everything worn: the vault assets, then the stock ones no vault asset
/// replaces (one skin at most).
fn wearing<'a>(doc: &Doc, zips: &'a Zips<'a>) -> Result<Vec<Wearing<'a>>, String> {
    let mut out = Vec::new();
    for a in &doc.assets {
        let files = zips
            .get(a.id.as_str())
            .ok_or_else(|| format!("vault asset {} was not opened", a.name))?;
        out.push(Wearing {
            item: asset::Item {
                path: a.item.clone(),
                kind: a.kind,
            },
            category: a.category.clone(),
            stock: false,
            files,
        });
    }
    // Items no longer in the stock set (older characters' stock hair, now
    // procedural) are skipped.
    for item in doc.stock.iter().filter(|i| stock::is_stock(i)) {
        let (kind, category) = stock::describe(item);
        let replaced = out
            .iter()
            .any(|w| w.category == category || (kind == asset::Kind::Skin && w.item.kind == kind));
        if !replaced {
            out.push(Wearing {
                item: asset::Item {
                    path: item.clone(),
                    kind,
                },
                category,
                stock: true,
                files: &stock::Cached,
            });
        }
    }
    Ok(out)
}

/// A worn mesh asset fitted to `body`: stock brows and lashes take
/// the character's colors and PBR-tuned materials.
fn fit_mesh(
    w: &Wearing,
    doc: &Doc,
    data: &AnnyData,
    body: &thinfer_models::anny::model::Body,
) -> Result<Layer, String> {
    let color = match w.category.as_str() {
        "hair" if w.stock => Some(fiber_albedo(doc.look.hair)),
        "eyebrows" if w.stock => Some(doc.look.brow()),
        "eyelashes" if w.stock => Some([24, 18, 16]),
        _ => None,
    };
    let mut l = asset::mesh(w.files, &w.item, data, body, color)?;
    let m = &mut l.look.material;
    if w.category == "eyelashes" {
        // Fine dark fibers: no glints off the cards.
        m.roughness = 0.9;
        m.specular = Some(0.15);
    }
    if ["hair", "eyebrows"].contains(&w.category.as_str()) {
        // MakeHuman hair is tuned for a litsphere: as PBR its shininess
        // reads as plastic.
        hair_fibers(m, fiber_albedo(doc.look.hair));
        // Keep the strands' soft alpha tips.
        m.cutoff = 0.25;
    }
    if w.category == "eyelashes" && w.stock {
        // The stock lashes are styled long and clumped (a mascara look):
        // shorter toward the lid, finer strands.
        let male = doc.phenotypes.get("gender").copied().unwrap_or(0.5);
        let keep = LASH_LENGTH.0 + (LASH_LENGTH.1 - LASH_LENGTH.0) * male;
        // A photo face already shows the lash line on its lid: the cards
        // only add the lashes' reach, shorter and finer.
        let keep = if doc.face.is_some() {
            keep * PHOTO_LASH_LENGTH
        } else {
            keep
        };
        let lower = lower_lashes(&l, data, body);
        shorten_lashes(&mut l, body, keep, &lower);
        if doc.face.is_some() {
            // A photo face paints its own lower lash line on the lid: cards
            // over it read as a dotted mascara line. (A lower card's root
            // vertices sit on the lid, not below it: any vertex hanging down
            // marks the triangle.)
            l.tris.retain(|t| !t.iter().any(|&v| lower[v as usize]));
        }
        if let Some(t) = l.look.texture.take() {
            // Lower lashes are finer than the upper (thinned once more).
            let once = look::thin_strands(&t)?;
            let once = if doc.face.is_some() {
                look::thin_strands(&once)?
            } else {
                once
            };
            let twice = look::thin_strands(&once)?;
            let tris: Vec<[u32; 3]> = l
                .tris
                .iter()
                .filter(|t| t.iter().any(|&v| lower[v as usize]))
                .copied()
                .collect();
            l.look.texture = Some(look::by_uv_region(&once, &twice, &l.uvs, &tris)?);
        }
    }
    Ok(l)
}

/// RGB distance past which a named hair color overrides the photos' hair.
const NAMED_HAIR_CHANGE: f32 = 90.0;

/// Stock lash length kept (female, male).
const LASH_LENGTH: (f64, f64) = (0.85, 0.5);
/// Stock lash length kept over a photo face (against [`LASH_LENGTH`]).
const PHOTO_LASH_LENGTH: f64 = 0.75;
/// Lower lashes' length against the upper's.
const LOWER_LASH: f64 = 0.2;

/// Shorten lashes: their vertices pulled toward where they sit on the lid
/// (their anchors), keeping `keep` of the offset (less for lower lashes).
/// Where a lash vertex sits on the lid (its anchor on the body).
fn lash_root(a: &[(u32, f64)], body: &thinfer_models::anny::model::Body) -> Option<V3> {
    let wsum: f64 = a.iter().map(|(_, w)| w).sum();
    if wsum <= 0.0 {
        return None;
    }
    let mut at = [0.0; 3];
    for &(v, w) in a {
        for (k, x) in at.iter_mut().enumerate() {
            *x += w / wsum * body.vertices[v as usize][k];
        }
    }
    Some(at)
}

/// Lash vertices of the lower lid: rooted below their eye's center. (Their
/// direction does not tell: lower lashes reach out more than down, and
/// barely any vertex hangs below its root.)
fn lower_lashes(l: &Layer, data: &AnnyData, body: &thinfer_models::anny::model::Body) -> Vec<bool> {
    // The eyeballs' centers (the eye bones' heads sit above the lids).
    let eyes: Vec<V3> = thinfer_models::character::face::dense::eye_vertices(data)
        .iter()
        .map(|vs| {
            let n = vs.len() as f64;
            vs.iter().fold([0.0; 3], |a, &v| {
                let p = body.vertices[v];
                [a[0] + p[0] / n, a[1] + p[1] / n, a[2] + p[2] / n]
            })
        })
        .collect();
    l.anchor
        .iter()
        .map(|a| {
            let Some(at) = lash_root(a, body) else {
                return false;
            };
            eyes.iter()
                .min_by(|e, f| (e[0] - at[0]).abs().total_cmp(&(f[0] - at[0]).abs()))
                .is_some_and(|e| at[2] < e[2])
        })
        .collect()
}

fn shorten_lashes(
    l: &mut Layer,
    body: &thinfer_models::anny::model::Body,
    keep: f64,
    lower: &[bool],
) {
    for ((p, a), &low) in l.positions.iter_mut().zip(&l.anchor).zip(lower) {
        let Some(at) = lash_root(a, body) else {
            continue;
        };
        // Lower lashes are shorter still.
        let keep = if low { keep * LOWER_LASH } else { keep };
        for k in 0..3 {
            p[k] = at[k] + keep * (p[k] - at[k]);
        }
    }
}

/// Hair as fibers: matte strands with a soft sheen, and light passing
/// through them (dense layers of opaque cards shadow each other to black,
/// where real hair glows with the light through it).
fn hair_fibers(m: &mut Material, hair: [u8; 3]) {
    let c = hair.map(|v| (v as f32 / 255.0).powf(2.2));
    m.roughness = m.roughness.max(0.6);
    m.specular = Some(0.35);
    m.sheen = Some((c.map(|v| (v * 1.6 + 0.08).min(1.0)), 0.45));
    m.scatter = Some(thinfer_models::character::gltf::Scatter {
        factor: HAIR_TRANSMISSION,
        color: c.map(|v| (v * 2.0 + 0.05).min(1.0)),
        thickness: 0.0,
        attenuation: [1.0; 3],
    });
}

/// A fiber's own color for hair seen as `seen` (a photo's, a named
/// color): layered cards shadow each other, so the strand is lighter than
/// the hair it makes (measured on renders against their photos: see
/// [`HAIR_LIFT`]).
fn fiber_albedo(seen: [u8; 3]) -> [u8; 3] {
    let c = seen.map(|v| v as f32 / 255.0);
    let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let c = c.map(|v| (l + (v - l) * HAIR_SATURATION) * HAIR_LIFT);
    let top = c.iter().copied().fold(0.0, f32::max);
    let fit = if top > HAIR_CEILING {
        HAIR_CEILING / top
    } else {
        1.0
    };
    c.map(|v| (v * fit * 255.0).round().clamp(0.0, 255.0) as u8)
}

/// Calibrated on renders against their photos. Cards (17 subjects): lift
/// 1.86, saturation 0.82. Settled fiber hair in thinfer-render (sD, hair
/// beside the face, studio at exposure 1.31 where the cheek renders at the
/// photo's luminance): at 1.86 / 0.82 the hair rendered 2.4x the photo's
/// linear luminance and 0.70x its saturation (fewer layers shadow each
/// other once settled), so lift by 0.42^(1 / 2.2) and saturation by 1.43;
/// re-measured at that (1.25 / 1.17): 2.2x and 0.84x, so lift by
/// 0.46^(1 / 2.2) and saturation by 1.2 again. The fiber renderer's
/// scattering returns more than a lambert albedo would: the fiber is darker
/// than the hair it makes. That overshot to dark blonde (the measured
/// boxes take in the photo's shadowed strands): between the two. Then the
/// renderer let light fibers pass light on through the volume (blond locks
/// against a shoulder had gone black) and the portrait studio got a small
/// key: by the face parse's hair (median of the middle half) the render
/// was 1.35x the photo's linear luminance at 1.05, so 1.05 * 1.35^(-1 /
/// 2.2), a little less (the volume's scattering grows faster than the
/// fiber's albedo).
const HAIR_SATURATION: f32 = 1.30;
const HAIR_LIFT: f32 = 0.93;
/// No fiber reflects more than this (white hair stays a little grey).
const HAIR_CEILING: f32 = 0.92;

/// The share of the lean extreme's relief a body gets as its anatomical
/// definition ([`definition::offsets`]).
const DEFINITION: f64 = 0.5;

/// How much light hair passes on (diffuse transmission).
const HAIR_TRANSMISSION: f32 = 0.4;
/// Hair cards' anisotropy strength (KHR_materials_anisotropy): a soft
/// highlight stretched across the strands. Strong (0.8 at roughness 0.45),
/// the side away from the light turned mirror-dark (it reflected the
/// surroundings along the strands instead of scattering).
const HAIR_ANISOTROPY: f32 = 0.5;

/// Build the whole character GLB from its document.
pub fn bake(
    data: &AnnyData,
    wheel: &[u8],
    doc: &Doc,
    opened: &Opened,
    correctives: Option<&thinfer_models::character::correctives::Correctives>,
) -> Result<Vec<u8>, String> {
    let body = doc.body(data)?;
    let atlas = thinfer_models::character::atlas::SkinAtlas::new(data);
    let texels = thinfer_models::character::surface::skin_texels(data, &body, &atlas);
    let eyes = thinfer_models::character::surface::eyes(data, &body);
    let face = doc
        .face
        .as_ref()
        .map(likeness::FaceImage::decode)
        .transpose()?;
    let eye_map = doc
        .face
        .as_ref()
        .map(likeness::FaceImage::eye_map)
        .transpose()?
        .flatten();
    let gloss_map = doc
        .face
        .as_ref()
        .map(likeness::FaceImage::gloss_map)
        .transpose()?
        .flatten();
    let face = doc
        .face
        .as_ref()
        .zip(face.as_ref())
        .map(|(f, (c, a))| look::Face {
            x: f.x,
            y: f.y,
            color: c,
            alpha: a,
            eyes: eye_map.as_ref(),
            gloss: gloss_map.as_ref(),
        });
    let zips: Zips = opened
        .iter()
        .map(|(id, b)| Ok((id.as_str(), asset::open(b)?)))
        .collect::<Result<_, String>>()?;
    let worn = wearing(doc, &zips)?;
    // MakeHuman asset types that replace a built-in part.
    let wears = |category: &str| worn.iter().any(|w| w.category == category);
    let skin = worn
        .iter()
        .find(|w| w.item.kind == asset::Kind::Skin)
        .map(|w| asset::skin(w.files, &w.item))
        .transpose()?;
    // Asset meshes, fitted first: worn hair shades the scalp beneath it.
    let fitted: Vec<(&Wearing, Layer)> = worn
        .iter()
        .filter(|w| w.item.kind == asset::Kind::Mesh)
        .map(|w| Ok((w, fit_mesh(w, doc, data, &body)?)))
        .collect::<Result<_, String>>()?;
    let hair_mesh = fitted
        .iter()
        .find(|(w, _)| w.category == "hair")
        .map(|(_, l)| {
            (
                l,
                thinfer_models::anny::geom::TriBvh::new(&l.positions, &l.tris),
            )
        });
    let hairline = doc
        .hair
        .as_ref()
        .filter(|_| hair_mesh.is_none())
        .and_then(|s| thinfer_models::character::hair::hairline(data, &body, s));
    // Under the hair: close to it, with the hair straight out along the
    // skin's normal (skin past the hair's edge sees it at a slant).
    let under_mesh = |p: V3, n: V3| {
        let Some((l, b)) = hair_mesh.as_ref() else {
            return 0.0;
        };
        let h = b.nearest(p);
        let q = l.tris[h.tri as usize]
            .iter()
            .zip(&h.bary)
            .fold([0.0; 3], |q, (&v, &w)| {
                thinfer_models::anny::geom::add(
                    q,
                    thinfer_models::anny::geom::scale(l.positions[v as usize], w),
                )
            });
        let d = thinfer_models::anny::geom::sub(q, p);
        let along = thinfer_models::anny::geom::dot(d, n) / h.dist.max(1e-9);
        let near = 1.0 - ((h.dist - SCALP_NEAR) / (SCALP_FAR - SCALP_NEAR)).clamp(0.0, 1.0);
        near * ((along - 0.5) / 0.3).clamp(0.0, 1.0)
    };
    let under_line = |p, n| hairline.as_ref().map_or(0.0, |l| l.coverage(p, n));
    let scalp = if hair_mesh.is_some() {
        Some(scalp_coverage(data, &body, under_mesh))
    } else if hairline.is_some() {
        Some(scalp_coverage(data, &body, under_line))
    } else {
        None
    };
    let mut painted = doc.look.clone();
    if wears("eyebrows") {
        painted.brows = 0.0;
    }
    // A skin without its own normal map gets the body relief map (its
    // credit then goes with the character).
    let relief = match skin.as_ref().and_then(|s| s.normal.as_ref()) {
        Some(_) => None,
        None => Some(stock::relief(&doc.phenotypes)?),
    };
    let tex = look::paint(
        wheel,
        &painted,
        data,
        &atlas,
        &texels,
        &eyes,
        face,
        scalp.as_deref(),
        skin.as_ref(),
        relief.as_ref().map(|(img, _)| img),
        &thinfer_models::anny::geom::TriBvh::new(&body.vertices, &data.tris),
    )?;
    let mut layers = vec![thinfer_models::character::surface::eyeballs(
        &eyes,
        Slot {
            // A wet cornea (the clear coat's small sharp highlight) over a
            // matte iris and sclera: a glossy base under it spread a broad
            // sheen over the whole eye (glassy, staring).
            material: Material {
                name: "eyes".into(),
                roughness: 0.55,
                clearcoat: Some(0.02),
                ..Material::default()
            },
            texture: Some(tex.eyes.clone()),
            normal: None,
            roughness: None,
        },
    )];
    // Clothing hides the skin it covers (nothing pokes through in motion).
    let clothe = |mut l: Layer| -> Layer {
        l.hides = thinfer_models::character::covered(data, &body, &l, COVER_GAP);
        l
    };
    for (w, l) in fitted {
        // Opaque meshes get the body's smoothing (and cover skin); alpha
        // cards stay as made.
        layers.push(if l.look.material.alpha == "OPAQUE" {
            let hair_like = ["hair", "eyebrows", "eyelashes"].contains(&w.category.as_str());
            // An asset's own delete list (made for this topology) is exact;
            // only assets without one get the measured cover.
            let authored = !l.hides.is_empty();
            let l = l.subdivided();
            if hair_like || authored { l } else { clothe(l) }
        } else {
            l
        });
    }
    if let Some(style) = doc.hair.as_ref().filter(|_| !wears("hair")) {
        use thinfer_models::character::hair;
        if let Some(h) = hair::build(data, &body, &atlas, style, 7) {
            // The shells' strand texture, when the style has shells.
            let shell_png = match h.shells.is_empty() {
                true => None,
                false => {
                    let (w, hgt, la) = hair::shell_texture(data, &body, &atlas, &texels, style, 7);
                    Some(outfit::luma_alpha_png(w, hgt, &la)?)
                }
            };
            // Linear hair color, darker toward the roots.
            let fiber = fiber_albedo(doc.look.hair);
            let lin = fiber.map(|c| (c as f32 / 255.0).powf(2.2));
            let n = h.shells.len();
            for (k, mut l) in h.shells.into_iter().enumerate() {
                let f = (k + 1) as f32 / n as f32;
                let ao = 0.45 + 0.55 * f;
                let mut material = Material {
                    name: l.name.clone(),
                    color: [lin[0] * ao, lin[1] * ao, lin[2] * ao, 1.0],
                    // Matte enough that the stack's highlight does not
                    // read as a white patch.
                    roughness: 0.72,
                    alpha: "MASK",
                    cutoff: 0.02 + 0.9 * k as f32 / n as f32,
                    ..Material::default()
                };
                hair_fibers(&mut material, fiber);
                l.look = Slot {
                    material,
                    texture: shell_png.clone(),
                    normal: None,
                    roughness: None,
                };
                layers.push(l);
            }
            if let Some(mut l) = h.cards {
                let mut material = Material {
                    name: l.name.clone(),
                    alpha: "MASK",
                    ..Material::default()
                };
                hair_fibers(&mut material, fiber);
                // The cards' tangents (and UV u) run across their strands:
                // the highlight spreads across them, a band around the head.
                // Rotation 0 keeps importers that derive tangents (from UVs,
                // or Blender's default around the vertical) on the same
                // direction.
                material.anisotropy = Some((HAIR_ANISOTROPY, 0.0));
                let palette: Vec<[u8; 3]> = doc
                    .look
                    .hair_palette
                    .iter()
                    .map(|&c| fiber_albedo(c))
                    .collect();
                l.look = Slot {
                    material,
                    texture: Some(outfit::hair_card_texture(fiber, &palette)?),
                    normal: None,
                    roughness: None,
                };
                layers.push(l);
            }
        }
    }
    // Facial hair the photos showed: strand cards over the painted beard.
    if let Some(fi) = doc.face.as_ref()
        && let Some(map) = fi.beard_map()?
    {
        use thinfer_models::character::atlas::Sheet;
        let density: Vec<f64> = texels
            .iter()
            .map(|t| {
                let inside = t.sheet == Sheet::Head
                    && (fi.x..fi.x + fi.w).contains(&t.x)
                    && (fi.y..fi.y + fi.h).contains(&t.y);
                if inside {
                    map.get_pixel(t.x - fi.x, t.y - fi.y).0[0] as f64 / 255.0
                } else {
                    0.0
                }
            })
            .collect();
        // Each card's color: the face texture's (the photos') where it roots,
        // as a fiber's own color, linear.
        let (face_rgb, _) = fi.decode()?;
        let colors: Vec<[f64; 3]> = texels
            .iter()
            .map(|t| {
                let inside = t.sheet == Sheet::Head
                    && (fi.x..fi.x + fi.w).contains(&t.x)
                    && (fi.y..fi.y + fi.h).contains(&t.y);
                if inside {
                    let c = fiber_albedo(face_rgb.get_pixel(t.x - fi.x, t.y - fi.y).0);
                    c.map(|v| (v as f64 / 255.0).powf(2.2))
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let built = thinfer_models::character::beard::build(
            data, &body, &atlas, &texels, &density, &colors, 11,
        );
        if let Some(mut l) = built {
            let color = fiber_albedo(fi.beard_color.unwrap_or(doc.look.hair));
            let mut material = Material {
                name: l.name.clone(),
                alpha: "MASK",
                ..Material::default()
            };
            hair_fibers(&mut material, color);
            l.look = Slot {
                material,
                // Neutral strands: the cards' vertex colors carry the color.
                texture: Some(outfit::hair_card_texture([255; 3], &[])?),
                normal: None,
                roughness: None,
            };
            layers.push(l);
        }
    }
    for w in &doc.outfit {
        let g: &Garment = &w.garment;
        let Some(b) = thinfer_models::character::garment::build(data, &body, g) else {
            continue;
        };
        let scale = thinfer_models::character::garment::uv_scale(&b);
        let (png, material) = outfit::texture(&w.fabric, scale, &g.name)?;
        let l = Layer {
            name: g.name.clone(),
            positions: b.positions,
            uvs: b.uvs,
            colors: Vec::new(),
            tris: b.tris,
            skin: b.skin,
            normals: Vec::new(),
            tangents: Vec::new(),
            anchor: b.anchor,
            hides: b.hides,
            look: Slot {
                material,
                texture: Some(png),
                normal: None,
                roughness: None,
            },
        }
        .subdivided();
        layers.push(
            if matches!(g.cut, thinfer_models::character::garment::Cut::Hair { .. }) {
                l
            } else {
                clothe(l)
            },
        );
    }
    let r = Rest::new(data, body);
    let clips: Vec<(String, f32, _)> = doc
        .clips
        .iter()
        .map(|c| Ok((c.name.clone(), c.fps, r.retarget(&c.motion()?))))
        .collect::<Result<_, String>>()?;
    let mat = |name: &str, color: [f32; 4], roughness: f32| Material {
        name: name.into(),
        color,
        roughness,
        ..Material::default()
    };
    let slot = |m: Material, t: Option<&Vec<u8>>| Slot {
        material: m,
        texture: t.cloned(),
        normal: None,
        roughness: None,
    };
    // Lashes as dark as the photos' lash line (else the brows': both facial
    // hair, darker than the scalp's: blond hair made near-invisible lashes;
    // the brows' left them light brown under a dark photo lash line).
    let lashes = look::eyelashes(
        doc.look
            .lash_color
            .or(doc.look.brow_color)
            .unwrap_or(doc.look.hair),
        1024,
    )?;
    // Skin: roughness from the maps, a skin-level specular (F0 ~0.028) and
    // a subsurface hint (red light travels furthest).
    let skin_mat = |name: &str| Material {
        roughness: 1.0,
        specular: Some(0.7),
        scatter: Some(SKIN_SCATTER),
        // Baked ambient occlusion rides in the roughness map's red channel.
        occlusion: Some(1.0),
        ..mat(name, [1.0; 4], 1.0)
    };
    let wet = |name: &str, color: [f32; 4], roughness: f32| Material {
        clearcoat: Some(0.08),
        ..mat(name, color, roughness)
    };
    let looks = [
        (
            "skin",
            Slot {
                normal: tex.skin_normal.clone(),
                roughness: Some(tex.skin_roughness.clone()),
                ..slot(skin_mat("skin"), Some(&tex.skin))
            },
        ),
        (
            "head",
            Slot {
                normal: Some(tex.head_normal.clone()),
                roughness: Some(tex.head_roughness.clone()),
                ..slot(skin_mat("head"), Some(&tex.head))
            },
        ),
        (
            "teeth_upper",
            slot(wet("teeth", [0.93, 0.9, 0.82, 1.0], 0.3), None),
        ),
        (
            "teeth_lower",
            slot(wet("teeth", [0.93, 0.9, 0.82, 1.0], 0.3), None),
        ),
        (
            "tongue",
            slot(wet("tongue", [0.7, 0.33, 0.33, 1.0], 0.45), None),
        ),
        (
            "eyelashes",
            slot(
                Material {
                    name: "eyelashes".into(),
                    roughness: 0.6,
                    alpha: "MASK",
                    double_sided: true,
                    ..Material::default()
                },
                Some(&lashes),
            ),
        ),
    ];
    // A lash asset replaces the built-in lashes.
    let looks: Vec<(&str, Slot)> = looks
        .into_iter()
        .filter(|(name, _)| *name != "eyelashes" || !wears("eyelashes"))
        .collect();
    // Corrective weights of every clip frame, baked to morph targets.
    let baked = correctives.map(|c| {
        let z: Vec<Vec<Vec<f32>>> = clips
            .iter()
            .map(|(_, _, frames)| {
                frames
                    .iter()
                    .map(|d| {
                        let local: Vec<_> = d.iter().map(|x| x.r).collect();
                        c.weights(&local, &data.reference, &data.bone_parents)
                    })
                    .collect()
            })
            .collect();
        c.bake(data, &r.body, &z)
    });
    let credits: Vec<&str> = relief.iter().map(|(_, c)| *c).collect();
    let extras = serde_json::json!({ DOC_KEY: doc, "credits": credits });
    Ok(export_glb(
        &r,
        &looks,
        &layers,
        &clips,
        baked.as_ref(),
        extras,
    ))
}

/// The request a wire spec describes (shared by the server and the CLI).
/// `decode` turns a base64 field into bytes.
pub fn request_from_spec(
    s: thinfer_client::wire::CharacterSpec,
    decode: impl Fn(&str, &str) -> Result<Vec<u8>, String>,
    budget: ResidencyBudget,
    vault_dir: std::path::PathBuf,
    output: std::path::PathBuf,
) -> Result<CharacterRequest, String> {
    let model = s
        .model
        .unwrap_or_else(|| CharacterModelId::for_part(s.part.unwrap_or(CharacterPart::Body)));
    if let Some(p) = s.part
        && p != model.part()
    {
        return Err(format!("{model} makes the {} part, not {p}", model.part()));
    }
    let refs = s
        .ref_images
        .unwrap_or_default()
        .iter()
        .map(|b| decode("refImages", b).map(ImageBytes))
        .collect::<Result<Vec<_>, _>>()?;
    let views = s
        .view_images
        .unwrap_or_default()
        .iter()
        .map(|b| decode("viewImages", b).map(ImageBytes))
        .collect::<Result<Vec<_>, _>>()?;
    if views.len() > views::MAX as usize {
        return Err(format!("at most {} viewImages", views::MAX));
    }
    if !views.is_empty() && (refs.is_empty() || model.part() != CharacterPart::Body) {
        return Err("viewImages need the body part and at least one photo (refImages)".into());
    }
    let base = s
        .character
        .as_deref()
        .map(|b| decode("character", b))
        .transpose()?;
    let req = CharacterRequest {
        model,
        prompt: s.prompt,
        base,
        refs,
        face_views: s.face_views.unwrap_or(views::DEFAULT).min(views::MAX),
        views,
        face_shape: s.face_shape.unwrap_or(true),
        head_views: s.head_views.unwrap_or(true),
        face_refine: s.face_refine.unwrap_or(false),
        hair_strands: s
            .hair_strands
            .as_deref()
            .map(|b| decode("hairStrands", b))
            .transpose()?,
        hair_model: s
            .hair_model
            .as_deref()
            .map(str::parse)
            .transpose()?
            .unwrap_or_default(),
        portrait: s.portrait.unwrap_or(true),
        controls: s.controls.unwrap_or_default().into_iter().collect(),
        replace: s.replace.unwrap_or(false),
        seconds: s
            .seconds
            .map_or_else(|| vec![motion::DEFAULT_SECONDS], |s| s.into_vec()),
        waypoints: s.waypoints.unwrap_or_default(),
        steps: s.steps.unwrap_or(motion::DEFAULT_STEPS),
        guidance: s.guidance.unwrap_or(motion::DEFAULT_GUIDANCE),
        clip_name: s.clip_name.filter(|n| !n.trim().is_empty()),
        export: s.export,
        assets: s
            .assets
            .unwrap_or_default()
            .into_iter()
            .map(|a| AssetRef {
                id: a.id,
                item: a.item.filter(|i| !i.trim().is_empty()),
            })
            .collect(),
        remove_assets: s.remove_assets.unwrap_or_default(),
        reading: s.reading.map(|r| *r),
        garments: s.garments,
        describe_only: s.describe_only.unwrap_or(false),
        describe_model: s.describe_model.unwrap_or(describe::MODEL),
        vault_password: s.password.filter(|p| !p.is_empty()).map(Secret::new),
        vault_dir,
        seed: s.seed,
        budget,
        output,
    };
    req.validate()?;
    Ok(req)
}
