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
mod draped;
pub mod hair_color;
#[cfg(feature = "vault")]
pub mod library;
pub mod likeness;
pub mod look;
mod merge;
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
use thinfer_models::anny::model::{Body, Rigid, Shape, coefficients, rest};
use thinfer_models::anny::{AnnyData, PHENOTYPES, build, manifest as anny_manifest};
use thinfer_models::character::definition;
use thinfer_models::character::face::dense;
use thinfer_models::character::garment::Garment;
use thinfer_models::character::gltf::Material;
use thinfer_models::character::hair::Style as HairStyle;
use thinfer_models::character::wind::Wind;
use thinfer_models::character::{ClipFrames, Layer, Look as Slot, Rest, export_glb, talk};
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
/// Version of an item file (an outfit, a worn asset or a motion clip
/// exported from a character to add to one).
const ITEM_VERSION: u32 = 1;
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
    /// Body part with photos: only make the face views (the result is them,
    /// see [`views::pack`]), no character is built. One job for all of them,
    /// so they run back to back without the client.
    pub views_only: bool,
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
    /// Motion: speech (an audio file) the face says through the clip:
    /// lips, jaw, brows and blinks. Never logged.
    pub voice: Option<Vec<u8>>,
    /// Motion: ground points the hips pass over.
    pub waypoints: Vec<Waypoint>,
    /// Motion: a second character moving with this one ([`Partner`]).
    pub partner: Option<Vec<u8>>,
    /// Motion of a pair: the partner's motion. Never logged.
    pub partner_prompt: String,
    /// Motion of a pair: where the two touch
    /// ([`thinfer_models::character::duet::Contact`]), as read from the two
    /// motions' descriptions and seen (and edited) by the user; empty: the
    /// text model reads them.
    pub contacts: Vec<String>,
    pub steps: u32,
    pub guidance: f32,
    /// Motion clip name (default `motion N`); with `export`, the clip to
    /// export (default the last).
    pub clip_name: Option<String>,
    /// Write this file from `base` instead of making a part.
    pub export: Option<CharacterExport>,
    /// Asset part: vault assets to add.
    pub assets: Vec<AssetRef>,
    /// Asset part: items to take off by name (a garment, a worn asset or
    /// its vault id, a motion clip).
    pub remove_assets: Vec<String>,
    /// Asset part: item files to add ([`Doc::add_item`]).
    pub items: Vec<String>,
    /// The item `export` writes (a garment or a worn asset, by name).
    pub item_name: Option<String>,
    /// Any part: the wind the hair and clothing move in from now on (speed
    /// 0: still air); `None` keeps the character's.
    pub wind: Option<Wind>,
    /// Any part: skirts and dresses hang as simulated cloth from now on
    /// (false: as cut); `None` keeps the character's.
    pub cloth: Option<bool>,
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
            .field("views_only", &self.views_only)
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
            .field("voice_bytes", &self.voice.as_ref().map(Vec::len))
            .field("partner", &self.partner.as_ref().map(Vec::len))
            .field("contacts", &self.contacts)
            .field("assets", &self.assets.len())
            .field("remove_assets", &self.remove_assets.len())
            .field("wind", &self.wind)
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
        if self.views_only {
            return self
                .view_requests()
                .first()
                .map(crate::request::ImageRequest::required_files)
                .unwrap_or_default();
        }
        let mut files = Self::files_of(self.model);
        let likeness = !self.refs.is_empty() || self.portrait_request().is_some();
        if self.model.part() == CharacterPart::Body && likeness {
            files.extend([
                crate::model::SCRFD,
                crate::model::FAN68,
                crate::model::FACE_MESH,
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
        if self.voice.is_some() {
            files.push(crate::model::LAM_A2E);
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
        if self.views_only {
            return if self.model.part() != CharacterPart::Body || self.refs.is_empty() {
                Err("face views need the body part and a photo of the person".into())
            } else if self.view_requests().is_empty() {
                Err("no face views to make (face views 0, or views already given)".into())
            } else {
                Ok(())
            };
        }
        if self.export.is_some() {
            return match &self.base {
                Some(_) => Ok(()),
                None => Err("export needs the character (GLB) to export from".into()),
            };
        }
        let part = self.model.part();
        if part == CharacterPart::Asset {
            if self.assets.is_empty()
                && self.remove_assets.is_empty()
                && self.items.is_empty()
                && self.wind.is_none()
                && self.cloth.is_none()
            {
                return Err(
                    "name the vault assets or items to add, what to take off, the wind or the cloth"
                        .into(),
                );
            }
            if !self.assets.is_empty() && self.vault_password.is_none() {
                return Err("a vault password is required to use vault assets".into());
            }
        } else if part != CharacterPart::Body
            && self.prompt.trim().is_empty()
            // Garments given (picked by hand or read and edited) need no words.
            && !(part == CharacterPart::Outfit && self.garments.as_ref().is_some_and(|g| !g.is_empty()))
        {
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
            if self.partner.is_some() && self.partner_prompt.trim().is_empty() {
                return Err("describe the partner's motion too".into());
            }
            if !self.partner_prompt.trim().is_empty() {
                let n = thinfer_models::kimodo::text::sentences(&self.partner_prompt).len();
                motion::segment_seconds(&self.seconds, n)?;
            }
        } else if self.partner.is_some() || !self.contacts.is_empty() {
            return Err("a partner moves with the character: the motion part".into());
        }
        if self.voice.is_some() && part != CharacterPart::Motion {
            return Err("a voice is spoken through a clip: the motion part".into());
        }
        for c in &self.contacts {
            thinfer_models::character::duet::Contact::parse(c)?;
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
    /// A pair's clip: where the two touch over it
    /// ([`thinfer_models::character::duet::Contact`]), on the lead's clip.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub touches: Vec<String>,
    /// A talking clip: the face's ARKit units per frame (base64, a byte per
    /// unit: 0..255 = 0..1, [`talk::UNITS`] per frame); empty: at rest.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub face: String,
    /// A talking clip: the speech it was made from (base64 of the audio
    /// file as given), played with the clip.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub voice: String,
}

/// A vault asset to add: the entry id and, in a pack, which asset.
#[derive(Clone, Debug)]
pub struct AssetRef {
    pub id: String,
    pub item: Option<String>,
    /// A held object that works the ground ([`DocAsset::ground`]).
    pub ground: bool,
    /// A held object held as a pair ([`DocAsset::pair`]).
    pub pair: bool,
    /// A dye over its colors ([`DocAsset::tint`]).
    pub tint: Option<[u8; 3]>,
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
    /// A held object: it works the ground (a hoe, a rake, a shovel), its
    /// working end on the ground ahead; otherwise it follows the hands.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ground: bool,
    /// A one-handed held object held as a matching pair, one in each hand
    /// (dumbbells, drumsticks, ski poles).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pair: bool,
    /// A dye over the asset's own colors (sRGB 0..255), multiplying its
    /// base color: a grey costume tail dyed to match a black costume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<[u8; 3]>,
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
    /// Soft tissue (m) over the neck past the body model's own neck, as the
    /// photos show it (the neck's widening): the skin's generic relief
    /// (sculpted on that neck) is buried that much deeper there.
    #[serde(default)]
    pub neck_fat: f64,
    /// Vault assets worn, in the order added.
    #[serde(default)]
    pub assets: Vec<DocAsset>,
    /// Stock assets worn (their files in MakeHuman's pack, see
    /// [`stock`]); a vault asset of the same category replaces one.
    #[serde(default)]
    pub stock: Vec<String>,
    /// The wind the hair and clothing move in (still air without).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind: Option<Wind>,
    /// Skirts and dresses hang as simulated cloth (draped at bake), not as
    /// cut.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cloth: bool,
    /// A second character moving with this one, clip for clip.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub partner: Option<Box<Partner>>,
}

/// A character's partner: its own character (its clips paired with the
/// lead's by position) and where the two touch.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Partner {
    pub doc: Doc,
    /// Where the two touched in clips made before each clip carried its own
    /// ([`Clip::touches`]): those clips keep them.
    #[serde(default)]
    pub contacts: Vec<String>,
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
            neck_fat: 0.0,
            assets: Vec::new(),
            stock: Vec::new(),
            wind: None,
            cloth: false,
            partner: None,
        }
    }
}

impl Doc {
    /// The document inside a character GLB.
    /// Add an item file's contents (an outfit, a worn asset or a motion
    /// clip, as [`CharacterExport`] writes it): a garment replaces the worn
    /// one of its kind, a clip joins the others, an asset as when worn.
    pub fn add_item(&mut self, text: &str) -> Result<(), String> {
        let bad = |w: &str| format!("not an item file: {w}");
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| bad(&e.to_string()))?;
        if v.get("thinferItem").and_then(|n| n.as_u64()) != Some(ITEM_VERSION as u64) {
            return Err(bad("no thinferItem version 1"));
        }
        let take = |key: &str| v.get(key).cloned().ok_or_else(|| bad(&format!("no {key}")));
        let parse = |e: serde_json::Error| bad(&e.to_string());
        match v.get("kind").and_then(|k| k.as_str()) {
            Some("outfit") => {
                let worn: Vec<outfit::Worn> =
                    serde_json::from_value(take("outfit")?).map_err(parse)?;
                for w in worn {
                    self.outfit.retain(|o| {
                        std::mem::discriminant(&o.garment.cut)
                            != std::mem::discriminant(&w.garment.cut)
                    });
                    self.outfit.push(w);
                }
            }
            Some("clip") => {
                // Added beside the character's own clips: a name it already
                // has gets a number (clips are named "motion N" by default,
                // so a replace by name dropped the character's own).
                let mut clip: Clip = serde_json::from_value(take("clip")?).map_err(parse)?;
                let base = clip.name.clone();
                let mut n = 2;
                while self.clips.iter().any(|c| c.name == clip.name) {
                    clip.name = format!("{base} ({n})");
                    n += 1;
                }
                self.clips.push(clip);
            }
            Some("asset") => {
                let a: DocAsset = serde_json::from_value(take("asset")?).map_err(parse)?;
                self.assets.retain(|o| {
                    let same = o.id == a.id && o.item == a.item;
                    let skin = a.kind == asset::Kind::Skin && o.kind == asset::Kind::Skin;
                    let held = a.kind == asset::Kind::Held && o.kind == asset::Kind::Held;
                    !(same || skin || held)
                });
                self.assets.push(a);
            }
            _ => return Err(bad("unknown kind")),
        }
        Ok(())
    }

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
                self.phenotypes.insert(k.clone(), v.clamp(0.0, 1.0));
            } else {
                let most = describe::EXAGGERATED;
                self.local_changes.insert(k.clone(), v.clamp(-most, most));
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
            touches: Vec::new(),
            face: String::new(),
            voice: String::new(),
        }
    }

    /// The face's units per frame ([`Clip::face`]).
    fn face(&self) -> Result<Vec<[f32; talk::UNITS]>, String> {
        let bytes = b64::decode(&self.face)?;
        if bytes.len() % talk::UNITS != 0 {
            return Err(format!("clip {}: inconsistent face data", self.name));
        }
        Ok(bytes
            .chunks_exact(talk::UNITS)
            .map(|f| std::array::from_fn(|i| f[i] as f32 / 255.0))
            .collect())
    }

    /// Store the face's units ([`Clip::face`]).
    fn set_face(&mut self, units: &[[f32; talk::UNITS]]) {
        let bytes: Vec<u8> = units
            .iter()
            .flat_map(|f| f.map(|x| (x.clamp(0.0, 1.0) * 255.0).round() as u8))
            .collect();
        self.face = b64::encode(&bytes);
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

/// Speech as 16 kHz mono (channels averaged), as the face model hears it.
fn speech_16k(voice: &[u8]) -> Result<Vec<f32>, String> {
    let audio = crate::audio_in::decode(voice).map_err(|e| format!("voice: {e}"))?;
    let (stereo, n) = crate::audio_in::prepare(audio, talk::SAMPLE_RATE, f64::MAX);
    Ok((0..n).map(|i| 0.5 * (stereo[i] + stereo[n + i])).collect())
}

/// The speech's length (seconds).
pub fn speech_seconds(voice: &[u8]) -> Result<f32, String> {
    let audio = crate::audio_in::decode(voice).map_err(|e| format!("voice: {e}"))?;
    Ok(audio.samples() as f32 / audio.rate as f32)
}

/// The face's units saying `voice`, for a clip of `frames` frames at `fps`.
async fn speech_units(
    backend: &Arc<WgpuBackend>,
    voice: &[u8],
    fps: f32,
    frames: usize,
    seed: u64,
    sink: &dyn ProgressSink,
) -> Result<Vec<[f32; talk::UNITS]>, String> {
    sink.note("lip sync: reading the speech");
    let audio = speech_16k(voice)?;
    let tar = likeness::read_file(&crate::model::LAM_A2E)?;
    // The release is a gzipped tar despite its name.
    let tar = if tar.starts_with(&[0x1f, 0x8b]) {
        thinfer_core::format::zip::gunzip(&tar).map_err(|e| format!("lip sync model: {e}"))?
    } else {
        tar
    };
    let entry = talk::tar_entry(&tar, crate::model::LAM_A2E_ENTRY)
        .ok_or_else(|| format!("lip sync model: no {}", crate::model::LAM_A2E_ENTRY))?;
    let tree = thinfer_core::format::pytorch::load_tree(entry)
        .map_err(|e| format!("lip sync model: {e}"))?;
    let sd = tree
        .get("state_dict")
        .ok_or("lip sync model: no state_dict")?;
    sink.check_cancel()?;
    let t0 = std::time::Instant::now();
    let units = talk::speak(backend, sd, &audio, seed)
        .await
        .map_err(|e| format!("lip sync: {e}"))?;
    sink.note(&format!(
        "{:.1} s of speech lip-synced in {:.1} s",
        audio.len() as f32 / talk::SAMPLE_RATE as f32,
        t0.elapsed().as_secs_f64()
    ));
    Ok(talk::resample(&units, fps, frames))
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
        fn to_json(v: &impl Serialize) -> Result<serde_json::Value, String> {
            serde_json::to_value(v).map_err(|e| e.to_string())
        }
        let clip = || {
            match &req.clip_name {
                Some(n) => doc.clips.iter().find(|c| &c.name == n),
                None => doc.clips.last(),
            }
            .ok_or("the character has no such motion clip")
        };
        let named = |what: &str| {
            req.item_name
                .as_deref()
                .ok_or_else(|| format!("name the {what} to export"))
        };
        let item = |kind: &str, key: &str, value: serde_json::Value| {
            serde_json::json!({ "thinferItem": ITEM_VERSION, "kind": kind, key: value }).to_string()
        };
        let bytes = match format {
            CharacterExport::Bvh => thinfer_models::kimodo::bvh::to_bvh(&clip()?.motion()?),
            CharacterExport::Outfit => {
                let worn: Vec<&outfit::Worn> = match &req.item_name {
                    Some(n) => doc.outfit.iter().filter(|w| &w.garment.name == n).collect(),
                    None => doc.outfit.iter().collect(),
                };
                if worn.is_empty() {
                    return Err("the character wears no such garment".into());
                }
                item("outfit", "outfit", to_json(&worn)?)
            }
            CharacterExport::Clip => item("clip", "clip", to_json(clip()?)?),
            CharacterExport::Asset => {
                let n = named("worn asset")?;
                let a = doc
                    .assets
                    .iter()
                    .find(|a| a.name == n || a.id == n)
                    .ok_or("the character wears no such asset")?;
                item("asset", "asset", to_json(a)?)
            }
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
            CharacterPart::Motion if !req.partner_prompt.trim().is_empty() => {
                let t = touch_reading(backend, req, seed, sink).await?;
                serde_json::to_vec(&serde_json::json!({ "contacts": t }))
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
            sink.check_cancel()?;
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
                for t in describe::shape_targets(&c.name) {
                    doc.local_changes.insert(t, c.amount as f64);
                }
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
                sink.check_cancel()?;
                doc.local_changes
                    .retain(|k, _| !likeness::is_face_change(k));
                doc.local_changes.extend(l.identity);
                // Explicit controls still win over the fit.
                doc.apply_controls(&req.controls);
                doc.face = l.face;
                doc.face_shape = l.shape;
                doc.neck_fat = l.neck_fat;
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
                doc.look.hair_locks = l.colors.hair_locks;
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
            // Gathered hair (a ponytail, a bun) is the description's: the
            // photos read it as long hair, and a photo refit naming no style
            // swapped it for loose long hair (grown by the strand model over
            // the photo's outline, tail and all: a dome over the skull).
            let gathered = doc.hair.as_ref().is_some_and(|h| h.ponytail || h.bun);
            let keep = style.is_none() && req.base.is_some() && gathered;
            if !keep && (style.is_some() || req.base.is_none() || long_hair.is_some()) {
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
            // Said beats seen: hair the description tucks back (or ears it
            // features) falls behind them.
            if let (Some(b), Some(h)) = (r.hair_behind_ears, doc.hair.as_mut())
                && !h.ponytail
                && !h.bun
            {
                h.behind_ears = b;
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
            // Not gathered hair's: what rises over its crown in a photo is
            // the ponytail or bun, not hair standing off the head.
            if let (Some(v), Some(h)) = (volume, doc.hair.as_mut())
                && !h.ponytail
                && !h.bun
            {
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
            // hair (else the style's own hair stands). It grows loose hair
            // only: a ponytail or bun keeps the style's gathered strands.
            if let (model, Some(f)) = (req.hair_model, front.as_ref())
                && model != strand_hair::HairModel::Procedural
                && doc.hair.as_ref().is_some_and(|h| !h.ponytail && !h.bun)
            {
                let backend = backend.ok_or(NO_DEVICE)?;
                let groom = match model {
                    strand_hair::HairModel::DiffLocks => {
                        strand_hair::diff_locks(backend, &data, &doc, f, seed, sink).await?
                    }
                    _ => strand_hair::safe_hair(backend, &data, &doc, f, seed, sink).await?,
                };
                sink.check_cancel()?;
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
            // A new piece replaces what was worn of its kind before; pieces
            // of one kind in one description are layers (a shirt under a
            // waistcoat under a coat), all kept.
            doc.outfit.retain(|o| {
                !worn.iter().any(|w| {
                    std::mem::discriminant(&o.garment.cut) == std::mem::discriminant(&w.garment.cut)
                })
            });
            doc.outfit.extend(worn);
        }
        CharacterPart::Asset => {
            for text in &req.items {
                doc.add_item(text)?;
            }
            let off = |n: &str| req.remove_assets.iter().any(|r| r == n);
            doc.assets.retain(|a| !(off(&a.name) || off(&a.id)));
            doc.outfit.retain(|w| !off(&w.garment.name));
            doc.clips.retain(|c| !off(&c.name));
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
            let mut made = Clip::of(name.clone(), &clip);
            if let Some(v) = &req.voice {
                let units = speech_units(backend, v, clip.fps, clip.frames(), seed, sink).await?;
                made.set_face(&units);
                made.voice = b64::encode(v);
            }
            doc.clips.push(made);
            if let Some(bytes) = &req.partner {
                let mut pd = Doc::from_glb(bytes)?;
                // A partner of its own does not come along.
                pd.partner = None;
                let contacts = doc
                    .partner
                    .as_ref()
                    .map(|p| p.contacts.clone())
                    .unwrap_or_default();
                doc.partner = Some(Box::new(Partner { doc: pd, contacts }));
            }
            let lead_body = doc.partner.is_some().then(|| doc.body(&data)).transpose()?;
            let mut touched = None;
            if let (Some(p), Some(lead_body)) = (&mut doc.partner, lead_body) {
                if req.partner_prompt.trim().is_empty() {
                    return Err("this character has a partner: describe its motion too".into());
                }
                // Where the two touch: as given, else read from the two
                // motions' descriptions (never matched word by word).
                let touches = touch_reading(Some(backend), req, seed, sink).await?;
                use thinfer_models::character::duet;
                let contacts = touches
                    .iter()
                    .map(|c| duet::Contact::parse(c))
                    .collect::<Result<Vec<_>, _>>()?;
                // The partner's clip walks where the lead's and the touches
                // put it.
                let lead = Rest::new(&data, lead_body);
                let pbody = p.doc.body(&data)?;
                let frames = lead.retarget(&clip);
                let every = (clip.fps / 2.0).round().max(1.0) as usize;
                let waypoints: Vec<Waypoint> = duet::partner_path(
                    &data,
                    &lead.body,
                    &pbody,
                    &frames,
                    &contacts,
                    clip.fps as f64,
                    every,
                )?
                .into_iter()
                .map(|(f, [x, z])| Waypoint {
                    seconds: f as f32 / clip.fps,
                    x: x as f32,
                    z: z as f32,
                })
                .collect();
                // As long as the lead's clip, its sentences sharing it.
                let total = clip.frames() as f32 / clip.fps;
                let n = thinfer_models::kimodo::text::sentences(&req.partner_prompt).len();
                let lead_secs = motion::segment_seconds(&req.seconds, n)?;
                let sum: f32 = lead_secs.iter().sum();
                let seconds: Vec<f32> = lead_secs.iter().map(|s| s * total / sum).collect();
                let pparams = motion::MotionParams {
                    seconds,
                    steps: req.steps,
                    guidance: [req.guidance, req.guidance],
                    seed: seed.wrapping_add(1),
                    waypoints,
                };
                let t0 = std::time::Instant::now();
                let mut pclip =
                    motion::generate(backend, m, &req.partner_prompt, &pparams, req.budget, sink)
                        .await?;
                // Frame for frame with the lead's (its last pose held).
                let want = clip.frames();
                pclip.local.truncate(want);
                pclip.root.truncate(want);
                pclip.contacts.truncate(want);
                while pclip.frames() < want && pclip.frames() > 0 {
                    let k = pclip.frames() - 1;
                    pclip.local.push(pclip.local[k]);
                    pclip.root.push(pclip.root[k]);
                    pclip.contacts.push(pclip.contacts[k]);
                }
                sink.note(&format!(
                    "the partner's {:.1} s of motion in {:.1} s",
                    pclip.frames() as f32 / pclip.fps,
                    t0.elapsed().as_secs_f64(),
                ));
                p.doc.clips.retain(|c| c.name != name);
                p.doc.clips.push(Clip::of(name.clone(), &pclip));
                touched = Some(contacts.iter().map(|c| c.name()).collect::<Vec<_>>());
            }
            if let (Some(t), Some(c)) = (touched, doc.clips.iter_mut().find(|c| c.name == name)) {
                c.touches = t;
            }
        }
    }
    if let Some(w) = &req.wind {
        doc.wind = (w.speed > 0.0).then(|| w.clone());
    }
    if let Some(c) = req.cloth {
        doc.cloth = c;
    }
    let mut opened = open_assets(req, &mut doc)?;
    if let Some(p) = &doc.partner {
        // The partner's own vault assets (none of the request's are its).
        let mut only = req.clone();
        only.assets.clear();
        let mut pd = p.doc.clone();
        opened.extend(open_assets(&only, &mut pd)?);
    }
    let correctives = if doc.clips.is_empty() {
        None
    } else {
        Some(load_correctives(&data).await?)
    };
    sink.check_cancel()?;
    sink.stage(Stage::Bake);
    let t0 = std::time::Instant::now();
    let mut glb = bake(&data, &wheel, &doc, &opened, correctives.as_ref(), &|| {
        sink.check_cancel()
    })?;
    sink.check_cancel()?;
    // The hair's fibers colored so the hair renders as it should look:
    // solved on this bake when the hair changed, then baked with it.
    let key = hair_color::key(&doc);
    if doc.look.hair_gain.as_ref().map(|g| g.key) != Some(key) {
        let t = std::time::Instant::now();
        let baked = doc.look.hair_gain.as_ref().map_or([1.0; 3], |g| g.gain);
        if let Some(gain) = hair_color::solve(&glb, doc.look.hair, baked, sink).await? {
            doc.look.hair_gain = Some(look::HairGain { gain, key });
            glb = bake(&data, &wheel, &doc, &opened, correctives.as_ref(), &|| {
                sink.check_cancel()
            })?;
            sink.note(&format!(
                "hair color solved in {:.1} s (fiber gain {:.2} {:.2} {:.2})",
                t.elapsed().as_secs_f64(),
                gain[0],
                gain[1],
                gain[2]
            ));
        }
    }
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
            ground: r.ground,
            pair: r.pair,
            tint: r.tint,
        };
        // One skin at a time; a mesh again replaces itself.
        doc.assets.retain(|a| {
            let same = a.id == worn.id && a.item == worn.item;
            let other_skin = worn.kind == asset::Kind::Skin && a.kind == asset::Kind::Skin;
            // One object in the hands at a time.
            let other_held = worn.kind == asset::Kind::Held && a.kind == asset::Kind::Held;
            !(same || other_skin || other_held)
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

/// Where a pair touch in a new motion: as given (seen and edited by the
/// user), else the text model's reading of the two motions' descriptions.
async fn touch_reading(
    backend: Option<&Arc<WgpuBackend>>,
    req: &CharacterRequest,
    seed: u64,
    sink: &dyn ProgressSink,
) -> Result<Vec<String>, String> {
    if !req.contacts.is_empty() {
        return Ok(req.contacts.clone());
    }
    let backend = backend.ok_or(NO_DEVICE)?;
    describe::touches(
        backend,
        req.describe_model,
        &req.prompt,
        &req.partner_prompt,
        seed,
        req.budget,
        sink,
    )
    .await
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
    /// A dye over its colors ([`DocAsset::tint`]).
    tint: Option<[u8; 3]>,
    files: &'a dyn asset::Files,
}

/// The least gap (m) between a garment and one worn under it over the same
/// part of the body: a layer of cloth's own thickness.
pub(super) const LAYER_GAP: f64 = 0.003;

/// The parts of the body a cut covers: torso, hips and legs, feet.
fn covers(c: &thinfer_models::character::garment::Cut) -> [bool; 3] {
    use thinfer_models::character::garment::Cut;
    match c {
        Cut::Top { .. } | Cut::Leotard { .. } | Cut::Bra { .. } => [true, false, false],
        Cut::Bottom { .. } | Cut::Skirt { .. } => [false, true, false],
        Cut::Dress { .. } | Cut::Bodysuit | Cut::Overalls { .. } => [true, true, false],
        // Stockings past the knee lie under whatever covers the thighs.
        Cut::Socks { height } if *height > 1.0 => [false, true, true],
        Cut::Socks { .. } | Cut::Shoes { .. } => [false, false, true],
        _ => [false; 3],
    }
}

/// How far (m) from an inner layer's vertex the layer over it is looked
/// for: past it, the outer one does not cover that part (a petticoat below
/// a shorter skirt's hem).
const LAYER_REACH: f64 = 0.02;

/// Each garment's vertices kept under every garment worn over the same part
/// of the body, by at least [`LAYER_GAP`] away from the body: layers a few
/// millimeters apart crossed where one's coarser triangles cut the other's
/// (a petticoat's flecks through a gown). `worn` holds each garment's layer
/// range and parts, in the order worn (first innermost).
fn resolve_layers(
    data: &AnnyData,
    body: &Body,
    layers: &mut [Layer],
    worn: &[(std::ops::Range<usize>, [bool; 3])],
) {
    use thinfer_models::anny::geom::{TriBvh, dot, norm, scale, sub};
    let skin = TriBvh::new(&body.vertices, &data.tris);
    let on = |h: &thinfer_models::anny::geom::Hit, verts: &[V3], tris: &[[u32; 3]]| -> V3 {
        let t = tris[h.tri as usize];
        (0..3).fold([0.0; 3], |p, k| {
            add(p, scale(verts[t[k] as usize], h.bary[k]))
        })
    };
    // Each garment out over what is under it, where it is: at least a
    // cloth's thickness past the inner layer along the way off the skin, in
    // the order worn (each over the inner ones as already moved). A whole
    // garment stood off by the layer under part of it (a blouse's sleeves
    // off the arms for the bra under its body) floated off the skin, seen
    // through sheer cloth as a halo round every limb.
    for (j, (outer, theirs)) in worn.iter().enumerate() {
        for (inner, mine) in &worn[..j] {
            if !(0..3).any(|k| mine[k] && theirs[k]) {
                continue;
            }
            for i in inner.clone() {
                let (iv, it) = (layers[i].positions.clone(), layers[i].tris.clone());
                if it.is_empty() {
                    continue;
                }
                let under = TriBvh::new(&iv, &it);
                for o in outer.clone() {
                    for v in layers[o].positions.iter_mut() {
                        let h = under.nearest(*v);
                        if h.dist > LAYER_REACH {
                            continue;
                        }
                        let i_at = on(&h, &iv, &it);
                        let b = skin.nearest(*v);
                        let away = sub(*v, on(&b, &body.vertices, &data.tris));
                        let n = norm(away);
                        if n < 1e-9 {
                            continue;
                        }
                        let away = scale(away, 1.0 / n);
                        // How far the outer vertex is short of the inner
                        // layer plus a cloth's thickness.
                        let short = dot(sub(i_at, *v), away) + LAYER_GAP;
                        if short > 0.0 {
                            *v = add(*v, scale(away, short));
                        }
                    }
                }
            }
        }
    }
    // Then what is left too close (an outer layer's coarser triangles
    // between its vertices) under it.
    for (j, (outer, theirs)) in worn.iter().enumerate().rev() {
        for (inner, mine) in &worn[..j] {
            if !(0..3).any(|k| mine[k] && theirs[k]) {
                continue;
            }
            for o in outer.clone() {
                let (ov, ot) = (layers[o].positions.clone(), layers[o].tris.clone());
                if ot.is_empty() {
                    continue;
                }
                let over = TriBvh::new(&ov, &ot);
                for i in inner.clone() {
                    for v in layers[i].positions.iter_mut() {
                        let h = over.nearest(*v);
                        if h.dist > LAYER_REACH {
                            continue;
                        }
                        let o_at = on(&h, &ov, &ot);
                        let b = skin.nearest(*v);
                        let away = sub(*v, on(&b, &body.vertices, &data.tris));
                        let n = norm(away);
                        if n < 1e-9 {
                            continue;
                        }
                        let away = scale(away, 1.0 / n);
                        // How far the inner vertex stands out past the outer
                        // layer less a cloth's thickness.
                        let past = dot(sub(*v, o_at), away) + LAYER_GAP;
                        if past > 0.0 {
                            *v = sub(*v, scale(away, past));
                        }
                    }
                }
            }
        }
    }
}

/// `tint` (sRGB) multiplied into `l`'s base color (linear).
fn dye(l: &mut Layer, tint: Option<[u8; 3]>) {
    if let Some(t) = tint {
        for (c, v) in l.look.material.color.iter_mut().zip(t) {
            *c *= (v as f32 / 255.0).powf(2.2);
        }
    }
}

/// Vault assets as zips over their opened bytes.
type Zips<'a> = std::collections::HashMap<&'a str, thinfer_core::format::zip::ZipArchive<'a>>;

/// MakeHuman asset categories inside the mouth.
const MOUTH_PARTS: [&str; 2] = ["teeth", "tongue"];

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
            tint: a.tint,
            files,
        });
    }
    // Items no longer in the stock set (older characters' stock hair, now
    // procedural) are skipped. The mouth is worn by every character.
    let mouth = stock::MOUTH.map(String::from);
    for item in doc
        .stock
        .iter()
        .filter(|i| stock::is_stock(i))
        .chain(mouth.iter())
    {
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
                tint: None,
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
        "hair" if w.stock => Some(fiber_albedo(doc.look.hair, &doc.look)),
        "eyebrows" if w.stock => Some(doc.look.brow()),
        "eyelashes" if w.stock => Some([24, 18, 16]),
        _ => None,
    };
    let mut l = asset::mesh(w.files, &w.item, data, body, color)?;
    let m = &mut l.look.material;
    if MOUTH_PARTS.contains(&w.category.as_str()) {
        // Wet: enamel and the tongue under a film of saliva (MakeHuman's
        // phong and litsphere terms do not carry over to PBR).
        m.roughness = if w.category == "teeth" { 0.3 } else { 0.45 };
        m.metallic = 0.0;
        m.clearcoat = Some(0.08);
    }
    if w.category == "eyelashes" {
        // Fine dark fibers: no glints off the cards.
        m.roughness = 0.9;
        m.specular = Some(0.15);
    }
    if ["hair", "eyebrows"].contains(&w.category.as_str()) {
        // MakeHuman hair is tuned for a litsphere: as PBR its shininess
        // reads as plastic.
        hair_fibers(m, fiber_albedo(doc.look.hair, &doc.look));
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

/// The length (m) of the hairs painted along the hairline: a fine hair's
/// straight run, at most a quarter of its curl's turn (straight 8 mm hairs
/// drew coily hair's hairline as a straight fringe over the forehead).
fn hairline_streak(curl: f64) -> f64 {
    const STRAIGHT: f64 = 0.008;
    if curl > 0.0 {
        STRAIGHT.min(0.25 * thinfer_models::character::hair::curl_size(curl).0)
    } else {
        STRAIGHT
    }
}

/// A fiber's own color for hair seen as `seen` (a photo's, a named
/// color): `seen` in linear light times the gain solved by rendering the
/// hair against how it should look ([`hair_color`]); none solved yet, the
/// fiber is `seen`. Layered fibers shadow each other and pass light on
/// through the volume, by amounts that vary with the hair's color, density
/// and style: a single calibrated lift (re-fit at every renderer change)
/// rendered blondes 1.2-2x and grey hair 0.35-1.4x their photos.
fn fiber_albedo(seen: [u8; 3], look: &look::Look) -> [u8; 3] {
    let gain = look.hair_gain.as_ref().map_or([1.0; 3], |g| g.gain);
    let c: [f32; 3] = std::array::from_fn(|k| (seen[k] as f32 / 255.0).powf(2.2) * gain[k]);
    let top = c.iter().copied().fold(0.0, f32::max);
    let fit = if top > HAIR_CEILING.powf(2.2) {
        HAIR_CEILING.powf(2.2) / top
    } else {
        1.0
    };
    c.map(|v| {
        ((v * fit).powf(1.0 / 2.2) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8
    })
}

/// Per channel, the factor [`fiber_albedo`] raises `seen` by (linear).
fn fiber_gain(seen: [u8; 3], look: &look::Look) -> [f32; 3] {
    let lin = |v: u8| (v as f32 / 255.0).powf(2.2);
    let f = fiber_albedo(seen, look);
    std::array::from_fn(|k| lin(f[k]) / lin(seen[k]).max(1e-4))
}

/// The mean factor [`fiber_albedo`] raises the hair's own color by (linear).
fn scatter_gain(look: &look::Look) -> f32 {
    let lin = |c: [u8; 3]| -> f32 { c.iter().map(|&v| (v as f32 / 255.0).powf(2.2)).sum() };
    lin(fiber_albedo(look.hair, look)) / lin(look.hair).max(1e-6)
}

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
    cancel: Cancel,
) -> Result<Vec<u8>, String> {
    let Some(p) = &doc.partner else {
        return bake_one(data, wheel, doc, opened, correctives, None, cancel);
    };
    use thinfer_models::character::duet;
    // A pair: both bodies' clips held together, each baked on its frames,
    // the two as one GLB (the clips matched by position, named as the
    // lead's).
    let parse = |list: &[String]| {
        list.iter()
            .map(|c| duet::Contact::parse(c))
            .collect::<Result<Vec<_>, _>>()
    };
    let lead = Rest::new(data, doc.body(data)?);
    let partner = Rest::new(data, p.doc.body(data)?);
    let mut lead_clips = clip_frames(doc, &lead)?;
    let mut partner_clips = clip_frames(&p.doc, &partner)?;
    if lead_clips.len() != partner_clips.len() {
        return Err(format!(
            "a pair needs a clip each: {} for the character, {} for the partner",
            lead_clips.len(),
            partner_clips.len()
        ));
    }
    for ((a, b), clip) in lead_clips
        .iter_mut()
        .zip(partner_clips.iter_mut())
        .zip(&doc.clips)
    {
        // A clip's own touches, else the pair's from before clips had them.
        let contacts = parse(if clip.touches.is_empty() {
            &p.contacts
        } else {
            &clip.touches
        })?;
        let n = a.frames.len().min(b.frames.len());
        a.frames.truncate(n);
        b.frames.truncate(n);
        a.face.truncate(n);
        b.face.truncate(n);
        b.name = a.name.clone();
        let got = duet::pair(
            data,
            &lead.body,
            &partner.body,
            &mut a.frames,
            &mut b.frames,
            &contacts,
            a.fps as f64,
        )?;
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            frames = n,
            turn = got.turn,
            spacing = ?got.spacing,
            miss = ?got.miss,
            inside = ?got.inside,
            clearance = got.clearance,
            "character: pair held together"
        );
    }
    let a = bake_one(
        data,
        wheel,
        doc,
        opened,
        correctives,
        Some(lead_clips),
        cancel,
    )?;
    let b = bake_one(
        data,
        wheel,
        &p.doc,
        opened,
        correctives,
        Some(partner_clips),
        cancel,
    )?;
    merge::merge(&a, &b)
}

/// A front panel's field over a garment's vertices: positive on the panel,
/// zero on its seam. The panel is an oval on the torso's front: its
/// half-height from the hip joints to the base of the neck, its half-width
/// the turn around the torso's axis (hips to neck) from straight ahead to
/// halfway round to the side, so it follows the body's own width.
fn panel_field(
    data: &AnnyData,
    body: &thinfer_models::anny::model::Body,
    anchor: &[Vec<(u32, f64)>],
) -> Vec<f64> {
    let bone = |n: &str| data.bone_labels.iter().position(|b| b == n);
    let (Some(hips), Some(hip), Some(neck)) = (bone("Hips"), bone("LeftLeg"), bone("Neck1")) else {
        return vec![-1.0; anchor.len()];
    };
    let (lo, hi) = (body.heads[hip][2], body.heads[neck][2]);
    let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
    let (base, top) = (body.heads[hips], body.heads[neck]);
    let width = std::f64::consts::FRAC_PI_4;
    anchor
        .iter()
        .map(|a| {
            let on: f64 = a.iter().map(|&(_, w)| w).sum();
            if a.is_empty() || on <= 0.0 {
                return -1.0;
            }
            // Where the vertex sits on the body.
            let q = a.iter().fold([0.0; 3], |q, &(v, w)| {
                let s = body.vertices[v as usize];
                [
                    q[0] + s[0] * w / on,
                    q[1] + s[1] * w / on,
                    q[2] + s[2] * w / on,
                ]
            });
            // The torso's axis at its height; the rest body faces -Y.
            let t = ((q[2] - base[2]) / (top[2] - base[2]).max(1e-9)).clamp(0.0, 1.0);
            let axis = [0, 1, 2].map(|k| base[k] + (top[k] - base[k]) * t);
            let turn = (q[0] - axis[0]).abs().atan2(axis[1] - q[1]);
            let (x, z) = (turn / width, (q[2] - mid) / half);
            1.0 - (x * x + z * z).sqrt()
        })
        .collect()
}

/// A clip's name, rate and per-frame bone deltas.
/// Cancellation polled between a bake's steps: `Err` stops it.
type Cancel<'a> = &'a dyn Fn() -> Result<(), String>;

/// A character's clips on its body.
fn clip_frames(doc: &Doc, r: &Rest) -> Result<Vec<ClipFrames>, String> {
    doc.clips
        .iter()
        .map(|c| {
            Ok(ClipFrames {
                name: c.name.clone(),
                fps: c.fps,
                frames: r.retarget(&c.motion()?),
                face: c.face()?,
            })
        })
        .collect()
}

/// Bake one character, its clips' frames given (a pair's, held together)
/// or its own.
fn bake_one(
    data: &AnnyData,
    wheel: &[u8],
    doc: &Doc,
    opened: &Opened,
    correctives: Option<&thinfer_models::character::correctives::Correctives>,
    frames: Option<Vec<ClipFrames>>,
    cancel: Cancel,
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
    // A stock skin (the default, chosen for the body) at one even tone; a
    // vault skin, the user's choice, as it is.
    let skin = worn
        .iter()
        .find(|w| w.item.kind == asset::Kind::Skin)
        .map(|w| {
            let mut s = asset::skin(w.files, &w.item)?;
            if w.stock {
                s.diffuse = look::even_tone(&s.diffuse);
            }
            Ok::<_, String>(s)
        })
        .transpose()?;
    cancel()?;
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
    // Worn hair meshes shade the skin they lie on (per vertex, smoothed);
    // the procedural hairline at each texel itself (interpolated from the
    // vertices, its edge followed the large temple triangles: angular
    // shards of painted hair below the hair).
    let mesh_scalp = hair_mesh
        .is_some()
        .then(|| scalp_coverage(data, &body, under_mesh));
    let by_vertex = |t: &thinfer_models::character::surface::Texel| {
        mesh_scalp.as_ref().map_or(0.0, |s| {
            let tri = data.tris[t.tri as usize];
            (0..3).map(|c| t.w[c] * s[tri[c] as usize]).sum::<f64>()
        })
    };
    let by_texel = |t: &thinfer_models::character::surface::Texel| under_line(t.p, t.n);
    let scalp: Option<&dyn Fn(&thinfer_models::character::surface::Texel) -> f64> =
        if mesh_scalp.is_some() {
            Some(&by_vertex)
        } else if hairline.is_some() {
            Some(&by_texel)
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
    let rim_points: Vec<V3> =
        thinfer_models::character::eye_tissue::rims(data, &body.vertices, &eyes)
            .iter()
            .flatten()
            .flat_map(|r| r.upper.iter().chain(&r.lower))
            .map(|&v| body.vertices[v as usize])
            .collect();
    let tex = look::paint(
        wheel,
        &painted,
        data,
        &atlas,
        &texels,
        &eyes,
        face,
        scalp,
        hairline_streak(doc.hair.as_ref().map_or(0.0, |h| h.curl)),
        skin.as_ref(),
        relief.as_ref().map(|(img, _)| img),
        &{
            // The body's own fat over an average body's, and the photos'
            // neck tissue past the model's over the neck.
            let mut fat = definition::fat_excess(data, &doc.shape()?)?;
            let neck = definition::bone_share(data, "neck");
            for (f, n) in fat.iter_mut().zip(&neck) {
                *f += doc.neck_fat * n;
            }
            fat
        },
        &thinfer_models::anny::geom::TriBvh::new(&body.vertices, &data.tris),
        &rim_points,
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
    // The eyes' wet tissue (waterline, caruncle) in the lips' mucosa color.
    let mucosa = look::lip_color(&doc.look).map(|c| c.powf(2.2));
    layers.extend(thinfer_models::character::eye_tissue::layers(
        data,
        &body.vertices,
        &eyes,
        mucosa,
    ));
    // Clothing hides the skin it covers (nothing pokes through in motion).
    let clothe = |mut l: Layer| -> Layer {
        l.hides = thinfer_models::character::covered(data, &body, &l, COVER_GAP);
        l
    };
    // Worn meshes that may hang off the body (a costume's tail), which a
    // joint chain swings.
    let mut worn_meshes: Vec<usize> = Vec::new();
    for (w, mut l) in fitted {
        dye(&mut l, w.tint);
        // Hair-like cards and the mouth's parts (inside the lips) neither
        // hang nor cover skin.
        let hair_like = ["hair", "eyebrows", "eyelashes"].contains(&w.category.as_str())
            || MOUTH_PARTS.contains(&w.category.as_str());
        if !hair_like {
            worn_meshes.push(layers.len());
        }
        // Opaque meshes get the body's smoothing (and cover skin); alpha
        // cards stay as made.
        layers.push(if l.look.material.alpha == "OPAQUE" {
            // An asset's own delete list (made for this topology) is exact;
            // only assets without one get the measured cover.
            let authored = !l.hides.is_empty();
            let l = l.subdivided();
            if hair_like || authored { l } else { clothe(l) }
        } else {
            l
        });
    }
    cancel()?;
    // A ponytail's cards layer and its tail, which a joint chain swings.
    let mut tailed: Option<(usize, thinfer_models::character::hair::Tail)> = None;
    // Loose long hair's cards layer, its hang line and the head's axis.
    let mut hanging: Option<(usize, f64, (V3, V3))> = None;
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
            let fiber = fiber_albedo(doc.look.hair, &doc.look);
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
            if let Some(mut l) = h.band {
                // The everyday elastic: black fabric over rubber, a soft sheen.
                l.look = Slot {
                    material: Material {
                        name: l.name.clone(),
                        color: [0.015, 0.015, 0.016, 1.0],
                        roughness: 0.6,
                        ..Material::default()
                    },
                    texture: None,
                    normal: None,
                    roughness: None,
                };
                layers.push(l);
            }
            if h.cards.is_some()
                && let Some(t) = h.tail
            {
                // The cards go in next.
                tailed = Some((layers.len(), t));
            }
            if h.cards.is_some()
                && let Some((z, head)) = h.hang
            {
                hanging = Some((layers.len(), z, head));
            }
            if let Some(mut l) = h.cards {
                let mut material = Material {
                    name: l.name.clone(),
                    alpha: "MASK",
                    ..Material::default()
                };
                hair_fibers(&mut material, doc.look.hair);
                // The cards' tangents (and UV u) run across their strands:
                // the highlight spreads across them, a band around the head.
                // Rotation 0 keeps importers that derive tangents (from UVs,
                // or Blender's default around the vertical) on the same
                // direction.
                material.anisotropy = Some((HAIR_ANISOTROPY, 0.0));
                // The curl's size, for renderers that grow fibers around the
                // cards' strands: each fiber coils on its own (the cards'
                // own helix is drawn per lock, too coarse for coils).
                // The hair as seen (what any renderer draws the cards in);
                // the fiber's own raise over it is for fiber renderers only
                // (`hairFiberGain`): baked into the texture, other engines
                // drew dark hair grey.
                let palette: Vec<[u8; 3]> = doc.look.hair_palette.clone();
                let mut extras = serde_json::Map::new();
                if style.curl > 0.0 {
                    // Radius 0: the strands draw the curl, the fibers follow.
                    let (period, radius) = hair::curl_size(style.curl);
                    let radius = if hair::fibers_coil(style) {
                        radius
                    } else {
                        0.0
                    };
                    extras.insert(
                        "hairCurl".into(),
                        serde_json::json!({"period": period, "radius": radius}),
                    );
                }
                // The photo's strand colors (linear), for renderers that
                // grow fibers: each fiber its own (the cards' texture draws
                // them per strand; a lock's fibers took its mean, so
                // salt-and-pepper hair rendered one flat grey).
                // How far the fiber color is raised over the hair's own,
                // for renderers that tint light crossing a fiber by the
                // latter (the raise stands for many scatterings).
                extras.insert(
                    "hairScatterGain".into(),
                    serde_json::json!(scatter_gain(&doc.look)),
                );
                extras.insert(
                    "hairFiberGain".into(),
                    serde_json::json!(fiber_gain(doc.look.hair, &doc.look)),
                );
                if !palette.is_empty() {
                    let lin: Vec<[f32; 3]> = palette
                        .iter()
                        .map(|c| c.map(|v| (v as f32 / 255.0).powf(2.2)))
                        .collect();
                    extras.insert("hairPalette".into(), serde_json::json!(lin));
                }
                if !extras.is_empty() {
                    material.extras = Some(serde_json::Value::Object(extras));
                }
                l.look = Slot {
                    material,
                    texture: Some(outfit::hair_card_texture(
                        doc.look.hair,
                        &palette,
                        &doc.look.hair_locks,
                    )?),
                    normal: None,
                    roughness: None,
                };
                layers.push(l);
            }
        }
    }
    cancel()?;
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
        // Each card's color: the hair's share of the face texture's (the
        // photos') where it roots, as seen, linear. A texel
        // of density d is d hair over (1 - d) skin: unmixed, the hair's
        // color, trusted as far as the texel is hair (else the beard's).
        // Taken whole, sparse edges grew skin-colored (orange, grey) hairs.
        let (face_rgb, _) = fi.decode()?;
        let lin = |c: [u8; 3]| c.map(|v| (v as f64 / 255.0).powf(2.2));
        let skin = lin(doc.look.skin);
        let beard = lin(fi.beard_color.unwrap_or(doc.look.hair));
        let colors: Vec<[f64; 3]> = texels
            .iter()
            .zip(&density)
            .map(|(t, &d)| {
                let inside = t.sheet == Sheet::Head
                    && (fi.x..fi.x + fi.w).contains(&t.x)
                    && (fi.y..fi.y + fi.h).contains(&t.y);
                if !inside {
                    return [0.0; 3];
                }
                let seen = lin(face_rgb.get_pixel(t.x - fi.x, t.y - fi.y).0);
                let hair: [u8; 3] = std::array::from_fn(|c| {
                    let unmixed = if d > 0.0 {
                        ((seen[c] - (1.0 - d) * skin[c]) / d).clamp(0.0, 1.0)
                    } else {
                        beard[c]
                    };
                    let v = beard[c] + d * (unmixed - beard[c]);
                    (v.powf(1.0 / 2.2) * 255.0).round() as u8
                });
                lin(hair)
            })
            .collect();
        let built = thinfer_models::character::beard::build(
            data, &body, &atlas, &texels, &density, &colors, 11,
        );
        if let Some(mut l) = built {
            // As seen, like the head's cards; fiber renderers raise it.
            let color = fi.beard_color.unwrap_or(doc.look.hair);
            let mut material = Material {
                name: l.name.clone(),
                alpha: "MASK",
                extras: Some(serde_json::json!({
                    "hairFiberGain": fiber_gain(color, &doc.look),
                })),
                ..Material::default()
            };
            hair_fibers(&mut material, color);
            // Fiber hair like the head's (its highlight across the strands):
            // a renderer growing fibers on the head hair grows them here too
            // (cards alone were dropped beside fibers, the beard only paint).
            material.anisotropy = Some((HAIR_ANISOTROPY, 0.0));
            l.look = Slot {
                material,
                // Neutral strands: the cards' vertex colors carry the color.
                texture: Some(outfit::hair_card_texture([255; 3], &[], &[])?),
                normal: None,
                roughness: None,
            };
            layers.push(l);
        }
    }
    // The layers a skirt rig swings (skirts' and dresses', a petticoat
    // under a gown included) and their flares, in the order worn.
    let mut skirted: Vec<(usize, f64)> = Vec::new();
    // The outermost skirt's layers (every piece of it: a dress with a front
    // panel is two) and its flare: the rig is fitted to them all (fitted to
    // its last piece alone, a panel's front, the back's sectors were empty
    // and no rig was built), its flare and its cloth's areal density.
    let mut outer_skirt: Option<(std::ops::Range<usize>, f64, f64)> = None;
    // The body cloth rests on (its rest skin).
    use thinfer_models::character::cloth;
    let body_normals = thinfer_models::character::vertex_normals(&body.vertices, &data.tris);
    let collider = cloth::Collider::new(&body.vertices, &body_normals, &data.tris);
    // The ground under the soles (floor-length cloth rests on it).
    let floor = body
        .vertices
        .iter()
        .map(|p| p[2])
        .fold(f64::INFINITY, f64::min);
    // Each garment's layers and the parts it covers, in the order worn.
    let mut worn_layers: Vec<(std::ops::Range<usize>, [bool; 3])> = Vec::new();
    // The layers whose straps run taut over the shoulders (overalls', and
    // every sleeveless top's, dress's or leotard's that has straps of its
    // own), each with its garment's cut.
    let mut strapped: Vec<(usize, thinfer_models::character::garment::Cut)> = Vec::new();
    // The garments draped as cloth, simulated again through the clips.
    let mut draped_garments: Vec<draped::Draped> = Vec::new();
    // Every garment's layers, in the order worn.
    let mut garment_layers: Vec<std::ops::Range<usize>> = Vec::new();
    for w in &doc.outfit {
        let g: &Garment = &w.garment;
        use thinfer_models::character::garment::Cut;
        // Drapes as cloth (the cloth option): built at the finer resolution
        // a drape folds at.
        let finer = doc.cloth
            && match g.cut {
                Cut::Skirt { .. } | Cut::Dress { .. } => true,
                Cut::Top { ease, .. } => ease > 0.0,
                // Trousers' lengthened legs (lengthen_legs) are laid out
                // for the helper's resolution.
                _ => false,
            };
        let Some(mut b) = thinfer_models::character::garment::build(data, &body, g, finer) else {
            continue;
        };
        let flared = match g.cut {
            Cut::Skirt { flare, .. } | Cut::Dress { flare, .. } => Some(flare),
            _ => None,
        };
        // How its cloth moves in clips, when draped: free below a height
        // (z; of what hangs only, or of all its cloth), slack or as cut,
        // and kept this far off the body.
        let mut in_motion: Option<(f64, bool, bool, f64)> = None;
        // As cloth: hung from the hips down (the skirt rig's hold), resting
        // on the body.
        if doc.cloth && flared.is_some() {
            let held = thinfer_models::character::garment::waistband(data, &body)
                - thinfer_models::character::skirt::HOLD;
            // A dress's skirt hangs over its own bodice, a layer out.
            let clear = match g.cut {
                Cut::Dress { .. } => g.offset + LAYER_GAP,
                _ => g.offset,
            };
            // A still character's cloth takes the wind at rest (shown
            // blown without a motion); a moving one's from the skirt rig.
            let air = match &doc.wind {
                Some(w) if doc.clips.is_empty() => w.rest_air(),
                _ => [0.0; 3],
            };
            cloth::drape(
                &mut b.positions,
                None,
                &b.tris,
                &b.hangs,
                held,
                floor,
                &collider,
                clear,
                air,
                g.areal,
                g.bend,
            );
            in_motion = Some((held, true, false, clear));
            // A dress's bodice under its skirt's waistband lies on the body,
            // a layer in from the band (cut from its own helper, it stood
            // out past the band snugged to the waist: a ledge round it).
            if let Cut::Dress { .. } = g.cut {
                let band = b
                    .positions
                    .iter()
                    .zip(&b.hangs)
                    .filter(|&(_, &h)| h)
                    .map(|(p, _)| p[2])
                    .fold(f64::NEG_INFINITY, f64::max);
                for (p, &h) in b.positions.iter_mut().zip(&b.hangs) {
                    if !h && p[2] < band {
                        let (out, n) = collider.outside(*p);
                        if out > g.offset {
                            for (c, d) in p.iter_mut().zip(n) {
                                *c -= d * (out - g.offset);
                            }
                        }
                    }
                }
            }
            b.follow_rims();
        }
        // As cloth, what lies over the shoulders and the chest is taut:
        // straps, cups and bodices span the hollows (above the collarbone,
        // between the breasts, the crease under them, a cup's sides)
        // instead of following the skin into them; from the waist down
        // the cloth keeps to the body.
        if doc.cloth
            && matches!(
                g.cut,
                Cut::Top { .. }
                    | Cut::Dress { .. }
                    | Cut::Leotard { .. }
                    | Cut::Bra { .. }
                    | Cut::Overalls { .. }
                    | Cut::Bodysuit
            )
        {
            let above = thinfer_models::character::garment::waist(data, &body);
            let neck = thinfer_models::character::garment::against_neck(data, &body);
            let cloth = b.moves_as_cloth();
            let free: Vec<bool> = b
                .positions
                .iter()
                .zip(&cloth)
                .map(|(p, &c)| c && p[2] > above && !neck(p))
                .collect();
            let tris = b.cloth_tris();
            cloth::tauten(&mut b.positions, &tris, &free, &collider, g.offset);
            b.follow_rims();
        }
        // An eased top as cloth: cut to the body's surface (the same cut
        // at ease 0), hung from the bust. The length its pattern has over
        // the hollows it now spans (under the bust, the small of the back,
        // the waist) is slack: it falls and folds where it rests.
        if doc.cloth
            && let Cut::Top { ease, .. } = g.cut
            && ease > 0.0
        {
            let mut cut = g.clone();
            if let Cut::Top { ease, .. } = &mut cut.cut {
                *ease = 0.0;
            }
            let pattern = thinfer_models::character::garment::build(data, &body, &cut, finer)
                .filter(|p| p.positions.len() == b.positions.len());
            if let Some(pattern) = pattern {
                let held = thinfer_models::character::garment::bust(data, &body)[2];
                let cloth = b.moves_as_cloth();
                let hangs: Vec<bool> = b
                    .positions
                    .iter()
                    .zip(&cloth)
                    .map(|(p, &c)| c && p[2] < held)
                    .collect();
                cloth::drape(
                    &mut b.positions,
                    Some(&pattern.positions),
                    &b.tris,
                    &hangs,
                    held,
                    floor,
                    &collider,
                    g.offset,
                    [0.0; 3],
                    g.areal,
                    g.bend,
                );
                b.follow_rims();
                in_motion = Some((held, false, true, g.offset));
            }
        }
        // Trousers past the ankle as cloth: below the knee they fall over
        // the feet to the floor.
        if doc.cloth
            && let Some((below, knee, rest)) =
                thinfer_models::character::garment::lengthen_legs(data, &body, g, &mut b)
        {
            cloth::drape(
                &mut b.positions,
                Some(&rest),
                &b.tris,
                &below,
                knee,
                floor,
                &collider,
                g.offset,
                [0.0; 3],
                g.areal,
                g.bend,
            );
            b.follow_rims();
            in_motion = Some((knee, false, true, g.offset));
        }
        let first_layer = layers.len();
        let (mut cloth_masks, mut free_masks) = (Vec::new(), Vec::new());
        let garment_parts = covers(&g.cut);
        // The fabric repeats a tile of its own physical size over the
        // garment (the sampler wraps), so its weave or print keeps its
        // detail however large the garment is.
        let scale = thinfer_models::character::garment::uv_scale(&b);
        let repeat = scale / outfit::TILE;
        let uvs = |b: &thinfer_models::character::garment::Built| -> Vec<[f64; 2]> {
            b.uvs
                .iter()
                .map(|&[u, v]| [u * repeat, v * repeat])
                .collect()
        };
        // A front panel is a piece of its own, sewn in: the garment cut
        // along the panel's seam, the panel in the accent cloth.
        let mut whole = w.fabric.clone();
        whole.panel = false;
        // Open cloth (lace, fishnet): its straps, ties and edges solid
        // elastic, a piece of their own (in the open pattern they were
        // holes held by threads).
        let open = w.fabric.pattern.open();
        let (b, trim) = if open {
            let field = b.trim.clone();
            let (trim, cloth) = b.split(&field);
            (cloth, Some(trim))
        } else {
            (b, None)
        };
        let mut pieces = if w.fabric.panel {
            let (on, off) = b.split(&panel_field(data, &body, &b.anchor));
            let mut accent = whole.clone();
            accent.color = w.fabric.accent;
            vec![
                (g.name.clone(), whole.clone(), off),
                (format!("{} panel", g.name), accent, on),
            ]
        } else {
            vec![(g.name.clone(), whole.clone(), b)]
        };
        if let Some(t) = trim {
            let mut solid = whole;
            solid.pattern = outfit::Pattern::Satin;
            pieces.push((format!("{} trim", g.name), solid, t));
        }
        for (name, fabric, b) in pieces {
            if b.tris.is_empty() {
                continue;
            }
            let (png, material) = outfit::texture(&fabric, &name)?;
            if let Some((held, hung_only, _, _)) = in_motion {
                let cloth = b.moves_as_cloth();
                free_masks.push(
                    b.positions
                        .iter()
                        .zip(&cloth)
                        .zip(&b.hangs)
                        .map(|((p, &c), &h)| c && (h || !hung_only) && p[2] < held)
                        .collect(),
                );
                cloth_masks.push(cloth);
            }
            let l = Layer {
                motion: None,
                name,
                uvs: uvs(&b),
                normals: b.normals(),
                positions: b.positions,
                colors: Vec::new(),
                tris: b.tris,
                skin: b.skin,
                tangents: Vec::new(),
                anchor: b.anchor,
                hides: b.hides,
                look: Slot {
                    material,
                    texture: Some(png),
                    normal: None,
                    roughness: None,
                },
            };
            // Sheer or open cloth shows the skin under it: none is hidden.
            layers.push(if fabric.sheer > 0.0 || open {
                Layer {
                    hides: Vec::new(),
                    ..l
                }
            } else if matches!(g.cut, thinfer_models::character::garment::Cut::Hair { .. }) {
                l
            } else {
                clothe(l)
            });
        }
        if let Some((_, _, slack, clear)) = in_motion
            && first_layer < layers.len()
        {
            draped_garments.push(draped::Draped {
                layers: first_layer..layers.len(),
                cloth: cloth_masks,
                free: free_masks,
                slack,
                clear,
                areal: g.areal,
                bend: g.bend,
            });
        }
        if first_layer < layers.len() {
            garment_layers.push(first_layer..layers.len());
        }
        strapped.extend((first_layer..layers.len()).map(|i| (i, g.cut.clone())));
        if let Some(flare) = flared {
            skirted.extend((first_layer..layers.len()).map(|i| (i, flare)));
            outer_skirt = Some((first_layer..layers.len(), flare, g.areal));
        }
        if garment_parts.iter().any(|&c| c) {
            worn_layers.push((first_layer..layers.len(), garment_parts));
        }
    }
    cancel()?;
    resolve_layers(data, &body, &mut layers, &worn_layers);
    let mut r = Rest::new(data, body);
    let mut clips: Vec<ClipFrames> = match frames {
        Some(f) => f,
        None => clip_frames(doc, &r)?,
    };
    // Accessories worn on the head sit on what is there (skin and hair).
    let worn_on_head: Vec<&Wearing> = worn
        .iter()
        .filter(|w| w.item.kind == asset::Kind::Worn)
        .collect();
    if !worn_on_head.is_empty() {
        let head = data
            .bone_labels
            .iter()
            .position(|b| b == "Head")
            .map(|h| h as u32);
        let headed = |s: &[(u32, f32)]| s.iter().any(|&(b, w)| Some(b) == head && w > 0.5);
        let mut on: Vec<V3> = r
            .body
            .vertices
            .iter()
            .zip(&data.skin)
            .filter(|(_, s)| headed(s))
            .map(|(p, _)| *p)
            .collect();
        for l in &layers {
            on.extend(
                l.positions
                    .iter()
                    .zip(&l.skin)
                    .filter(|(_, s)| headed(s))
                    .map(|(p, _)| *p),
            );
        }
        for w in worn_on_head {
            let mut ls = asset::on_head(w.files, &w.item, data, &on)?;
            ls.iter_mut().for_each(|l| dye(l, w.tint));
            layers.extend(ls);
        }
    }
    // A held object: in the lead hand (nearer its working end, as the motion
    // holds it), the other hand on its second grip.
    if let Some(w) = worn.iter().find(|w| w.item.kind == asset::Kind::Held) {
        use thinfer_models::character::held;
        let all: Vec<Vec<Rigid>> = clips
            .iter()
            .flat_map(|c| c.frames.iter().cloned())
            .collect();
        let side = held::lead_hand(data, &r.body, &all);
        let mut h = asset::held(w.files, &w.item, data, &r.body, side)?;
        h.layers.iter_mut().for_each(|l| dye(l, w.tint));
        let worn_as = doc.assets.iter().find(|a| a.kind == asset::Kind::Held);
        let ground = worn_as.is_some_and(|a| a.ground);
        // A pair: the same object in the other hand too, each hand holding
        // its own.
        let pair = if worn_as.is_some_and(|a| a.pair) {
            if h.left.is_some() {
                return Err(format!(
                    "{}: a two-handed object cannot be held as a pair",
                    w.item.name()
                ));
            }
            let mut p = asset::held(w.files, &w.item, data, &r.body, side.other())?;
            p.layers.iter_mut().for_each(|l| dye(l, w.tint));
            Some(p)
        } else {
            None
        };
        for c in &mut clips {
            held::hold(
                data,
                &r.body,
                &mut c.frames,
                side,
                h.left,
                h.reach,
                h.upper,
                ground,
                &h.tool,
            );
            if let Some(p) = &pair {
                held::hold(
                    data,
                    &r.body,
                    &mut c.frames,
                    side.other(),
                    None,
                    p.reach,
                    p.upper,
                    ground,
                    &p.tool,
                );
            }
        }
        layers.extend(h.layers);
        if let Some(p) = pair {
            layers.extend(p.layers.into_iter().map(|mut l| {
                l.name = format!("{} ({})", l.name, side.other().name());
                l
            }));
        }
    }
    cancel()?;
    // The air the hair and clothing move in, per clip and frame: the wind
    // gusting as it does at the hips' height above the floor, its gusts
    // drawn by the clip's name (the same clip gusts the same each bake).
    let gust_height = data
        .bone_labels
        .iter()
        .position(|b| b == "Hips")
        .map(|h| {
            let floor = r
                .body
                .vertices
                .iter()
                .map(|v| v[2])
                .fold(f64::INFINITY, f64::min);
            r.body.heads[h][2] - floor
        })
        // (No hips bone: an adult's hips stand about a meter up.)
        .unwrap_or(1.0);
    let air = |name: &str, fps: f32, frames: &[Vec<Rigid>]| -> Vec<V3> {
        match (&doc.wind, frames.first()) {
            (Some(w), Some(first)) => {
                let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                    (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
                });
                thinfer_models::character::wind::gusts(
                    w.air(data, &r.body, first),
                    gust_height,
                    frames.len(),
                    fps,
                    seed,
                )
            }
            _ => vec![[0.0; 3]; frames.len()],
        }
    };
    // A skirt hangs from hinges of its own, swung clear of the legs and
    // flared by a spin.
    let mut added = Vec::new();
    if let Some((i, tail)) = &tailed {
        use thinfer_models::character::tail::TailRig;
        if let Some(rig) = TailRig::new(data, &r.body, tail) {
            let first = (data.bone_count() + added.len()) as u32;
            let l = &mut layers[*i];
            rig.skin(&l.positions, &mut l.skin, first);
            let posed: Vec<Vec<Vec<Rigid>>> = clips
                .iter()
                .map(
                    |ClipFrames {
                         name, fps, frames, ..
                     }| {
                        rig.animate(data, &r.body, frames, *fps, &air(name, *fps, frames))
                    },
                )
                .collect();
            for (k, rest) in rig.rest().into_iter().enumerate() {
                added.push(thinfer_models::character::AddedJoint {
                    name: format!("ponytail_{k:02}"),
                    parent: rig.parent,
                    rest,
                    frames: posed
                        .iter()
                        .map(|c| c.iter().map(|f| f[k]).collect())
                        .collect(),
                });
            }
        }
    }
    for &i in &worn_meshes {
        use thinfer_models::character::tail::{TailRig, hung_line};
        let l = &mut layers[i];
        let Some((line, radius)) = hung_line(&r.body, &l.positions) else {
            continue;
        };
        let Some(rig) = TailRig::hung(data, &r.body, &line, radius) else {
            continue;
        };
        let first = (data.bone_count() + added.len()) as u32;
        rig.skin(&l.positions, &mut l.skin, first);
        let posed: Vec<Vec<Vec<Rigid>>> = clips
            .iter()
            .map(
                |ClipFrames {
                     name, fps, frames, ..
                 }| {
                    rig.animate(data, &r.body, frames, *fps, &air(name, *fps, frames))
                },
            )
            .collect();
        // How far its tip hangs below where it is fixed, over every frame
        // (negative: above).
        let drops: Vec<f64> = posed
            .iter()
            .flatten()
            .filter_map(|f| Some(f.first()?.t[1] - f.last()?.t[1]))
            .collect();
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            layer = l.name.as_str(),
            joints = rig.points.len(),
            radius,
            least_drop = drops.iter().copied().fold(f64::INFINITY, f64::min),
            most_drop = drops.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            first_drop = drops.first().copied().unwrap_or(0.0),
            last_drop = drops.last().copied().unwrap_or(0.0),
            "character: hung part swings"
        );
        for (k, rest) in rig.rest().into_iter().enumerate() {
            added.push(thinfer_models::character::AddedJoint {
                name: format!("hung_{i}_{k:02}"),
                parent: rig.parent,
                rest,
                frames: posed
                    .iter()
                    .map(|c| c.iter().map(|f| f[k]).collect())
                    .collect(),
            });
        }
    }
    let mut strap_joints = 0;
    for (i, cut) in strapped {
        use thinfer_models::character::{garment, straps::StrapsRig};
        let l = &mut layers[i];
        let (on, neck_y) = match cut {
            garment::Cut::Overalls { .. } => garment::straps(data, &r.body, &l.positions),
            c => match garment::strap_alone(data, &r.body, &c, &l.positions) {
                Some(s) => s,
                None => continue,
            },
        };
        // Outward: from the skin point each vertex was cut from to the
        // vertex (the cloth stands off the skin along it).
        let normals: Vec<V3> = l
            .anchor
            .iter()
            .zip(&l.positions)
            .map(|(a, p)| {
                let q = a.iter().fold([0.0; 3], |q, &(v, w)| {
                    let s = r.body.vertices[v as usize];
                    [q[0] + s[0] * w, q[1] + s[1] * w, q[2] + s[2] * w]
                });
                let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                let m = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-12);
                [d[0] / m, d[1] / m, d[2] / m]
            })
            .collect();
        let front = |p: V3| p[1] < neck_y;
        if l.anchor.len() == l.positions.len()
            && let Some(rig) = StrapsRig::new(data, &l.positions, &l.skin, &normals, on, &front)
        {
            let first = (data.bone_count() + added.len()) as u32;
            rig.skin(&l.positions, &mut l.skin, first);
            let posed: Vec<Vec<Vec<Rigid>>> = clips
                .iter()
                .map(|ClipFrames { frames, .. }| rig.animate(data, &r.body, frames))
                .collect();
            for (k, rest) in rig.rest().into_iter().enumerate() {
                added.push(thinfer_models::character::AddedJoint {
                    name: format!("strap_{:02}", strap_joints + k),
                    parent: rig.chest,
                    rest,
                    frames: posed
                        .iter()
                        .map(|c| c.iter().map(|f| f[k]).collect())
                        .collect(),
                });
            }
            strap_joints += rig.rest().len();
        }
    }
    if let Some((i, hang, head)) = hanging {
        use thinfer_models::character::locks::LocksRig;
        let l = &mut layers[i];
        if let Some(rig) = LocksRig::new(data, &r.body, &l.positions, &l.skin, head, hang) {
            let first = (data.bone_count() + added.len()) as u32;
            rig.skin(&l.positions, &mut l.skin, first);
            // A still character's hair is shown in the wind (as its cloth
            // is): settled to the air at rest, the lean baked into its shape.
            if let Some(w) = doc.wind.as_ref().filter(|_| doc.clips.is_empty()) {
                let poses = rig.settle(&r.body, w.rest_air());
                rig.deform(&poses, l, first);
            }
            let posed: Vec<Vec<Vec<Rigid>>> = clips
                .iter()
                .map(
                    |ClipFrames {
                         name, fps, frames, ..
                     }| {
                        rig.animate(data, &r.body, frames, *fps, &air(name, *fps, frames))
                    },
                )
                .collect();
            for (k, rest) in rig.rest().into_iter().enumerate() {
                added.push(thinfer_models::character::AddedJoint {
                    name: format!("hair_lock_{k:03}"),
                    parent: rig.head,
                    rest,
                    frames: posed
                        .iter()
                        .map(|c| c.iter().map(|f| f[k]).collect())
                        .collect(),
                });
            }
        }
    }
    cancel()?;
    // One rig, the outermost skirt's (worn last), swings every skirt layer:
    // layers rigged apart swung through each other.
    if let Some((outer, flare, areal)) = outer_skirt {
        use thinfer_models::character::skirt::SkirtRig;
        let band = thinfer_models::character::garment::waistband(data, &r.body);
        let positions: Vec<V3> = layers[outer.clone()]
            .iter()
            .flat_map(|l| l.positions.iter().copied())
            .collect();
        let rig = SkirtRig::new(data, &r.body, &positions, band, flare, areal);
        if rig.is_none() {
            tracing::warn!(
                target: thinfer_core::trace::DIAG,
                layer = %layers[outer.start].name,
                "skirt rig not built: the skirt follows the legs"
            );
        }
        if let Some(rig) = rig {
            let first = (data.bone_count() + added.len()) as u32;
            for &(i, _) in &skirted {
                let l = &mut layers[i];
                rig.skin(&l.positions, &mut l.skin, first);
            }
            let posed: Vec<Vec<Vec<Rigid>>> = clips
                .iter()
                .map(
                    |ClipFrames {
                         name, fps, frames, ..
                     }| {
                        rig.animate(data, &r.body, frames, *fps, &air(name, *fps, frames))
                    },
                )
                .collect();
            use thinfer_models::character::skirt::SEGMENTS;
            for (k, rest) in rig.rest().into_iter().enumerate() {
                added.push(thinfer_models::character::AddedJoint {
                    name: format!("skirt_{:02}_{}", k / SEGMENTS, k % SEGMENTS),
                    parent: rig.hips,
                    rest,
                    frames: posed
                        .iter()
                        .map(|c| c.iter().map(|f| f[k]).collect())
                        .collect(),
                });
            }
        }
    }
    cancel()?;
    // The bust's soft tissue swings on springs of its own (the body and
    // what is worn over it): measured against the same body with none.
    if !clips.is_empty() {
        use thinfer_models::character::jiggle::JiggleRig;
        let mut flat = doc.clone();
        flat.phenotypes.insert("cupsize".into(), 0.0);
        flat.local_changes.retain(|k, _| !k.starts_with("breast"));
        if let Some(rig) = JiggleRig::bust(data, &r.body, &flat.body(data)?) {
            let first = (data.bone_count() + added.len()) as u32;
            rig.skin(&mut r.skin, first);
            for l in layers.iter_mut().filter(|l| !l.anchor.is_empty()) {
                rig.skin_anchored(&l.anchor, &mut l.skin, first);
            }
            tracing::info!(
                target: thinfer_core::trace::DIAG,
                masses_kg = ?rig.masses.iter().map(|m| m.mass).collect::<Vec<_>>(),
                "bust rig"
            );
            let posed: Vec<Vec<Vec<Rigid>>> = clips
                .iter()
                .map(|ClipFrames { fps, frames, .. }| rig.animate(data, &r.body, frames, *fps))
                .collect();
            for (k, rest) in rig.rest().into_iter().enumerate() {
                added.push(thinfer_models::character::AddedJoint {
                    name: format!("bust_{k}"),
                    parent: rig.parent,
                    rest,
                    frames: posed
                        .iter()
                        .map(|c| c.iter().map(|f| f[k]).collect())
                        .collect(),
                });
            }
        }
    }
    // Draped cloth through the clips: simulated on the moving body and
    // baked as morph targets over its skinning.
    if doc.cloth && !clips.is_empty() && !draped_garments.is_empty() {
        let airs: Vec<Vec<V3>> = clips
            .iter()
            .map(
                |ClipFrames {
                     name, fps, frames, ..
                 }| air(name, *fps, frames),
            )
            .collect();
        draped::animate(
            data,
            &r,
            &clips,
            &added,
            &mut layers,
            &draped_garments,
            &airs,
            &garment_layers,
            cancel,
        )?;
    }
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
    // A lash, teeth or tongue asset replaces the built-in part.
    let looks: Vec<(&str, Slot)> = looks
        .into_iter()
        .filter(|(name, _)| match *name {
            "eyelashes" => !wears("eyelashes"),
            "teeth_upper" | "teeth_lower" => !wears("teeth"),
            "tongue" => !wears("tongue"),
            _ => true,
        })
        .collect();
    cancel()?;
    // Corrective weights of every clip frame, baked to morph targets.
    let baked = correctives.map(|c| {
        let z: Vec<Vec<Vec<f32>>> = clips
            .iter()
            .map(|ClipFrames { frames, .. }| {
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
        &added,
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
    let pair = s.pair.map(|p| *p).unwrap_or_default();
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
    let voice = s.voice.as_deref().map(|b| decode("voice", b)).transpose()?;
    let seconds = match (s.seconds, &voice) {
        (Some(s), _) => s.into_vec(),
        // Speech sets the clip's length, shared by its sentences.
        (None, Some(v)) => {
            let total = speech_seconds(v)?;
            let n = thinfer_models::kimodo::text::sentences(&s.prompt)
                .len()
                .max(1);
            let each = (total / n as f32).max(0.5);
            if each > motion::MAX_SECONDS {
                return Err(format!(
                    "the voice is {total:.1} s: describe the motion in at least {} sentences \
                     (each is at most {} s)",
                    (total / motion::MAX_SECONDS).ceil(),
                    motion::MAX_SECONDS
                ));
            }
            vec![each]
        }
        (None, None) => vec![motion::DEFAULT_SECONDS],
    };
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
        seconds,
        voice,
        waypoints: s.waypoints.unwrap_or_default(),
        partner: pair
            .partner
            .as_deref()
            .map(|b| decode("partner", b))
            .transpose()?,
        partner_prompt: pair.partner_prompt.unwrap_or_default(),
        contacts: pair.contacts.unwrap_or_default(),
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
                ground: a.ground,
                pair: a.pair,
                tint: a.tint,
            })
            .collect(),
        remove_assets: s.remove_assets.unwrap_or_default(),
        items: s.items.unwrap_or_default(),
        item_name: s.item_name.filter(|n| !n.trim().is_empty()),
        wind: s.wind.map(|w| Wind {
            speed: w.speed.max(0.0),
            from: w.from,
        }),
        cloth: s.cloth,
        reading: s.reading.map(|r| *r),
        garments: s.garments,
        describe_only: s.describe_only.unwrap_or(false),
        views_only: s.views_only.unwrap_or(false),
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
