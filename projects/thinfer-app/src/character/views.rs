//! Face views for the likeness: a single photo sees the face from one side
//! under its own light, so the cheeks, ears, jaw line and under the chin
//! come out smeared or missing. The image-edit model turns the first photo
//! into the same person from other angles under even studio light; the
//! likeness fit then takes them as extra photos (the real photo stays the
//! first). The views live only in RAM for the job.
//!
//! Without photos, a new face starts from a portrait the image model paints
//! from the description (already evenly lit and frontal, so it gets the
//! three-quarter views only).

use crate::model::ImageModelId;
use crate::request::{ImageBytes, ImageFormat, ImageRequest};

use super::CharacterRequest;

/// Views made unless the request says otherwise.
pub const DEFAULT: u32 = 3;
/// Every view there is (both three-quarter views, then the front).
pub const MAX: u32 = 3;
/// View size (px, square).
pub const SIZE: u32 = 1024;
/// The image-edit model that makes the views.
pub const MODEL: ImageModelId = ImageModelId::QwenImageEditRapid;

/// The text-to-image model for portraits.
const PORTRAIT_MODEL: ImageModelId = ImageModelId::ZImageTurboQ4;

const LIGHT: &str = "neutral expression, mouth closed, soft even studio lighting with no shadows, \
plain light grey background, sharp focus, head and shoulders portrait showing the whole head and hair";

/// Views after a portrait: it is already the evenly lit front.
pub const AFTER_PORTRAIT: u32 = 2;

/// A views-only job's result: each view as `[u32 LE byte length][PNG]`, in
/// view order.
pub fn pack(views: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(views.iter().map(|v| v.len() + 4).sum());
    for v in views {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(v);
    }
    out
}

/// The views in a [`pack`]ed result.
pub fn unpack(mut bytes: &[u8]) -> Result<Vec<&[u8]>, String> {
    let mut views = Vec::new();
    while !bytes.is_empty() {
        let (len, rest) = bytes
            .split_first_chunk::<4>()
            .ok_or("face views: truncated length")?;
        let len = u32::from_le_bytes(*len) as usize;
        let view = rest.get(..len).ok_or("face views: truncated view")?;
        views.push(view);
        bytes = &rest[len..];
    }
    Ok(views)
}

/// Every view's prompt, in order (the catalog publishes them).
pub fn prompts() -> Vec<String> {
    (0..MAX).map(prompt).collect()
}

/// The prompt of view `i`, in order: three-quarter left, three-quarter
/// right, front.
fn prompt(i: u32) -> String {
    let pose = match i {
        0 => "head turned 45 degrees to the left, three-quarter view",
        1 => "head turned 45 degrees to the right, three-quarter view",
        _ => "facing the camera straight on",
    };
    format!("The same person from Picture 1, {pose}, {LIGHT}")
}

impl CharacterRequest {
    /// The body part without photos makes a portrait when the character has
    /// no face yet (a new one, or one built without photos or a portrait).
    pub fn portrait_request(&self) -> Option<ImageRequest> {
        let has_face = self
            .base
            .as_deref()
            .and_then(|b| super::Doc::from_glb(b).ok())
            .is_some_and(|d| d.face.is_some());
        if !self.portrait
            || self.export.is_some()
            || self.describe_only
            || self.model.part() != crate::model::CharacterPart::Body
            || !self.refs.is_empty()
            || has_face
        {
            return None;
        }
        let who = if self.prompt.trim().is_empty() {
            "an adult person"
        } else {
            self.prompt.trim()
        };
        // The model's authored size: its VAE decode at 1024 is one long GPU
        // submission (a device loss on a shared 8 GB card); the edit model
        // still makes 1024 views from it.
        let d = PORTRAIT_MODEL.defaults();
        Some(ImageRequest {
            model: PORTRAIT_MODEL,
            prompt: format!(
                "Studio headshot photograph of {who}, facing the camera straight on, {LIGHT}"
            ),
            width: d.width,
            height: d.height,
            steps: d.steps,
            seed: self.seed,
            i8_matmul: true,
            full_precision: false,
            input_images: Vec::new(),
            keep_size: true,
            lora: Vec::new(),
            vault_password: None,
            vault_dir: self.vault_dir.clone(),
            budget: self.budget,
            output: self.output.with_extension("portrait.png"),
            format: ImageFormat::Png,
        })
    }

    /// The image-edit jobs that make this request's face views (none unless
    /// it is a body part with photos and no views were given).
    pub fn view_requests(&self) -> Vec<ImageRequest> {
        if self.export.is_some()
            || self.describe_only
            || self.model.part() != crate::model::CharacterPart::Body
            || self.refs.is_empty()
            || !self.views.is_empty()
        {
            return Vec::new();
        }
        let model = MODEL;
        (0..self.face_views.min(MAX))
            .map(|i| ImageRequest {
                model,
                prompt: prompt(i),
                width: SIZE,
                height: SIZE,
                steps: model.defaults().steps,
                seed: self.seed.map(|s| s.wrapping_add(i as u64)),
                i8_matmul: true,
                full_precision: false,
                input_images: vec![ImageBytes(self.refs[0].0.clone())],
                keep_size: true,
                lora: Vec::new(),
                vault_password: None,
                vault_dir: self.vault_dir.clone(),
                // The job's own budget (serve config / CLI flags), like a
                // plain image job: a smaller one streams the DiT every step.
                budget: self.budget,
                output: self.output.with_extension(format!("view{i}.png")),
                format: ImageFormat::Png,
            })
            .collect()
    }
}
