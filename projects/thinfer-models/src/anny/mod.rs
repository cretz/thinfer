//! Anny parametric human body (naver/anny, Apache-2.0; MakeHuman / MPFB2
//! assets CC0) on NVIDIA's SOMA 77-joint rig, CPU only. Built from the
//! upstream wheel ([`manifest`]), evaluated per character ([`model`]).
//!
//! The rig is the one Kimodo animates (`somaskel77`): bones 1..=77 are
//! Kimodo's joints in order, bone 0 a virtual root at the hips.

pub mod build;
pub mod geom;
pub mod manifest;
pub mod mesh;
pub mod model;

use geom::{M3, V3};

#[derive(Debug)]
pub enum AnnyError {
    /// A packaged asset is missing or malformed.
    Asset(String),
    /// A caller-supplied parameter name or value is invalid.
    Param(String),
}

impl std::fmt::Display for AnnyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Asset(e) => write!(f, "anny asset: {e}"),
            Self::Param(e) => write!(f, "anny parameter: {e}"),
        }
    }
}

impl std::error::Error for AnnyError {}

/// Anny's `PHENOTYPE_VARIATIONS` (order matters: it indexes the masks).
pub const PHENOTYPE_VARIATIONS: [(&str, &[&str]); 9] = [
    ("race", &["african", "asian", "caucasian"]),
    ("gender", &["male", "female"]),
    ("age", &["newborn", "baby", "child", "young", "old"]),
    ("muscle", &["minmuscle", "averagemuscle", "maxmuscle"]),
    ("weight", &["minweight", "averageweight", "maxweight"]),
    ("height", &["minheight", "maxheight"]),
    ("proportions", &["idealproportions", "uncommonproportions"]),
    ("cupsize", &["mincup", "averagecup", "maxcup"]),
    (
        "firmness",
        &["minfirmness", "averagefirmness", "maxfirmness"],
    ),
];

/// The phenotype controls, in Anny's `PHENOTYPE_LABELS` order. All in
/// `[0, 1]`, default 0.5. Age: 0 newborn .. 0.25 baby .. 0.5 child .. 0.75
/// young adult .. 1 old (Anny anchors `-1/3 .. 1`).
pub const PHENOTYPES: [&str; 11] = [
    "gender",
    "age",
    "muscle",
    "weight",
    "height",
    "proportions",
    "cupsize",
    "firmness",
    "african",
    "asian",
    "caucasian",
];

/// ARKit-named face units (Anny `FACIAL_ACTION_LABELS`).
pub const FACIAL_ACTIONS: [&str; 52] = [
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
];

/// A bone's children and their bind-pose offsets in the bone's bind frame.
pub type Children = Vec<(usize, V3)>;

/// The built model (Anny `ModelData` for `rig="soma", topology="anny-full"`).
pub struct AnnyData {
    /// Rest vertices at zero coefficients, Anny frame (Z up, meters).
    pub template: Vec<V3>,
    /// `[C][V][3]` blendshape offsets.
    pub blendshapes: Vec<f32>,
    /// `C` labels: phenotype blocks, then `facial_action:*`, then
    /// `local_change:*` (positive, negative pairs).
    pub labels: Vec<String>,
    /// Per phenotype blendshape, which of the 26 variations it multiplies.
    pub phenotype_masks: Vec<[f64; 26]>,
    /// Local change controls (each drives a +/- blendshape pair).
    pub local_change_labels: Vec<String>,
    pub bone_labels: Vec<String>,
    pub bone_parents: Vec<i32>,
    pub template_heads: Vec<V3>,
    /// `[C][B]` bone origin offsets.
    pub head_blendshapes: Vec<V3>,
    pub orient_template: Vec<M3>,
    /// `[C][B]` orientation covariance offsets.
    pub orient_blendshapes: Vec<M3>,
    /// SOMA T-pose world orientations (the `local-ref` reference frames).
    pub reference: Vec<M3>,
    pub children: Vec<Children>,
    /// Per vertex `(bone, weight)`, weights summing to 1.
    pub skin: Vec<Vec<(u32, f32)>>,
    /// Rendered body triangles (skin, eyes, tongue) and their texture indices.
    pub tris: Vec<[u32; 3]>,
    pub uv_tris: Vec<[u32; 3]>,
    /// Per rendered triangle, its index in [`build::BODY_GROUPS`].
    pub tri_group: Vec<u8>,
    pub uvs: Vec<[f64; 2]>,
    /// The MakeHuman base mesh (helper groups for garments, hair, teeth).
    pub base: mesh::Obj,
}

impl AnnyData {
    pub fn vertex_count(&self) -> usize {
        self.template.len()
    }
    pub fn bone_count(&self) -> usize {
        self.bone_labels.len()
    }
    pub fn blendshape_count(&self) -> usize {
        self.labels.len()
    }
    /// Number of phenotype blendshapes (the leading block).
    pub fn phenotype_blendshapes(&self) -> usize {
        self.phenotype_masks.len()
    }
}
