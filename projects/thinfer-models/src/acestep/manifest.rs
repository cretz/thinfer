//! ACE-Step 1.5 files: the official bf16 safetensors (turbo DiT with its
//! condition encoders, the Oobleck VAE, the caption encoder and the 5 Hz
//! planning LM), each with its own tokenizer where it has one; and the XL
//! turbo DiT sharing the rest (its silence latent is turbo's, bit for bit).

use thinfer_core::manifest::{FileRef, ModelManifest};

/// The official checkpoint.
pub const REPO: &str = "ACE-Step/Ace-Step1.5";
/// The XL turbo DiT (4B) in bf16: the official f32 release
/// (`ACE-Step/acestep-v15-xl-turbo`) rounded to bf16, every tensor equal to
/// that rounding (checked); half the download and host memory.
pub const XL_REPO: &str = "marcorez8/acestep-v15-xl-turbo-bf16";

pub mod role {
    pub const DIT: &str = "acestep/dit";
    pub const VAE: &str = "acestep/vae";
    pub const TEXT: &str = "acestep/text-encoder";
    pub const TEXT_TOKENIZER: &str = "acestep/text-tokenizer";
    pub const LM: &str = "acestep/lm";
    pub const LM_TOKENIZER: &str = "acestep/lm-tokenizer";
    /// The latent of silence the pipeline starts from (`silence_latent.pt`).
    pub const SILENCE: &str = "acestep/silence-latent";
    /// XL turbo's DiT.
    pub const XL_DIT: &str = "acestep/xl-dit";
}

/// What a song without the planning LM reads.
pub const RUNTIME_ROLES: &[&str] = &[
    role::DIT,
    role::VAE,
    role::TEXT,
    role::TEXT_TOKENIZER,
    role::SILENCE,
];

/// What an XL turbo song without the planning LM reads.
pub const XL_RUNTIME_ROLES: &[&str] = &[
    role::XL_DIT,
    role::VAE,
    role::TEXT,
    role::TEXT_TOKENIZER,
    role::SILENCE,
];

/// The planning LM, when a song uses it.
pub const LM_ROLES: &[&str] = &[role::LM, role::LM_TOKENIZER];

pub static MANIFEST: ModelManifest = ModelManifest {
    id: "acestep-1.5-turbo",
    files: &[
        (
            role::DIT,
            FileRef::new(REPO, "acestep-v15-turbo/model.safetensors"),
        ),
        (
            role::SILENCE,
            FileRef::new(REPO, "acestep-v15-turbo/silence_latent.pt"),
        ),
        (
            role::VAE,
            FileRef::new(REPO, "vae/diffusion_pytorch_model.safetensors"),
        ),
        (
            role::TEXT,
            FileRef::new(REPO, "Qwen3-Embedding-0.6B/model.safetensors"),
        ),
        (
            role::TEXT_TOKENIZER,
            FileRef::new(REPO, "Qwen3-Embedding-0.6B/tokenizer.json"),
        ),
        (
            role::LM,
            FileRef::new(REPO, "acestep-5Hz-lm-1.7B/model.safetensors"),
        ),
        (
            role::LM_TOKENIZER,
            FileRef::new(REPO, "acestep-5Hz-lm-1.7B/tokenizer.json"),
        ),
        (role::XL_DIT, FileRef::new(XL_REPO, "model.safetensors")),
    ],
};
