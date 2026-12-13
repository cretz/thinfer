//! MiniMax Music 3 files: the five components as Q8_0 GGUF (language model,
//! depth decoder, flow-matching DiT; the condition encoder and the Flow-VAE
//! decoder ship f32) and the checkpoint's own tokenizer.

use thinfer_core::manifest::{FileRef, ModelManifest};

/// The GGUF conversion of the components.
pub const GGUF_REPO: &str = "ldov/MiniMax-Music3-GGUF";
/// The official checkpoint (tokenizer).
pub const REPO: &str = "MiniMaxAI/MiniMax-Music3";

pub mod role {
    pub const LM: &str = "music/language-model";
    pub const DEPTH: &str = "music/depth-decoder";
    pub const COND: &str = "music/condition-encoder";
    pub const DIT: &str = "music/dit";
    pub const VAE: &str = "music/vae";
    pub const TOKENIZER: &str = "music/tokenizer";
}

pub const RUNTIME_ROLES: &[&str] = &[
    role::LM,
    role::DEPTH,
    role::COND,
    role::DIT,
    role::VAE,
    role::TOKENIZER,
];

pub static MANIFEST: ModelManifest = ModelManifest {
    id: "minimax-music3",
    files: &[
        (
            role::LM,
            FileRef::new(GGUF_REPO, "MiniMax-Music3-language_model-Q8_0.gguf"),
        ),
        (
            role::DEPTH,
            FileRef::new(GGUF_REPO, "MiniMax-Music3-rvq_depth_decoder-Q8_0.gguf"),
        ),
        (
            role::COND,
            FileRef::new(GGUF_REPO, "MiniMax-Music3-condition_encoder-F32.gguf"),
        ),
        (
            role::DIT,
            FileRef::new(GGUF_REPO, "MiniMax-Music3-transformer-Q8_0.gguf"),
        ),
        (
            role::VAE,
            FileRef::new(GGUF_REPO, "MiniMax-Music3-vocoder-F32.gguf"),
        ),
        (
            role::TOKENIZER,
            FileRef::new(REPO, "tokenizer/tokenizer.json"),
        ),
    ],
};
