//! MiniMax Music 3: lyrics + a music description to a song (44.1 kHz stereo).
//!
//! Reference: the diffusers modular pipeline (`MiniMaxMusic3*`, diffusers
//! PR #14456). Stages:
//! - A Qwen3-8B global language model writes one semantic code per audio
//!   frame (25 fps), with classifier-free guidance as a second batch row.
//! - A 4-layer depth decoder writes the frame's seven residual codes; the
//!   frame's codes are embedded and fed back to the global model.
//! - The per-frame hidden states (global + seven depth steps) condition a
//!   flow-matching DiT over the Flow-VAE latent (86.13 latent frames per
//!   second), in overlapping 200-frame windows.
//! - A DAC-style decoder turns the latents into stereo audio.

pub mod ar;
pub mod cond;
pub mod dit;
pub mod manifest;
pub mod pipeline;
pub mod prompt;
pub mod source;
pub mod vocoder;

/// Audio frames per second of the language-model stage.
pub const FRAME_RATE: f64 = 25.0;
/// The longest song the model writes (frames).
pub const MAX_FRAMES: usize = 9_000;
/// The longest prompt the model reads (tokens).
pub const MAX_PROMPT_TOKENS: usize = 5_000;
/// Output sample rate.
pub const SAMPLE_RATE: u32 = 44_100;
/// Output samples per latent frame.
pub const LATENT_HOP: usize = 512;

/// The end-of-audio token.
pub const AUDIO_END: u32 = 151_670;
/// The token every prompt position but the first and the last two becomes in
/// the unconditional (CFG) row.
pub const AUDIO_CFG: u32 = 151_654;
/// Semantic code `c` is token `AUDIO_CODE_OFFSET + c`.
pub const AUDIO_CODE_OFFSET: u32 = 151_675;
/// Semantic (first) codebook size.
pub const SEMANTIC_VOCAB: usize = 16_384;
/// Residual (acoustic) codebook size.
pub const ACOUSTIC_VOCAB: usize = 1_024;
/// Codebooks per frame: one semantic, seven acoustic.
pub const CODEBOOKS: usize = 8;

/// The reference's fixed sampling of the language-model stage.
pub const AR_GUIDANCE: f32 = 1.5;
pub const AR_TOP_K: usize = 50;

/// The flow-matching stage's defaults.
pub const DEFAULT_STEPS: u32 = 30;
pub const DEFAULT_GUIDANCE: f32 = 1.7;
pub const DEFAULT_SECONDS: f32 = 60.0;
