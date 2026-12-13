//! ACE-Step 1.5 (turbo): a song from a caption and lyrics, optionally styled
//! after a reference recording (48 kHz stereo).
//!
//! Reference: `third-party/ACE-Step-1.5` (`acestep/models/turbo`). Stages:
//! - Qwen3-Embedding-0.6B encodes the caption (hidden states, 1024 wide);
//!   its token embeddings carry the lyrics.
//! - The condition encoder: a lyric encoder (8 Qwen3-style bidirectional
//!   layers over the projected lyric embeddings), a timbre encoder (4 layers
//!   over a reference's VAE latents, pooled to one vector) and the caption
//!   projection, packed into one cross-attention sequence.
//! - Optionally the 5 Hz planning LM (Qwen3-1.7B) writes metadata and audio
//!   codes; the detokenizer turns codes into 25 Hz context latents.
//! - A 24-layer flow-matching DiT (AdaLN from the timestep and `t - r`,
//!   alternating 128-frame sliding and full self-attention, cross-attention
//!   to the condition) denoises 64-channel 25 Hz latents in eight steps.
//! - The Oobleck VAE decodes latents to audio (1920 samples per frame).

pub mod codes;
pub mod cond;
pub mod dit;
pub mod layer;
pub mod lm;
pub mod manifest;
pub mod pipeline;
pub mod prompt;
pub mod reference;
pub mod source;
pub mod text;
pub mod vae;

#[derive(Debug)]
pub enum AceError {
    Load(String),
    Run(String),
    Cancelled,
}

impl core::fmt::Display for AceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Load(m) => write!(f, "ACE-Step load: {m}"),
            Self::Run(m) => write!(f, "ACE-Step: {m}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl From<String> for AceError {
    fn from(m: String) -> Self {
        Self::Run(m)
    }
}

/// Any engine error, as a run error.
pub(crate) fn err(e: impl core::fmt::Debug) -> AceError {
    AceError::Run(format!("{e:?}"))
}

/// Frames of the checkpoint's silence latent (`silence_latent.pt`).
pub const SILENCE_FRAMES: usize = 15_000;

/// Output sample rate.
pub const SAMPLE_RATE: u32 = 48_000;
/// Output samples per latent frame (the VAE's total downsampling).
pub const LATENT_HOP: usize = 1_920;
/// Latent frames per second.
pub const LATENT_RATE: f64 = SAMPLE_RATE as f64 / LATENT_HOP as f64;
/// Latent channels.
pub const LATENT_DIM: usize = 64;

/// The condition encoders, pooler and detokenizer (and turbo's DiT):
/// `acestep-v15-turbo/config.json`'s encoder widths. XL's DiT is wider
/// ([`Dims::read`] its own); its encoders stay these.
pub const HIDDEN: usize = 2_048;
pub const INTERMEDIATE: usize = 6_144;
pub const HEADS: usize = 16;
/// Key-value heads and head width: every stack of every variant.
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const RMS_EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 1_000_000.0;
pub const SLIDING_WINDOW: usize = 128;
pub const LYRIC_LAYERS: usize = 8;
pub const TIMBRE_LAYERS: usize = 4;
pub const POOLER_LAYERS: usize = 2;
pub const DETOKENIZER_LAYERS: usize = 2;
/// The DiT patchifies time by this factor.
pub const PATCH: usize = 2;
/// The DiT reads `[context, noisy]` latents (`in_channels`).
pub const DIT_IN: usize = 192;
/// Caption hidden width (Qwen3-Embedding-0.6B).
pub const TEXT_HIDDEN: usize = 1_024;
/// The timbre encoder reads this many latent frames (30 s) of reference.
pub const TIMBRE_FRAMES: usize = 750;
/// 25 Hz latent frames per 5 Hz code.
pub const POOL_WINDOW: usize = 5;

/// A stack's widths: residual stream, MLP, query heads (of [`HEAD_DIM`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub hidden: u32,
    pub ffn: u32,
    pub heads: u32,
}

impl Dims {
    /// The encoders' (and turbo's DiT's).
    pub const ENCODER: Self = Self {
        hidden: HIDDEN as u32,
        ffn: INTERMEDIATE as u32,
        heads: HEADS as u32,
    };

    /// Query projection width.
    pub fn qw(self) -> u32 {
        self.heads * HEAD_DIM as u32
    }

    /// The DiT's widths and layer count, from its tensors' shapes (turbo
    /// 2048 / 6144 / 16 heads / 24 layers, XL 2560 / 9728 / 32 / 32).
    pub fn read_dit(
        catalog: &thinfer_core::weight::WeightCatalog,
    ) -> Result<(Self, usize), AceError> {
        let shape = |n: &str| {
            catalog
                .get(&thinfer_core::weight::WeightId(n.into()))
                .map(|e| e.shape.0.clone())
                .ok_or_else(|| AceError::Load(format!("the DiT has no {n}")))
        };
        let gate = shape("dit.decoder.layers.0.mlp.gate_proj.weight")?;
        let q = shape("dit.decoder.layers.0.self_attn.q_proj.weight")?;
        let d = Self {
            hidden: gate[1] as u32,
            ffn: gate[0] as u32,
            heads: (q[0] / HEAD_DIM) as u32,
        };
        let layers = (0..)
            .take_while(|i| {
                catalog
                    .get(&thinfer_core::weight::WeightId(format!(
                        "dit.decoder.layers.{i}.mlp_norm.weight"
                    )))
                    .is_some()
            })
            .count();
        Ok((d, layers))
    }
}

/// Turbo's denoising steps (distilled; no classifier-free guidance).
pub const DEFAULT_STEPS: u32 = 8;
pub const DEFAULT_SECONDS: f32 = 60.0;
/// The longest song (seconds).
pub const MAX_SECONDS: f32 = 600.0;
