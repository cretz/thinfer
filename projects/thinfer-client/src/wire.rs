//! The client/server wire types: the JSON job specs a client sends, the
//! responses it gets back, and the SSE event payloads. Both ends share this
//! one definition: `thinfer-serve` deserializes specs + serializes events,
//! and [`crate::Client`] does the mirror. The server keeps the
//! parts a client never sees -- artifact paths, budgets, the in-memory job
//! store -- next to its handlers.
//!
//! The OpenAPI `ToSchema` derives ride the `utoipa` feature (the server's).

use serde::{Deserialize, Serialize};

use crate::model::{
    AttnPrecision, EncoderQuant, ImageModelId, RefCrop, RefImageSize, RewriteQuality, SuperRes,
    SwapModel, TextModelId, VaeChoice, VideoModelId, VideoSampler,
};
use crate::progress::Stage;

/// What a client submits to `POST /jobs`: a [`JobSpec`] JSON sealed under a
/// per-job key (`crate::jobkey` layout, base64), and the key. The server holds
/// the key in RAM only, decrypts the spec only when a worker runs the job, and
/// zeroes the key when the job ends, so the job runs without the client there.
/// Never logged (no `Debug`).
#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct SealedJob {
    pub sealed: String,
    /// `POST /uploads` ids the sealed spec references, in the clear so the
    /// server can hold them for this job while it waits in the queue (exempt
    /// from the upload TTL). Opaque ids the server issued; they reveal nothing
    /// about the content. See [`JobSpec::upload_ids`].
    #[serde(default)]
    pub uploads: Vec<String>,
    /// Queue priority: higher runs first (default 0). Waiting raises it by
    /// one level per `queue_aging_secs`, so low-priority work never starves.
    #[serde(default)]
    pub priority: i32,
    /// The base64 job key. Managing the job (cancel, pause, `PATCH`,
    /// `DELETE`) and fetching its result take its SHA-256 in the
    /// `x-job-key-sha256` header.
    pub key: String,
    /// Run next, ahead of the queue: when no worker is free, the
    /// lowest-priority running job that can pause pauses this way and goes
    /// back in the queue, resuming after this job. Any job may preempt: a
    /// pause loses no work (like a higher `priority`, it only reorders).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preempt: Option<PauseMode>,
}

/// How a running job pauses. Encode, each denoise step, and the VAE decode
/// are steps; a paused job keeps its state from its last finished step
/// (sealed under its key, on disk), gives up the GPU and its memory, and
/// resumes from there: the result is the same as an uninterrupted run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub enum PauseMode {
    /// When the step in flight finishes.
    #[default]
    StepEnd,
    /// As soon as the job can stop: the step in flight is abandoned and runs
    /// again on resume.
    Now,
}

/// `POST /jobs/{id}/pause` body.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct JobPause {
    #[serde(default)]
    pub mode: PauseMode,
    /// Hold the job until `POST /jobs/{id}/resume` (default: back in the
    /// queue as soon as it has paused).
    #[serde(default)]
    pub hold: bool,
    /// Its queue priority from here on (default: unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,
}

/// `POST /jobs/{id}/resume` body.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct JobResume {
    /// Its queue priority from here on (default: unchanged).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<i32>,
}

/// `PATCH /jobs/{id}` body.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct JobPatch {
    /// New queue priority (queued jobs only).
    pub priority: i32,
}

/// A job request from a client, as sealed inside [`SealedJob`]. Internally tagged by `kind`. Carries only what a
/// caller chooses; the server assigns the artifact path and pulls budgets from
/// its config.
#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum JobSpec {
    Image(ImageSpec),
    Text(TextSpec),
    Audio(AudioSpec),
    Music(MusicSpec),
    Video(VideoSpec),
    FaceSwap(FaceSwapSpec),
    /// Boxed: the largest spec by far.
    Character(Box<CharacterSpec>),
}

impl JobSpec {
    /// The `POST /uploads` ids this spec references (sent in the clear beside
    /// the sealed spec; see [`SealedJob::uploads`]).
    pub fn upload_ids(&self) -> Vec<String> {
        let ids = match self {
            JobSpec::Image(_) | JobSpec::Text(_) | JobSpec::Audio(_) | JobSpec::Video(_) => vec![],
            JobSpec::Character(s) => vec![s.character_upload.as_ref()],
            JobSpec::Music(s) => vec![
                s.reference_audio_upload.as_ref(),
                s.source_audio_upload.as_ref(),
            ],
            JobSpec::FaceSwap(s) => vec![s.input_video_upload.as_ref()],
        };
        ids.into_iter().flatten().cloned().collect()
    }

    /// Per-request opt-out of the cooperative-matrix (tensor-core) path. `None`
    /// = use the server default. `Some(true)` forces the dense/i8 kernels even
    /// on a coopmat-capable GPU (A/B, debugging). A no-op when the GPU lacks
    /// coopmat support (it falls back regardless).
    pub fn disable_coopmat(&self) -> Option<bool> {
        match self {
            JobSpec::Image(s) => s.disable_coopmat,
            JobSpec::Text(_) | JobSpec::Audio(_) | JobSpec::Music(_) | JobSpec::Character(_) => {
                None
            }
            JobSpec::Video(s) => s.disable_coopmat,
            JobSpec::FaceSwap(s) => s.disable_coopmat,
        }
    }
}

/// A speech request: `text` spoken in a described voice (`instruct`, voice
/// design models) or in a reference clip's voice (`refAudios`, voice clone
/// models; with `refText`, its transcript, the clip's delivery carries over
/// too). `GET /models` lists what each model takes. No `Debug`: text and
/// clips are never logged.
#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct AudioSpec {
    pub model: Option<crate::model::AudioModelId>,
    /// What to say.
    pub text: String,
    /// The voice and delivery, in words: "a warm young woman, out of breath
    /// and whispering". Voice design models only.
    #[serde(default)]
    pub instruct: Option<String>,
    /// Base64 reference clip (WAV, FLAC, MP3, M4A/AAC, Ogg): the voice to
    /// speak in. Voice clone models only; one clip. Held in RAM.
    #[serde(default)]
    pub ref_audios: Option<Vec<String>>,
    /// The reference clip's transcript (in-context cloning: its pace, tone
    /// and emotion carry over as well as its voice).
    #[serde(default)]
    pub ref_text: Option<String>,
    /// `auto` (default) or a language the model lists.
    #[serde(default)]
    pub language: Option<String>,
    /// Speech: longest output in seconds (default 60).
    #[serde(default)]
    pub max_seconds: Option<f32>,
    pub seed: Option<u64>,
    /// Speech sampling overrides (default: the model's).
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Sound: the clip's length in seconds (default 10, rounded to 0.1).
    #[serde(default)]
    pub seconds: Option<f32>,
    /// Sound: a seamless loop (its end runs into its start). Off by default.
    #[serde(default, rename = "loop")]
    pub looped: Option<bool>,
    /// Sound: denoising steps (default 100; fewer is faster and rougher).
    #[serde(default)]
    pub steps: Option<u32>,
    /// Sound: classifier-free guidance (default 4).
    #[serde(default)]
    pub guidance: Option<f32>,
}

/// A song: `lyrics` sung to the style `description` describes (genre, mood,
/// tempo, key, vocals, instruments, arrangement). Lyrics may carry section tags
/// on their own lines (`[verse]`, `[chorus]`, `[bridge]`, `[instrumental]`).
/// No `Debug`: the description and lyrics are never logged.
#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct MusicSpec {
    pub model: Option<crate::model::MusicModelId>,
    /// The music: style, mood, tempo, key, vocals, instruments, arrangement.
    pub description: String,
    /// What is sung, with optional section tags on their own lines. Empty
    /// when `lyrics_prompt` asks for them to be written.
    #[serde(default)]
    pub lyrics: String,
    /// Instead of `lyrics`: what the song should say ("comical, my daughter
    /// is bad at 4th-grade math, three verses and a chorus"). A text model
    /// writes tagged lyrics from it and the description; they stream back as
    /// text before the song is made.
    #[serde(default)]
    pub lyrics_prompt: Option<String>,
    /// The text model that writes them (default: the default text model).
    #[serde(default)]
    pub lyrics_model: Option<crate::model::TextModelId>,
    /// The song's file (default WAV, lossless).
    #[serde(default)]
    pub format: Option<crate::model::SongFormat>,
    /// The longest the song may run (default 60; the model may end sooner).
    #[serde(default)]
    pub seconds: Option<f32>,
    pub seed: Option<u64>,
    /// Flow-matching steps (default per model: MiniMax 30 per window,
    /// ACE-Step 8).
    #[serde(default)]
    pub steps: Option<u32>,
    /// Flow-matching guidance (MiniMax only; default 1.7).
    #[serde(default)]
    pub guidance: Option<f32>,
    /// A recording (base64 WAV, FLAC, MP3, OGG or M4A) whose sound the song
    /// takes after: timbre, mix and performance, not its notes (ACE-Step
    /// only). Job data, wiped after use.
    #[serde(default)]
    pub reference_audio: Option<String>,
    /// The same as an id from `POST /uploads` (sealed under the job key;
    /// any size). Wins over `reference_audio`.
    #[serde(default)]
    pub reference_audio_upload: Option<String>,
    /// ACE-Step: the planning LM writes the song's plan (metadata, a fuller
    /// caption, 5 Hz audio codes) before the DiT runs (default on; off is
    /// faster).
    #[serde(default)]
    pub plan: Option<bool>,
    /// ACE-Step with a plan: the DiT keeps the description as written
    /// instead of the planner's rewrite (the plan's metadata and codes still
    /// apply). Default off, as the reference.
    #[serde(default)]
    pub keep_caption: Option<bool>,
    /// ACE-Step: a song (wav, flac, mp3, m4a, ogg; base64) to cover or
    /// repaint. Alone: a cover (its melody and structure, restyled by the
    /// description and lyrics; the song's length is the source's). With
    /// `repaint_start` / `repaint_end`: only that span is regenerated. Job
    /// data, wiped after use.
    #[serde(default)]
    pub source_audio: Option<String>,
    /// The same as an id from `POST /uploads`. Wins over `source_audio`.
    #[serde(default)]
    pub source_audio_upload: Option<String>,
    /// Repaint from this second of the source (default 0).
    #[serde(default)]
    pub repaint_start: Option<f32>,
    /// Repaint up to this second (default the source's end); past the end
    /// extends the song.
    #[serde(default)]
    pub repaint_end: Option<f32>,
}

/// Seconds as one number (for every item) or one per item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(untagged)]
pub enum Seconds {
    One(f32),
    Each(Vec<f32>),
}

impl Seconds {
    pub fn into_vec(self) -> Vec<f32> {
        match self {
            Self::One(s) => vec![s],
            Self::Each(v) => v,
        }
    }
}

/// Motion: where the hips pass over the ground at a time of the clip. The
/// clip starts at the origin facing +Z (x to the character's left);
/// meters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct Waypoint {
    pub seconds: f32,
    pub x: f32,
    pub z: f32,
}

/// A steady wind for a character's hair and clothing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct CharacterWind {
    /// Speed (m/s): 3 a light breeze, 6 a moderate one, 10 a strong one.
    pub speed: f64,
    /// Where it blows from (degrees about up from the character's front:
    /// 0 in the face, 90 from its left, 180 from behind).
    #[serde(default)]
    pub from: f64,
}

/// A file a character job writes instead of the character GLB.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum CharacterExport {
    /// One motion clip of `character` (`clipName`, default the last) as BVH
    /// on the SOMA skeleton (Kimodo's export). No generation, no GPU.
    Bvh,
    /// An item file (JSON) to add to a character later: the outfit (or its
    /// garment `itemName`), the motion clip `clipName` (default the last),
    /// or the worn asset `itemName` (its vault bytes stay in the vault).
    Outfit,
    Clip,
    Asset,
}

/// A 3D character part (`GET /models`, kind `character`). The result is
/// always the whole character as a GLB; send it back as `character` to
/// build on it (add an outfit, a motion, reshape the body). No `Debug`:
/// prompts and photos are never logged.
#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct CharacterSpec {
    /// A model id; without it, `part`'s default model.
    pub model: Option<crate::model::CharacterModelId>,
    /// `body` (default), `outfit` or `motion`.
    #[serde(default)]
    pub part: Option<crate::model::CharacterPart>,
    /// The body, clothing or motion, in words.
    #[serde(default)]
    pub prompt: String,
    /// Base64 character GLB (a previous result) to build on.
    #[serde(default)]
    pub character: Option<String>,
    /// The same as an id from `POST /uploads` (sealed under the job key; a
    /// character of tens of MB as base64 passed the JSON body's cap). Wins
    /// over `character`.
    #[serde(default)]
    pub character_upload: Option<String>,
    /// Base64 reference photos of the person (body part).
    #[serde(default)]
    pub ref_images: Option<Vec<String>>,
    /// Body part with photos: views of the face the image-edit model makes
    /// from the first photo before the likeness fit: 0 = the photos only,
    /// 2 = both three-quarter views, 3 = also an evenly lit front (default).
    #[serde(default)]
    pub face_views: Option<u32>,
    /// Body part: the description already interpreted (a `describeOnly`
    /// job's result, as shown and edited by the user): used as given,
    /// instead of interpreting `prompt` again.
    #[serde(default)]
    pub reading: Option<Box<BodyReading>>,
    /// Outfit part: the clothing already interpreted (likewise).
    #[serde(default)]
    pub garments: Option<Vec<GarmentReading>>,
    /// Body / outfit part: only interpret the description with the text
    /// model; the result is that reading as JSON (`BodyReading`, or
    /// `{"garments": [GarmentReading]}`), no character is built.
    #[serde(default)]
    pub describe_only: Option<bool>,
    /// Body part with photos: only make the `faceViews` views of the first
    /// photo, all in this one job; the result is each view as `[u32 LE byte
    /// length][PNG]`, in order. No character is built.
    #[serde(default)]
    pub views_only: Option<bool>,
    /// The text model that interprets descriptions (default: the default
    /// text model).
    #[serde(default)]
    pub describe_model: Option<crate::model::TextModelId>,
    /// Body part with photos: face views made beforehand (base64 images,
    /// e.g. image-edit jobs run from the catalog's `character.faceViews`
    /// prompts and kept after review), used instead of generating them
    /// (`faceViews` is then ignored). At most 3.
    #[serde(default)]
    pub view_images: Option<Vec<String>>,
    /// Body part with photos: the face's 3D shape from a face
    /// reconstruction network (MICA) instead of from the landmarks alone
    /// (default true).
    #[serde(default)]
    pub face_shape: Option<bool>,
    /// Body part with photos: the multi-view head model draws the head from
    /// the sides and profiles from the first photo, taken as more photos
    /// (the hair's volume and outline, the profile; default true).
    #[serde(default)]
    pub head_views: Option<bool>,
    /// Body part with photos: the face refined per vertex against the
    /// photos' dense correspondences, past what the shape model reaches
    /// (opt-in while it is measured; default false).
    #[serde(default)]
    pub face_refine: Option<bool>,
    /// Body part: base64 groom (a strand model's strands and the head they
    /// were grown on, `.safetensors`) cut into the hair in place of the
    /// procedural hair.
    #[serde(default)]
    pub hair_strands: Option<String>,
    /// Body part with photos: the model the hair's strands come from:
    /// `safe-hair` (default), `procedural` or `difflocks`.
    #[serde(default)]
    pub hair_model: Option<String>,
    /// Body part without photos, on a character with no face yet: the image
    /// model paints a portrait from the description first and the face is
    /// built from it like from a photo (default true).
    #[serde(default)]
    pub portrait: Option<bool>,
    /// Explicit body controls by name (`gender`, `age`, `muscle`, `weight`,
    /// `height`, `proportions`, ... in 0..1; local changes in -1..1).
    #[serde(default)]
    pub controls: Option<std::collections::BTreeMap<String, f64>>,
    /// Outfit: replace the current clothing instead of adding to it.
    #[serde(default)]
    pub replace: Option<bool>,
    /// Motion: seconds per sentence (Kimodo: each sentence is a segment),
    /// one number for every sentence or one each (default 5, each 0.5..=10,
    /// 60 in all).
    #[serde(default)]
    pub seconds: Option<Seconds>,
    /// Motion: base64 speech (wav, flac, mp3, m4a, ogg) the face says
    /// through the clip (lips, jaw, brows, blinks; LAM Audio2Expression).
    /// Without `seconds`, the clip is as long as the speech, shared by the
    /// sentences.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    /// Motion: denoising steps (default 100).
    #[serde(default)]
    pub steps: Option<u32>,
    /// Motion: text guidance (default 2).
    #[serde(default)]
    pub guidance: Option<f32>,
    /// Motion: points the hips must pass over (a path).
    #[serde(default)]
    pub waypoints: Option<Vec<Waypoint>>,
    /// Motion: the clip's name (default `motion N`). With `export`: the clip
    /// to export (default the last).
    #[serde(default)]
    pub clip_name: Option<String>,
    /// Motion of a pair: a second character moving with this one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair: Option<Box<PairSpec>>,
    pub seed: Option<u64>,
    /// Write this file from `character` instead of making a part.
    #[serde(default)]
    pub export: Option<CharacterExport>,
    /// Asset part: vault assets (`mh-asset` entries) to add to the body.
    #[serde(default)]
    pub assets: Option<Vec<AssetSpec>>,
    /// Asset part: items to take off, by name: a garment, a worn asset (or
    /// its vault id) or a motion clip.
    #[serde(default)]
    pub remove_assets: Option<Vec<String>>,
    /// Asset part: item files to add (the JSON text of an outfit, a worn
    /// asset or a motion clip exported from a character).
    #[serde(default)]
    pub items: Option<Vec<String>>,
    /// With `export` `outfit` (one garment) or `asset`: the item's name.
    #[serde(default)]
    pub item_name: Option<String>,
    /// Any part: the wind the hair and clothing move in from now on
    /// (speed 0: still air); absent keeps the character's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind: Option<CharacterWind>,
    /// Any part: skirts and dresses hang as simulated cloth (true: soft
    /// folds over the hips) or as cut (false: a smooth flared shape) from now
    /// on; absent keeps the character's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloth: Option<bool>,
    /// Vault password: required whenever the character uses vault assets
    /// (every part re-fits them). Transient: decrypts this request's assets
    /// only, never stored or logged.
    #[serde(default)]
    pub password: Option<String>,
}

/// One vault asset in a character request: the entry id and, for an entry
/// holding several assets (a pack), which one (its path in the pack).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct AssetSpec {
    pub id: String,
    #[serde(default)]
    pub item: Option<String>,
    /// A held object that works the ground (a hoe, a rake, a shovel): its
    /// end goes on the ground ahead. Otherwise it follows the motion's hands.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ground: bool,
    /// A one-handed held object held as a matching pair, one in each hand
    /// (dumbbells, drumsticks, ski poles).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pair: bool,
    /// A dye over the asset's own colors (sRGB 0..255; multiplies its base
    /// color, as glTF's base color factor does).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tint: Option<[u8; 3]>,
}

/// One chat turn of a [`TextSpec`]. No `Debug`: content is never logged.
#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct TextMessage {
    /// `system`, `user`, `assistant` or `tool` (a tool call's result).
    pub role: String,
    /// The text (a `tool` turn: the call's result, as the model should read
    /// it).
    #[serde(default)]
    pub content: String,
    /// An `assistant` turn's tool calls (as a reply returned them).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<crate::tools::ToolCall>,
    /// A `tool` turn: the id of the call it answers...
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// ...and that call's tool name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl TextMessage {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }

    /// The assistant turn of a reply that made `calls` (as the reply
    /// returned them), for resending the conversation statelessly.
    pub fn assistant_calls(calls: Vec<crate::tools::ToolCall>) -> Self {
        let mut m = Self::new("assistant", "");
        m.tool_calls = calls;
        m
    }

    /// The result of running `call`, as the model should read it.
    pub fn tool_result(call: &crate::tools::ToolCall, content: impl Into<String>) -> Self {
        let mut m = Self::new("tool", content);
        m.tool_call_id = Some(call.id.clone());
        m.name = Some(call.name.clone());
        m
    }
}

/// A chat reply request (LLM text generation). Unset sampling fields take the
/// model card's defaults for the chosen mode.
#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct TextSpec {
    pub model: Option<TextModelId>,
    /// The conversation, oldest first.
    pub messages: Vec<TextMessage>,
    /// Reply token budget. `0` with a `session`: a prefix-only request that
    /// processes `messages` (system / user turns) into a node and generates
    /// nothing; requests continuing from that node send the turns that
    /// follow (same `tools` and `think`).
    pub max_tokens: Option<u32>,
    /// Let the model reason before it answers (thinking mode).
    pub think: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    /// Constrain the reply (after any thinking) to a JSON Schema or a Lark
    /// grammar. Forced runs (fixed keys, punctuation) are inserted in one pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<crate::text_format::TextFormat>,
    /// Continue a server-held session (`POST /sessions`) instead of
    /// re-sending the conversation: `messages` then holds only the new turns.
    /// The reply's state becomes a new node (`TextResult.sessionNode`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<TextSessionRef>,
    /// Tools the model may call. Every call names one of them and its
    /// arguments match the tool's schema (constrained decoding in the
    /// model's own call syntax). A reply of calls ends the job with
    /// `finishReason: toolCalls` and the calls in `TextResult.toolCalls`;
    /// run them, then continue with one `tool` turn per call (send the tools
    /// again). With a session, continue from the reply's node with just the
    /// `tool` turns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<crate::tools::ToolDef>,
    /// Default `auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<crate::tools::ToolChoice>,
    /// A decision instead of a reply: the model picks one of these options
    /// (2 to 26) for the last user turn, in one prefill with no generation.
    /// The reply is a [`Decision`] as JSON. A session is resumed but gets no
    /// new node; not with `think`, `tools` or `format`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decision: Vec<String>,
}

/// A decision request's reply (`TextSpec.decision`), the job's text output
/// as JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct Decision {
    /// Index of the most likely option.
    pub choice: usize,
    /// Each option's probability, in request order (sums to 1).
    pub probs: Vec<f32>,
    /// How much of the model's next-token probability fell on the option
    /// labels at all: low means the model wanted to answer otherwise, so the
    /// decision is unreliable.
    pub mass: f32,
}

impl TextSpec {
    /// A reply to `messages` (oldest first) with the model's defaults.
    pub fn new(messages: Vec<TextMessage>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }
}

/// A text job's session reference. Rides inside the sealed spec, so the
/// session key reaches the server only when the job runs.
#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct TextSessionRef {
    pub id: String,
    /// Node to continue from; `None` = a new root (send the whole
    /// conversation, system prompt included).
    #[serde(default)]
    pub from: Option<String>,
    /// Base64 32-byte AES-256-GCM session key (client-held; the server's
    /// copy of the session is sealed under it).
    pub key: String,
}

/// `POST /sessions` body.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct CreateSession {
    /// The text model every node is built with (default: the text default).
    #[serde(default)]
    pub model: Option<TextModelId>,
    /// Idle time before the server forgets the session (default
    /// `session_ttl_secs`).
    #[serde(default)]
    pub ttl_secs: Option<u64>,
    /// Base64 SHA-256 of the session key: managing the session requires it
    /// (`x-session-key-sha256`), and jobs must use the matching key.
    pub key_proof: String,
}

/// `PATCH /sessions/{id}` body.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct SessionPatch {
    pub ttl_secs: u64,
}

/// A session's structure (no content: every node's state is sealed).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct SessionInfo {
    pub id: String,
    pub model: TextModelId,
    pub ttl_secs: u64,
    /// Seconds until the server forgets it if unused.
    pub expires_in_secs: u64,
    /// Sealed bytes held across all nodes.
    pub bytes: u64,
    pub nodes: Vec<SessionNodeInfo>,
}

/// One node: the state one text request added (positions `start..end`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct SessionNodeInfo {
    pub id: String,
    pub parent: Option<String>,
    pub start: u32,
    pub end: u32,
    pub bytes: u64,
    pub age_secs: u64,
    /// Ends without a reply: a prefix node (`maxTokens: 0`), continued with
    /// new turns.
    #[serde(default)]
    pub open: bool,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct ImageSpec {
    pub model: Option<ImageModelId>,
    pub prompt: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    pub seed: Option<u64>,
    /// DP4A i8 matmul on the DP4A-safe DiT sites (Ideogram-4 only). Default true.
    pub i8_matmul: Option<bool>,
    /// Run a bf16-source Z-Image DiT (`zimage-turbo-bf16`) at full bf16
    /// precision instead of the default load-time Q8 transcode (~6x slower, max
    /// precision). Default false. No effect on GGUF variants / other models.
    #[serde(default)]
    pub full_precision: Option<bool>,
    /// Base64-encoded input images (PNG/JPEG), in prompt order: 1 to 3 for
    /// qwen-image-edit-rapid (the prompt names them "Picture 1", ...), up to
    /// 10 condition images for qwen-image-2.1-turbo, rejected otherwise. Held
    /// in RAM server-side.
    #[serde(default)]
    pub input_images: Vec<String>,
    /// With input images (qwen-image-2.1-turbo; other models always render
    /// the requested size): true = exactly the requested width x height,
    /// false = the last input's aspect ratio at that pixel area. Unset =
    /// true when `width` or `height` is set, else false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_size: Option<bool>,
    /// Opt out of the cooperative-matrix (tensor-core) path; see
    /// [`JobSpec::disable_coopmat`].
    #[serde(default)]
    pub disable_coopmat: Option<bool>,
    /// User adapters (vault LoRAs) to fold into the DiT for this generation, in
    /// fold order. Each `id` is a `vault list` entry for THIS model. Empty/absent
    /// = the plain base model. Only models that support adapters accept a
    /// non-empty list; requires `password`.
    #[serde(default)]
    pub lora: Vec<LoraSpec>,
    /// Vault password, required when `lora` is non-empty. Transient: used to
    /// decrypt the adapters for this request only, never stored or logged.
    #[serde(default)]
    pub password: Option<String>,
}

/// One adapter reference in a generate request: a vault entry id + optional blend
/// weight (defaults to 1.0).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct LoraSpec {
    pub id: String,
    #[serde(default)]
    pub weight: Option<f32>,
}

impl ImageSpec {
    /// A `prompt` image with the model's defaults.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Self::default()
        }
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct VideoSpec {
    pub model: Option<VideoModelId>,
    /// One prompt, or several for chained FastH3 / MiniMax-H3 clips.
    pub prompts: Vec<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// Frame counts (one for the whole clip, or one per chained-clip prompt).
    /// Mutually exclusive with `durations`.
    pub frames: Option<Vec<u32>>,
    pub durations: Option<Vec<f32>>,
    pub fps: Option<u32>,
    pub seed: Option<u64>,
    /// FastWan denoise sampler. Unset -> the model default (UniPC, matching the
    /// public Spaces; DMD for FastWan2.1-1.3B, its card's 3-step regime). DMD is
    /// also the byte-parity reference path.
    pub sampler: Option<VideoSampler>,
    /// UniPC denoise steps (1..=8, default 4). DMD ignores it.
    pub steps: Option<u32>,
    /// Temporal self-attention window radius in LATENT frames (Wan2.2 14B and
    /// Hunyuan 1.5). When set, DiT self-attention is restricted to keys within
    /// `±N` latent frames, breaking the O(frames^2) cost on long clips at the
    /// price of long-range temporal coherence. `None`/omitted = the model
    /// default (Wan2.2-14B: 3; Hunyuan and others: full attention). `0` = full
    /// attention. Ignored by models without a windowed path.
    #[serde(default)]
    pub attn_window: Option<u32>,
    pub vae: Option<VaeChoice>,
    /// Base64-encoded first-frame image bytes (PNG/JPEG). OPTIONAL on
    /// hunyuan-video-1.5-ti2v: with it the run is image-conditioned (I2V),
    /// without it the model generates text-only. Rejected by every other model.
    /// The server decodes it to a temp file under the job dir like the
    /// image-edit path.
    #[serde(default)]
    pub input_image: Option<String>,
    /// LTX native-I2V frame-0 conditioning strength (`0.0..=1.0`; default 1.0).
    /// `1.0` locks the encoded input frame through the denoise; lower lets it
    /// drift. Used only with `input_image` on ltx2-rapid; ignored otherwise.
    #[serde(default)]
    pub strength: Option<f32>,
    /// Base64-encoded reference images (PNG/JPEG). Reference-to-video models
    /// only (at most 9): the prompt names them `<Picture 1>`, `<Picture 2>`,
    /// ... in order. Held in RAM by the server, never written to disk.
    #[serde(default)]
    pub ref_images: Option<Vec<String>>,
    /// Base64-encoded reference audio clips (WAV, FLAC, MP3, M4A/AAC, Ogg):
    /// a voice to speak in, a sound to use. Reference-to-video models only,
    /// at most 3, and only alongside at least one `ref_images` entry. The
    /// prompt names them `<Audio 1>`, `<Audio 2>`, ... in order (counted
    /// apart from the pictures), e.g. "<Picture 1> says hello in the voice of
    /// <Audio 1>". Each is cut to the clip's length. Held in RAM.
    #[serde(default)]
    pub ref_audios: Option<Vec<String>>,
    /// FastH3-Omni: how each reference image is sized. `match` (default, as in
    /// ComfyUI: the canvas's pixel area, never upscaled), `max` (short edge
    /// capped at 2048) or `diffusers` (short edge exactly 2048, the reference;
    /// ~2.4x slower with one reference).
    #[serde(default)]
    pub ref_image_size: Option<RefImageSize>,
    /// FastH3-Omni: `off` (default) always keeps the whole image, as the
    /// reference does; `auto` crops each reference in on its faces when they
    /// would come out small (a person photographed from afar).
    #[serde(default)]
    pub ref_crop: Option<RefCrop>,
    /// LTX-2.3 text-encoder quantization: `q8` (default, conditioning-quality
    /// baseline) or `q4` (Q4_K_M, ~2.8x faster encode, lower precision). Applies
    /// to all LTX models; ignored by Wan.
    pub encoder: Option<EncoderQuant>,
    pub i8_matmul: Option<bool>,
    /// MiniMax-H3 family attention precision: `int8-fp8` (default), `int8`
    /// or `bf16` (the reference: slower, same quality, different sample).
    pub attn: Option<AttnPrecision>,
    /// Decode + mux an audio track. Joint-AV models only (LTX and MiniMax-H3;
    /// the silent Wan models ignore it). Defaults to `true`; `false` skips the
    /// audio tail for a video-only, faster MP4.
    pub audio: Option<bool>,
    /// LTX-2.3 distilled only: opt in to the 2x spatial-upscale refine path
    /// (half-res denoise -> latent upscale -> refine). Defaults to `false` =
    /// single-stage denoise at the target res. Ignored by the Wan models.
    pub upscale: Option<bool>,
    /// MiniMax-H3 / FastH3: RelayVSR super-resolution of the finished video,
    /// `2x` or `4x`. Absent = native resolution.
    pub super_res: Option<SuperRes>,
    /// MiniMax-H3 / FastH3: also return the video's last frame losslessly, a
    /// PNG at the generation resolution (before any `superRes`), sealed in
    /// `JobResult.lastFrame`. For chaining clips: the next job's `inputImage`
    /// without a lossy decode of the MP4. Defaults to `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_frame: Option<bool>,
    /// LTX joint-AV: opt in to a finer denoise schedule for better audio
    /// (subdivides the coarse distilled sigma jumps into more Euler substeps).
    /// Honored on every LTX path: the single-stage schedule (ltx2-rapid always,
    /// the 22B line with `upscale` off) and both stage schedules on the two-stage
    /// 22B line (8+3 -> 16+11 steps, ~2.5x denoise). Wan ignores it. Defaults to
    /// `false`.
    #[serde(default)]
    pub audio_hq: Option<bool>,
    /// MiniMax-H3 / FastH3: the reference / first-frame VAE encode in f32
    /// (the exact path) instead of bf16 on tensor cores (the reference's
    /// precision, ~3x faster). Defaults to `false`.
    #[serde(default)]
    pub vae_encode_f32: Option<bool>,
    /// MiniMax-H3 GGUF models: every block GEMM in bf16 with unfolded adapters
    /// (the exact path) instead of the default 8-bit GEMMs and folded
    /// adapters. Defaults to `false`.
    #[serde(default)]
    pub bf16_gemm: Option<bool>,
    /// HunyuanVideo 1.5 only: expand a short prompt into a detailed caption via
    /// the rewrite endpoint before encoding. Defaults to `true` (the model needs
    /// detailed captions); `false` sends the raw prompt. Other models ignore it.
    #[serde(default)]
    pub rewrite: Option<bool>,
    /// HunyuanVideo 1.5 only: which rewriter model to run when `rewrite` is set.
    /// `fast` (default) = the ~2.5GB Qwen3-VL-4B (budget-honest), `full` = the
    /// ~5.85GB Qwen3-VL-8B. Ignored when `rewrite` is false or by other models.
    #[serde(default)]
    pub rewrite_quality: Option<RewriteQuality>,
    /// Opt out of the cooperative-matrix (tensor-core) path; see
    /// [`JobSpec::disable_coopmat`].
    #[serde(default)]
    pub disable_coopmat: Option<bool>,
    /// User adapters (vault LoRAs) to fold into the DiT for this generation, in
    /// fold order. Each `id` is a `vault list` entry for THIS model. Empty/absent
    /// = the plain base model. Only models that support adapters (AnyFlow,
    /// FastWan2.1-1.3B) accept a non-empty list; requires `password`.
    #[serde(default)]
    pub lora: Vec<LoraSpec>,
    /// Vault password, required when `lora` is non-empty. Transient: used to
    /// decrypt the adapters for this request only, never stored or logged.
    #[serde(default)]
    pub password: Option<String>,
}

impl VideoSpec {
    /// A one-prompt video with the model's defaults.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompts: vec![prompt.into()],
            ..Self::default()
        }
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct FaceSwapSpec {
    pub model: Option<SwapModel>,
    /// Local path to the input video (the server reads it directly; localhost
    /// deployments only). Mutually exclusive with `input_video_b64`.
    #[serde(default)]
    pub input_video: Option<String>,
    /// Local path to the source face image. Mutually exclusive with
    /// `source_image_b64`.
    #[serde(default)]
    pub source_image: Option<String>,
    /// Base64-encoded input VIDEO bytes (mp4), for browser uploads. Held
    /// RAM-first; a large upload spills to an encrypted on-disk blob under a
    /// per-request ephemeral key (never plaintext on disk). Takes precedence over
    /// `input_video` when both are set. Prefer `input_video_upload` for large
    /// clips: base64-in-JSON inflates the body ~33% and hits the JSON size cap.
    #[serde(default)]
    pub input_video_b64: Option<String>,
    /// Id of a video previously streamed to `POST /uploads`. The raw mp4 rides
    /// its own request body (no base64, no JSON size cap); the server holds it
    /// RAM-first / encrypted-spill under a TTL until this job consumes it. Takes
    /// precedence over `input_video_b64` and `input_video`.
    #[serde(default)]
    pub input_video_upload: Option<String>,
    /// Base64-encoded source FACE image bytes (PNG/JPEG), for browser uploads.
    /// Takes precedence over `source_image` when both are set.
    #[serde(default)]
    pub source_image_b64: Option<String>,
    /// Opt out of the cooperative-matrix (tensor-core) path; see
    /// [`JobSpec::disable_coopmat`].
    #[serde(default)]
    pub disable_coopmat: Option<bool>,
    /// Intersect the paste mask with an XSeg occlusion mask so occluders
    /// (hands/hair/glasses) crossing the face show the original frame through.
    /// Adds one ONNX forward per face.
    #[serde(default)]
    pub occlusion_mask: Option<bool>,
    /// Intersect the paste mask with HyperSwap's own confidence mask (free).
    #[serde(default)]
    pub hyperswap_mask: Option<bool>,
    /// Run the GFPGAN face enhancer on each swapped face.
    #[serde(default)]
    pub enhance: Option<bool>,
    /// Detect faces every Nth frame, reusing the previous detection in between.
    /// 1 = every frame (default). Higher = faster, looser tracking.
    #[serde(default)]
    pub detect_stride: Option<u32>,
    /// Output H.264 bitrate as a multiple of the source video bitrate (default
    /// 1.15). Falls back to a bits-per-pixel target if the source bitrate is
    /// unknown.
    #[serde(default)]
    pub bitrate_scale: Option<f32>,
    /// Only swap+output the source window starting at this many seconds (rebased
    /// to 0). Default: clip start.
    #[serde(default)]
    pub start_secs: Option<f32>,
    /// Only swap+output the source window ending at this many seconds. Default:
    /// clip end.
    #[serde(default)]
    pub end_secs: Option<f32>,
    /// dreamid-v: denoise steps (default 16).
    #[serde(default)]
    pub steps: Option<u32>,
    /// dreamid-v: image-CFG guidance scale on the source face (default 4).
    #[serde(default)]
    pub guide_scale: Option<f32>,
    /// dreamid-v: seed (default random).
    #[serde(default)]
    pub seed: Option<u64>,
    /// dreamid-v: working size; the clip is resized toward this pixel area,
    /// its aspect kept (default 832x480, multiples of 16).
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    /// dreamid-v opt-in: the unguided forward every N steps (default 1).
    #[serde(default)]
    pub cfg_every: Option<u32>,
    /// dreamid-v opt-in: run on the face region only, pasted back at the
    /// source resolution.
    #[serde(default)]
    pub face_crop: Option<bool>,
}

/// `GET /capabilities`: what the server's GPU supports.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct Capabilities {
    /// GPU supports the coopmat (tensor-core) matmul path.
    pub coopmat: bool,
    /// The native accelerator (CUDA) is present: the MiniMax-H3 family's
    /// longer row limits (`VideoInfo::max_rows`) apply.
    #[serde(default)]
    pub accelerator: bool,
}

/// The `POST /jobs` response.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct CreateResponse {
    pub id: String,
    pub queue_position: usize,
}

/// The `POST /uploads` response: an opaque id a job spec references via
/// `input_video_upload`, plus the received byte count.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct UploadResponse {
    pub id: String,
    pub size: usize,
}

/// Coarse job lifecycle state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum JobStateKind {
    Queued,
    /// Taken by a worker: waiting for the key, then opening the spec.
    Starting,
    Running,
    /// Paused and held: out of the queue until resumed.
    Paused,
    Done,
    Failed,
    Cancelled,
}

/// Serializable mirror of [`Stage`] (the wire shape of a progress event).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(tag = "stage", rename_all = "camelCase")]
pub enum ProgressStage {
    /// The job has a worker and is loading its model (see [`Stage::Loading`]).
    Loading,
    TextEncode,
    Step {
        i: u32,
        n: u32,
    },
    // Enum-level `rename_all` renames the variant tag, not struct-variant
    // fields, so camelCase the fields explicitly (clients read `numChunks` /
    // `numSteps`).
    #[serde(rename_all = "camelCase")]
    ChunkStep {
        chunk: u32,
        num_chunks: u32,
        step: u32,
        num_steps: u32,
    },
    VaeDecode,
    FrameSwapped {
        done: u32,
        total: u32,
    },
    Audio {
        ms: u32,
    },
    Bake,
}

impl From<Stage> for ProgressStage {
    fn from(s: Stage) -> Self {
        match s {
            Stage::Loading => ProgressStage::Loading,
            Stage::TextEncode => ProgressStage::TextEncode,
            Stage::Step { i, n } => ProgressStage::Step { i, n },
            Stage::ChunkStep {
                chunk,
                num_chunks,
                step,
                num_steps,
            } => ProgressStage::ChunkStep {
                chunk,
                num_chunks,
                step,
                num_steps,
            },
            Stage::VaeDecode => ProgressStage::VaeDecode,
            Stage::FrameSwapped { done, total } => ProgressStage::FrameSwapped { done, total },
            Stage::Audio { ms } => ProgressStage::Audio { ms },
            Stage::Bake => ProgressStage::Bake,
        }
    }
}

impl From<ProgressStage> for Stage {
    fn from(s: ProgressStage) -> Self {
        match s {
            ProgressStage::Loading => Stage::Loading,
            ProgressStage::TextEncode => Stage::TextEncode,
            ProgressStage::Step { i, n } => Stage::Step { i, n },
            ProgressStage::ChunkStep {
                chunk,
                num_chunks,
                step,
                num_steps,
            } => Stage::ChunkStep {
                chunk,
                num_chunks,
                step,
                num_steps,
            },
            ProgressStage::VaeDecode => Stage::VaeDecode,
            ProgressStage::FrameSwapped { done, total } => Stage::FrameSwapped { done, total },
            ProgressStage::Audio { ms } => Stage::Audio { ms },
            ProgressStage::Bake => Stage::Bake,
        }
    }
}

/// What a finished job produced (the SSE `done` payload + status `result`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct JobResult {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: Option<u32>,
    pub seed: Option<u64>,
    /// Relative URL to fetch the artifact bytes.
    pub result_url: String,
    /// Text jobs: token counts and speed (the reply itself is the artifact).
    #[serde(default)]
    pub text: Option<TextResult>,
    /// Audio jobs: the clip's length and rate (the WAV is the artifact).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioResult>,
    /// With `VideoSpec.lastFrame`: the last frame as a PNG, sealed under the
    /// job key (`crate::jobkey` blob, base64).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_frame: Option<String>,
}

/// A finished audio clip.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct AudioResult {
    pub seconds: f32,
    pub sample_rate: u32,
}

/// Token counts and timings of a finished text job.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct TextResult {
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    /// The session node this reply created (session jobs only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_node: Option<String>,
    #[serde(default)]
    pub finish_reason: crate::tools::FinishReason,
    /// With `finishReason: toolCalls`: the calls, a JSON array of
    /// `ToolCall`, sealed under the job key (`crate::jobkey` blob, base64).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<String>,
}

/// Snapshot of a job for `GET /jobs/{id}`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct JobStatus {
    pub id: String,
    pub state: JobStateKind,
    pub priority: i32,
    pub queue_position: Option<usize>,
    pub progress: Option<ProgressStage>,
    pub result: Option<JobResult>,
    pub error: Option<String>,
    /// Whether the job can pause now: it runs a model that can, and is not
    /// already pausing.
    #[serde(default)]
    pub pausable: bool,
}

/// One `GET /jobs` row: structural fields only (the spec is sealed; no result
/// or error text).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct JobListEntry {
    pub id: String,
    pub state: JobStateKind,
    pub priority: i32,
    /// Run-order index while queued.
    pub queue_position: Option<usize>,
    pub progress: Option<ProgressStage>,
    /// Seconds since submit.
    pub age_secs: u64,
    /// See [`JobStatus::pausable`].
    #[serde(default)]
    pub pausable: bool,
}

/// `GET /jobs` body: pending jobs in run order, then the rest newest first.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct JobList {
    pub jobs: Vec<JobListEntry>,
}

/// One SSE event payload. `type` tags the variant; the SSE `event:` name is
/// [`JobEvent::kind`]. The server serializes these; a `RemoteExecutor` parses
/// them back.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum JobEvent {
    Queued {
        position: usize,
    },
    Started,
    Progress {
        stage: ProgressStage,
    },
    Log {
        message: String,
    },
    /// A streamed piece of a text job's reply, sealed under the job key
    /// (`crate::jobkey` blob, base64): reply text never crosses the server in
    /// the clear.
    Text {
        sealed: String,
    },
    Done {
        result: JobResult,
    },
    Error {
        message: String,
    },
    Cancelled,
    /// The job paused (see [`PauseMode`]) and gave up its worker. It resumes
    /// from its last finished step. `held`: it waits for `POST
    /// /jobs/{id}/resume`; else it is back in the queue (a `queued` event
    /// follows).
    Paused {
        held: bool,
    },
}

impl JobEvent {
    pub fn kind(&self) -> &'static str {
        match self {
            JobEvent::Queued { .. } => "queued",
            JobEvent::Started => "started",
            JobEvent::Progress { .. } => "progress",
            JobEvent::Log { .. } => "log",
            JobEvent::Text { .. } => "text",
            JobEvent::Done { .. } => "done",
            JobEvent::Error { .. } => "error",
            JobEvent::Cancelled => "cancelled",
            JobEvent::Paused { .. } => "paused",
        }
    }

    /// Terminal events end the SSE stream.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            JobEvent::Done { .. } | JobEvent::Error { .. } | JobEvent::Cancelled
        )
    }
}

/// `GET /models` body: every model this server runs.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct ModelList {
    pub models: Vec<ModelInfo>,
}

/// What a model runs, takes and makes.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    /// The job spec's `model` value.
    pub id: String,
    pub kind: ModelKind,
    /// One-line description.
    pub title: String,
    /// The model a spec without `model` runs.
    pub default: bool,
    /// Every weight file its default job needs is on the server already (else
    /// the first job downloads them, when the server allows it).
    pub downloaded: bool,
    /// Its jobs can pause (`POST /jobs/{id}/pause`).
    pub pausable: bool,
    /// The media it takes (images, audio clips, a video); empty: only the
    /// prompt.
    pub inputs: Vec<InputSlot>,
    /// The media a result carries: `[text]`, `[image]`, `[video]` or
    /// `[video, audio]` (a soundtrack: generated, or for face swap the input
    /// video's own, copied).
    pub outputs: Vec<Media>,
    /// Image / video models: what sets the output size, and its rules.
    pub size: Option<SizeRules>,
    /// Video models.
    pub video: Option<VideoInfo>,
    /// Audio models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioInfo>,
    /// 3D character models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character: Option<CharacterInfo>,
    /// Music models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub music: Option<MusicInfo>,
}

/// What a music model makes besides its inputs.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct MusicInfo {
    /// Output sample rate (Hz); the artifact is a stereo 16-bit WAV.
    pub sample_rate: u32,
    /// Longest song (seconds; the model may end sooner).
    pub max_seconds: f32,
    /// How to use it well (description, lyrics tags).
    pub notes: String,
}

/// What a character model makes and takes besides its inputs.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct CharacterInfo {
    pub part: crate::model::CharacterPart,
    /// Motion: longest sentence (seconds; each sentence is a segment).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seconds: Option<f32>,
    /// Motion: longest clip (seconds, all sentences).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_total_seconds: Option<f32>,
    /// Body: the named controls `controls` takes, each `[name, min, max]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub controls: Vec<(String, f32, f32)>,
    /// Body: the face views a job with photos generates (unless given as
    /// `viewImages`): the image-edit jobs that make them, one per prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_views: Option<FaceViewsInfo>,
    /// How to use it well.
    pub notes: String,
}

/// A body description as the text model reads it onto the body's controls.
/// `None` / empty: the description does not say (photos or defaults decide).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct BodyReading {
    /// 0 male .. 1 female.
    #[serde(default)]
    pub gender: Option<f32>,
    #[serde(default)]
    pub age_years: Option<f32>,
    #[serde(default)]
    pub height_cm: Option<f32>,
    /// 0 frail .. 0.5 average .. 1 bodybuilder.
    #[serde(default)]
    pub muscle: Option<f32>,
    /// 0 very thin .. 0.5 average .. 1 obese.
    #[serde(default)]
    pub weight: Option<f32>,
    /// Body proportions: 0 .. 0.5 average .. 1 idealized.
    #[serde(default)]
    pub proportions: Option<f32>,
    /// Bust size: 0 small .. 0.5 average .. 1 large.
    #[serde(default)]
    pub cupsize: Option<f32>,
    /// 0 soft .. 1 firm.
    #[serde(default)]
    pub firmness: Option<f32>,
    /// Ancestry mix (each 0..1).
    #[serde(default)]
    pub african: Option<f32>,
    #[serde(default)]
    pub asian: Option<f32>,
    #[serde(default)]
    pub caucasian: Option<f32>,
    #[serde(default)]
    pub skin_color: Option<[u8; 3]>,
    #[serde(default)]
    pub eye_color: Option<[u8; 3]>,
    #[serde(default)]
    pub hair_color: Option<[u8; 3]>,
    /// `bald`, `buzz`, `short`, `medium`, `long`, `curly`, `ponytail`,
    /// `high ponytail`, `bun`, `high bun`, `two buns`.
    #[serde(default)]
    pub hair_style: Option<String>,
    /// 0 straight .. 1 tight coils.
    #[serde(default)]
    pub hair_curl: Option<f32>,
    /// A beard or moustache (`Some(false)`: clean-shaven).
    #[serde(default)]
    pub facial_hair: Option<bool>,
    /// Loose hair falls behind the ears (tucked back, or ears the
    /// description features, such as pointed elf ears).
    #[serde(default)]
    pub hair_behind_ears: Option<bool>,
    /// Local body-shape changes (the body model's targets, `-1..1`).
    #[serde(default)]
    pub body_shape: Vec<ShapeChange>,
}

/// One local body-shape change: a target name and how far (`-1..1`;
/// negative = the opposite direction).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct ShapeChange {
    pub name: String,
    pub amount: f32,
}

/// A pair's motion: a second character moving with the first.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct PairSpec {
    /// The second character (base64 GLB): the pair's clip is made for both
    /// (`partnerPrompt` its motion), the partner facing the first, and the
    /// result holds both. A character already paired keeps its partner
    /// without this.
    #[serde(default)]
    pub partner: Option<String>,
    /// The partner's motion, in words (the prompt is the first's).
    #[serde(default)]
    pub partner_prompt: Option<String>,
    /// Where the two touch over the new clip, `LEAD:PARTNER[@START-END]`,
    /// each place `PART/FACE[/ALONG]`: a part (`head`, `neck`, `chest`,
    /// `belly`, `waist`, `hips`, `shoulder-l`, `upper-arm-l`, `forearm-l`,
    /// `hand-l`, `thigh-l`, `shin-l`, `foot-l`, and their `-r`), a side
    /// (`front`, `back`, `left`, `right`, `top`, `bottom`, `inner`, `outer`,
    /// `palm`) and how far along the part (0..1, default 0.5); the times are
    /// shares of the clip (default all of it). E.g.
    /// `hand-r/palm:chest/back/0.6@0.2-0.9`. Absent or empty: the text model
    /// reads them from the two motions' descriptions (a description-only
    /// job returns that reading, `{"contacts": [...]}`, to see and edit).
    #[serde(default)]
    pub contacts: Option<Vec<String>>,
}

/// One garment as the text model reads it: its kind, the cut parameters
/// that kind uses (the rest are ignored), its thickness and fabric.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct GarmentReading {
    pub name: String,
    /// `top`, `bottom`, `skirt`, `dress`, `bodysuit`, `leotard`, `overalls`,
    /// `bra`, `socks` or `shoes`.
    pub kind: String,
    /// Top: 0 sleeveless .. 0.3 short .. 0.55 elbow .. 1 wrist.
    pub sleeve: f32,
    /// Top: 0 cropped .. 0.5 waist .. 1 hips .. 1.4 upper thigh. Skirt:
    /// 0.25 mini .. 0.5 knee .. 0.75 midi .. 1 ankle.
    pub length: f32,
    /// Top: 0 crew .. 1 deep scoop.
    pub neck: f32,
    /// Sleeveless top, dress or leotard: its shoulder straps, 0 spaghetti ..
    /// 1 wide tank (unset: from the neckline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strap: Option<f32>,
    /// Bottom: 0 high-cut briefs (a bikini's) .. 0.12 boy shorts .. 0.35
    /// shorts .. 0.6 knee .. 1 ankle .. 1.1 to the floor (a break) .. 1.2
    /// stacked (as cloth: the length past the ankle falls over the feet).
    pub leg: f32,
    /// Bottom: 0 skin-tight .. 0.6 jeans .. 1 straight .. 1.5 baggy. Top:
    /// 0 skin-tight .. 1 regular .. 2 oversized.
    pub ease: f32,
    /// Bottom: how far below the waist the top edge sits, 0 at the waist ..
    /// 0.25 low-rise .. 0.5 low on the hips (a bikini's).
    #[serde(default)]
    pub low: f32,
    /// Skirt: 0 straight .. 1 full.
    pub flare: f32,
    /// Bra: how far up the breast its cups reach, 0 demi (level with the
    /// apex) .. 1 full.
    #[serde(default)]
    pub cup: f32,
    /// Bra: its cups' shape, 0 round .. 1 triangles.
    #[serde(default)]
    pub shape: f32,
    /// Bra: its band, 0 a string .. 1 a bra's band (unset: a band).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<f32>,
    /// Bra: straps around the back of the neck.
    #[serde(default)]
    pub halter: bool,
    /// Briefs: the sides' height, 0 strings .. 1 full (unset: full).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side: Option<f32>,
    /// Briefs: the seat's cover, 0 a thong .. 1 full (unset: full).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub back: Option<f32>,
    /// Socks / shoes: 0 ankle .. 1 knee; socks .. 1.75 thigh-high
    /// (stockings).
    pub height: f32,
    /// 0 thin (a tee) .. 1 heavy (a winter coat).
    pub thickness: f32,
    /// How much light the cloth lets through, seen square on: 0 opaque
    /// (most cloth) .. 0.3 thin (voile, a thin white tee) .. 0.6 sheer
    /// (chiffon, organza, sheer stockings) .. 0.85 open (tulle, fishnet).
    #[serde(default)]
    pub sheer: f32,
    pub color: [u8; 3],
    /// Stripe / plaid second color.
    pub accent: [u8; 3],
    /// `plain`, `denim`, `knit`, `leather`, `satin`, `stripes`, `plaid`,
    /// `floral`, `fur`.
    pub pattern: String,
    /// A front panel in the accent color down the chest and belly (an
    /// animal costume's belly patch).
    #[serde(default)]
    pub panel: bool,
}

/// How a body job's face views are made: image jobs on `model`, `size`
/// square, the first photo as Picture 1, one per prompt in order (the first
/// `faceViews` of them).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct FaceViewsInfo {
    pub model: String,
    pub size: u32,
    pub prompts: Vec<String>,
}

/// What an audio model takes and makes besides its media inputs.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct AudioInfo {
    /// `speech` (says `text`) or `sound` (makes the sound `text` describes).
    pub kind: AudioKindInfo,
    /// Output sample rate (Hz); the artifact is a mono 16-bit WAV.
    pub sample_rate: u32,
    /// Longest output (seconds).
    pub max_seconds: f32,
    /// Takes `instruct` (a written voice / delivery description).
    pub instruct: bool,
    /// `language` values it takes (`auto` = detect).
    pub languages: Vec<String>,
    /// How to use it well (prompting, cloning).
    pub notes: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub enum AudioKindInfo {
    Speech,
    Sound,
}

/// A model family, as a job spec's `kind` names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub enum ModelKind {
    Text,
    Image,
    Audio,
    Video,
    FaceSwap,
    Character,
    Music,
}

/// One kind of image input a model takes.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct InputSlot {
    /// The spec field that carries it (`inputImages`, `inputImage`,
    /// `refImages`, `refAudios`, `sourceImageB64`, `inputVideoUpload`).
    pub field: String,
    /// What the field holds: base64 file bytes (or an upload id) of this
    /// medium.
    pub media: Media,
    /// File types it decodes (lowercase extensions).
    pub formats: Vec<String>,
    pub used_as: InputUse,
    pub min: u32,
    pub max: u32,
    /// How a prompt names the n-th item of this slot (`{n}` from 1, in the
    /// field's order), when it can. Each slot counts on its own: with two
    /// images and one clip, `<Picture 1>`, `<Picture 2>` and `<Audio 1>`.
    pub prompt_tag: Option<String>,
    /// How the model uses it and any rule beyond `min` / `max`.
    pub notes: String,
}

/// A medium a model takes or makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub enum Media {
    Text,
    Image,
    Video,
    Audio,
    /// A 3D asset: a GLB (glTF 2.0 binary).
    Model,
}

/// What a model does with an input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub enum InputUse {
    /// Conditioning for an edit or a composition (several, in prompt order).
    Condition,
    /// The one image an edit changes.
    Edit,
    /// The video's first frame.
    FirstFrame,
    /// Named references the video draws on: people, objects, styles
    /// (images), a voice or a sound (audio).
    Reference,
    /// The face to swap in.
    Face,
    /// The media a job edits: a face swap's video, the song a cover or
    /// repaint works from.
    Target,
    /// The voice speech is spoken in.
    Voice,
    /// The character a part builds on (a previous character GLB).
    Character,
}

/// What decides the output size, and the sizes allowed.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct SizeRules {
    /// Width and height must be multiples of this.
    pub multiple: u32,
    pub default_width: u32,
    pub default_height: u32,
    /// With input images, the output can take the last input's aspect ratio
    /// at the requested pixel area: when the spec sets no size, or sets
    /// `keepSize: false`.
    pub follows_last_input: bool,
}

/// Video limits that matter to callers.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
#[serde(rename_all = "camelCase")]
pub struct VideoInfo {
    /// Playback frame rate (fixed when `fixedFps`).
    pub fps: u32,
    pub fixed_fps: bool,
    /// At the default size, the most frames one clip can have on this
    /// server's GPU budget (larger sizes allow fewer); `None`: set by the
    /// prompt's length (a longer one leaves fewer).
    pub max_frames: Option<u32>,
    /// Legal clip lengths: `frameStep * n + frameOffset` frames (`n >= 0`).
    /// Other requests are moved onto this grid (see `framesRoundUp`).
    pub frame_step: u32,
    pub frame_offset: u32,
    /// Off-grid lengths round UP to the next legal one (else to the nearest).
    pub frames_round_up: bool,
    /// Several prompts render as chained clips (each starts on the previous
    /// one's last frame).
    pub chained_clips: bool,
    /// MiniMax-H3 / FastH3: the most packed rows one clip may have on this
    /// server (its accelerator decides). Count a clip's rows with
    /// `thinfer_client::h3::packed_rows`; a longer clip is refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rows: Option<u32>,
}
