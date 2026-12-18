//! The local execution path: load weights, run the model, encode the output.
//! Holds the wgpu backend so a long-running host (thinfer-serve) builds it once
//! and reuses it across jobs; the CLI just builds one per invocation. Callers
//! ensure the request's files are cached first (see [`crate::download`]); `run`
//! assumes they are present and opens them.

#[cfg(feature = "vault")]
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::model::{
    ImageModelEngine, SwapModelEngine, VaeChoiceEngine, VideoModelEngine, VideoSamplerEngine,
};
use thinfer_core::backend::WgpuBackend;
use thinfer_core::format::gguf::GgufSource;
use thinfer_core::format::safetensors::SafetensorsSource;
use thinfer_core::format::safetensors::ShardedSafetensorsSource;
use thinfer_core::format::union::{RenamedSource, UnionSource};
use thinfer_core::residency::WeightResidency;
use thinfer_core::tokenizer::Tokenizer;
#[cfg(feature = "vault")]
use thinfer_core::weight::WeightId;
use thinfer_core::weight::WeightSource;
use thinfer_models::common::lora as vault_lora;
use thinfer_models::faceswap::image::Image;
use thinfer_models::ideogram4::lora::LoraFoldSource;
use thinfer_models::ideogram4::manifest::role as idrole;
use thinfer_models::ideogram4::pipeline::{
    self as idpipe, GenerationParams as IdParams, Ideogram4Pipeline,
};
use thinfer_models::krea::manifest::role as krole;
use thinfer_models::krea::pipeline::{self as kreapipe, KreaPipeline};
use thinfer_models::qwen_image::manifest::role as qrole;
use thinfer_models::qwen_image::pipeline::{self as qpipe, QwenImagePipeline};
use thinfer_models::qwen_image::text_encoder::qwen2vl_gguf_renames;
use thinfer_models::wan::manifest as wanmf;
use thinfer_models::wan::pipeline::{
    self as wanpipe, GenerationParams as WanParams, VaeChoice, WanModel, WanVariant, WanVideo,
};
use thinfer_models::wan::source::{dit_gguf_renames, open_dreamidv_source, open_wan22_source};
use thinfer_models::z_image::manifest::role as zrole;
use thinfer_models::z_image::pipeline::{self as zpipe, GenerationParams as ZParams, ZImageModel};
use thinfer_models::z_image::qwen3_gguf_renames;
use thinfer_models::z_image::source::{GgufOpeners, ZImageSource};
use thinfer_models::z_image::tokenizer::format_qwen3_prompt;
use thinfer_native::MmapFileOpener;
use thinfer_native::tokenizer::HfTokenizer;

use crate::codec;
use crate::config::{BackendConfig, init_backend, random_seed};
use crate::download::{resolve_file, resolve_role};
use crate::model::VideoModelId;
use crate::progress::{ProgressSink, Stage};
use crate::request::{
    FaceSwapRequest, ImageRequest, JobRequest, JobSummary, VideoFormat, VideoInput, VideoRequest,
};

/// Image-model weight-residency cap for thin (8GB) hardware. serve runs a high
/// global `vram_budget` (6.5G) so the LTX VAE tiler seeds large tiles; LTX caps
/// its own DiT residency to 2G internally (see `ltx::LTX_VRAM_BUDGET_CAP`), so
/// that global budget only feeds its VAE phase. Image DiTs have NO such internal
/// cap, so the raw 6.5G budget would pin nearly the whole 8GB card as resident
/// weights and starve the activation workspace, OOMing at larger resolutions.
/// Cap image residency so bigger images keep several GB of device slack; callers
/// requesting LESS keep it (the cap only lowers an over-large budget). Revisit
/// for >8GB cards.
const IMAGE_VRAM_BUDGET_CAP: u64 = 5 * 1024 * 1024 * 1024;

/// Lower an over-large residency budget to [`IMAGE_VRAM_BUDGET_CAP`] for the
/// image pipelines (see the constant's rationale).
fn image_budget(
    budget: thinfer_core::policy::ResidencyBudget,
) -> thinfer_core::policy::ResidencyBudget {
    thinfer_core::policy::ResidencyBudget {
        vram_bytes: budget.vram_bytes.min(IMAGE_VRAM_BUDGET_CAP),
        ..budget
    }
}

/// Runs jobs on this machine's GPU. Construct once; the backend is reused.
/// The last text model stays loaded between text jobs ([`crate::llm::WarmLlm`]):
/// another text model releases it first, and so does any other job (all of
/// it, or with [`Self::keep_text_host`] only its VRAM).
pub struct LocalExecutor {
    backend: Arc<WgpuBackend>,
    warm_llm: std::sync::Mutex<Option<crate::llm::WarmLlm>>,
    /// The last audio model, between audio jobs (any other job frees it).
    warm_audio: std::sync::Mutex<Option<crate::audio::WarmAudio>>,
    keep_text_host: bool,
}

/// Run `req` without a GPU device when it needs none (a character part that
/// runs no model), so such jobs take no VRAM; `None` when it needs one.
pub async fn run_on_host(
    req: &JobRequest,
    sink: &dyn ProgressSink,
) -> Option<Result<JobSummary, String>> {
    match req {
        JobRequest::Character(r) if !req.needs_device() => {
            Some(crate::character::run(None, r, sink).await)
        }
        _ => None,
    }
}

impl LocalExecutor {
    pub async fn new(cfg: BackendConfig) -> Result<Self, String> {
        Ok(Self {
            backend: init_backend(cfg).await?,
            warm_llm: std::sync::Mutex::new(None),
            warm_audio: std::sync::Mutex::new(None),
            keep_text_host: false,
        })
    }

    /// Keep the warm text model's host side (parsed assets, compiled
    /// pipelines, page-locked expert cache) through other jobs, freeing only
    /// its VRAM, so a text job after one skips that work. Costs the expert
    /// cache's page-locked RAM while those jobs run.
    pub fn keep_text_host(mut self, keep: bool) -> Self {
        self.keep_text_host = keep;
        self
    }

    /// A text or speech model is kept between jobs (loaded, or a text
    /// model's host side).
    pub fn holds_warm_model(&self) -> bool {
        self.warm_llm.lock().unwrap().is_some() || self.warm_audio.lock().unwrap().is_some()
    }

    /// A kept model has weights on the device (buffers of
    /// [`thinfer_core::mem::VramCategory::Weights`] stay between jobs).
    pub fn holds_warm_weights(&self) -> bool {
        self.warm_llm
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|w| w.is_loaded())
            || self.warm_audio.lock().unwrap().is_some()
    }

    /// Release each kept model idle for at least its TTL (text, audio).
    pub fn expire_warm(&self, text_ttl: std::time::Duration, audio_ttl: std::time::Duration) {
        if self.warm_model_idle().is_some_and(|idle| idle >= text_ttl) {
            self.release_warm_model();
        }
        let mut audio = self.warm_audio.lock().unwrap();
        if audio.as_ref().is_some_and(|w| w.idle() >= audio_ttl)
            && let Some(w) = audio.take()
        {
            tracing::info!(model = %w.model(), idle_secs = w.idle().as_secs(), "warm audio model released");
        }
    }

    /// Time until the first kept model's TTL runs out (`None`: none kept).
    pub fn warm_time_left(
        &self,
        text_ttl: std::time::Duration,
        audio_ttl: std::time::Duration,
    ) -> Option<std::time::Duration> {
        let text = self.warm_model_idle().map(|i| text_ttl.saturating_sub(i));
        let audio = self
            .warm_audio
            .lock()
            .unwrap()
            .as_ref()
            .map(|w| audio_ttl.saturating_sub(w.idle()));
        match (text, audio) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Time since a text job last used the kept text model.
    pub fn warm_model_idle(&self) -> Option<std::time::Duration> {
        self.warm_llm.lock().unwrap().as_ref().map(|w| w.idle())
    }

    /// Release the kept text model (its VRAM and RAM).
    pub fn release_warm_model(&self) {
        let warm = self.warm_llm.lock().unwrap().take();
        if let Some(w) = &warm {
            tracing::info!(
                idle_secs = w.idle().as_secs(),
                host_bytes = w.host_bytes(),
                "warm text model released"
            );
        }
    }

    /// The wgpu backend, for the caller's end-of-run memory rollup.
    pub fn backend(&self) -> &Arc<WgpuBackend> {
        &self.backend
    }

    /// Execute a request to completion, reporting progress through `sink`.
    pub async fn run(
        &self,
        req: &JobRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        // An audio job keeps only an audio model warm; anything else frees it.
        if let JobRequest::Audio(r) = req {
            self.release_text_device();
            let mut warm = self.warm_audio.lock().unwrap().take();
            let out = crate::audio::run(&self.backend, r, sink, &mut warm).await;
            *self.warm_audio.lock().unwrap() = warm;
            return out;
        }
        self.warm_audio.lock().unwrap().take();
        if let JobRequest::Text(r) = req {
            let mut warm = self.warm_llm.lock().unwrap().take();
            let out = crate::llm::run(&self.backend, r, sink, &mut warm).await;
            *self.warm_llm.lock().unwrap() = warm;
            return out;
        }
        // Any other job needs the room: the loaded text model goes first
        // (its VRAM at least).
        self.release_text_device();
        match req {
            JobRequest::Image(r) => self.run_image(r, sink).await,
            JobRequest::Text(_) | JobRequest::Audio(_) => unreachable!("handled above"),
            JobRequest::Video(r) => self.run_video(r, sink).await,
            JobRequest::FaceSwap(r) => self.run_faceswap(r, sink).await,
            JobRequest::Character(r) => self.run_character(r, sink).await,
            JobRequest::Music(r) => crate::music::run(&self.backend, r, sink).await,
        }
    }

    /// A character part; a body from photos first gets its face views from
    /// the image-edit model (in RAM, added after the photos).
    async fn run_character(
        &self,
        req: &crate::character::CharacterRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        let portrait = req.portrait_request();
        let views = req.view_requests();
        if portrait.is_none() && views.is_empty() && req.views.is_empty() {
            return crate::character::run(Some(&self.backend), req, sink).await;
        }
        let mut req = req.clone();
        if let Some(p) = portrait {
            sink.note("painting a portrait from the description");
            let capture = crate::progress::Capture::new(sink);
            self.run_image(&p, &capture).await?;
            let png = capture.take().ok_or("the portrait made no image")?;
            req.refs.push(crate::request::ImageBytes(png));
            req.face_views = req.face_views.min(crate::character::views::AFTER_PORTRAIT);
        }
        let views = req.view_requests();
        let mut made = Vec::with_capacity(views.len());
        for (i, v) in views.iter().enumerate() {
            sink.note(&format!("face view {} of {}", i + 1, views.len()));
            let capture = crate::progress::Capture::new(sink);
            self.run_image(v, &capture).await?;
            made.push(capture.take().ok_or("the face view made no image")?);
        }
        if req.views_only {
            let packed = crate::character::views::pack(&made);
            crate::progress::write_artifact(sink, &req.output, packed)?;
            return Ok(JobSummary {
                output: req.output.clone(),
                ..Default::default()
            });
        }
        req.refs
            .extend(made.into_iter().map(crate::request::ImageBytes));
        // Views made (and reviewed) beforehand: extra photos after the real
        // ones. Moved only now: `view_requests` makes none while they are set.
        if !req.views.is_empty() {
            sink.note(&format!(
                "using {} face view(s) given with the job",
                req.views.len()
            ));
            let given = std::mem::take(&mut req.views);
            req.refs.extend(given);
        }
        crate::character::run(Some(&self.backend), &req, sink).await
    }

    /// Free the kept text model's VRAM (all of it, or with
    /// [`Self::keep_text_host`] its device side only).
    fn release_text_device(&self) {
        if self.keep_text_host {
            if let Some(w) = self.warm_llm.lock().unwrap().as_mut() {
                w.release_device();
            }
        } else {
            self.release_warm_model();
        }
    }

    async fn run_image(
        &self,
        req: &ImageRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        req.validate()?;
        match req.model.kind() {
            crate::model::ImageKind::ZImage => self.run_zimage(req, sink).await,
            crate::model::ImageKind::Ideogram4 => self.run_ideogram4(req, sink).await,
            crate::model::ImageKind::QwenImageEdit => self.run_qwen_image_edit(req, sink).await,
            crate::model::ImageKind::QwenImage => self.run_qwen_image(req, sink).await,
            crate::model::ImageKind::Krea2 => self.run_krea(req, sink).await,
            crate::model::ImageKind::QwenImage21 => {
                crate::qwen21::run(&self.backend, req, image_budget(req.budget), sink).await
            }
        }
    }

    async fn run_zimage(
        &self,
        req: &ImageRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        let manifest = req.model.manifest();
        let variant = req.model.variant();

        let mut weight_openers: Vec<MmapFileOpener> =
            Vec::with_capacity(variant.weight_roles.len());
        for role in variant.weight_roles {
            weight_openers.push(open_mmap(&resolve_role(manifest, role)?).await?);
        }
        let mut open_gguf = Vec::with_capacity(2);
        for role in [variant.dit_gguf_role, variant.te_gguf_role]
            .into_iter()
            .flatten()
        {
            open_gguf.push(open_mmap(&resolve_role(manifest, role)?).await?);
        }
        let gguf_openers = match (open_gguf.pop(), open_gguf.pop()) {
            (Some(te), Some(dit)) => Some(GgufOpeners { dit, te }),
            (None, None) => None,
            _ => return Err("variant must set both gguf roles or neither".into()),
        };
        let source = ZImageSource::open(weight_openers, gguf_openers)
            .await
            .map_err(|e| format!("parse weight files: {e:?}"))?;

        let tokenizer = load_tokenizer(&resolve_role(manifest, zrole::TOKENIZER_JSON)?).await?;

        // A resumed run: the seed it drew and where it stood.
        let resume = sink
            .take_resume()
            .map(|b| read_zimage_paused(&b))
            .transpose()?;
        let seed = resume
            .as_ref()
            .map(|(seed, _)| *seed)
            .or(req.seed)
            .unwrap_or_else(random_seed);
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            model = %req.model, width = req.width, height = req.height,
            steps = req.steps, seed, ram_budget = req.budget.ram_bytes,
            vram_budget = req.budget.vram_bytes, "generate start",
        );
        sink.note(&format!(
            "Generating {}x{} image, {} steps, seed {} ({})",
            req.width, req.height, req.steps, seed, req.model,
        ));

        let progress = |ev: zpipe::ProgressEvent| sink.stage(map_z(ev));
        let params = ZParams {
            prompt: req.prompt.clone(),
            height: req.height,
            width: req.width,
            steps: req.steps,
            seed,
        };
        let residency = WeightResidency::new(source, image_budget(req.budget));
        let model = {
            let _s = tracing::info_span!("model_load").entered();
            // Default Q8: a bf16-source DiT (the bf16 variant) transcodes to Q8
            // at load for the fast i8 matmul. `--full-precision` opts into bf16.
            ZImageModel::load(
                self.backend.clone(),
                residency,
                tokenizer,
                !req.full_precision,
            )
            .await
            .map_err(|e| format!("model load: {e:?}"))?
        };
        let stop_here = || crate::checkpoint::stop_here(sink);
        let ctl = zpipe::StepControl {
            resume: resume.map(|(_, state)| state),
            stop_here: Some(&stop_here),
        };
        let png = match model
            .generate_ctl(&params, Some(&progress), ctl)
            .await
            .map_err(|e| format!("generate: {e:?}"))?
        {
            zpipe::Generated::Done(png) => png,
            zpipe::Generated::Stopped(st) => {
                return Err(crate::checkpoint::stop(sink, ZIMAGE_PAUSED_TAG, |w| {
                    w.u64(seed);
                    w.usize(st.step);
                    w.usize(st.cap_len);
                    w.f32s(&st.cap);
                    w.f32s(&st.sample);
                }));
            }
        };
        let bytes = png.len();
        crate::progress::write_artifact(sink, &req.output, png)?;
        tracing::info!(target: thinfer_core::trace::DIAG, path = %req.output.display(), bytes, "wrote output");

        Ok(JobSummary {
            text: None,
            audio: None,
            session: None,
            tool_calls: Vec::new(),
            last_frame: None,
            output: req.output.clone(),
            width: req.width,
            height: req.height,
            frames: 1,
            fps: None,
            seed: Some(seed),
        })
    }

    /// Ideogram-4 + turbotime LoRA. Distinct from Z-Image: three weight files
    /// (Qwen3-VL encoder GGUF, DiT GGUF folded with the LoRA, FLUX.2 VAE) unioned
    /// into one residency, the DiT GGUF wrapped by [`LoraFoldSource`].
    async fn run_ideogram4(
        &self,
        req: &ImageRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        let manifest = req.model.manifest();
        // Ideogram-4 runs Q8_0 throughout: the LoRA fold dequantizes the base
        // DiT and re-quantizes to Q8_0 (near-lossless). The encoder is Q8_0 too
        // (the quantized Qwen3 GGUFs are mixed-precision and the encoder pipeline
        // probes one dtype uniformly).
        let (dit_role, fold_target) = (idrole::DIT_GGUF_Q8_0, thinfer_core::quant::QuantKind::Q8_0);
        let enc_role = idrole::ENCODER_GGUF_Q8_0;
        let enc = open_mmap(&resolve_role(manifest, enc_role)?).await?;
        let dit = open_mmap(&resolve_role(manifest, dit_role)?).await?;
        let vae = open_mmap(&resolve_role(manifest, idrole::VAE)?).await?;
        let lora = open_mmap(&resolve_role(manifest, idrole::LORA)?).await?;
        let tokenizer = load_tokenizer(&resolve_role(manifest, idrole::TOKENIZER)?).await?;

        // union(encoder-renamed-gguf, lora-folded-dit-gguf, vae-safetensors).
        let enc_src = RenamedSource::with_passthrough(
            GgufSource::open(enc)
                .await
                .map_err(|e| format!("parse encoder gguf: {e:?}"))?,
            qwen3_gguf_renames(),
        );
        let dit_src = LoraFoldSource::new(
            GgufSource::open(dit)
                .await
                .map_err(|e| format!("parse dit gguf: {e:?}"))?,
            SafetensorsSource::open(lora)
                .await
                .map_err(|e| format!("parse lora safetensors: {e:?}"))?,
            fold_target,
        );
        let vae_src = SafetensorsSource::open(vae)
            .await
            .map_err(|e| format!("parse vae safetensors: {e:?}"))?;
        let source = UnionSource::new(UnionSource::new(dit_src, enc_src), vae_src);

        let token_ids = tokenizer
            .encode(&format_qwen3_prompt(&req.prompt), false)
            .map_err(|e| format!("tokenize: {e:?}"))?;
        if token_ids.is_empty() {
            return Err("empty prompt produced no tokens".into());
        }

        // A resumed run: the seed it drew and where it stood.
        let resume = crate::checkpoint::take_steps(sink, IDEOGRAM_PAUSED_TAG)?;
        let seed = resume
            .as_ref()
            .map(|r| r.seed)
            .or(req.seed)
            .unwrap_or_else(random_seed);
        let resume = resume.map(|r| r.state);
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            model = %req.model, width = req.width, height = req.height,
            steps = req.steps, seed, tokens = token_ids.len(), "ideogram4 generate start",
        );
        sink.note(&format!(
            "Generating {}x{} image, {} steps, seed {} ({})",
            req.width, req.height, req.steps, seed, req.model,
        ));

        let progress = |ev: idpipe::ProgressEvent| sink.stage(map_ideo(ev));
        let params = IdParams::new(token_ids, req.height, req.width, req.steps, seed);
        let residency = WeightResidency::new(source, image_budget(req.budget));
        let pipeline = {
            let _s = tracing::info_span!("model_load").entered();
            Ideogram4Pipeline::load(self.backend.clone(), residency, req.i8_matmul)
                .await
                .map_err(|e| format!("model load: {e:?}"))?
        };
        let stop_here = || crate::checkpoint::stop_here(sink);
        let rgb = match pipeline
            .generate_rgb_ctl(
                &params,
                None,
                Some(&progress),
                crate::checkpoint::step_control(resume, &stop_here),
            )
            .await
            .map_err(|e| format!("generate: {e:?}"))?
        {
            thinfer_models::common::Generated::Done((rgb, _, _)) => rgb,
            thinfer_models::common::Generated::Stopped(st) => {
                return Err(crate::checkpoint::stop_steps(
                    sink,
                    IDEOGRAM_PAUSED_TAG,
                    seed,
                    &st,
                ));
            }
        };
        let png = thinfer_models::z_image::pipeline::encode_png(&rgb, req.width, req.height)
            .map_err(|e| format!("encode png: {e}"))?;
        let bytes = png.len();
        crate::progress::write_artifact(sink, &req.output, png)?;
        tracing::info!(target: thinfer_core::trace::DIAG, path = %req.output.display(), bytes, "wrote output");

        Ok(JobSummary {
            text: None,
            audio: None,
            session: None,
            tool_calls: Vec::new(),
            last_frame: None,
            output: req.output.clone(),
            width: req.width,
            height: req.height,
            frames: 1,
            fps: None,
            seed: Some(seed),
        })
    }

    /// Qwen-Image-Edit-Rapid (image->image, CFG-free 4-step). Four sources union
    /// into one residency: DiT GGUF (Q8_0, 1:1 keys), the Qwen2.5-VL encoder GGUF
    /// (renamed), the f16 mmproj (native keys), and the full Qwen-Image KL VAE
    /// (safetensors, encoder+decoder). Host-side input prep (image preprocess +
    /// edit-template tokenization) lives in [`crate::preprocess`].
    async fn run_qwen_image_edit(
        &self,
        req: &ImageRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        let manifest = req.model.manifest();
        let max = crate::preprocess::MAX_EDIT_IMAGES;
        if req.input_images.is_empty() || req.input_images.len() > max {
            return Err(format!(
                "qwen-image-edit-rapid takes 1 to {max} --input-image"
            ));
        }

        // --- 4-source union: dit(1:1) + encoder(renamed) + mmproj(native) + vae ---
        let dit = open_mmap(&resolve_role(manifest, qrole::DIT_GGUF_Q8_0)?).await?;
        let enc = open_mmap(&resolve_role(manifest, qrole::ENCODER_GGUF_Q8_0)?).await?;
        let mmproj = open_mmap(&resolve_role(manifest, qrole::MMPROJ_F16)?).await?;
        let vae = open_mmap(&resolve_role(manifest, qrole::VAE)?).await?;
        let tokenizer = load_tokenizer(&resolve_role(manifest, qrole::TOKENIZER)?).await?;

        let dit_src = GgufSource::open(dit)
            .await
            .map_err(|e| format!("parse dit gguf: {e:?}"))?;
        let enc_src = RenamedSource::with_passthrough(
            GgufSource::open(enc)
                .await
                .map_err(|e| format!("parse encoder gguf: {e:?}"))?,
            qwen2vl_gguf_renames(),
        );
        let mmproj_src = GgufSource::open(mmproj)
            .await
            .map_err(|e| format!("parse mmproj gguf: {e:?}"))?;
        let vae_src = SafetensorsSource::open(vae)
            .await
            .map_err(|e| format!("parse vae safetensors: {e:?}"))?;

        // --- host-side input prep: decode source, preprocess, tokenize ---
        let rgbs = req
            .input_images
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let rgb = image::load_from_memory(&b.0)
                    .map_err(|e| format!("decode input image {}: {e}", i + 1))?
                    .to_rgb8();
                sink.note(&format!(
                    "Loaded Picture {} ({}x{})",
                    i + 1,
                    rgb.width(),
                    rgb.height()
                ));
                Ok::<_, String>(rgb)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let inputs = crate::preprocess::prepare_multi_edit_inputs(&rgbs, &req.prompt, &tokenizer)?;
        drop(rgbs);

        // A resumed run: the seed it drew and where it stood.
        let resume = crate::checkpoint::take_steps(sink, QWEN_EDIT_PAUSED_TAG)?;
        let seed = resume
            .as_ref()
            .map(|r| r.seed)
            .or(req.seed)
            .unwrap_or_else(random_seed);
        let resume = resume.map(|r| r.state);
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            model = %req.model, width = req.width, height = req.height,
            steps = req.steps, seed, tokens = inputs.token_ids.len(),
            images = inputs.images.len(), drop = inputs.drop,
            vit_grids = ?inputs.images.iter().map(|i| i.vit_grid).collect::<Vec<_>>(),
            vae_dims = ?inputs.images.iter().map(|i| i.vae_dims).collect::<Vec<_>>(),
            adapters = req.lora.len(), "qwen-image-edit generate start",
        );
        sink.note(&format!(
            "Generating {}x{} image, {} steps, seed {} ({})",
            req.width, req.height, req.steps, seed, req.model,
        ));

        // Fold any request-time user adapters into the DiT (encrypted vault); the
        // folded source is a distinct type, so each arm hands its concrete source
        // to the shared generic finish (mirrors `run_krea`).
        #[cfg(feature = "vault")]
        if !req.lora.is_empty() {
            let renames = thinfer_models::qwen_image::lora::lora_key_renames();
            let folded = self
                .fold_adapters(
                    dit_src,
                    &req.lora,
                    req.vault_password.as_ref(),
                    &req.vault_dir,
                    &req.model.to_string(),
                    renames,
                    sink,
                )
                .await?;
            let source = UnionSource::new(
                UnionSource::new(UnionSource::new(folded, enc_src), mmproj_src),
                vae_src,
            );
            return self
                .qwen_image_edit_generate(source, req, &inputs, seed, resume, sink)
                .await;
        }
        #[cfg(not(feature = "vault"))]
        if !req.lora.is_empty() {
            return Err("this build has no adapter (vault) support".into());
        }
        let source = UnionSource::new(
            UnionSource::new(UnionSource::new(dit_src, enc_src), mmproj_src),
            vae_src,
        );
        self.qwen_image_edit_generate(source, req, &inputs, seed, resume, sink)
            .await
    }

    /// Load the Qwen-Image EDIT pipeline over `source` (plain or adapter-folded
    /// DiT) and run the CFG-free edit denoise -> PNG. Generic over the source so
    /// the fold and base paths share one body.
    async fn qwen_image_edit_generate<S: WeightSource>(
        &self,
        source: S,
        req: &ImageRequest,
        inputs: &crate::preprocess::MultiEditInputs,
        seed: u64,
        resume: Option<thinfer_models::common::StepState>,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        let residency = WeightResidency::new(source, image_budget(req.budget));
        let pipeline = {
            let _s = tracing::info_span!("model_load").entered();
            // The edit encoder even-pads the sequence (mask layout wants even
            // s_k), so size the rope table to the next even length.
            let max_seq = (inputs.token_ids.len() + 1) & !1;
            QwenImagePipeline::load(
                self.backend.clone(),
                residency,
                max_seq,
                req.i8_matmul,
                true,
            )
            .await
            .map_err(|e| format!("model load: {e:?}"))?
        };
        let progress = |ev: qpipe::ProgressEvent| sink.stage(map_qwen(ev));
        let stop_here = || crate::checkpoint::stop_here(sink);
        let rgb_out = match pipeline
            .generate_edit_rgb_ctl(
                &inputs.token_ids,
                inputs.drop,
                &inputs
                    .images
                    .iter()
                    .map(|i| qpipe::EditImage {
                        pad_start: i.pad_start,
                        vit_pixels: &i.vit_pixels,
                        vit_grid: i.vit_grid,
                        vae_image: &i.vae_image,
                        vae_dims: i.vae_dims,
                    })
                    .collect::<Vec<_>>(),
                req.height,
                req.width,
                req.steps,
                seed,
                Some(&progress),
                crate::checkpoint::step_control(resume, &stop_here),
            )
            .await
            .map_err(|e| format!("generate: {e:?}"))?
        {
            thinfer_models::common::Generated::Done(rgb) => rgb,
            thinfer_models::common::Generated::Stopped(st) => {
                return Err(crate::checkpoint::stop_steps(
                    sink,
                    QWEN_EDIT_PAUSED_TAG,
                    seed,
                    &st,
                ));
            }
        };
        let png = thinfer_models::z_image::pipeline::encode_png(&rgb_out, req.width, req.height)
            .map_err(|e| format!("encode png: {e}"))?;
        let bytes = png.len();
        crate::progress::write_artifact(sink, &req.output, png)?;
        tracing::info!(target: thinfer_core::trace::DIAG, path = %req.output.display(), bytes, "wrote output");

        Ok(JobSummary {
            text: None,
            audio: None,
            session: None,
            tool_calls: Vec::new(),
            last_frame: None,
            output: req.output.clone(),
            width: req.width,
            height: req.height,
            frames: 1,
            fps: None,
            seed: Some(seed),
        })
    }

    /// Qwen-Image-Rapid (text->image, CFG-free 4-step). Same MMDiT as the edit
    /// path but text-only: three sources union into one residency (DiT GGUF
    /// Q8_0, the renamed Qwen2.5-VL encoder GGUF, the Qwen-Image KL VAE), no
    /// mmproj / vision tower. Host-side prep is just the t2i-template tokenize
    /// (see [`crate::preprocess::tokenize_t2i`]).
    async fn run_qwen_image(
        &self,
        req: &ImageRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        let manifest = req.model.manifest();

        // --- 3-source union: dit(1:1) + encoder(renamed) + vae ---
        let dit = open_mmap(&resolve_role(manifest, qrole::DIT_GGUF_Q8_0)?).await?;
        let enc = open_mmap(&resolve_role(manifest, qrole::ENCODER_GGUF_Q8_0)?).await?;
        let vae = open_mmap(&resolve_role(manifest, qrole::VAE)?).await?;
        let tokenizer = load_tokenizer(&resolve_role(manifest, qrole::TOKENIZER)?).await?;

        let dit_src = GgufSource::open(dit)
            .await
            .map_err(|e| format!("parse dit gguf: {e:?}"))?;
        let enc_src = RenamedSource::with_passthrough(
            GgufSource::open(enc)
                .await
                .map_err(|e| format!("parse encoder gguf: {e:?}"))?,
            qwen2vl_gguf_renames(),
        );
        let vae_src = SafetensorsSource::open(vae)
            .await
            .map_err(|e| format!("parse vae safetensors: {e:?}"))?;
        let token_ids = crate::preprocess::tokenize_t2i(&req.prompt, &tokenizer)?;
        // A resumed run: the seed it drew and where it stood.
        let resume = crate::checkpoint::take_steps(sink, QWEN_PAUSED_TAG)?;
        let seed = resume
            .as_ref()
            .map(|r| r.seed)
            .or(req.seed)
            .unwrap_or_else(random_seed);
        let resume = resume.map(|r| r.state);
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            model = %req.model, width = req.width, height = req.height,
            steps = req.steps, seed, tokens = token_ids.len(),
            adapters = req.lora.len(), "qwen-image generate start",
        );
        sink.note(&format!(
            "Generating {}x{} image, {} steps, seed {} ({})",
            req.width, req.height, req.steps, seed, req.model,
        ));

        // Fold any request-time user adapters into the DiT (encrypted vault). The
        // folded source is a distinct type, so each arm hands its concrete source
        // to the shared generic finish (mirrors `run_krea`).
        #[cfg(feature = "vault")]
        if !req.lora.is_empty() {
            let renames = thinfer_models::qwen_image::lora::lora_key_renames();
            let folded = self
                .fold_adapters(
                    dit_src,
                    &req.lora,
                    req.vault_password.as_ref(),
                    &req.vault_dir,
                    &req.model.to_string(),
                    renames,
                    sink,
                )
                .await?;
            let source = UnionSource::new(UnionSource::new(folded, enc_src), vae_src);
            return self
                .qwen_image_generate(source, req, &token_ids, seed, resume, sink)
                .await;
        }
        #[cfg(not(feature = "vault"))]
        if !req.lora.is_empty() {
            return Err("this build has no adapter (vault) support".into());
        }
        let source = UnionSource::new(UnionSource::new(dit_src, enc_src), vae_src);
        self.qwen_image_generate(source, req, &token_ids, seed, resume, sink)
            .await
    }

    /// Load the Qwen-Image t2i pipeline over `source` (plain or adapter-folded
    /// DiT) and run the CFG-free denoise -> PNG. Generic over the source so the
    /// fold and base paths share one body.
    async fn qwen_image_generate<S: WeightSource>(
        &self,
        source: S,
        req: &ImageRequest,
        token_ids: &[u32],
        seed: u64,
        resume: Option<thinfer_models::common::StepState>,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        let residency = WeightResidency::new(source, image_budget(req.budget));
        let pipeline = {
            let _s = tracing::info_span!("model_load").entered();
            // The encoder even-pads to the next even length; size the rope table
            // for it (+2 headroom, matching the e2e gate).
            let max_seq = token_ids.len() + 2;
            QwenImagePipeline::load(
                self.backend.clone(),
                residency,
                max_seq,
                req.i8_matmul,
                false,
            )
            .await
            .map_err(|e| format!("model load: {e:?}"))?
        };
        let progress = |ev: qpipe::ProgressEvent| sink.stage(map_qwen(ev));
        let stop_here = || crate::checkpoint::stop_here(sink);
        let rgb_out = match pipeline
            .generate_rgb_ctl(
                token_ids,
                req.height,
                req.width,
                req.steps,
                seed,
                Some(&progress),
                crate::checkpoint::step_control(resume, &stop_here),
            )
            .await
            .map_err(|e| format!("generate: {e:?}"))?
        {
            thinfer_models::common::Generated::Done(rgb) => rgb,
            thinfer_models::common::Generated::Stopped(st) => {
                return Err(crate::checkpoint::stop_steps(
                    sink,
                    QWEN_PAUSED_TAG,
                    seed,
                    &st,
                ));
            }
        };
        let png = thinfer_models::z_image::pipeline::encode_png(&rgb_out, req.width, req.height)
            .map_err(|e| format!("encode png: {e}"))?;
        let bytes = png.len();
        crate::progress::write_artifact(sink, &req.output, png)?;
        tracing::info!(target: thinfer_core::trace::DIAG, path = %req.output.display(), bytes, "wrote output");

        Ok(JobSummary {
            text: None,
            audio: None,
            session: None,
            tool_calls: Vec::new(),
            last_frame: None,
            output: req.output.clone(),
            width: req.width,
            height: req.height,
            frames: 1,
            fps: None,
            seed: Some(seed),
        })
    }

    /// Krea 2 Turbo t2i: DiT GGUF (1:1 krea2 keys) + Qwen3-VL-4B encoder GGUF
    /// (renamed) + Wan2.1 VAE, unioned into one residency; shared Qwen-Image t2i
    /// tokenize template; 8-step turbo CFG-free denoise. Mirrors `run_qwen_image`.
    /// Krea 2 Turbo t2i: DiT GGUF (1:1 krea2 keys) + Qwen3-VL-4B encoder GGUF
    /// (renamed) + Wan2.1 VAE, unioned into one residency; shared Qwen-Image t2i
    /// tokenize template; 8-step turbo CFG-free denoise. Mirrors `run_qwen_image`.
    async fn run_krea(
        &self,
        req: &ImageRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        let manifest = req.model.manifest();
        let dit = open_mmap(&resolve_role(manifest, krole::DIT_GGUF_Q8_0)?).await?;
        let enc = open_mmap(&resolve_role(manifest, krole::ENCODER_GGUF)?).await?;
        let vae = open_mmap(&resolve_role(manifest, krole::VAE)?).await?;
        let tokenizer = load_tokenizer(&resolve_role(manifest, krole::TOKENIZER)?).await?;

        let dit_src = GgufSource::open(dit)
            .await
            .map_err(|e| format!("parse dit gguf: {e:?}"))?;
        let enc_src = RenamedSource::with_passthrough(
            GgufSource::open(enc)
                .await
                .map_err(|e| format!("parse encoder gguf: {e:?}"))?,
            qwen3_gguf_renames(),
        );
        let vae_src = SafetensorsSource::open(vae)
            .await
            .map_err(|e| format!("parse vae safetensors: {e:?}"))?;

        let token_ids = crate::preprocess::tokenize_t2i(&req.prompt, &tokenizer)?;
        // A resumed run: the seed it drew and where it stood.
        let resume = crate::checkpoint::take_steps(sink, KREA_PAUSED_TAG)?;
        let seed = resume
            .as_ref()
            .map(|r| r.seed)
            .or(req.seed)
            .unwrap_or_else(random_seed);
        let resume = resume.map(|r| r.state);
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            model = %req.model, width = req.width, height = req.height,
            steps = req.steps, seed, tokens = token_ids.len(),
            adapters = req.lora.len(), "krea generate start",
        );
        sink.note(&format!(
            "Generating {}x{} image, {} steps, seed {} ({})",
            req.width, req.height, req.steps, seed, req.model,
        ));

        // Fold any request-time user adapters into the DiT (encrypted vault).
        // The folded source is a distinct type from the plain GGUF, so each arm
        // hands its concrete source to the shared generic finish.
        #[cfg(feature = "vault")]
        if !req.lora.is_empty() {
            // Community Krea LoRAs use diffusers names; map onto the sd.cpp GGUF.
            let renames = thinfer_models::krea::lora::lora_key_renames();
            let folded = self
                .fold_adapters(
                    dit_src,
                    &req.lora,
                    req.vault_password.as_ref(),
                    &req.vault_dir,
                    &req.model.to_string(),
                    renames,
                    sink,
                )
                .await?;
            let source = UnionSource::new(UnionSource::new(folded, enc_src), vae_src);
            return self
                .krea_generate(source, req, &token_ids, seed, resume, sink)
                .await;
        }
        #[cfg(not(feature = "vault"))]
        if !req.lora.is_empty() {
            return Err("this build has no adapter (vault) support".into());
        }
        let source = UnionSource::new(UnionSource::new(dit_src, enc_src), vae_src);
        self.krea_generate(source, req, &token_ids, seed, resume, sink)
            .await
    }

    /// Load the Krea pipeline over `source` (plain DiT or an adapter-folded DiT)
    /// and run the 8-step turbo denoise -> PNG. Generic over the source so the
    /// fold path and the base path share one body.
    async fn krea_generate<S: WeightSource>(
        &self,
        source: S,
        req: &ImageRequest,
        token_ids: &[u32],
        seed: u64,
        resume: Option<thinfer_models::common::StepState>,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        let residency = WeightResidency::new(source, image_budget(req.budget));
        let pipeline = {
            let _s = tracing::info_span!("model_load").entered();
            let max_seq = token_ids.len() + 2;
            KreaPipeline::load(
                self.backend.clone(),
                residency,
                max_seq,
                thinfer_core::quant::QuantKind::Q8_0,
            )
            .await
            .map_err(|e| format!("model load: {e:?}"))?
        };
        let progress = |ev: kreapipe::ProgressEvent| sink.stage(map_krea(ev));
        let stop_here = || crate::checkpoint::stop_here(sink);
        let rgb_out = match pipeline
            .generate_rgb_ctl(
                token_ids,
                req.height,
                req.width,
                req.steps,
                seed,
                Some(&progress),
                crate::checkpoint::step_control(resume, &stop_here),
            )
            .await
            .map_err(|e| format!("generate: {e:?}"))?
        {
            thinfer_models::common::Generated::Done(rgb) => rgb,
            thinfer_models::common::Generated::Stopped(st) => {
                return Err(crate::checkpoint::stop_steps(
                    sink,
                    KREA_PAUSED_TAG,
                    seed,
                    &st,
                ));
            }
        };
        let png = thinfer_models::z_image::pipeline::encode_png(&rgb_out, req.width, req.height)
            .map_err(|e| format!("encode png: {e}"))?;
        let bytes = png.len();
        crate::progress::write_artifact(sink, &req.output, png)?;
        tracing::info!(target: thinfer_core::trace::DIAG, path = %req.output.display(), bytes, "wrote output");

        Ok(JobSummary {
            text: None,
            audio: None,
            session: None,
            tool_calls: Vec::new(),
            last_frame: None,
            output: req.output.clone(),
            width: req.width,
            height: req.height,
            frames: 1,
            fps: None,
            seed: Some(seed),
        })
    }

    /// Decrypt this request's vault adapters and wrap `base` (the target DiT
    /// source) in the generic LoRA fold. `renames` maps community adapter keys
    /// (diffusers naming) onto the base DiT's keys so the fold discovers their
    /// sites (else 0); each model supplies its own map. Each adapter's plaintext
    /// bytes live only for the fold build; the password is re-derived here and
    /// never logged. `validate` has already guaranteed a password is present.
    #[cfg(feature = "vault")]
    #[allow(clippy::too_many_arguments)]
    async fn fold_adapters<B: WeightSource>(
        &self,
        base: B,
        lora: &[crate::request::LoraRef],
        password: Option<&crate::request::Secret>,
        vault_dir: &Path,
        model_label: &str,
        lora_renames: HashMap<WeightId, WeightId>,
        sink: &dyn ProgressSink,
    ) -> Result<vault_lora::LoraFoldSource<B, AdapterSource>, String> {
        let stacks = self
            .vault_stacks(
                &base,
                lora,
                password,
                vault_dir,
                model_label,
                lora_renames,
                sink,
            )
            .await?;
        vault_lora::LoraFoldSource::new(base, stacks)
            .map_err(|e| format!("build adapter fold: {e}"))
    }

    /// The fold stacks of [`Self::fold_adapters`], for callers that stack them
    /// over a model's own LoRA.
    #[cfg(feature = "vault")]
    #[allow(clippy::too_many_arguments)]
    async fn vault_stacks<B: WeightSource>(
        &self,
        base: &B,
        lora: &[crate::request::LoraRef],
        password: Option<&crate::request::Secret>,
        vault_dir: &Path,
        model_label: &str,
        lora_renames: HashMap<WeightId, WeightId>,
        sink: &dyn ProgressSink,
    ) -> Result<Vec<AdapterStack>, String> {
        let password = password.ok_or("a vault password is required to use adapters")?;
        let vault = crate::vault::Vault::new(vault_dir);
        let mut stacks = Vec::with_capacity(lora.len());
        for l in lora {
            let bytes = vault
                .open(password.expose(), model_label, &l.id)
                .map_err(|e| e.to_string())?;
            let raw = ShardedSafetensorsSource::open(vec![BytesOpener::new(bytes)])
                .await
                .map_err(|e| format!("parse adapter {}: {e:?}", l.id))?;
            let adapter = RenamedSource::with_passthrough(raw, lora_renames.clone());
            stacks.push(adapter_stack(base, adapter, l.weight, &l.id).await?);
        }
        let sites: usize = stacks.iter().map(|(_, _, s)| s.len()).sum();
        if sites == 0 {
            return Err(format!(
                "adapter(s) folded 0 sites into {model_label} -- the LoRA keys match no \
                 {model_label} DiT tensor (is this a LoRA for a different model?)",
            ));
        }
        sink.note(&format!(
            "Folding {} adapter(s) into {model_label} ({sites} sites); first-touch quantizes each site",
            stacks.len(),
        ));
        Ok(stacks)
    }

    async fn run_video(
        &self,
        req: &VideoRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        // LTX-2.3 is a distinct joint-AV pipeline (Gemma encoder, dual-stream
        // DiT, two VAEs + vocoder); it shares none of the Wan variant/sampler/vae
        // machinery, so it dispatches to its own driver before any Wan lookup.
        if req.model.is_ltx() {
            return crate::ltx::run(&self.backend, req, sink).await;
        }
        // MiniMax-H3: one packed sequence under full self-attention, its own
        // conditioner and two VAEs. Dispatch before any Wan lookup.
        if req.model.is_minimax() {
            return crate::minimax::run(&self.backend, req, sink).await;
        }
        // HunyuanVideo 1.5: its own encoder/refiner/DiT/VAE pipeline, no Wan
        // variant/sampler/vae machinery. Dispatch before any Wan lookup; the
        // causal I2V variant has its own driver (chunked AR + image cond).
        if req.model.is_hunyuan_i2v() {
            return crate::hunyuan::run_i2v(&self.backend, req, sink).await;
        }
        if req.model.is_hunyuan() {
            return crate::hunyuan::run(&self.backend, req, sink).await;
        }
        let plan = req.resolve()?;
        for w in &plan.warnings {
            tracing::warn!(target: thinfer_core::trace::DIAG, "{w}");
            sink.note(w);
        }
        let manifest = req.model.manifest();
        let variant = req.model.variant();
        // Wan2.2-A14B has only the full Wan2.1 VAE (no tiny decoder path).
        let vae: VaeChoice = if matches!(req.model, VideoModelId::Wan22T2vA14b) {
            VaeChoice::Full
        } else {
            req.vae.engine()
        };

        let mut weight_openers: Vec<MmapFileOpener> =
            Vec::with_capacity(variant.weight_roles.len());
        for role in variant.weight_roles {
            weight_openers.push(open_mmap(&resolve_role(manifest, role)?).await?);
        }
        // The tiny decoder is an extra safetensors shard (disjoint keys), unioned
        // into the same catalog. Only when selected, so the parity path is
        // byte-for-byte the source it always was.
        // `vae` here is the Wan-mapped choice (`req.vae.engine()`), so a Hunyuan-only
        // `TinyFt` request has already collapsed to `Tiny` -- this load covers it.
        if vae == VaeChoice::Tiny {
            weight_openers
                .push(open_mmap(&resolve_role(manifest, req.model.wan_tiny_vae_role())?).await?);
        }

        let tokenizer =
            load_tokenizer(&resolve_role(manifest, wanmf::role::TOKENIZER_JSON)?).await?;

        // A resumed run: the seed it drew and where it stood.
        let resume = crate::checkpoint::take_steps(sink, WAN_PAUSED_TAG)?;
        let seed = resume
            .as_ref()
            .map(|r| r.seed)
            .or(req.seed)
            .unwrap_or_else(random_seed);
        let mut resume = resume.map(|r| r.state);
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            model = %req.model,
            width = req.width, height = req.height, frames = plan.frames, fps = plan.fps,
            seed, ram_budget = req.budget.ram_bytes, vram_budget = req.budget.vram_bytes,
            "generate video start",
        );
        sink.note(&format!(
            "Generating {}x{} video, {} frames, {} fps (~{:.1}s), seed {} ({})",
            req.width,
            req.height,
            plan.frames,
            plan.fps,
            plan.frames as f32 / plan.fps as f32,
            seed,
            req.model,
        ));

        let progress = |ev: wanpipe::ProgressEvent| sink.stage(map_wan(ev));
        let cancel = || sink.cancelled();
        let stop_here = || crate::checkpoint::stop_here(sink);
        let params = WanParams {
            prompt: req.prompts[0].clone(),
            height: req.height,
            width: req.width,
            num_frames: plan.frames,
            seed,
            sampler: req.sampler.into_engine(req.steps),
            // Unset -> the model default (Some(3) for Wan22, on the long-clip
            // tiled path only); an explicit 0 flows through as full attention.
            // Single source for both CLI and serve so they cannot drift.
            attn_window: req.attn_window.or_else(|| req.model.default_attn_window()),
            // AnyFlow any-step: the user's --steps drives the flow-map schedule.
            // The fixed distill samplers ignore it.
            steps: Some(req.steps),
        };

        let video = if matches!(req.model, VideoModelId::Wan22T2vA14b) {
            // Wan2.2-A14B MoE: two folded GGUF experts + the safetensors tail
            // (umT5 reused from the FastWan bundle + the Wan2.1 VAE; both already in
            // `weight_openers` from the variant tail roles).
            let hi_gguf =
                open_mmap(&resolve_role(manifest, variant.gguf_high_role.unwrap())?).await?;
            let lo_gguf =
                open_mmap(&resolve_role(manifest, variant.gguf_low_role.unwrap())?).await?;
            let hi_lora =
                open_mmap(&resolve_role(manifest, variant.lora_high_role.unwrap())?).await?;
            let lo_lora =
                open_mmap(&resolve_role(manifest, variant.lora_low_role.unwrap())?).await?;
            let num_layers = thinfer_models::wan::dit_block::WanDitConfig::wan22_14b().num_layers;
            let source = open_wan22_source(
                hi_gguf,
                hi_lora,
                lo_gguf,
                lo_lora,
                weight_openers,
                num_layers,
            )
            .await
            .map_err(|e| format!("parse Wan2.2 weights: {e:?}"))?;
            self.run_wan(
                source,
                req,
                tokenizer,
                &params,
                vae,
                WanVariant::wan22_t2v_a14b(),
                &progress,
                &cancel,
                crate::checkpoint::step_control(resume.take(), &stop_here),
            )
            .await?
        } else {
            // Single-file safetensors Wan (GGUF deferred: the union path in
            // wan::source is retained for a published FastWan GGUF). DiT slots take
            // diffusers or original-Wan (ComfyUI) names; the renames are no-ops on
            // the former. The fold serves the model's own distill LoRA, then any
            // request-time vault adapters on top (none = passthrough). `run_wan`
            // is generic over the source.
            let wan_variant = plain_wan_variant(req.model);
            let n = wan_variant.dit.num_layers;
            let base = RenamedSource::with_passthrough(
                ShardedSafetensorsSource::open(weight_openers)
                    .await
                    .map_err(|e| format!("parse weight files: {e:?}"))?,
                dit_gguf_renames(n),
            );
            let mut stacks = Vec::new();
            if let Some(role) = variant.lora_low_role {
                let path = resolve_role(manifest, role)?;
                let bytes =
                    std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
                let raw = ShardedSafetensorsSource::open(vec![BytesOpener::new(bytes)])
                    .await
                    .map_err(|e| format!("parse distill LoRA: {e:?}"))?;
                let lora = RenamedSource::with_passthrough(
                    raw,
                    thinfer_models::wan::lora::distill_lora_key_renames(n),
                );
                stacks.push(adapter_stack(&base, lora, 1.0, "distill").await?);
            }
            if req.model.supports_adapters() && !req.lora.is_empty() {
                #[cfg(feature = "vault")]
                stacks.extend(
                    self.vault_stacks(
                        &base,
                        &req.lora,
                        req.vault_password.as_ref(),
                        &req.vault_dir,
                        &req.model.to_string(),
                        thinfer_models::wan::lora::lora_key_renames(n),
                        sink,
                    )
                    .await?,
                );
                #[cfg(not(feature = "vault"))]
                return Err("this build has no adapter (vault) support".into());
            }
            let source = vault_lora::LoraFoldSource::new(base, stacks)
                .map_err(|e| format!("build adapter fold: {e}"))?;
            self.run_wan(
                source,
                req,
                tokenizer,
                &params,
                vae,
                wan_variant,
                &progress,
                &cancel,
                crate::checkpoint::step_control(resume.take(), &stop_here),
            )
            .await?
        };

        let video = match video {
            thinfer_models::common::Generated::Done(video) => video,
            thinfer_models::common::Generated::Stopped(st) => {
                return Err(crate::checkpoint::stop_steps(
                    sink,
                    WAN_PAUSED_TAG,
                    seed,
                    &st,
                ));
            }
        };
        match req.format {
            VideoFormat::Mp4 => {
                sink.note("Encoding MP4 (H.264)");
                crate::progress::write_artifact(
                    sink,
                    &req.output,
                    codec::encode_mp4(&video, plan.fps)?,
                )?;
            }
            VideoFormat::PngFrames => {
                sink.note("Writing PNG frames");
                codec::write_png_frames(&video, &req.output)?;
            }
        }
        tracing::info!(target: thinfer_core::trace::DIAG, path = %req.output.display(), "wrote output");

        Ok(JobSummary {
            text: None,
            audio: None,
            session: None,
            tool_calls: Vec::new(),
            last_frame: None,
            output: req.output.clone(),
            width: video.width as u32,
            height: video.height as u32,
            frames: video.num_frames as u32,
            fps: Some(plan.fps),
            seed: Some(seed),
        })
    }

    /// Load + denoise a Wan model from `source`. Generic over the weight source
    /// so the safetensors and GGUF-backed paths share the load/generate/error
    /// tail.
    #[allow(clippy::too_many_arguments)]
    async fn run_wan<S: thinfer_core::weight::WeightSource>(
        &self,
        source: S,
        req: &VideoRequest,
        tokenizer: HfTokenizer,
        params: &WanParams,
        vae: VaeChoice,
        variant: WanVariant,
        progress: &dyn Fn(wanpipe::ProgressEvent),
        cancel: &dyn Fn() -> bool,
        ctl: thinfer_models::common::StepControl<'_>,
    ) -> Result<thinfer_models::common::Generated<WanVideo>, String> {
        let residency = WeightResidency::new(source, req.budget);
        let model = {
            let _s = tracing::info_span!("model_load").entered();
            WanModel::load_variant(
                self.backend.clone(),
                residency,
                tokenizer,
                vae,
                variant,
                None,
                req.i8_matmul,
            )
            .await
            .map_err(|e| format!("model load: {e:?}"))?
        };
        // Cooperative cancellation: the denoise loop polls `cancel` between steps
        // and aborts with GenerateError::Cancelled, which the worker maps to a
        // cancelled job state.
        model
            .generate_ctl(params, vae, Some(progress), Some(&cancel), ctl)
            .await
            .map_err(|e| format!("generate: {e:?}"))
    }

    async fn run_faceswap(
        &self,
        req: &FaceSwapRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        req.validate()?;
        if req.model.is_dreamidv() {
            return self.run_dreamidv(req, sink).await;
        }
        // HyperSwap runs no accelerator op: plain buffers (exporting costs per
        // allocation). AlphaFace's convs run on the accelerator, so its
        // activations and weights must be exportable.
        let _plain = (req.model.swapper()
            != Some(thinfer_models::faceswap::SwapperKind::AlphaFace))
        .then(|| self.backend.plain_allocations());
        let scrfd = std::fs::read(resolve_file(&crate::model::SCRFD)?)
            .map_err(|e| format!("read scrfd: {e}"))?;
        let arcface = std::fs::read(resolve_file(&crate::model::ARCFACE)?)
            .map_err(|e| format!("read arcface: {e}"))?;
        let (Some(swap_file), Some(swapper_kind)) = (req.model.file(), req.model.swapper()) else {
            return Err("not a per-frame swap model".into());
        };
        let swapper_onnx =
            std::fs::read(resolve_file(&swap_file)?).map_err(|e| format!("read swapper: {e}"))?;
        let xseg = if req.options.occlusion {
            Some(
                std::fs::read(resolve_file(&crate::model::XSEG)?)
                    .map_err(|e| format!("read xseg: {e}"))?,
            )
        } else {
            None
        };
        let gfpgan = if req.options.enhance {
            Some(
                std::fs::read(resolve_file(&crate::model::GFPGAN)?)
                    .map_err(|e| format!("read gfpgan: {e}"))?,
            )
        } else {
            None
        };

        let source = codec::load_image_bytes(&req.source_image.0)?;
        sink.note(&format!("Loaded source {}x{}", source.w, source.h));

        tracing::info!(
            target: thinfer_core::trace::DIAG, model = %req.model,
            occlusion = req.options.occlusion, hyperswap_mask = req.options.hyperswap_mask,
            enhance = req.options.enhance,
            ram_budget = req.budget.ram_bytes, vram_budget = req.budget.vram_bytes, "face-swap start",
        );
        let swapper = thinfer_models::faceswap::FaceSwapper::load_with(
            self.backend.clone(),
            &scrfd,
            &arcface,
            &swapper_onnx,
            thinfer_models::faceswap::SwapOptions {
                swapper: swapper_kind,
                hyperswap_mask: req.options.hyperswap_mask,
                occlusion: req.options.occlusion,
                enhance: req.options.enhance,
            },
            xseg.as_deref(),
            gfpgan.as_deref(),
        )
        .await
        .map_err(|e| format!("load models: {e}"))?;
        let embedding = swapper
            .source_embedding(&source)
            .await
            .map_err(|e| format!("source embedding (no face in source image?): {e}"))?;
        sink.note("Extracted source face embedding");

        // Materialize the target video in RAM (decrypting an encrypted spill with
        // its RAM-held ephemeral key). The plaintext lives only for this decode.
        let video_bytes = resolve_video_bytes(&req.input_video)?;
        let (w, h, fps, n) = codec::swap_video_streaming(
            &swapper,
            &embedding,
            video_bytes.as_ref(),
            &req.output,
            codec::StreamOptions {
                detect_stride: req.options.detect_stride.max(1),
                bitrate_scale: req.options.bitrate_scale,
                start_secs: req.options.start_secs,
                end_secs: req.options.end_secs,
            },
            sink,
        )
        .await?;
        tracing::info!(target: thinfer_core::trace::DIAG, path = %req.output.display(), "wrote output");

        Ok(JobSummary {
            text: None,
            audio: None,
            session: None,
            tool_calls: Vec::new(),
            last_frame: None,
            output: req.output.clone(),
            width: w as u32,
            height: h as u32,
            frames: n as u32,
            fps: Some(fps),
            seed: None,
        })
    }

    /// DreamID-V-Wan-1.3B-Faster diffusion video face-swap. Decodes the target
    /// video (RAM), generates the DWPose face-mask clip live, loads the source
    /// face image, and runs the `wan::dreamidv` pipeline (VAE-encode the three
    /// inputs -> 48-ch image-CFG denoise -> VAE-decode) -> MP4. The DiT `.pth` +
    /// Wan2.1 VAE + the two pose ONNX nets all download as needed (the DiT is read
    /// directly, no offline conversion); the baked umT5 context is an in-tree
    /// constant ([`baked_context`]).
    async fn run_dreamidv(
        &self,
        req: &FaceSwapRequest,
        sink: &dyn ProgressSink,
    ) -> Result<JobSummary, String> {
        use thinfer_models::wan::dreamidv::{DreamIdvInputs, DreamIdvPipeline, RgbFrames};

        let manifest = &wanmf::MANIFEST;
        let opts = &req.options;
        let d = &opts.diffusion;

        // --- 1. decode the target video into RAM frames ---
        // The (possibly decrypted) container bytes end with this block.
        let (mut frames, fps) = {
            let video_bytes = resolve_video_bytes(&req.input_video)?;
            sink.note("Decoding target video");
            codec::decode_mp4_frames(video_bytes.as_ref())?
        };
        // The optional [start, end) window, in source seconds.
        let at = |secs: f32| (secs * fps as f32).round() as usize;
        let first = opts.start_secs.map_or(0, at).min(frames.len());
        let last = opts.end_secs.map_or(frames.len(), at).min(frames.len());
        frames.truncate(last);
        frames.drain(..first);

        // The pipeline runs `4k + 1` frames: the largest that fits the window.
        let cap = largest_4k_plus_1(frames.len());
        if cap == 0 {
            return Err("target video is too short (need at least 1 frame)".into());
        }
        frames.truncate(cap);
        let (fw, fh) = (frames[0].w, frames[0].h);

        // --- 2. source face image (small; RAM only, never on disk) ---
        let source_img = codec::load_image_bytes(&req.source_image.0)?;
        sink.note(&format!(
            "Loaded source face {}x{}",
            source_img.w, source_img.h
        ));

        // --- 3. live DWPose face-mask clip (yolox + dw-ll_ucoco RTMPose) ---
        let yolox = std::fs::read(resolve_role(manifest, wanmf::role::YOLOX_ONNX)?)
            .map_err(|e| format!("read yolox onnx: {e}"))?;
        let dwpose = std::fs::read(resolve_role(manifest, wanmf::role::DWPOSE_ONNX)?)
            .map_err(|e| format!("read dwpose onnx: {e}"))?;
        sink.note(&format!(
            "Generating face masks for {} frames (DWPose)",
            cap
        ));
        // DWPose runs no accelerator op: plain buffers, not the costly
        // exportable ones (its executor allocates per run; ~3x slower).
        let masks = {
            let _plain = self.backend.plain_allocations();
            thinfer_models::faceswap::dwpose::face_mask_video(
                self.backend.clone(),
                &yolox,
                &dwpose,
                &frames,
            )
            .await
            .map_err(|e| format!("face-mask (DWPose): {e:?}"))?
        };
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            mem = ?thinfer_core::backend::Backend::mem_account(&*self.backend).snapshot(),
            "dreamid-v masks done",
        );

        // Opt-in face crop: the pipeline sees only the face region.
        let crop = if d.face_crop {
            let r = face_crop_rect(&masks);
            if r.is_none() {
                sink.note("No face in the masks: running on the whole frame");
            }
            r
        } else {
            None
        };
        let cropped = crop.map(|r| {
            let cut = |v: &[Image]| -> Vec<Image> {
                v.iter().map(|i| i.crop(r.x, r.y, r.w, r.h)).collect()
            };
            (cut(&frames), cut(&masks))
        });
        let (src_w, src_h) = (fw, fh);
        let (vframes, vmasks): (&[Image], &[Image]) = match &cropped {
            Some((f, m)) => (f, m),
            None => (&frames, &masks),
        };
        let (fw, fh) = (vframes[0].w, vframes[0].h);

        // --- 4. flatten to interleaved RGB [n, h, w, 3] the pipeline expects ---
        let mut video_rgb = Vec::with_capacity(cap * fh * fw * 3);
        for f in vframes {
            if (f.w, f.h) == (fw, fh) {
                video_rgb.extend_from_slice(&f.to_rgb8());
            } else {
                video_rgb.extend_from_slice(&f.resize(fw, fh).to_rgb8());
            }
        }
        let mut mask_rgb = Vec::with_capacity(cap * fh * fw * 3);
        for m in vmasks {
            if (m.w, m.h) == (fw, fh) {
                mask_rgb.extend_from_slice(&m.to_rgb8());
            } else {
                mask_rgb.extend_from_slice(&m.resize(fw, fh).to_rgb8());
            }
        }
        let src_rgb = source_img.to_rgb8();
        // Run-to-run determinism probe: identical inputs must hash identically.
        let digest = |b: &[u8]| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            b.hash(&mut h);
            h.finish()
        };
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            video = digest(&video_rgb), mask = digest(&mask_rgb),
            "dreamid-v inputs digest",
        );

        // --- 5. resolve the downloaded DiT `.pth` + Wan2.1 VAE (baked context is
        //         an in-tree model constant, not a download) ---
        let dit_path = resolve_role(manifest, wanmf::role::DIT_DREAMIDV)?;
        let (context, ctx_rows) = thinfer_models::wan::dreamidv::baked_context();
        let vae_path = resolve_role(manifest, wanmf::role::VAE_WAN21)?;
        let dit_opener = open_mmap(&dit_path).await?;
        let vae_opener = open_mmap(&vae_path).await?;
        let num_layers = thinfer_models::wan::dit_block::WanDitConfig::dreamid_v().num_layers;
        let source = open_dreamidv_source(dit_opener, vec![vae_opener], num_layers)
            .await
            .map_err(|e| format!("open dreamidv source: {e:?}"))?;

        // A resumed run: the seed it drew and where it stood.
        let resume = crate::checkpoint::take_steps(sink, DREAMIDV_PAUSED_TAG)?;
        let seed = resume
            .as_ref()
            .map(|r| r.seed)
            .or(d.seed)
            .unwrap_or_else(random_seed);
        let resume = resume.map(|r| r.state);
        let (guide_scale, steps) = (d.guide_scale, d.steps);
        // A crop runs at up to its native size (never upscaled).
        let target_area = match crop {
            Some(r) => ((r.w * r.h) as f64).min(d.width as f64 * d.height as f64),
            None => d.width as f64 * d.height as f64,
        };
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            model = %req.model, frames = cap, width = fw, height = fh,
            steps, guide_scale, seed, ram_budget = req.budget.ram_bytes,
            vram_budget = req.budget.vram_bytes, "dreamid-v generate start",
        );
        sink.note(&format!(
            "Face-swapping {cap} frames, {steps} steps, guide {guide_scale}, seed {seed} ({})",
            req.model,
        ));

        // --- 6. load + run the pipeline ---
        let residency = WeightResidency::new(source, req.budget);
        let pipeline = {
            let _s = tracing::info_span!("model_load").entered();
            // i8 DP4A on the DiT is a ~24% speedup but visibly degrades the
            // swapped face (identity is sensitive), so DreamID stays bf16 by
            // default regardless of the generic `i8_matmul` flag. The capability
            // is retained on `DreamIdvPipeline::load` for A/B measurement.
            DreamIdvPipeline::load(self.backend.clone(), residency, &context, ctx_rows, false)
                .await
                .map_err(|e| format!("model load: {e:?}"))?
        };
        let inputs = DreamIdvInputs {
            video: RgbFrames {
                data: &video_rgb,
                frames: cap,
                h: fh,
                w: fw,
            },
            mask: RgbFrames {
                data: &mask_rgb,
                frames: cap,
                h: fh,
                w: fw,
            },
            image: RgbFrames {
                data: &src_rgb,
                frames: 1,
                h: source_img.h,
                w: source_img.w,
            },
            target_area,
            steps,
            guide_scale,
            seed,
            cfg_every: d.cfg_every,
        };
        sink.stage(Stage::VaeDecode);
        let stop_here = || crate::checkpoint::stop_here(sink);
        let out = match pipeline
            .generate_ctl(
                &inputs,
                None,
                crate::checkpoint::step_control(resume, &stop_here),
            )
            .await
            .map_err(|e| {
                tracing::warn!(
                    target: thinfer_core::trace::DIAG,
                    mem = ?thinfer_core::backend::Backend::mem_account(&*self.backend).snapshot(),
                    "dreamid-v generate failed",
                );
                format!("generate: {e:?}")
            })? {
            thinfer_models::common::Generated::Done(out) => out,
            thinfer_models::common::Generated::Stopped(st) => {
                return Err(crate::checkpoint::stop_steps(
                    sink,
                    DREAMIDV_PAUSED_TAG,
                    seed,
                    &st,
                ));
            }
        };

        // --- 7. encode the swapped clip -> MP4 ---
        let video = match crop {
            Some(r) => WanVideo {
                frames: paste_crop(&frames, &out, r).into(),
                num_frames: out.num_frames,
                height: src_h,
                width: src_w,
            },
            None => WanVideo {
                frames: out.frames.into(),
                num_frames: out.num_frames,
                height: out.height,
                width: out.width,
            },
        };
        sink.note("Encoding MP4 (H.264)");
        crate::progress::write_artifact(sink, &req.output, codec::encode_mp4(&video, fps)?)?;
        tracing::info!(target: thinfer_core::trace::DIAG, path = %req.output.display(), "wrote output");

        Ok(JobSummary {
            text: None,
            audio: None,
            session: None,
            tool_calls: Vec::new(),
            last_frame: None,
            output: req.output.clone(),
            width: video.width as u32,
            height: video.height as u32,
            frames: video.num_frames as u32,
            fps: Some(fps),
            seed: Some(seed),
        })
    }
}

/// A face-crop window in source pixels.
#[derive(Clone, Copy, Debug)]
struct CropRect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

/// The DreamID-V face crop: the union of every frame's face mask, grown to a
/// square of twice its longer side (hair, neck and some background for
/// context), clamped to the frame, sides multiples of 16. `None` when no
/// mask has a face.
fn face_crop_rect(masks: &[Image]) -> Option<CropRect> {
    let (w, h) = (masks[0].w, masks[0].h);
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for m in masks {
        for y in 0..h {
            for x in 0..w {
                if m.data[(y * w + x) * 3] > 127.0 {
                    (x0, y0) = (x0.min(x), y0.min(y));
                    (x1, y1) = (x1.max(x + 1), y1.max(y + 1));
                }
            }
        }
    }
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let side = |n: usize, lim: usize| (n.min(lim) / 16 * 16).max(16.min(lim));
    let s = 2 * (x1 - x0).max(y1 - y0);
    let (cw, ch) = (side(s, w), side(s, h));
    let place = |c: usize, len: usize, lim: usize| c.saturating_sub(len / 2).min(lim - len);
    Some(CropRect {
        x: place((x0 + x1) / 2, cw, w),
        y: place((y0 + y1) / 2, ch, h),
        w: cw,
        h: ch,
    })
}

/// The full-resolution clip with the decoded crop resized back into `r`:
/// CTHW `[3, n, h, w]` in `[-1, 1]`. The crop's inner edges feather over an
/// eighth of its shorter side so the seam does not show (frame borders take
/// the crop as is).
fn paste_crop(
    frames: &[Image],
    out: &thinfer_models::wan::dreamidv::DreamIdvVideo,
    r: CropRect,
) -> Vec<f32> {
    let (w, h) = (frames[0].w, frames[0].h);
    let (n, oh, ow) = (out.num_frames, out.height, out.width);
    let feather = (r.w.min(r.h) / 8).max(1) as f32;
    let ramp = |p: usize, lo: usize, len: usize, edge_lo: bool, edge_hi: bool| {
        let a = if edge_lo {
            f32::MAX
        } else {
            (p - lo) as f32 + 0.5
        };
        let b = if edge_hi {
            f32::MAX
        } else {
            (lo + len - p) as f32 - 0.5
        };
        (a.min(b) / feather).min(1.0)
    };
    let mut video = vec![0f32; 3 * n * h * w];
    for (t, frame) in frames.iter().enumerate().take(n) {
        let mut crop = vec![0f32; oh * ow * 3];
        for c in 0..3 {
            for i in 0..oh * ow {
                crop[i * 3 + c] = (out.frames[(c * n + t) * oh * ow + i] + 1.0) * 127.5;
            }
        }
        let crop = Image {
            w: ow,
            h: oh,
            data: crop,
        }
        .resize(r.w, r.h);
        for y in 0..h {
            for x in 0..w {
                let mut px = [0f32; 3];
                px.copy_from_slice(&frame.data[(y * w + x) * 3..][..3]);
                if (r.x..r.x + r.w).contains(&x) && (r.y..r.y + r.h).contains(&y) {
                    let a = ramp(x, r.x, r.w, r.x == 0, r.x + r.w == w).min(ramp(
                        y,
                        r.y,
                        r.h,
                        r.y == 0,
                        r.y + r.h == h,
                    ));
                    let q = &crop.data[((y - r.y) * r.w + x - r.x) * 3..][..3];
                    for c in 0..3 {
                        px[c] += a * (q[c] - px[c]);
                    }
                }
                for c in 0..3 {
                    video[(c * n + t) * h * w + y * w + x] = px[c] / 127.5 - 1.0;
                }
            }
        }
    }
    video
}

/// Largest `4k + 1` not exceeding `n` (the DreamID-V temporal grid), or 0 when
/// `n == 0`.
fn largest_4k_plus_1(n: usize) -> usize {
    if n == 0 { 0 } else { 4 * ((n - 1) / 4) + 1 }
}

/// An upload's bytes (a target video, a reference recording): a RAM upload
/// borrowed as is, or a decrypted spill (page-locked on a server, zeroized
/// on drop).
pub enum VideoBytes<'a> {
    Ram(&'a [u8]),
    #[cfg(feature = "vault")]
    Decrypted(thinfer_core::secmem::Locked<u8>),
}

impl AsRef<[u8]> for VideoBytes<'_> {
    fn as_ref(&self) -> &[u8] {
        match self {
            VideoBytes::Ram(b) => b,
            #[cfg(feature = "vault")]
            VideoBytes::Decrypted(b) => b,
        }
    }
}

/// Materialize a target video's bytes in RAM. A `Ram` upload is borrowed
/// directly; an `Encrypted` spill is read + decrypted with its RAM-held ephemeral
/// key (the plaintext lives only for the decode, and is never logged).
pub fn resolve_video_bytes(input: &VideoInput) -> Result<VideoBytes<'_>, String> {
    match input {
        VideoInput::Ram(b) => Ok(VideoBytes::Ram(b)),
        VideoInput::Encrypted { path, key, nonce } => {
            #[cfg(feature = "vault")]
            {
                let ct = std::fs::read(path).map_err(|e| format!("read encrypted upload: {e}"))?;
                let pt = crate::vault::ephemeral_unseal(key, nonce, &ct)
                    .map_err(|e| format!("decrypt upload: {e}"))?;
                Ok(VideoBytes::Decrypted(pt.into()))
            }
            #[cfg(not(feature = "vault"))]
            {
                let _ = (path, key, nonce);
                Err("encrypted video spill requires the vault feature".into())
            }
        }
    }
}

async fn open_mmap(path: &Path) -> Result<MmapFileOpener, String> {
    MmapFileOpener::new(path)
        .await
        .map_err(|e| format!("open {}: {e}", path.display()))
}

/// A `FileOpener` over adapter bytes held in RAM (vault-decrypted, or a
/// manifest distill LoRA), so `ShardedSafetensorsSource` can parse it like a
/// file and every fold stack shares one adapter type. Cheap to reopen (an `Arc`
/// clone per per-tensor reader). Vault plaintext lives only as long as the fold
/// source that reads it, and is zeroed when the last reader drops.
#[derive(Clone)]
pub(crate) struct BytesOpener(Arc<PlainBytes>);

/// Decrypted adapter bytes, zeroed on drop (never merely freed).
pub(crate) struct PlainBytes(Box<[u8]>);

impl Drop for PlainBytes {
    fn drop(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.0[..]);
    }
}

impl BytesOpener {
    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        Self(Arc::new(PlainBytes(bytes.into_boxed_slice())))
    }
}

impl thinfer_core::weight::FileOpener for BytesOpener {
    type Reader = BytesReader;
    type Error = std::convert::Infallible;
    async fn open(&self) -> Result<BytesReader, Self::Error> {
        Ok(BytesReader {
            bytes: Arc::clone(&self.0),
        })
    }
}

pub(crate) struct BytesReader {
    bytes: Arc<PlainBytes>,
}

impl thinfer_core::weight::WeightReader for BytesReader {
    type Error = std::convert::Infallible;
    fn len(&self) -> u64 {
        self.bytes.0.len() as u64
    }
    async fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Self::Error> {
        let off = offset as usize;
        dst.copy_from_slice(&self.bytes.0[off..off + dst.len()]);
        Ok(())
    }
}

/// A parsed, renamed LoRA in RAM (vault adapter or manifest distill LoRA).
type AdapterSource = RenamedSource<ShardedSafetensorsSource<BytesOpener>>;
/// One fold stack: the adapter, its strength, and its discovered sites.
type AdapterStack = (AdapterSource, f32, Vec<vault_lora::FoldSpec>);

/// Discover `adapter`'s fold sites on `base` (logged under `label`).
async fn adapter_stack<B: WeightSource>(
    base: &B,
    adapter: AdapterSource,
    strength: f32,
    label: &str,
) -> Result<AdapterStack, String> {
    let specs = vault_lora::discover_specs(base, &adapter)
        .await
        .map_err(|e| format!("discover adapter {label} sites: {e:?}"))?;
    // Delta keys in the adapter vs sites that matched a base tensor: an
    // unmatched remainder means keys the rename map does not cover.
    let deltas = adapter
        .catalog()
        .entries
        .keys()
        .filter(|k| {
            [".lora_A.weight", ".lora_down.weight", ".diff", ".diff_b"]
                .iter()
                .any(|s| k.0.ends_with(s))
        })
        .count();
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        matched = specs.len(),
        unmatched = deltas.saturating_sub(specs.len()),
        strength,
        "adapter sites discovered",
    );
    Ok((adapter, strength, specs))
}

async fn load_tokenizer(path: &Path) -> Result<HfTokenizer, String> {
    HfTokenizer::from_path(path)
        .await
        .map_err(|e| format!("tokenizer {}: {e:?}", path.display()))
}

fn map_z(ev: zpipe::ProgressEvent) -> Stage {
    match ev {
        zpipe::ProgressEvent::TextEncode => Stage::TextEncode,
        zpipe::ProgressEvent::Step { i, n } => Stage::Step { i, n },
        zpipe::ProgressEvent::VaeDecode => Stage::VaeDecode,
    }
}

fn map_qwen(ev: qpipe::ProgressEvent) -> Stage {
    match ev {
        qpipe::ProgressEvent::TextEncode => Stage::TextEncode,
        qpipe::ProgressEvent::Step { i, n } => Stage::Step { i, n },
        qpipe::ProgressEvent::VaeDecode => Stage::VaeDecode,
    }
}

fn map_krea(ev: kreapipe::ProgressEvent) -> Stage {
    match ev {
        kreapipe::ProgressEvent::TextEncode => Stage::TextEncode,
        kreapipe::ProgressEvent::Step { i, n } => Stage::Step { i, n },
        kreapipe::ProgressEvent::VaeDecode => Stage::VaeDecode,
    }
}

fn map_ideo(ev: idpipe::ProgressEvent) -> Stage {
    match ev {
        idpipe::ProgressEvent::TextEncode => Stage::TextEncode,
        idpipe::ProgressEvent::Step { i, n } => Stage::Step { i, n },
        idpipe::ProgressEvent::VaeDecode => Stage::VaeDecode,
    }
}

/// The Wan variant for a single-expert, all-safetensors text-to-video model
/// (the DiT shard(s) lead the opener list). AnyFlow flips the 14B geometry +
/// delta embedder + Q8 block transcode + the any-step denoise; mobilewan the
/// pruned self-attention heads; FastWan2.1 the stock 1.3B backbone + Wan2.1 VAE.
fn plain_wan_variant(model: VideoModelId) -> WanVariant {
    match model {
        VideoModelId::AnyflowT2v14b => WanVariant::anyflow_t2v_14b(),
        VideoModelId::Mobilewan => WanVariant::mobilewan(),
        VideoModelId::Fastwan21T2v13b | VideoModelId::Wan21T2v13b => {
            WanVariant::fastwan21_t2v_1_3b()
        }
        _ => WanVariant::fastwan_ti2v_5b(),
    }
}

fn map_wan(ev: wanpipe::ProgressEvent) -> Stage {
    match ev {
        wanpipe::ProgressEvent::TextEncode => Stage::TextEncode,
        wanpipe::ProgressEvent::Step { i, n } => Stage::Step { i, n },
        wanpipe::ProgressEvent::VaeDecode => Stage::VaeDecode,
    }
}

/// Paused-run layouts (see [`crate::checkpoint::take_steps`]).
const KREA_PAUSED_TAG: &str = "krea/1";
const IDEOGRAM_PAUSED_TAG: &str = "ideogram4/1";
const QWEN_PAUSED_TAG: &str = "qwen-image/1";
const QWEN_EDIT_PAUSED_TAG: &str = "qwen-image-edit/1";
const WAN_PAUSED_TAG: &str = "wan/1";
const DREAMIDV_PAUSED_TAG: &str = "dreamid-v/1";

/// Z-Image's paused-run layout (see [`crate::checkpoint`]); bump on change.
const ZIMAGE_PAUSED_TAG: &str = "zimage/1";

/// A paused Z-Image run: its seed and where it stood.
fn read_zimage_paused(buf: &[u8]) -> Result<(u64, zpipe::ZState), String> {
    let mut r = crate::checkpoint::Reader::open(buf, ZIMAGE_PAUSED_TAG)?;
    let seed = r.u64()?;
    let step = r.usize()?;
    let cap_len = r.usize()?;
    let state = zpipe::ZState {
        cap: r.f32s()?,
        cap_len,
        step,
        sample: r.f32s()?,
    };
    r.finish()?;
    Ok((seed, state))
}
