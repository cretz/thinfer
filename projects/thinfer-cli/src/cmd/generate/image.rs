//! `thinfer generate image` (Z-Image-Turbo t2i). Thin clap adapter over
//! `thinfer_app::ImageRequest`.

use std::path::PathBuf;

use clap::Args;
use thinfer_app::config::ResidencyBudget;
use thinfer_app::model::ImageModelId;
use thinfer_app::request::{
    ImageBytes, ImageFormat, ImageRequest, LoraRef, Secret, resolve_keep_size,
};
use thinfer_app::vault::{self, Vault};
use thinfer_app::wire::{ImageSpec, JobSpec};
use thinfer_app::{JobRequest, parse_budget, resolve_output_format};

#[derive(Args)]
pub struct GenerateImage {
    /// Model identifier. Defaults to `zimage-turbo-q4` (8-step Turbo, CFG-free,
    /// upstream weights). `qwen-image-rapid` needs its DiT weight slot filled in
    /// the user's weight sources.
    #[arg(long, default_value_t = ImageModelId::DEFAULT, value_enum)]
    pub model: ImageModelId,
    #[arg(long)]
    pub prompt: String,
    /// Input image (PNG/JPEG); repeat for several, in prompt order. 1 to 3
    /// for `qwen-image-edit-rapid` (the prompt names them "Picture 1",
    /// "Picture 2", ...); up to 10 condition images for
    /// `qwen-image-2.1-turbo` (edit / composition: "image 1", "image 2",
    /// ...); rejected for the t2i models.
    #[arg(long = "input-image")]
    pub input_images: Vec<PathBuf>,
    /// With `--input-image` (`qwen-image-2.1-turbo`): render at exactly
    /// `--width` x `--height`. The default whenever either is set; with
    /// neither set, the output takes the last input's aspect ratio.
    #[arg(long, conflicts_with = "input_aspect")]
    pub keep_size: bool,
    /// With `--input-image` (`qwen-image-2.1-turbo`): take the last input's
    /// aspect ratio at the `--width` x `--height` pixel area, even when a
    /// size is set.
    #[arg(long)]
    pub input_aspect: bool,
    #[arg(long)]
    pub output: PathBuf,
    /// Output format. Defaults to inferring from the `--output` extension;
    /// errors if the extension is missing or unrecognized.
    #[arg(long, value_enum)]
    pub output_format: Option<ImageFormat>,
    /// Image height in pixels (must be divisible by VAE_SCALE, 16). Unset -> the
    /// model's authored default (e.g. 1024 for qwen-image-rapid, 768 for Z-Image).
    #[arg(long)]
    pub height: Option<u32>,
    /// Image width in pixels (must be divisible by VAE_SCALE, 16). Unset -> the
    /// model's authored default.
    #[arg(long)]
    pub width: Option<u32>,
    /// Inference steps. Unset -> the model's authored default (e.g. 4 for
    /// qwen-image-rapid, 8 for the Turbo models).
    #[arg(long)]
    pub steps: Option<u32>,
    /// Seed. Omit for a randomized seed.
    #[arg(long)]
    pub seed: Option<u64>,
    /// Host RAM budget for the weight residency manager. e.g. `8G`, `512M`,
    /// raw bytes.
    #[arg(long)]
    pub ram_budget: Option<String>,
    /// GPU VRAM budget for the weight residency manager.
    #[arg(long)]
    pub vram_budget: Option<String>,
    /// Disable the DP4A i8 matmul on the DP4A-safe DiT sites (Ideogram-4 only;
    /// forces the bf16 reference path). No effect on Z-Image.
    #[arg(long)]
    pub no_i8_matmul: bool,
    /// Run a bf16-source Z-Image DiT (`zimage-turbo-bf16`) at FULL bf16
    /// precision instead of the default load-time Q8 transcode. Max precision but
    /// ~6x slower per step; the default Q8 path matches the `zimage-turbo-q8`
    /// quality. No effect on the GGUF variants or other models.
    #[arg(long)]
    pub full_precision: bool,
    /// Fold a stored adapter into the DiT, as `NAME_OR_ID[:WEIGHT]` (repeatable,
    /// applied in order). Resolved against the vault for `--model`; needs the
    /// vault password (hidden prompt, or `THINFER_VAULT_PASSWORD`). Local runs
    /// only (not `--remote`); only models that support adapters accept it.
    #[arg(long = "lora", value_name = "NAME[:WEIGHT]")]
    pub lora: Vec<String>,
    /// Vault directory for `--lora`. Defaults to the shared location
    /// (`THINFER_VAULT_DIR`, else `<hf-cache>/vault`).
    #[arg(long)]
    pub vault_dir: Option<PathBuf>,
    /// Skip the TTY consent prompt and download missing weight files.
    #[arg(long, default_value_t = false)]
    pub download_as_needed: bool,
    #[command(flatten)]
    pub remote: super::RemoteArgs,
}

impl GenerateImage {
    /// The explicit size choice, if any (`--keep-size` / `--input-aspect`).
    fn keep_choice(&self) -> Option<bool> {
        if self.keep_size {
            Some(true)
        } else if self.input_aspect {
            Some(false)
        } else {
            None
        }
    }
}

pub async fn run_image(args: GenerateImage) -> Result<(), String> {
    let keep_choice = args.keep_choice();
    // Resolve up front so a bad extension fails before any download / GPU work.
    let format = resolve_output_format(
        args.output_format,
        &args.output,
        ImageFormat::from_ext,
        ImageFormat::KNOWN,
    )?;

    if args.remote.remote.is_some() {
        if !args.lora.is_empty() {
            return Err(
                "--lora (adapters) is not supported over --remote; run locally or use the web UI"
                    .into(),
            );
        }
        let spec = JobSpec::Image(ImageSpec {
            model: Some(args.model),
            prompt: args.prompt,
            // Unset dims/steps travel as None so the server resolves the model's
            // authored defaults (matches a bare local run).
            width: args.width,
            height: args.height,
            steps: args.steps,
            seed: args.seed,
            input_images: args
                .input_images
                .iter()
                .map(|p| super::video::base64_file(p))
                .collect::<Result<_, _>>()?,
            // The server resolves None against the dims (resolve_keep_size).
            keep_size: keep_choice,
            i8_matmul: Some(!args.no_i8_matmul),
            full_precision: Some(args.full_precision),
            // Remote path defers coopmat to the server default; local runs read
            // THINFER_NO_COOPMAT via BackendConfig.
            disable_coopmat: None,
            // Adapters over --remote are guarded above.
            lora: Vec::new(),
            password: None,
        });
        return super::run_remote(&args.remote, spec, args.output)
            .await
            .map(drop);
    }
    let ram = parse_budget("--ram-budget", args.ram_budget.as_deref())?;
    let vram = parse_budget("--vram-budget", args.vram_budget.as_deref())?;

    // Resolve any --lora names/ids against the vault (needs the password).
    let (lora, vault_password) = if args.lora.is_empty() {
        (Vec::new(), None)
    } else {
        let (refs, password) = resolve_loras(args.model, args.vault_dir.as_deref(), &args.lora)?;
        (refs, Some(password))
    };

    // Resolve unset dims/steps to the model's authored defaults (mirrors the
    // per-model resolution the video path does via `video_defaults`).
    let defaults = args.model.defaults();
    let req = ImageRequest {
        model: args.model,
        prompt: args.prompt,
        width: args.width.unwrap_or(defaults.width),
        height: args.height.unwrap_or(defaults.height),
        steps: args.steps.unwrap_or(defaults.steps),
        seed: args.seed,
        i8_matmul: !args.no_i8_matmul,
        full_precision: args.full_precision,
        input_images: args
            .input_images
            .iter()
            .map(|p| {
                std::fs::read(p)
                    .map(ImageBytes)
                    .map_err(|e| format!("read {}: {e}", p.display()))
            })
            .collect::<Result<_, _>>()?,
        keep_size: resolve_keep_size(keep_choice, args.width, args.height),
        lora,
        vault_password,
        vault_dir: vault::resolve_dir(args.vault_dir.as_deref()),
        budget: ResidencyBudget {
            ram_bytes: ram,
            vram_bytes: vram,
        },
        output: args.output,
        format,
    };
    req.validate()?;
    let files = req.required_files();
    super::run_job(
        JobRequest::Image(req),
        &files,
        args.download_as_needed,
        ram,
        vram,
    )
    .await
    .map(drop)
}

/// Parse a `--lora` value: `NAME_OR_ID` optionally suffixed with `:WEIGHT`. The
/// suffix is only a weight if it parses as a float (ids/names never contain a
/// trailing `:float`), so a bare name is unambiguous.
fn parse_lora_arg(s: &str) -> (&str, Option<f32>) {
    if let Some((key, w)) = s.rsplit_once(':')
        && let Ok(weight) = w.parse::<f32>()
    {
        return (key, Some(weight));
    }
    (s, None)
}

/// Resolve `--lora` values to vault entry ids by matching each against the
/// model's stored adapters (by id or decrypted name). Reads the vault password
/// (prompt / env). The weight is the explicit `:WEIGHT`, else the adapter's
/// stored suggestion, else 1.0.
pub(super) fn resolve_loras<M: std::fmt::Display + Copy>(
    model: M,
    vault_dir: Option<&std::path::Path>,
    specs: &[String],
) -> Result<(Vec<LoraRef>, Secret), String> {
    let password = crate::cmd::vault::read_password(false)?;
    let vault = Vault::new(vault::resolve_dir(vault_dir));
    let entries = vault
        .list(password.expose(), &model.to_string())
        .map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(specs.len());
    for spec in specs {
        let (key, weight) = parse_lora_arg(spec);
        let entry = entries
            .iter()
            .find(|e| e.id == key || e.name == key)
            .ok_or_else(|| {
                format!(
                    "no adapter '{key}' for {model} in the vault \
                     (see `thinfer vault list --model {model}`)"
                )
            })?;
        let weight = weight
            .or_else(|| entry.extra.get("weight").and_then(|w| w.parse().ok()))
            .unwrap_or(1.0);
        out.push(LoraRef {
            id: entry.id.clone(),
            weight,
        });
    }
    Ok((out, password))
}
