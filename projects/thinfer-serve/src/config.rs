//! Deployment configuration, loaded from a TOML file (with sane defaults). This
//! is the server/host layer: bind address, worker pool size, artifact storage,
//! retention, download policy, and the GPU/budget knobs. Per-generation defaults
//! (steps, dims) are NOT here -- they live in the model registry
//! (`thinfer_app::model`) so the CLI and API never drift.

use std::path::{Path, PathBuf};

use serde::Deserialize;
use thinfer_app::config::{BackendConfig, ResidencyBudget};
use thinfer_core::backend::PowerPreference;

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServeConfig {
    /// Address to bind. Defaults to `0.0.0.0:8080` (reachable on the LAN, e.g.
    /// from a phone). Set `auth_token` before exposing it beyond a trusted
    /// network.
    pub bind: String,
    /// Optional bearer token. When set, every `/jobs*` request (and the OpenAPI
    /// doc) must carry `Authorization: Bearer <token>`; the static web UI loads
    /// unauthenticated so it can prompt for the token. `None` = open access.
    pub auth_token: Option<String>,
    /// Serve HTTPS with a self-signed cert generated at startup. Default true:
    /// plain HTTP is refused on any non-loopback bind (job keys and sealed media
    /// must not cross a network in the clear, and the browser's WebCrypto needs
    /// a secure context). Clients see a one-time cert warning to accept.
    /// Ignored when `tls_cert`/`tls_key` are set.
    pub tls_self_signed: bool,
    /// Extra Subject Alternative Names (DNS names or IPs) to put in the
    /// self-signed cert, on top of `localhost`, `127.0.0.1`, and the
    /// auto-detected primary LAN IP. Add other addresses you reach the box by
    /// (e.g. a Tailscale IP) so they avoid a cert name-mismatch warning.
    pub tls_sans: Vec<String>,
    /// Bring-your-own TLS cert (PEM). Set with `tls_key` to serve HTTPS with a
    /// trusted cert instead of a self-signed one.
    pub tls_cert: Option<PathBuf>,
    /// Bring-your-own TLS private key (PEM); pairs with `tls_cert`.
    pub tls_key: Option<PathBuf>,
    /// Directory of static web-UI assets to serve at `/`. When unset, the
    /// compiled-in UI is served (self-contained binary); set it for an
    /// edit-reload dev loop without a rebuild.
    pub web_dir: Option<PathBuf>,
    /// GPU worker pool size. One executor (and one resident model) per worker;
    /// on a single-GPU box keep this at 1 (the DiT denoise saturates one GPU).
    pub workers: usize,
    /// Where job outputs are written (one subdir per job id).
    pub artifact_dir: PathBuf,
    /// Where the encrypted adapter (LoRA) vault lives. Unset = the shared default
    /// (`THINFER_VAULT_DIR` env, else `<hf-cache>/vault`) so an adapter added via
    /// the CLI on this box is usable from the web UI. Set it to pin a location.
    pub vault_dir: Option<PathBuf>,
    /// Finished jobs (and any unfetched sealed result) are reaped this many
    /// seconds after they end. Default 24h.
    pub retention_secs: u64,
    /// How long a worker waits for the client to deliver a job's key (after
    /// the `keyRequired` event) before failing the job without running it.
    /// Default 600s.
    pub key_wait_secs: u64,
    /// Max bytes accepted on `POST /jobs` (the JSON spec, which still carries the
    /// small base64 source/reference image). Large videos go through `/uploads`
    /// instead, so this stays modest. Default 32 MiB.
    pub max_json_bytes: usize,
    /// Max bytes accepted on `POST /uploads` (a single raw video body). Default
    /// 2 GiB.
    pub max_upload_bytes: usize,
    /// How long an uploaded (but not yet consumed) video is retained before the
    /// reaper deletes it (and any encrypted spill). Default 1800s (30 min).
    pub upload_ttl_secs: u64,
    /// Download missing weight files automatically (no interactive consent on a
    /// server). When false, a job whose files are missing fails fast.
    pub download_as_needed: bool,
    /// `high` | `low` | `none` (wgpu power preference). Default `high`.
    pub power_preference: String,
    /// Residency budgets (e.g. `5G`, `512M`, raw bytes).
    pub ram_budget: String,
    pub vram_budget: String,
    /// Text (LLM chat) job budgets: an MoE LLM streams its experts through a
    /// host cache, so it wants more RAM than the image/video default. Same
    /// defaults as the CLI's `generate text`.
    pub text_ram_budget: String,
    pub text_vram_budget: String,
    /// Music job budgets: the 8B planner runs the layers that neither fit
    /// the VRAM budget nor stream in time on the CPU, from RAM, so it wants
    /// more RAM than the default. Same defaults as the CLI's `generate music`.
    pub music_ram_budget: String,
    pub music_vram_budget: String,
    /// Native CUDA hot-op interop on NVIDIA (see `BackendConfig::cuda`).
    /// Falls back to the wgpu path when unavailable. Default true.
    pub cuda: bool,
    /// A queued job gains one priority level per this many seconds waited
    /// (no starvation). Default 300.
    pub queue_aging_secs: u64,
    /// Opt-in text sessions (`/sessions`): max sealed state held in RAM
    /// across all sessions (least recently used nodes are evicted past it).
    /// Never written to disk. Default `4G`.
    pub session_ram_budget: String,
    /// Idle seconds before a session is forgotten, unless it sets its own.
    /// Default 1800.
    pub session_ttl_secs: u64,
    /// Keep the last text model loaded (and the GPU device it is on) until
    /// this many seconds after a text job last used it, whatever ran in
    /// between; `0` = load per job. Pristine model data only: no job data
    /// stays (a job must leave no buffers behind, or the device is
    /// discarded), and any failed job discards it. Default 0: opt-in, an
    /// idle server holds no GPU memory unless the operator asks it to.
    pub warm_text_secs: u64,
    /// The same for the last speech (audio) model: kept loaded until this
    /// many seconds after an audio job last used it; `0` = load per job.
    /// Any non-audio job frees it first. Default 0 (opt-in). Image and video
    /// models are never kept.
    pub warm_audio_secs: u64,
    /// Keep the warm text model's host side (parsed tokenizer, compiled
    /// pipelines, page-locked expert cache) through image/video jobs, which
    /// still get all of its VRAM, so the next text job skips that work.
    /// Costs that page-locked RAM (not swappable) while they run.
    /// Default false.
    pub keep_text_host: bool,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            bind: "0.0.0.0:8080".into(),
            auth_token: None,
            tls_self_signed: true,
            tls_sans: Vec::new(),
            tls_cert: None,
            tls_key: None,
            web_dir: None,
            workers: 1,
            artifact_dir: PathBuf::from("thinfer-artifacts"),
            vault_dir: None,
            retention_secs: 24 * 60 * 60,
            key_wait_secs: 600,
            max_json_bytes: 32 << 20,
            max_upload_bytes: 2 << 30,
            upload_ttl_secs: 30 * 60,
            download_as_needed: true,
            power_preference: "high".into(),
            ram_budget: "5G".into(),
            vram_budget: "5G".into(),
            text_ram_budget: thinfer_app::model::TEXT_DEFAULT_RAM.into(),
            text_vram_budget: thinfer_app::model::TEXT_DEFAULT_VRAM.into(),
            music_ram_budget: thinfer_app::model::MUSIC_DEFAULT_RAM.into(),
            music_vram_budget: thinfer_app::model::MUSIC_DEFAULT_VRAM.into(),
            cuda: true,
            queue_aging_secs: 300,
            session_ram_budget: "4G".into(),
            session_ttl_secs: 1800,
            warm_text_secs: 0,
            warm_audio_secs: 0,
            keep_text_host: false,
        }
    }
}

impl ServeConfig {
    /// Load from a TOML file, or all-defaults when `path` is `None`.
    pub fn load(path: Option<&Path>) -> Result<Self, String> {
        let Some(path) = path else {
            return Ok(Self::default());
        };
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        toml::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))
    }

    pub fn backend_config(&self) -> BackendConfig {
        let power_preference = match self.power_preference.to_ascii_lowercase().as_str() {
            "low" | "lowpower" | "integrated" => PowerPreference::LowPower,
            "none" => PowerPreference::None,
            _ => PowerPreference::HighPerformance,
        };
        BackendConfig {
            power_preference,
            // Server runs do not drive the trace rollup.
            timestamps: false,
            // Coopmat (tensor-core) path stays ON when the GPU supports it.
            disable_coopmat: false,
            cuda: self.cuda,
        }
    }

    /// The resolved vault directory (config override, else the shared default).
    pub fn resolved_vault_dir(&self) -> PathBuf {
        thinfer_app::vault::resolve_dir(self.vault_dir.as_deref())
    }

    pub fn budget(&self) -> Result<ResidencyBudget, String> {
        Ok(ResidencyBudget {
            ram_bytes: thinfer_app::parse_budget("ram_budget", Some(&self.ram_budget))?,
            vram_bytes: thinfer_app::parse_budget("vram_budget", Some(&self.vram_budget))?,
        })
    }

    /// Budget of a music job.
    pub fn music_budget(&self) -> Result<ResidencyBudget, String> {
        Ok(ResidencyBudget {
            ram_bytes: thinfer_app::parse_budget("music_ram_budget", Some(&self.music_ram_budget))?,
            vram_bytes: thinfer_app::parse_budget(
                "music_vram_budget",
                Some(&self.music_vram_budget),
            )?,
        })
    }

    /// Budget of a text (LLM chat) job.
    pub fn text_budget(&self) -> Result<ResidencyBudget, String> {
        Ok(ResidencyBudget {
            ram_bytes: thinfer_app::parse_budget("text_ram_budget", Some(&self.text_ram_budget))?,
            vram_bytes: thinfer_app::parse_budget(
                "text_vram_budget",
                Some(&self.text_vram_budget),
            )?,
        })
    }
}
