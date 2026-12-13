//! thinfer-serve: a long-running host exposing image/video/face-swap generation
//! over an async OpenAPI job API. One serial GPU per worker (default 1), a job
//! queue, in-memory metadata, on-disk artifacts.
//!
//! Usage:
//!   thinfer-serve [--config <path.toml>]      # run the server
//!   thinfer-serve --emit-openapi <path.json>  # write the OpenAPI doc and exit

use std::net::SocketAddr;
use std::process::ExitCode;
use std::sync::Arc;

use axum_server::tls_rustls::RustlsConfig;

mod api;
mod config;
mod job;
mod jobspec;
mod sessions;
mod uploads;
mod vault;
mod web;
mod worker;

use api::AppState;
use config::ServeConfig;
use job::JobStore;

/// Delete what an earlier process left in `artifact_dir`: its jobs and
/// uploads lived in RAM, so their dirs (sealed results, paused jobs' sealed
/// state, sealed uploads) can no longer be fetched or resumed. Only the
/// server's own entries go: dirs named by its 32-hex-char ids.
fn sweep_orphans(artifact_dir: &std::path::Path) {
    let ours = |name: &std::ffi::OsStr| {
        name.to_str()
            .is_some_and(|n| n.len() == 32 && n.bytes().all(|b| b.is_ascii_hexdigit()))
    };
    let mut swept = 0;
    for dir in [artifact_dir.to_path_buf(), artifact_dir.join("uploads")] {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if ours(&entry.file_name())
                && entry.file_type().is_ok_and(|t| t.is_dir())
                && std::fs::remove_dir_all(entry.path()).is_ok()
            {
                swept += 1;
            }
        }
    }
    if swept > 0 {
        tracing::info!(swept, "removed job and upload dirs left by an earlier run");
    }
}

fn main() -> ExitCode {
    // rustls 0.23 with the no-provider feature needs a process-wide crypto
    // provider installed before any TLS config is built. Ignore the error if a
    // provider is already installed (e.g. a dependency did it first).
    let _ = rustls::crypto::ring::default_provider().install_default();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                // Default: info, but mute the per-op parity probes
                // (`thinfer::diag`, thousands of lines + a GPU readback each per
                // generate). Re-enable with `RUST_LOG=info,thinfer::diag=info`.
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,thinfer::diag=warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let args: Vec<String> = std::env::args().collect();
    let cli = match parse_args(&args) {
        Ok(cli) => cli,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let config_path = match cli {
        Cli::Help => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Cli::EmitOpenapi { path } => return emit_openapi(&path),
        Cli::Serve { config } => config,
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    match rt.block_on(serve(config_path)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

const USAGE: &str = "\
Usage:
  thinfer-serve [--config <path.toml>]      run the server (default: built-in config)
  thinfer-serve --emit-openapi <path.json>  write the OpenAPI doc and exit
  thinfer-serve --help                      show this help";

/// Parsed command line. Unknown / positional args are rejected (not silently
/// dropped) so a misplaced config path can't boot the server with defaults.
enum Cli {
    Serve { config: Option<String> },
    EmitOpenapi { path: String },
    Help,
}

fn parse_args(args: &[String]) -> Result<Cli, String> {
    let mut config = None;
    let mut emit = None;
    let mut i = 1; // skip argv[0]
    // Consume the value following the flag at `i`, erroring if absent.
    let value_after = |i: usize, label: &str| -> Result<String, String> {
        args.get(i + 1)
            .cloned()
            .ok_or_else(|| format!("{label} requires a value"))
    };
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => return Ok(Cli::Help),
            "--config" => {
                config = Some(value_after(i, "--config")?);
                i += 2;
            }
            "--emit-openapi" => {
                emit = Some(value_after(i, "--emit-openapi")?);
                i += 2;
            }
            other => {
                return Err(format!(
                    "unknown argument: {other:?} (the config path must follow --config)"
                ));
            }
        }
    }
    if let Some(path) = emit {
        return Ok(Cli::EmitOpenapi { path });
    }
    Ok(Cli::Serve { config })
}

fn emit_openapi(path: &str) -> ExitCode {
    let doc = api::openapi_doc();
    let json = match doc.to_pretty_json() {
        Ok(j) => j,
        Err(e) => {
            eprintln!("error: serialize openapi: {e}");
            return ExitCode::from(1);
        }
    };
    match std::fs::write(path, json) {
        Ok(()) => {
            eprintln!("wrote {path}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: write {path}: {e}");
            ExitCode::from(1)
        }
    }
}

async fn serve(config_path: Option<String>) -> Result<(), String> {
    match &config_path {
        Some(p) => tracing::info!(config = %p, "loading serve config"),
        None => tracing::info!("no --config; using built-in defaults"),
    }
    let config = ServeConfig::load(config_path.as_deref().map(std::path::Path::new))?;
    // Job plaintext stays in RAM (never swapped) and this process's memory is
    // closed to other ordinary processes.
    thinfer_core::secmem::enforce();
    thinfer_native::harden::harden_process();
    std::fs::create_dir_all(&config.artifact_dir)
        .map_err(|e| format!("create {}: {e}", config.artifact_dir.display()))?;

    sweep_orphans(&config.artifact_dir);
    let store = Arc::new(JobStore::new(
        std::time::Duration::from_secs(config.queue_aging_secs.max(1)),
        config.workers.max(1),
    ));
    let backend_cfg = config.backend_config();
    // Probe coopmat (tensor-core) support once at startup: build a throwaway
    // device, check, drop it (no VRAM held across jobs). Surfaced to the web UI
    // via GET /capabilities so the toggle greys out on unsupported hardware.
    // The same probe reports the native accelerator (the MiniMax-H3 family's
    // row limits depend on it).
    let (coopmat_supported, accelerator) = match thinfer_app::config::init_backend(backend_cfg)
        .await
    {
        Ok(b) => {
            use thinfer_core::backend::Backend;
            (b.supports_coopmat(), b.accelerator().is_some())
        }
        Err(e) => {
            tracing::warn!(error = %e, "capability probe: backend init failed; reporting unsupported");
            (false, false)
        }
    };
    tracing::info!(coopmat_supported, accelerator, "capability probe");
    tracing::info!(
        bind = %config.bind, workers = config.workers.max(1), artifact_dir = %config.artifact_dir.display(),
        "thinfer-serve starting",
    );

    let vault_dir = config.resolved_vault_dir();
    tracing::info!(vault_dir = %vault_dir.display(), "adapter vault");

    // Streamed-video upload store + its TTL reaper (deletes uploads never
    // consumed by a job so no encrypted spill lingers indefinitely).
    let uploads_dir = config.artifact_dir.join("uploads");
    std::fs::create_dir_all(&uploads_dir)
        .map_err(|e| format!("create {}: {e}", uploads_dir.display()))?;
    let uploads = Arc::new(uploads::UploadStore::new(uploads_dir));
    uploads::spawn_reaper(
        uploads.clone(),
        std::time::Duration::from_secs(config.upload_ttl_secs),
    );
    job::spawn_reaper(
        store.clone(),
        std::time::Duration::from_secs(config.retention_secs),
    );
    let session_budget =
        thinfer_app::parse_budget("session_ram_budget", Some(&config.session_ram_budget))?;
    let sessions = Arc::new(sessions::SessionStore::new(
        session_budget,
        std::time::Duration::from_secs(config.session_ttl_secs.max(1)),
    ));
    sessions::spawn_reaper(sessions.clone());
    let config_arc = Arc::new(config.clone());
    let workers = config.workers.max(1);
    for i in 0..workers {
        worker::spawn_worker(
            i,
            worker::WorkerCtx {
                store: store.clone(),
                config: config_arc.clone(),
                uploads: uploads.clone(),
                sessions: sessions.clone(),
            },
        );
    }

    let web = web::router(config.web_dir.as_deref());
    let state = AppState {
        store,
        config: config_arc,
        coopmat_supported,
        accelerator,
        vault: Arc::new(thinfer_app::vault::Vault::new(vault_dir)),
        uploads,
        sessions,
    };
    let app = api::router(state)
        .merge(web)
        .layer(axum::middleware::map_response(web::security_headers));

    match tls_config(&config).await? {
        Some(tls) => {
            let addr: SocketAddr = config
                .bind
                .parse()
                .map_err(|e| format!("bind addr {} (https needs ip:port): {e}", config.bind))?;
            tracing::info!(%addr, "thinfer-serve listening (https)");
            axum_server::bind_rustls(addr, tls)
                .serve(app.into_make_service())
                .await
                .map_err(|e| format!("serve tls: {e}"))
        }
        None => {
            // Plain HTTP only on loopback: job keys and sealed media must not
            // cross a network in the clear (and browsers need a secure context
            // for WebCrypto anyway).
            if !bind_is_loopback(&config.bind) {
                return Err(format!(
                    "refusing plain HTTP on non-loopback bind {}; set tls_self_signed = true or tls_cert/tls_key",
                    config.bind
                ));
            }
            let listener = tokio::net::TcpListener::bind(&config.bind)
                .await
                .map_err(|e| format!("bind {}: {e}", config.bind))?;
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await
                .map_err(|e| format!("serve: {e}"))
        }
    }
}

/// Whether `bind` (`ip:port` or `host:port`) is a loopback address.
fn bind_is_loopback(bind: &str) -> bool {
    match bind.parse::<SocketAddr>() {
        Ok(addr) => addr.ip().is_loopback(),
        Err(_) => bind.starts_with("localhost:"),
    }
}

/// Build the TLS config when enabled: a bring-your-own cert (`tls_cert`+
/// `tls_key`) wins; otherwise `tls_self_signed` mints a fresh cert at startup.
/// Returns `None` for plain HTTP.
async fn tls_config(config: &ServeConfig) -> Result<Option<RustlsConfig>, String> {
    if let (Some(cert), Some(key)) = (&config.tls_cert, &config.tls_key) {
        let tls = RustlsConfig::from_pem_file(cert, key)
            .await
            .map_err(|e| format!("load tls cert/key: {e}"))?;
        return Ok(Some(tls));
    }
    if config.tls_self_signed {
        let sans = self_signed_sans(&config.tls_sans);
        let (cert_pem, key_pem) = self_signed_pem(&sans)?;
        let tls = RustlsConfig::from_pem(cert_pem.into_bytes(), key_pem.into_bytes())
            .await
            .map_err(|e| format!("self-signed tls: {e}"))?;
        tracing::warn!(
            sans = %sans.join(", "),
            "serving HTTPS with a self-signed cert; clients accept the one-time warning",
        );
        return Ok(Some(tls));
    }
    Ok(None)
}

/// The SAN list for the self-signed cert: localhost + the auto-detected primary
/// LAN IP (so reaching the box by that IP avoids a name-mismatch) + any extras
/// from config. Deduplicated, order preserved.
fn self_signed_sans(extra: &[String]) -> Vec<String> {
    let mut sans = vec!["localhost".to_string(), "127.0.0.1".to_string()];
    if let Some(ip) = primary_local_ip() {
        sans.push(ip);
    }
    sans.extend(extra.iter().cloned());
    sans.dedup();
    sans
}

/// Best-effort primary LAN IP via the default route: a UDP socket "connected"
/// to a public address sends nothing but resolves the local interface address.
/// `None` if offline / no route.
fn primary_local_ip() -> Option<String> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    Some(sock.local_addr().ok()?.ip().to_string())
}

/// Generate a self-signed cert + key (PEM) for `sans` (rcgen parses IP-shaped
/// entries as IP SANs, the rest as DNS names).
fn self_signed_pem(sans: &[String]) -> Result<(String, String), String> {
    let cert = rcgen::generate_simple_self_signed(sans.to_vec())
        .map_err(|e| format!("generate self-signed cert: {e}"))?;
    Ok((cert.cert.pem(), cert.key_pair.serialize_pem()))
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutdown signal received");
}
