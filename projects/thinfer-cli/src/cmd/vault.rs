//! `thinfer vault` -- manage the encrypted adapter (LoRA) vault from the CLI,
//! without a running server. Operates on the SAME on-disk vault serve uses (the
//! shared default dir, or `--vault-dir`), so an adapter added here is usable from
//! the web UI on this box. Adapters are scoped by `--model`.
//!
//! The password is read from a hidden interactive prompt (or `THINFER_VAULT_
//! PASSWORD` for automation), never a flag -- it stays out of shell history and
//! the process table, and is never logged.

use std::path::PathBuf;

use clap::{Args, Subcommand};
use thinfer_app::request::Secret;
use thinfer_app::vault::{self, Vault};

#[derive(Subcommand)]
pub enum VaultCmd {
    /// Download an adapter (or, for `mh-asset`, a character asset zip) and
    /// store it encrypted for a model.
    Add(VaultAdd),
    /// List a model's stored entries.
    List(VaultList),
    /// Remove a stored adapter by id.
    Remove(VaultRemove),
    /// Search MakeHuman's public asset library (clothes, hair, skins) for
    /// `vault add --model mh-asset --library ID`.
    Browse(VaultBrowse),
}

#[derive(Args)]
pub struct VaultBrowse {
    /// Words that must all appear in the title, category or author.
    #[arg(default_value = "")]
    pub query: String,
    /// `clothes` (meshes: clothes, hair, eyebrows, ...) or `skin`.
    #[arg(long)]
    pub kind: Option<String>,
    /// License, e.g. `CC0` (no attribution needed) or `CC-BY`.
    #[arg(long)]
    pub license: Option<String>,
    /// At most this many results.
    #[arg(long, default_value_t = 40)]
    pub limit: usize,
}

#[derive(Args)]
pub struct VaultAdd {
    /// The model these adapters apply to (e.g. `krea-2-turbo`).
    #[arg(long)]
    pub model: String,
    /// Direct download URL (a Civitai model file link, any safetensors URL, or
    /// for `mh-asset` a MakeHuman asset zip).
    #[arg(long, required_unless_present_any = ["file", "library"], conflicts_with_all = ["file", "library"])]
    pub url: Option<String>,
    /// A local file instead of a download.
    #[arg(long, conflicts_with = "library")]
    pub file: Option<PathBuf>,
    /// For `mh-asset`: an asset of MakeHuman's library, by id (see `vault
    /// browse`). Its license and author are stored with it.
    #[arg(long)]
    pub library: Option<u64>,
    /// Download token (Civitai). Appended as a `token` query param; not stored.
    #[arg(long)]
    pub token: Option<String>,
    /// Display name; defaults to the downloaded filename.
    #[arg(long)]
    pub name: Option<String>,
    /// Suggested blend weight, stored (encrypted) as a hint for later use.
    #[arg(long)]
    pub weight: Option<f32>,
    /// Vault directory. Defaults to the shared location (see the module docs).
    #[arg(long)]
    pub vault_dir: Option<PathBuf>,
}

#[derive(Args)]
pub struct VaultList {
    #[arg(long)]
    pub model: String,
    #[arg(long)]
    pub vault_dir: Option<PathBuf>,
}

#[derive(Args)]
pub struct VaultRemove {
    #[arg(long)]
    pub model: String,
    /// Adapter id (from `vault list`).
    #[arg(long)]
    pub id: String,
    #[arg(long)]
    pub vault_dir: Option<PathBuf>,
}

/// Read the vault password: `THINFER_VAULT_PASSWORD` if set (automation), else a
/// hidden prompt. `confirm` re-prompts and checks a match (add, where a typo on a
/// first-ever password would be unrecoverable).
pub fn read_password(confirm: bool) -> Result<Secret, String> {
    if let Ok(p) = std::env::var("THINFER_VAULT_PASSWORD")
        && !p.is_empty()
    {
        return Ok(Secret::new(p));
    }
    let p = rpassword::prompt_password("Vault password: ")
        .map_err(|e| format!("read password: {e}"))?;
    if p.is_empty() {
        return Err("password must not be empty".into());
    }
    if confirm {
        let again = rpassword::prompt_password("Confirm password: ")
            .map_err(|e| format!("read password: {e}"))?;
        if again != p {
            return Err("passwords do not match".into());
        }
    }
    Ok(Secret::new(p))
}

pub async fn run(cmd: VaultCmd) -> Result<(), String> {
    match cmd {
        VaultCmd::Add(a) => add(a).await,
        VaultCmd::List(l) => list(l),
        VaultCmd::Remove(r) => remove(r),
        VaultCmd::Browse(b) => browse(b).await,
    }
}

async fn add(a: VaultAdd) -> Result<(), String> {
    if thinfer_app::model::vault_kind(&a.model).is_none() {
        return Err(format!("{} keeps no vault entries", a.model));
    }
    let password = read_password(true)?;
    let vault = Vault::new(vault::resolve_dir(a.vault_dir.as_deref()));
    let model = a.model.clone();

    let mut provenance = Vec::new();
    let (filename, bytes) = match (&a.url, &a.file) {
        _ if a.library.is_some() => {
            let id = a.library.expect("library id");
            eprintln!("Fetching MakeHuman library asset {id} ...");
            let (name, zip, p) = thinfer_app::character::library::fetch(id).await?;
            provenance = p;
            (name, zip)
        }
        (_, Some(f)) => {
            let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
            let name = f
                .file_name()
                .map_or_else(|| "asset".into(), |n| n.to_string_lossy().into_owned());
            (name, bytes)
        }
        (Some(url), None) => {
            eprintln!("Downloading {url} ...");
            vault::download(url, a.token.as_deref())
                .await
                .map_err(|e| e.to_string())?
        }
        (None, None) => return Err("give --url or --file".into()),
    };
    let (what, mut extra) = vault::check_entry(&model, &bytes).map_err(|e| e.to_string())?;
    let name = a.name.unwrap_or(filename);

    if let Some(w) = a.weight {
        extra.insert("weight".to_string(), w.to_string());
    }
    extra.extend(provenance);
    let info = vault
        .add(password.expose(), &model, &name, &bytes, extra)
        .map_err(|e| e.to_string())?;
    println!(
        "added \"{}\" for {model} ({what}, {:.1} MB) id={}",
        info.name,
        info.size as f64 / (1024.0 * 1024.0),
        info.id,
    );
    Ok(())
}

async fn browse(b: VaultBrowse) -> Result<(), String> {
    use thinfer_app::character::library::{Query, index, search};
    let all = index().await?;
    let q = Query {
        query: b.query,
        kind: b.kind,
        license: b.license,
    };
    let found = search(&all, &q);
    println!(
        "{} match(es){}",
        found.len(),
        if found.len() > b.limit {
            format!(", first {}", b.limit)
        } else {
            String::new()
        }
    );
    for e in found.into_iter().take(b.limit) {
        let cat = if e.category.is_empty() {
            e.kind.as_str()
        } else {
            e.category.as_str()
        };
        println!(
            "  {:>6}  {:<7} {:<24} {}  (by {})",
            e.id, e.license, cat, e.title, e.author
        );
    }
    Ok(())
}

fn list(l: VaultList) -> Result<(), String> {
    let password = read_password(false)?;
    let vault = Vault::new(vault::resolve_dir(l.vault_dir.as_deref()));
    let model = l.model.to_string();
    let items = vault
        .list(password.expose(), &model)
        .map_err(|e| e.to_string())?;
    if items.is_empty() {
        println!("nothing stored for {model}");
        return Ok(());
    }
    println!(
        "{} entr{} for {model}:",
        items.len(),
        if items.len() == 1 { "y" } else { "ies" }
    );
    for e in items {
        let weight = e
            .extra
            .get("weight")
            .map(|w| format!(" weight={w}"))
            .unwrap_or_default();
        let credit = e
            .extra
            .get("credit")
            .filter(|_| {
                e.extra
                    .get("license")
                    .is_some_and(|l| !l.eq_ignore_ascii_case("cc0"))
            })
            .map(|c| format!("  credit: {c}"))
            .unwrap_or_default();
        println!(
            "  {}  {:>8.1} MB  {}{weight}{credit}",
            e.id,
            e.size as f64 / (1024.0 * 1024.0),
            e.name,
        );
    }
    Ok(())
}

fn remove(r: VaultRemove) -> Result<(), String> {
    let password = read_password(false)?;
    let vault = Vault::new(vault::resolve_dir(r.vault_dir.as_deref()));
    vault
        .remove(password.expose(), &r.model.to_string(), &r.id)
        .map_err(|e| e.to_string())?;
    println!("removed {}", r.id);
    Ok(())
}
