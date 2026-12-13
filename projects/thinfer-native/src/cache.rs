//! HF cache resolution and lazy download for `FileRef`s.
//!
//! Native-only. Web has its own cache layer (OPFS) consuming the same
//! `FileRef` manifest. Keep this module free of model-specific knowledge.

use std::path::PathBuf;
use std::sync::Arc;
use thinfer_core::manifest::FileRef;

use hf_hub::api::tokio::{ApiBuilder, ApiError, Progress};
use hf_hub::{Cache, Repo, RepoType};

/// Sink for download progress. Methods may be called from any tokio worker
/// (hf-hub fans chunks across tasks) - implementors must handle concurrent
/// `update` calls. `update`'s `delta` is the byte count for that chunk, not
/// the running total.
pub trait DownloadProgress: Send + Sync + 'static {
    fn init(&self, size: u64);
    fn update(&self, delta: u64);
    fn finish(&self);
}

#[derive(Debug)]
pub enum CacheError {
    Api(ApiError),
    /// A pinned direct download (`FileRef::url`) failed or did not match its
    /// sha256.
    Url(String),
    /// A default-less weight slot the user's sources do not fill (or a broken
    /// sources file); the message carries the fix (see `crate::sources`).
    Sources(String),
}

impl From<ApiError> for CacheError {
    fn from(e: ApiError) -> Self {
        Self::Api(e)
    }
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Api(e) => write!(f, "hf-hub: {e}"),
            Self::Url(e) => write!(f, "download: {e}"),
            Self::Sources(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for CacheError {}

fn repo_of(file: &FileRef) -> Repo {
    match file.revision {
        Some(rev) => Repo::with_revision(file.repo.into(), RepoType::Model, rev.into()),
        None => Repo::model(file.repo.into()),
    }
}

/// Look up `file` in the HF cache without touching the network. `None` if the
/// file isn't already cached (or is an unfilled weight slot). Used by
/// integration tests so they can skip when the file isn't present rather than
/// triggering a multi-GB download. Slotted refs resolve through the user's
/// sources (`crate::sources::effective`).
pub fn resolve(file: &FileRef) -> Option<PathBuf> {
    let file = crate::sources::effective(file);
    if file.is_unfilled() {
        return None;
    }
    if file.url.is_some() {
        let p = url_path(&file);
        return p.is_file().then_some(p);
    }
    Cache::from_env().repo(repo_of(&file)).get(file.path)
}

/// Cache lookup, downloading from HF if missing. Single file only; never pulls
/// the whole repo. Concurrent calls for the same file are safe — `hf-hub`
/// downloads to a temp file then renames.
pub async fn download(file: &FileRef) -> Result<PathBuf, CacheError> {
    download_with_progress(file, None).await
}

/// Like `download` but reports progress to `sink` if provided. hf-hub will
/// `init(total)`, then `update(committed)` once at the start to seed any
/// already-downloaded bytes (resume case), then `update(delta)` per chunk.
pub async fn download_with_progress(
    file: &FileRef,
    sink: Option<Arc<dyn DownloadProgress>>,
) -> Result<PathBuf, CacheError> {
    let file = crate::sources::require(file).map_err(CacheError::Sources)?;
    if file.url.is_some() {
        return download_url(&file, sink).await;
    }
    let api = ApiBuilder::from_env().build()?;
    let repo = api.repo(repo_of(&file));
    match sink {
        None => repo.download(file.path).await.map_err(Into::into),
        Some(sink) => repo
            .download_with_progress(file.path, ProgressAdapter(sink))
            .await
            .map_err(Into::into),
    }
}

#[derive(Clone)]
struct ProgressAdapter(Arc<dyn DownloadProgress>);

impl Progress for ProgressAdapter {
    async fn init(&mut self, size: usize, _filename: &str) {
        self.0.init(size as u64);
    }
    async fn update(&mut self, size: usize) {
        self.0.update(size as u64);
    }
    async fn finish(&mut self) {
        self.0.finish();
    }
}

/// Resolve every file in `files`. Returns `(resolved, missing)` partition so
/// the CLI can show one consent prompt covering all missing files. Both halves
/// carry the effective ref (the user's source for a filled slot), so prompts
/// name what will actually be fetched; it keeps its slot, so re-resolving it is
/// idempotent.
pub fn resolve_all<'a>(
    files: impl IntoIterator<Item = &'a FileRef>,
) -> (Vec<(FileRef, PathBuf)>, Vec<FileRef>) {
    let mut hit = Vec::new();
    let mut miss = Vec::new();
    for f in files {
        let f = crate::sources::effective(f);
        match resolve(&f) {
            Some(p) => hit.push((f, p)),
            None => miss.push(f),
        }
    }
    (hit, miss)
}

/// Default cache root (`$HF_HOME` or platform default). For error messages
/// that tell the user where things would land.
pub fn cache_root() -> PathBuf {
    Cache::from_env().path().clone()
}

/// Where a pinned direct download lives: `<cache root>/thinfer-url/<sha256>/<path>`.
/// Content-addressed, so a changed pin never reuses stale bytes.
fn url_path(file: &FileRef) -> PathBuf {
    if let Some(local) = file
        .url
        .and_then(|u| u.strip_prefix(crate::sources::LOCAL_SCHEME))
    {
        return PathBuf::from(local);
    }
    cache_root()
        .join("thinfer-url")
        .join(file.sha256.unwrap_or("unpinned"))
        .join(file.path)
}

/// Fetch a `FileRef::url` into the cache, streaming to a temp file and
/// renaming only once the sha256 matches the pin.
async fn download_url(
    file: &FileRef,
    sink: Option<Arc<dyn DownloadProgress>>,
) -> Result<PathBuf, CacheError> {
    use sha2::{Digest, Sha256};
    use tokio::io::AsyncWriteExt;
    if let Some(local) = file
        .url
        .and_then(|u| u.strip_prefix(crate::sources::LOCAL_SCHEME))
    {
        // A local file is used where it lies; nothing to fetch.
        let p = PathBuf::from(local);
        return if p.is_file() {
            Ok(p)
        } else {
            Err(CacheError::Url(format!(
                "{local}: no such file (weight sources)"
            )))
        };
    }
    let (Some(url), Some(want)) = (file.url, file.sha256) else {
        return Err(CacheError::Url(format!("{} has no sha256 pin", file.path)));
    };
    let dst = url_path(file);
    if dst.is_file() {
        return Ok(dst);
    }
    let err = |e: &dyn std::fmt::Display| CacheError::Url(format!("{url}: {e}"));
    let dir = dst.parent().ok_or_else(|| err(&"bad cache path"))?;
    tokio::fs::create_dir_all(dir).await.map_err(|e| err(&e))?;
    let mut req = reqwest::Client::new().get(url);
    if let Some(e) = &file.entry {
        let last = e.offset + e.len.max(1) - 1;
        req = req.header(reqwest::header::RANGE, format!("bytes={}-{last}", e.offset));
    }
    let mut resp = req
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| err(&e))?;
    if file.entry.is_some() && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        return Err(err(&"the server ignored the byte range"));
    }
    if let (Some(s), Some(n)) = (&sink, resp.content_length()) {
        s.init(n);
    }
    let part = dst.with_extension("part");
    let mut hash = Sha256::new();
    {
        let mut out = tokio::fs::File::create(&part).await.map_err(|e| err(&e))?;
        if let Some(e) = &file.entry {
            // A zip member (a few MB at most): buffer, inflate, then write.
            let mut stored = Vec::with_capacity(e.len as usize);
            while let Some(chunk) = resp.chunk().await.map_err(|e| err(&e))? {
                stored.extend_from_slice(&chunk);
                if let Some(s) = &sink {
                    s.update(chunk.len() as u64);
                }
            }
            let bytes = if e.deflated {
                thinfer_core::format::zip::inflate_raw(&stored).map_err(|e| err(&e))?
            } else {
                stored
            };
            hash.update(&bytes);
            out.write_all(&bytes).await.map_err(|e| err(&e))?;
        } else {
            while let Some(chunk) = resp.chunk().await.map_err(|e| err(&e))? {
                hash.update(&chunk);
                out.write_all(&chunk).await.map_err(|e| err(&e))?;
                if let Some(s) = &sink {
                    s.update(chunk.len() as u64);
                }
            }
        }
        out.flush().await.map_err(|e| err(&e))?;
    }
    let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if got != want {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(err(&format!("sha256 {got}, expected {want}")));
    }
    tokio::fs::rename(&part, &dst).await.map_err(|e| err(&e))?;
    if let Some(s) = &sink {
        s.finish();
    }
    Ok(dst)
}
