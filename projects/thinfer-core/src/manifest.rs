//! Declarative model file manifest. Pure data; no I/O, no platform deps.
//!
//! Resolvers in `thinfer-native::cache` (HF cache + download) and (later)
//! `thinfer-web::cache` (HF Hub HTTP -> OPFS) consume `FileRef` to produce a
//! tier-appropriate handle (path, ArrayBuffer, OPFS handle).

/// One file in a model: HF repo + path inside the repo. Optional `revision`
/// pins to a commit/branch/tag for reproducibility (`None` = repo default,
/// typically `main`). No on-disk path; resolution is the caller's job.
///
/// A ref with a `url` is a pinned direct download instead (an upstream
/// package archive with no HF repo, e.g. a PyPI wheel): `repo` is then a
/// display name, `path` the file name, and `sha256` is required and checked.
/// Native-only; the web cache serves HF refs alone. With an `entry` the
/// ref is one member of a zip at `url` (fetched by HTTP range, inflated when
/// deflated) and `sha256` pins the member's own bytes.
///
/// `slot` names a user-fillable weight slot: the resolver substitutes the
/// user's sources entry for that slot when one is set (see
/// `thinfer-native::sources`). A slotted ref with an empty `repo` has no
/// default and only resolves once the user fills it ([`Self::user`]). The
/// project ships upstream checkpoints as defaults; which finetune fills a slot
/// is the user's choice, kept out of source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileRef {
    pub repo: &'static str,
    pub path: &'static str,
    pub revision: Option<&'static str>,
    pub slot: Option<&'static str>,
    pub url: Option<&'static str>,
    pub sha256: Option<&'static str>,
    pub entry: Option<ZipEntry>,
}

/// Where a zip member's stored bytes sit in its archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ZipEntry {
    /// Offset of the stored (maybe compressed) data, past the local header.
    pub offset: u64,
    /// Stored length.
    pub len: u64,
    /// Raw deflate (zip method 8); else stored.
    pub deflated: bool,
}

impl FileRef {
    pub const fn new(repo: &'static str, path: &'static str) -> Self {
        Self {
            repo,
            path,
            revision: None,
            slot: None,
            url: None,
            sha256: None,
            entry: None,
        }
    }
    /// A pinned direct download: `name` (display), `path` (file name),
    /// fetched from `url` and verified against `sha256` (lowercase hex).
    pub const fn url(
        name: &'static str,
        path: &'static str,
        url: &'static str,
        sha256: &'static str,
    ) -> Self {
        Self {
            repo: name,
            path,
            revision: None,
            slot: None,
            url: Some(url),
            sha256: Some(sha256),
            entry: None,
        }
    }
    /// One member of the zip at `url` (see [`ZipEntry`]), pinned by the
    /// member's sha256.
    pub const fn zip_entry(
        name: &'static str,
        path: &'static str,
        url: &'static str,
        entry: ZipEntry,
        sha256: &'static str,
    ) -> Self {
        Self {
            entry: Some(entry),
            ..Self::url(name, path, url, sha256)
        }
    }
    pub const fn pinned(repo: &'static str, path: &'static str, rev: &'static str) -> Self {
        Self {
            repo,
            path,
            revision: Some(rev),
            slot: None,
            url: None,
            sha256: None,
            entry: None,
        }
    }
    /// A slot with no default: resolves only once the user's sources fill it.
    pub const fn user(slot: &'static str) -> Self {
        Self {
            repo: "",
            path: "",
            revision: None,
            slot: Some(slot),
            url: None,
            sha256: None,
            entry: None,
        }
    }
    /// Make this (default) ref overridable through the user's sources `slot`.
    pub const fn in_slot(self, slot: &'static str) -> Self {
        Self {
            slot: Some(slot),
            ..self
        }
    }
    /// Whether this is an unfilled default-less slot ([`Self::user`]).
    pub const fn is_unfilled(&self) -> bool {
        self.repo.is_empty()
    }
}

/// Per-model manifest: stable role -> file mapping. `Role` is a per-model
/// `&'static str` (e.g. "dit", "text_encoder/model", "vae/decoder"). Open-set
/// strings keep the type model-agnostic; per-model crates expose typed
/// accessors over the same data so callers don't typo role keys.
#[derive(Clone, Copy, Debug)]
pub struct ModelManifest {
    pub id: &'static str,
    pub files: &'static [(&'static str, FileRef)],
}

impl ModelManifest {
    pub fn get(&self, role: &str) -> Option<&'static FileRef> {
        self.files.iter().find(|(r, _)| *r == role).map(|(_, f)| f)
    }
    pub fn iter(&self) -> impl Iterator<Item = &'static (&'static str, FileRef)> + '_ {
        self.files.iter()
    }
}
