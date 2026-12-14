//! MakeHuman's public asset library: its index (every user-contributed
//! asset with license, author and per-file URLs), search over it, and
//! packing one entry into a vault zip in MakeHuman's folder layout (the same
//! zip a user could add by hand). Only meshes fitted to the body (`clothes`,
//! which includes hair, eyebrows and the like) and skins are offered: the
//! other types (poses, rigs, targets) have no use here.

use serde::{Deserialize, Serialize};

/// The library's index (about 4 MB of JSON).
pub const INDEX_URL: &str = "https://www.makehumancommunity.org/sites/default/files/assets.json";
/// The only host asset files and thumbnails come from.
pub const FILES_HOST: &str = "files.makehumancommunity.org";

/// One library entry.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Entry {
    pub id: u64,
    pub title: String,
    /// `clothes` or `skin`.
    pub kind: String,
    /// The uploader's category (`Hair`, `Shoes/Boots/Socks`, ...), if any.
    pub category: String,
    /// `CC0`, `CC-BY`, ...
    pub license: String,
    pub author: String,
    /// The uploader's description (plain text).
    pub description: String,
    /// Last changed (`yyyy-mm-dd`).
    pub changed: String,
    /// MakeHuman versions it was made for (`1.1.x`), if said.
    pub compatibility: Option<String>,
    /// Thumbnail URL (PNG), if any.
    pub thumb: Option<String>,
    /// Larger preview render URL, if any.
    pub preview: Option<String>,
    /// The roles of the files it comes with (`mhclo`, `diffuse`, `normals`, ...).
    pub parts: Vec<String>,
    /// File role (`mhclo`, `obj`, `mhmat`, `diffuse`, `normals`, ...) -> URL.
    #[serde(skip_serializing)]
    pub files: std::collections::BTreeMap<String, String>,
}

impl Entry {
    /// Whether the license asks for attribution (anything but CC0).
    pub fn needs_credit(&self) -> bool {
        !self.license.trim().eq_ignore_ascii_case("cc0")
    }

    /// The credit line to show where the asset is used.
    pub fn credit(&self) -> String {
        format!("\"{}\" by {} ({})", self.title, self.author, self.license)
    }
}

#[derive(Deserialize)]
struct RawEntry {
    #[serde(default)]
    title: String,
    #[serde(rename = "type", default)]
    kind: String,
    #[serde(default)]
    category: Option<String>,
    #[serde(default)]
    license: String,
    #[serde(default)]
    username: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    changed: String,
    #[serde(default)]
    compatibility: Option<String>,
    #[serde(default)]
    nid: serde_json::Value,
    #[serde(default)]
    files: serde_json::Value,
}

/// Parse the index JSON (a map of id -> entry) into the offered entries,
/// sorted by title.
pub fn parse_index(json: &[u8]) -> Result<Vec<Entry>, String> {
    let raw: std::collections::BTreeMap<String, RawEntry> =
        serde_json::from_slice(json).map_err(|e| format!("asset index: {e}"))?;
    let https = |u: &str| u.replacen("http://", "https://", 1);
    let mut out: Vec<Entry> = raw
        .into_iter()
        .filter_map(|(key, r)| {
            if r.kind != "clothes" && r.kind != "skin" {
                return None;
            }
            let id = r
                .nid
                .as_u64()
                .or_else(|| r.nid.as_str().and_then(|s| s.parse().ok()))
                .or_else(|| key.parse().ok())?;
            let files: std::collections::BTreeMap<String, String> = r
                .files
                .as_object()?
                .iter()
                .filter_map(|(k, v)| Some((k.clone(), https(v.as_str()?))))
                .filter(|(_, u)| host_ok(u))
                .collect();
            let usable = match r.kind.as_str() {
                "clothes" => ["mhclo", "obj", "mhmat"]
                    .iter()
                    .all(|k| files.contains_key(*k)),
                _ => files.contains_key("mhmat") && files.contains_key("diffuse"),
            };
            usable.then(|| Entry {
                id,
                title: r.title.trim().to_string(),
                kind: r.kind,
                category: r.category.unwrap_or_default(),
                license: r.license,
                author: r.username,
                description: r.description.trim().to_string(),
                changed: r.changed,
                compatibility: r.compatibility.filter(|c| !c.trim().is_empty()),
                thumb: files.get("thumb").or_else(|| files.get("render")).cloned(),
                preview: files.get("render").or_else(|| files.get("thumb")).cloned(),
                parts: files.keys().cloned().collect(),
                files,
            })
        })
        .collect();
    out.sort_by_key(|a| a.title.to_lowercase());
    Ok(out)
}

/// Whether `url` is an https URL on the library's file host.
pub fn host_ok(url: &str) -> bool {
    reqwest::Url::parse(url)
        .is_ok_and(|u| u.scheme() == "https" && u.host_str() == Some(FILES_HOST))
}

/// A search over the index: every word of `query` in the title, category or
/// author; `kind` / `license` exact (case-insensitive) when given.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Query {
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub license: Option<String>,
}

pub fn search<'a>(entries: &'a [Entry], q: &Query) -> Vec<&'a Entry> {
    let words: Vec<String> = q.query.split_whitespace().map(str::to_lowercase).collect();
    let same = |a: &str, b: &Option<String>| b.as_deref().is_none_or(|b| a.eq_ignore_ascii_case(b));
    entries
        .iter()
        .filter(|e| same(&e.kind, &q.kind) && same(&e.license, &q.license))
        .filter(|e| {
            let hay = format!("{} {} {}", e.title, e.category, e.author).to_lowercase();
            words.iter().all(|w| hay.contains(w))
        })
        .collect()
}

async fn get(url: &str) -> Result<Vec<u8>, String> {
    let resp = reqwest::Client::new()
        .get(url)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("{url}: {e}"))?;
    Ok(resp
        .bytes()
        .await
        .map_err(|e| format!("{url}: {e}"))?
        .to_vec())
}

/// Download and parse the index.
pub async fn index() -> Result<Vec<Entry>, String> {
    parse_index(&get(INDEX_URL).await?)
}

/// A thumbnail's bytes (only from the library's file host).
pub async fn thumbnail(url: &str) -> Result<Vec<u8>, String> {
    if !host_ok(url) {
        return Err("not a MakeHuman library file".into());
    }
    get(url).await
}

/// The folder MakeHuman keeps an asset type in.
fn folder(e: &Entry) -> &'static str {
    if e.kind == "skin" {
        return "skins";
    }
    match e.category.to_ascii_lowercase().as_str() {
        "hair" => "hair",
        "eyebrows" => "eyebrows",
        "eyelashes" => "eyelashes",
        "teeth" => "teeth",
        _ => "clothes",
    }
}

/// A file-system-safe name.
fn slug(s: &str) -> String {
    let s: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let s = s.trim_matches('_').to_string();
    if s.is_empty() { "asset".into() } else { s }
}

/// The value of `key` in a MakeHuman text file (`key value` lines).
fn field<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    text.lines().find_map(|l| {
        let mut w = l.split_whitespace();
        (w.next() == Some(key)).then(|| w.next()).flatten()
    })
}

fn base_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// Download an entry's files and pack them as a zip in MakeHuman's layout
/// (`<folder>/<name>/...`), each file under the name the asset's own files
/// use for it. Returns a display name and the zip.
pub async fn pack(e: &Entry) -> Result<(String, Vec<u8>), String> {
    let dir = format!("{}/{}", folder(e), slug(&e.title));
    let url = |k: &str| {
        e.files
            .get(k)
            .ok_or_else(|| format!("the asset has no {k} file"))
    };
    let mhmat_url = url("mhmat")?;
    let mhmat = get(mhmat_url).await?;
    let text = String::from_utf8_lossy(&mhmat).into_owned();
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut put =
        |name: &str, bytes: Vec<u8>| files.push((format!("{dir}/{}", base_name(name)), bytes));
    let mhmat_name = if e.kind == "clothes" {
        let mhclo = get(url("mhclo")?).await?;
        let clo = String::from_utf8_lossy(&mhclo).into_owned();
        let obj_name = field(&clo, "obj_file")
            .unwrap_or(base_name(url("obj")?))
            .to_string();
        let mat_name = field(&clo, "material")
            .unwrap_or(base_name(mhmat_url))
            .to_string();
        put(&format!("{}.mhclo", slug(&e.title)), mhclo);
        put(&obj_name, get(url("obj")?).await?);
        mat_name
    } else {
        format!("{}.mhmat", slug(&e.title))
    };
    // Textures under the names the material gives them.
    for (key, role) in [
        ("diffuseTexture", "diffuse"),
        ("normalmapTexture", "normals"),
    ] {
        if let (Some(name), Some(u)) = (field(&text, key), e.files.get(role)) {
            put(name, get(u).await?);
        }
    }
    put(&mhmat_name, mhmat);
    let name = e.title.clone();
    Ok((name, thinfer_core::format::zip::write_stored(&files)))
}

/// Library entry `id` packed for the vault: (display name, zip, settings
/// to store with it).
pub async fn fetch(id: u64) -> Result<(String, Vec<u8>, Vec<(String, String)>), String> {
    let all = index().await?;
    let e = all
        .iter()
        .find(|e| e.id == id)
        .ok_or_else(|| format!("no usable library asset {id} (only clothes, hair and skins)"))?;
    let (name, zip) = pack(e).await?;
    Ok((name, zip, provenance(e)))
}

/// The settings to store with a library asset's vault entry: where it came
/// from and its license (attribution travels with it).
pub fn provenance(e: &Entry) -> Vec<(String, String)> {
    vec![
        ("source".into(), format!("makehuman:{}", e.id)),
        ("license".into(), e.license.clone()),
        ("author".into(), e.author.clone()),
        ("credit".into(), e.credit()),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: &str = r#"{
        "10": {"title": "Nose ring", "type": "clothes", "category": "Jewelry", "license": "CC0",
               "username": "a", "nid": 10, "files": {
               "mhclo": "http://files.makehumancommunity.org/x/a.mhclo",
               "obj": "http://files.makehumancommunity.org/x/a.obj",
               "mhmat": "http://files.makehumancommunity.org/x/a.mhmat",
               "thumb": "http://files.makehumancommunity.org/x/a.thumb"}},
        "11": {"title": "A pose", "type": "pose", "license": "CC0", "nid": 11, "files": {}},
        "12": {"title": "Bob hair", "type": "clothes", "category": "Hair", "license": "CC-BY",
               "username": "b", "nid": "12", "files": {
               "mhclo": "http://files.makehumancommunity.org/x/b.mhclo",
               "obj": "http://evil.example/b.obj",
               "mhmat": "http://files.makehumancommunity.org/x/b.mhmat"}}
    }"#;

    #[test]
    fn index_keeps_usable_meshes_on_the_file_host() {
        let e = parse_index(INDEX.as_bytes()).unwrap();
        // The pose is not offered; the hair's obj is off-host so it is unusable.
        assert_eq!(e.len(), 1);
        assert_eq!(e[0].id, 10);
        assert!(e[0].files["obj"].starts_with("https://"));
        assert!(!e[0].needs_credit());
        assert_eq!(folder(&e[0]), "clothes");
    }

    #[test]
    fn search_matches_all_words() {
        let e = parse_index(INDEX.as_bytes()).unwrap();
        let q = |s: &str| Query {
            query: s.into(),
            ..Default::default()
        };
        assert_eq!(search(&e, &q("nose jewelry")).len(), 1);
        assert_eq!(search(&e, &q("nose hat")).len(), 0);
    }

    #[test]
    fn fields_and_names() {
        assert_eq!(
            field("name x\nobj_file sub\\a.obj\n", "obj_file"),
            Some("sub\\a.obj")
        );
        assert_eq!(base_name("sub\\a.obj"), "a.obj");
        assert_eq!(slug("Bob Hair #2"), "bob_hair__2");
    }
}
