//! HTTP surface for the encrypted adapter (LoRA) vault. Thin wrappers over
//! `thinfer_app::vault`: the crypto/storage lives there so the CLI drives the
//! same vault without a server. Every op carries the password in its body (over
//! TLS); the server holds no key and caches nothing decrypted. Blocking crypto/
//! IO runs on `spawn_blocking` so a large add can't stall the async runtime.
//!
//! Adapters are scoped by `model`: `list`/`add`/`remove` only ever see one
//! model's adapters. The password is never logged (these request types do not
//! derive `Debug`).

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::Json;
use serde::{Deserialize, Serialize};
use thinfer_app::vault::{VaultEntryInfo, VaultError};
use utoipa::ToSchema;

use crate::api::{ApiError, AppState};

/// `POST /vault/adapters/add` body. `token` (Civitai) and `password` are
/// transient secrets -- never stored, never logged (no `Debug`).
#[derive(Deserialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AddAdapterRequest {
    /// Model id (kebab wire string) these adapters apply to. Image or video;
    /// validated against [`thinfer_app::model::vault_kind`].
    pub model: String,
    /// Direct download URL (a Civitai model file link, or any safetensors URL).
    #[serde(default)]
    pub url: String,
    /// For `mh-asset` instead of `url`: a MakeHuman library asset by id
    /// (`GET /character/library`). Its license and author are stored with it.
    #[serde(default)]
    pub library: Option<u64>,
    /// Optional download token (Civitai). Appended as a `token` query param.
    #[serde(default)]
    pub token: Option<String>,
    /// Display name override; defaults to the downloaded filename.
    #[serde(default)]
    pub name: Option<String>,
    /// Suggested blend weight, stored (encrypted) as a hint for the UI.
    #[serde(default)]
    pub weight: Option<f32>,
    pub password: String,
}

/// `POST /vault/adapters/list` body.
#[derive(Deserialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct ListAdaptersRequest {
    /// Model id (kebab wire string) these adapters apply to. Image or video;
    /// validated against [`thinfer_app::model::vault_kind`].
    pub model: String,
    pub password: String,
}

/// `POST /vault/adapters/remove` body.
#[derive(Deserialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct RemoveAdapterRequest {
    /// Model id (kebab wire string) these adapters apply to. Image or video;
    /// validated against [`thinfer_app::model::vault_kind`].
    pub model: String,
    pub id: String,
    pub password: String,
}

/// The `list`/`add` response: this model's adapters (decrypted names/sizes).
#[derive(Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct AdaptersResponse {
    pub adapters: Vec<VaultEntryInfo>,
}

fn map_err(e: VaultError) -> ApiError {
    let status = match e {
        VaultError::Auth => StatusCode::UNAUTHORIZED,
        VaultError::NotFound => StatusCode::NOT_FOUND,
        VaultError::Format(_) => StatusCode::BAD_REQUEST,
        VaultError::Download(_) => StatusCode::BAD_GATEWAY,
        VaultError::Io(_) | VaultError::Serde(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    ApiError::new(status, e.to_string())
}

/// List a model's adapters. Wrong password => 401 (opaque). Uninitialized vault
/// => empty list.
#[utoipa::path(
    post, path = "/vault/adapters/list",
    request_body = ListAdaptersRequest,
    responses(
        (status = 200, body = AdaptersResponse),
        (status = 401, description = "Invalid password"),
    )
)]
pub async fn list_adapters(
    State(state): State<AppState>,
    Json(req): Json<ListAdaptersRequest>,
) -> Result<Json<AdaptersResponse>, ApiError> {
    let vault = state.vault.clone();
    let model = req.model.to_string();
    let adapters = tokio::task::spawn_blocking(move || vault.list(&req.password, &model))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(map_err)?;
    Ok(Json(AdaptersResponse { adapters }))
}

/// Download an entry from a URL, validate it by content for `model`'s vault
/// (a safetensors adapter, or a MakeHuman asset zip for `mh-asset`), encrypt
/// it into the vault under `model`, and return the new entry.
#[utoipa::path(
    post, path = "/vault/adapters/add",
    request_body = AddAdapterRequest,
    responses(
        (status = 200, body = VaultEntryInfo),
        (status = 400, description = "Not a valid entry for this model"),
        (status = 401, description = "Invalid password"),
        (status = 502, description = "Download failed"),
    )
)]
pub async fn add_adapter(
    State(state): State<AppState>,
    Json(req): Json<AddAdapterRequest>,
) -> Result<Json<VaultEntryInfo>, ApiError> {
    if thinfer_app::model::vault_kind(&req.model).is_none() {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            format!("{} keeps no vault entries", req.model),
        ));
    }
    // Download (async), then validate + encrypt (blocking) off the runtime.
    let bad = |e: String| ApiError::new(StatusCode::BAD_GATEWAY, e);
    let (filename, bytes, provenance) = match req.library {
        Some(id) => thinfer_app::character::library::fetch(id)
            .await
            .map_err(bad)?,
        None => {
            let (f, b) = thinfer_app::vault::download(&req.url, req.token.as_deref())
                .await
                .map_err(map_err)?;
            (f, b, Vec::new())
        }
    };
    let (_, mut extra) = thinfer_app::vault::check_entry(&req.model, &bytes).map_err(map_err)?;
    extra.extend(provenance);

    let vault = state.vault.clone();
    let model = req.model.to_string();
    let name = req.name.unwrap_or(filename);
    let password = req.password;
    if let Some(w) = req.weight {
        extra.insert("weight".to_string(), w.to_string());
    }
    let info =
        tokio::task::spawn_blocking(move || vault.add(&password, &model, &name, &bytes, extra))
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
            .map_err(map_err)?;
    Ok(Json(info))
}

/// Remove one adapter (deletes its blob + index entry). Needs the password.
#[utoipa::path(
    post, path = "/vault/adapters/remove",
    request_body = RemoveAdapterRequest,
    responses(
        (status = 200, description = "Removed"),
        (status = 401, description = "Invalid password"),
        (status = 404, description = "No such adapter"),
    )
)]
pub async fn remove_adapter(
    State(state): State<AppState>,
    Json(req): Json<RemoveAdapterRequest>,
) -> Result<StatusCode, ApiError> {
    let vault = state.vault.clone();
    let model = req.model.to_string();
    tokio::task::spawn_blocking(move || vault.remove(&req.password, &model, &req.id))
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(map_err)?;
    Ok(StatusCode::OK)
}

/// `GET /character/library`: MakeHuman's asset library (clothes, hair,
/// skins) for `mh-asset` vault entries. Public data, fetched per request (the
/// server keeps no copy); clients filter it themselves.
#[utoipa::path(
    get, path = "/character/library",
    responses((status = 200, description = "Library entries", body = [LibraryEntry]))
)]
pub async fn library() -> Result<Json<Vec<thinfer_app::character::library::Entry>>, ApiError> {
    thinfer_app::character::library::index()
        .await
        .map(Json)
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, e))
}

/// One `GET /character/library` entry (schema only).
#[derive(Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct LibraryEntry {
    pub id: u64,
    pub title: String,
    pub kind: String,
    pub category: String,
    pub license: String,
    pub author: String,
    pub description: String,
    pub changed: String,
    pub compatibility: Option<String>,
    pub thumb: Option<String>,
    pub preview: Option<String>,
    pub parts: Vec<String>,
}

/// `GET /character/shapes`: every local shape of the body (a body control,
/// -1..1, by `name`), by region with a title and its ends' words, for
/// pickers.
#[utoipa::path(
    get, path = "/character/shapes",
    responses(
        (status = 200, description = "The body's local shapes", body = [ShapeEntry]),
        (status = 503, description = "The body model is not downloaded yet"),
    ),
)]
pub async fn shapes() -> Result<Json<Vec<thinfer_app::character::shapes::Shape>>, ApiError> {
    thinfer_app::character::shapes::catalog()
        .map(Json)
        .map_err(|e| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, e))
}

/// One `GET /character/shapes` entry (schema only).
#[derive(Serialize, ToSchema)]
#[serde(rename_all = "camelCase")]
pub struct ShapeEntry {
    pub name: String,
    pub region: String,
    pub title: String,
    pub less: String,
    pub more: String,
}

#[derive(Deserialize)]
pub struct ThumbQuery {
    pub url: String,
}

/// `GET /character/library/thumb?url=`: a library thumbnail, proxied so the
/// page (whose CSP allows no remote images) can show it. Only the library's
/// file host.
pub async fn library_thumb(
    axum::extract::Query(q): axum::extract::Query<ThumbQuery>,
) -> Result<axum::response::Response, ApiError> {
    use axum::response::IntoResponse;
    let bytes = thinfer_app::character::library::thumbnail(&q.url)
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e))?;
    Ok((
        [
            (axum::http::header::CONTENT_TYPE, "image/png"),
            (axum::http::header::CACHE_CONTROL, "private, max-age=86400"),
        ],
        bytes,
    )
        .into_response())
}
