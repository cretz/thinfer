//! Static web UI. By default the assets are compiled into the binary
//! (self-contained deploy); set `web_dir` in the config to serve them from a
//! directory instead (edit-reload dev loop, no rebuild). These routes are mounted
//! outside the auth layer so the page can always load and prompt for a token.

use std::path::Path;

use axum::Router;
use axum::http::{StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::get;
use tower_http::services::ServeDir;

const INDEX_HTML: &str = include_str!("../web/index.html");
const STYLE_CSS: &str = include_str!("../web/style.css");
const APP_JS: &str = include_str!("../web/app.js");
const VIEWER_JS: &str = include_str!("../web/viewer.js");
const VIEWER_THREE_JS: &str = include_str!("../web/viewer-three.js");
/// The character renderer's browser package (`thinfer-render/scripts/build-web.sh`).
const RENDER_JS: &str = include_str!("../web/vendor/thinfer-render/thinfer_render.js");
const RENDER_WASM: &[u8] = include_bytes!("../web/vendor/thinfer-render/thinfer_render_bg.wasm");

/// Vendored three.js and the path tracer with its BVH (see
/// `web/vendor/README.md`): versioned paths, so they are served immutable.
const THREE: [(&str, &str); 8] = [
    (
        "/vendor/three-r170/three.module.min.js",
        include_str!("../web/vendor/three-r170/three.module.min.js"),
    ),
    (
        "/vendor/three-r170/GLTFLoader.js",
        include_str!("../web/vendor/three-r170/GLTFLoader.js"),
    ),
    (
        "/vendor/three-r170/OrbitControls.js",
        include_str!("../web/vendor/three-r170/OrbitControls.js"),
    ),
    (
        "/vendor/three-r170/RoomEnvironment.js",
        include_str!("../web/vendor/three-r170/RoomEnvironment.js"),
    ),
    (
        "/vendor/three-r170/BufferGeometryUtils.js",
        include_str!("../web/vendor/three-r170/BufferGeometryUtils.js"),
    ),
    (
        "/vendor/three-r170/Pass.js",
        include_str!("../web/vendor/three-r170/Pass.js"),
    ),
    (
        "/vendor/three-mesh-bvh-0.8.3/three-mesh-bvh.module.js",
        include_str!("../web/vendor/three-mesh-bvh-0.8.3/three-mesh-bvh.module.js"),
    ),
    (
        "/vendor/three-gpu-pathtracer-0.0.23/three-gpu-pathtracer.module.js",
        include_str!("../web/vendor/three-gpu-pathtracer-0.0.23/three-gpu-pathtracer.module.js"),
    ),
];

/// The UI router. With `web_dir`, files are served live from disk; otherwise the
/// compiled-in assets are served.
pub fn router(web_dir: Option<&Path>) -> Router {
    // No icon: answer the browser's automatic request instead of a 404.
    let icon = get(|| async { StatusCode::NO_CONTENT });
    let ui = match web_dir {
        // From disk (development): never cached, so an edited page or a
        // rebuilt viewer shows on the next load (a cached old copy hid
        // fixes).
        Some(dir) => Router::new().fallback_service(ServeDir::new(dir)).layer(
            axum::middleware::map_response(|mut r: axum::response::Response| async move {
                r.headers_mut().insert(
                    header::CACHE_CONTROL,
                    header::HeaderValue::from_static("no-store"),
                );
                r
            }),
        ),
        None => Router::new()
            .route("/", get(|| asset("text/html; charset=utf-8", INDEX_HTML)))
            .route(
                "/index.html",
                get(|| asset("text/html; charset=utf-8", INDEX_HTML)),
            )
            .route("/style.css", get(|| asset("text/css", STYLE_CSS)))
            .route("/app.js", get(|| asset("text/javascript", APP_JS)))
            .route("/viewer.js", get(|| asset("text/javascript", VIEWER_JS)))
            .route(
                "/viewer-three.js",
                get(|| asset("text/javascript", VIEWER_THREE_JS)),
            )
            .route(
                "/vendor/thinfer-render/thinfer_render.js",
                get(|| asset("text/javascript", RENDER_JS)),
            )
            .route(
                "/vendor/thinfer-render/thinfer_render_bg.wasm",
                get(|| async {
                    (
                        [
                            (header::CONTENT_TYPE, "application/wasm"),
                            (header::CACHE_CONTROL, "no-store"),
                        ],
                        RENDER_WASM,
                    )
                }),
            ),
    };
    let ui = match web_dir {
        Some(_) => ui,
        None => THREE.iter().fold(ui, |ui, &(path, body)| {
            ui.route(path, get(move || vendored(body)))
        }),
    };
    ui.route("/favicon.ico", icon)
}

/// Content-Security-Policy for every response. The UI is same-origin module
/// scripts and a stylesheet with no inline code (`'wasm-unsafe-eval'` lets
/// the character renderer's WebAssembly compile; it permits no script eval); results and input
/// thumbnails display from `blob:` URLs the page decrypts into; every request
/// (API, `EventSource`) is same-origin, plus `fetch` of those `blob:` URLs
/// (the GLB loader reads a character's embedded textures that way). Nothing else may load, connect, frame
/// the page or be framed: injected markup cannot run script or ship plaintext
/// (prompts, decrypted results) anywhere.
const CSP: &str = "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; \
    img-src 'self' blob:; media-src 'self' blob:; connect-src 'self' blob:; \
    form-action 'self'; base-uri 'none'; frame-ancestors 'none'";

/// Security headers on every response (UI and API), applied as the outermost
/// layer: the CSP above, no MIME sniffing, no referrer to other origins, an
/// isolated browsing context group, and no device / sensor permissions.
pub async fn security_headers(mut res: axum::response::Response) -> axum::response::Response {
    use axum::http::HeaderValue;
    let h = res.headers_mut();
    for (name, value) in [
        (header::CONTENT_SECURITY_POLICY, CSP),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
        (
            header::HeaderName::from_static("cross-origin-opener-policy"),
            "same-origin",
        ),
        (
            header::HeaderName::from_static("permissions-policy"),
            "camera=(), microphone=(), geolocation=(), usb=(), payment=()",
        ),
    ] {
        h.insert(name, HeaderValue::from_static(value));
    }
    res
}

async fn asset(content_type: &'static str, body: &'static str) -> impl IntoResponse {
    // no-store so a redeploy's HTML/JS/CSS is never served stale from cache
    // (otherwise an old app.js lingers and mis-reads new event fields).
    (
        [
            (header::CONTENT_TYPE, content_type),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
}

/// A vendored library file: its path carries the version, so cache it for good.
async fn vendored(body: &'static str) -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "text/javascript"),
            (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
        ],
        body,
    )
}
