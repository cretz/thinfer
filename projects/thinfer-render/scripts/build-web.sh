#!/bin/bash
# Build the browser package (wasm + JS glue) into thinfer-serve's vendored web
# assets, where the UI's character viewer loads it. Run from anywhere.
set -euo pipefail
P=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$P/thinfer-serve/web/vendor/thinfer-render
cd "$P"
cargo build --profile wasm-release --target wasm32-unknown-unknown -p thinfer-render -j 2
# The CLI must match the lockfile's wasm-bindgen exactly (WASM_BINDGEN overrides).
"${WASM_BINDGEN:-wasm-bindgen}" --target web --no-typescript --out-dir "$OUT" target/wasm32-unknown-unknown/wasm-release/thinfer_render.wasm
ls -la "$OUT"
