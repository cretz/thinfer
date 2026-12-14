# Vendored web libraries

Served by thinfer-serve from the binary (`include_str!`), same-origin, because the
page's CSP is `script-src 'self'` (no CDNs, no inline import maps).

## `three-r170/` — three.js r170 (MIT, `three-r170/LICENSE`)

The character viewer (GLB with skinning, morph targets, animation clips). From the
npm tarball `three-0.170.0.tgz`, sha512 checked against the registry's `dist.integrity`
(`FQK+LEpYc0fBD+J8g6oSEyyNzjp+Q7Ks1C568WWaoMRLW+TkNNWmenWeGgJjV105Gd+p/2ql1ZcjYvNiPZBhuQ==`).

Files, verbatim except the import lines:
- `build/three.module.min.js` -> `three.module.min.js` (unchanged)
- `examples/jsm/loaders/GLTFLoader.js`, `examples/jsm/controls/OrbitControls.js`,
  `examples/jsm/environments/RoomEnvironment.js`, `examples/jsm/utils/BufferGeometryUtils.js`,
  `examples/jsm/postprocessing/Pass.js` (for the path tracer) -> flat in `three-r170/`

Every edit is an import specifier (`'three'` -> `'./three.module.min.js'`, the
BufferGeometryUtils path flattened), marked `// THINFER-PATCH(import path)`.

The version is in the path so the files are served `immutable`. On upgrade: copy the
same files into a new `three-rNNN/`, `grep -rn THINFER-PATCH`, re-apply, update the
version + integrity here, the routes in `thinfer-serve/src/web.rs` and the import in
`viewer.js`, then delete the old directory.

## `three-gpu-pathtracer-0.0.23/` + `three-mesh-bvh-0.8.3/` (MIT, `LICENSE` in each)

The viewer's Render button (a path-traced still), loaded by dynamic import on first use.
0.0.23 is the last release whose peer range takes three r170 (later ones want r180+).
From the npm tarballs, sha512 checked against the registry's `dist.integrity`:
- `three-gpu-pathtracer-0.0.23.tgz`
  (`CjMX5YU3ajDklOv3hW1EQ4CCkPLiLR+jB31w6G5WLf6Nasemib62tmCj45vBK5ItKAD0aHG1NWc479gXzk6fOQ==`):
  `build/index.module.js` -> `three-gpu-pathtracer.module.js`
- `three-mesh-bvh-0.8.3.tgz`
  (`4G5lBaF+g2auKX3P0yqx+MJC6oVt6sB5k+CchS6Ob0qvH0YIhuUk1eYr7ktsIpY+albCqE80/FVQGV190PmiAg==`):
  `build/index.module.js` -> `three-mesh-bvh.module.js`

Edits, each marked `// THINFER-PATCH(...)`: the import specifiers (`'three'`,
`'three-mesh-bvh'`, `'three/examples/jsm/postprocessing/Pass.js'` -> the vendored
paths), and `blending: NoBlending` on the path tracer's texture `CopyMaterial` (the
default blend multiplied every copied texture by its alpha, so cutout cards such as
hair came out with near-black edges). Upgrade together with three.js.

## `thinfer-render/`: this repository's character renderer (browser build)

Not third-party: the wasm + JS glue of `projects/thinfer-render`, built by
`thinfer-render/scripts/build-web.sh` (wasm-bindgen CLI matching the lockfile's
version). Committed because thinfer-serve embeds it (`include_bytes!`); rebuild it
whenever the renderer changes.
