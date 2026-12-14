// Character viewer: thinfer-render (wasm + WebGPU) draws the GLB with skin
// subsurface scattering, refracting eyes and fiber hair; a still view keeps
// refining until it converges. Drag to orbit, wheel to zoom. The three.js
// viewer (viewer-three.js) shows the GLB instead when it carries animation
// clips (until thinfer-render plays them) or when this browser cannot run
// WebGPU. Nothing leaves the page.

const PKG = "./vendor/thinfer-render/thinfer_render.js";

// True when the GLB's JSON chunk lists animations.
function hasClips(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.byteLength < 20 || dv.getUint32(0, true) !== 0x46546c67) return false;
  const len = dv.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + len)));
  return Array.isArray(json.animations) && json.animations.length > 0;
}

let wasm = null;

// Show `bytes` (a GLB) in `container`. Returns { dispose, trace, samples }
// like viewer-three.js; `clips`/`play`/`still` stay hidden here. `low` (a
// checkbox, optional): low quality (thinfer-render's `Settings::low`, pixel
// density 1); toggling it rebuilds the view from the same bytes.
export async function show(container, bytes, clips, play, still, low) {
  const basic = async () => {
    const three = await import("./viewer-three.js");
    return three.show(container, bytes, clips, play, still);
  };
  if (hasClips(bytes) || !navigator.gpu) return basic();
  clips.hidden = true;
  play.hidden = true;
  if (still) still.hidden = true;
  try {
    // A fresh copy per page load (the renderer changes often; no stale
    // cached JS or wasm from an earlier build).
    const v = `?v=${Date.now()}`;
    wasm ??= await import(PKG + v).then(async (m) => {
      await m.default({ module_or_path: new URL(PKG.replace(/\.js$/, "_bg.wasm") + v, location.href) });
      return m;
    });
  } catch (e) {
    console.warn("thinfer-render unavailable, basic viewer:", e);
    return basic();
  }

  const canvas = document.createElement("canvas");
  canvas.style.width = "100%";
  canvas.style.height = "100%";
  canvas.style.touchAction = "none";
  container.replaceChildren(canvas);
  const isLow = () => !!low?.checked;
  const fit = () => {
    const r = container.getBoundingClientRect();
    const dpr = isLow() ? 1 : Math.min(window.devicePixelRatio, 2);
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
  };
  fit();
  let viewer;
  try {
    viewer = await wasm.Viewer.create(canvas);
  } catch (e) {
    // No adapter / device (WebGPU present but unusable): the basic viewer.
    console.warn("WebGPU device unavailable, basic viewer:", e);
    container.replaceChildren();
    return basic();
  }
  try {
    viewer.set_low_quality(isLow());
    viewer.load(bytes);
  } catch (e) {
    console.warn("thinfer-render could not load the character, basic viewer:", e);
    viewer.free();
    container.replaceChildren();
    return basic();
  }

  // Render on demand: input wakes the loop; a converged still stops it.
  let raf = 0;
  let failed = false;
  // A GPU error (a shader the browser rejects, a lost device) stops the loop
  // and says so on the page instead of leaving a black canvas.
  const fail = (msg) => {
    failed = true;
    console.error("thinfer-render:", msg);
    const note = document.createElement("pre");
    note.className = "viewer-error";
    note.textContent = `The renderer hit a GPU error:
${msg}`;
    container.append(note);
  };
  const loop = () => {
    raf = 0;
    if (failed) return;
    let more = false;
    try {
      more = viewer.frame();
    } catch (e) {
      return fail(String(e?.message ?? e));
    }
    const err = viewer.error();
    if (err) return fail(err);
    if (more) raf = requestAnimationFrame(loop);
  };
  const wake = () => {
    if (!raf) raf = requestAnimationFrame(loop);
  };
  wake();

  const ro = new ResizeObserver(() => {
    fit();
    viewer.resize(canvas.width, canvas.height);
    wake();
  });
  ro.observe(container);

  // Pointers: one drags to orbit (right / shift drag pans), two pinch to
  // zoom and drag together to pan; double tap / click resets the view.
  const pointers = new Map();
  let pan = false;
  const pair = () => {
    const [a, b] = [...pointers.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, d: Math.hypot(a.x - b.x, a.y - b.y) };
  };
  let last = null;
  const down = (e) => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    pan = e.button === 2 || e.shiftKey;
    last = pointers.size === 2 ? pair() : null;
  };
  const move = (e) => {
    const p = pointers.get(e.pointerId);
    if (!p) return;
    const h = Math.max(canvas.clientHeight, 1);
    if (pointers.size === 1) {
      const dx = e.clientX - p.x;
      const dy = e.clientY - p.y;
      if (pan) viewer.pan(dx / h, -dy / h);
      else viewer.orbit((-dx * 3) / h, (dy * 3) / h);
      p.x = e.clientX;
      p.y = e.clientY;
    } else if (pointers.size === 2) {
      p.x = e.clientX;
      p.y = e.clientY;
      const now = pair();
      if (last) {
        if (now.d > 1 && last.d > 1) viewer.zoom(last.d / now.d);
        viewer.pan((now.x - last.x) / h, -(now.y - last.y) / h);
      }
      last = now;
    }
    wake();
  };
  const up = (e) => {
    pointers.delete(e.pointerId);
    last = pointers.size === 2 ? pair() : null;
  };
  const wheel = (e) => {
    e.preventDefault();
    viewer.zoom(Math.exp(e.deltaY * 0.001));
    wake();
  };
  const reset = () => {
    viewer.reset();
    wake();
  };
  const menu = (e) => e.preventDefault();
  const onLow = () => {
    viewer.set_low_quality(isLow());
    fit();
    viewer.resize(canvas.width, canvas.height);
    try {
      viewer.load(bytes);
    } catch (e) {
      return fail(String(e?.message ?? e));
    }
    wake();
  };
  low?.addEventListener("change", onLow);
  canvas.addEventListener("pointerdown", down);
  canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("wheel", wheel, { passive: false });
  canvas.addEventListener("dblclick", reset);
  canvas.addEventListener("contextmenu", menu);

  return {
    trace() {},
    samples: () => 0,
    dispose() {
      if (raf) cancelAnimationFrame(raf);
      low?.removeEventListener("change", onLow);
      ro.disconnect();
      viewer.free();
      container.replaceChildren();
    },
  };
}
