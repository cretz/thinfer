// Character viewer: thinfer-render (wasm + WebGPU) draws the GLB with skin
// subsurface scattering, refracting eyes and fiber hair; a still view keeps
// refining until it converges, a playing clip redraws every frame. Drag to
// orbit, wheel to zoom. The three.js viewer (viewer-three.js) shows the GLB
// instead when this browser cannot run WebGPU. Nothing leaves the page.

const PKG = "./vendor/thinfer-render/thinfer_render.js";

let wasm = null;

// Show `bytes` (a GLB) in `container`. Returns { dispose, trace, samples }
// like viewer-three.js; `clips`/`play` pick and pause the file's clips,
// `still` stays hidden here. `quality` (a
// select of "high" / "low" / "lowest", optional): thinfer-render's
// `Settings::tier` and the pixel density below; changing it rebuilds the view
// from the same bytes.
export async function show(container, bytes, clips, play, still, quality) {
  const basic = async () => {
    const three = await import("./viewer-three.js");
    return three.show(container, bytes, clips, play, still);
  };
  // The full renderer plays clips too; the basic viewer is for browsers
  // without WebGPU.
  if (!navigator.gpu) return basic();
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
  const tier = () => quality?.value ?? "high";
  // Pixels per CSS pixel: the screen's (to 2) at high, 1 at low, under 1 at
  // lowest (a phone's fill rate is what stalls it).
  const DENSITY = { high: Math.min(window.devicePixelRatio, 2), low: 1, lowest: 0.75 };
  const fit = () => {
    const r = container.getBoundingClientRect();
    const dpr = DENSITY[tier()] ?? 1;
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
    viewer.set_quality(tier());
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
  let ticked = 0;
  // A talking clip's voice, playing: it keeps the clip's time.
  let audio = null;
  const loop = (now) => {
    raf = 0;
    if (failed) return;
    let more = false;
    try {
      // Clip time runs on the wall clock (capped: a hidden tab resumes, not jumps).
      if (audio && !audio.paused) viewer.set_time(audio.currentTime);
      else viewer.advance(ticked ? Math.min((now - ticked) / 1000, 0.1) : 0);
      ticked = now;
      more = viewer.frame();
    } catch (e) {
      return fail(String(e?.message ?? e));
    }
    const err = viewer.error();
    if (err) return fail(err);
    if (more) raf = requestAnimationFrame(loop);
  };
  const wake = () => {
    if (!raf) {
      ticked = 0;
      raf = requestAnimationFrame(loop);
    }
  };
  wake();

  // Clips: the first plays on load; pick another or pause it.
  const names = viewer.clip_names();
  clips.replaceChildren(
    ...names.map((n, i) => {
      const o = document.createElement("option");
      o.value = String(i);
      o.textContent = n;
      return o;
    }),
  );
  clips.hidden = names.length === 0;
  play.hidden = names.length === 0;
  let playing = names.length > 0;
  play.textContent = "Pause";
  // Talking clips' voices (the speech they were made from), by clip name.
  const voices = clipVoices(bytes);
  const startVoice = () => {
    audio?.pause();
    audio = null;
    const url = voices.get(names[Number(clips.value || 0)]);
    if (!url) return;
    audio = new Audio(url);
    audio.loop = true;
    // Without leave to play sound the clip runs silent on the wall clock.
    if (playing) audio.play().catch(() => {});
  };
  startVoice();
  const onClip = () => {
    viewer.set_clip(Number(clips.value));
    startVoice();
    wake();
  };
  const onPlay = () => {
    playing = !playing;
    viewer.set_playing(playing);
    play.textContent = playing ? "Pause" : "Play";
    if (audio) {
      if (playing) audio.play().catch(() => {});
      else audio.pause();
    }
    wake();
  };
  clips.addEventListener("change", onClip);
  play.addEventListener("click", onPlay);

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
  const onQuality = () => {
    viewer.set_quality(tier());
    fit();
    viewer.resize(canvas.width, canvas.height);
    try {
      // Same character, new quality: the camera stays where it is.
      viewer.reload(bytes);
    } catch (e) {
      return fail(String(e?.message ?? e));
    }
    wake();
  };
  quality?.addEventListener("change", onQuality);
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
      audio?.pause();
      for (const url of voices.values()) URL.revokeObjectURL(url);
      quality?.removeEventListener("change", onQuality);
      clips.removeEventListener("change", onClip);
      play.removeEventListener("click", onPlay);
      ro.disconnect();
      viewer.free();
      container.replaceChildren();
    },
  };
}

// The voices of a character GLB's talking clips (its document in the
// asset extras keeps each clip's speech as base64), as object URLs by clip
// name.
export function clipVoices(bytes) {
  const out = new Map();
  try {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (view.getUint32(0, true) !== 0x46546c67) return out;
    const len = view.getUint32(12, true);
    const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + len)));
    for (const c of json.asset?.extras?.thinferCharacter?.clips ?? []) {
      if (!c.voice) continue;
      const bin = Uint8Array.from(atob(c.voice), (ch) => ch.charCodeAt(0));
      out.set(c.name, URL.createObjectURL(new Blob([bin])));
    }
  } catch (e) {
    console.warn("clip voices unreadable:", e);
  }
  return out;
}
