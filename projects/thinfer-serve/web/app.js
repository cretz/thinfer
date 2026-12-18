// Server-backed thinfer UI. Generation runs on the thinfer-serve box this page
// is served from: POST a job, tail its SSE event stream, then download the
// finished artifact. All three calls go through fetch (not EventSource) so the
// optional bearer token rides an Authorization header the whole way.
//
// Privacy: every job gets a fresh AES-256-GCM key generated here. The job spec
// (prompts, images) and any uploaded video are sealed with it BEFORE they leave
// the browser. The key goes with the submit and the server holds it in RAM
// only, so the job runs while this page sleeps or is closed; the server
// decrypts right before the model uses the data, seals the result with the
// same key, and forgets the key when the job ends. The result is fetched as ciphertext (with
// a SHA-256-of-key proof), opened here, and shown from an in-memory blob; the
// raw key is wiped after the job. WebCrypto needs a secure context (https or
// localhost); without one, generation is refused rather than sent in the clear.

const $ = (id) => document.getElementById(id);
const setStatus = (text) => {
  $("status").textContent = text;
};
// Hide a control together with its label: the `.field` block that holds both.
const setLabeledHidden = (id, hidden) => {
  const el = $(id);
  const field = el?.closest(".field") ?? el;
  if (field) field.hidden = hidden;
};
// Set while any job runs (Generate, a description interpretation, face
// views); log lines are then prefixed with elapsed-from-start, mirroring the
// CLI's stamped stderr sink (`[  12.3s] ...`, width-6 like the CLI's
// `{:6.1}`). Jobs that overlap share one clock, started by the first; it stops
// when the last ends. Generate restarts it at its own submit.
let genStart = null;
let clockJobs = 0;
const stamp = () => (genStart === null ? "" : `[${((performance.now() - genStart) / 1000).toFixed(1).padStart(6)}s] `);
const clockOn = (restart = false) => {
  clockJobs += 1;
  if (restart || genStart === null) genStart = performance.now();
};
const clockOff = () => {
  clockJobs = Math.max(clockJobs - 1, 0);
  if (!clockJobs) genStart = null;
};
const log = (line) => {
  const el = $("log");
  el.value += `${stamp()}${line}\n`;
  el.scrollTop = el.scrollHeight;
};
// A job's log line, named by what it is when several run at once (a
// description read alongside face views interleaved unlabeled).
const jobLog = (tag, line) => log(tag ? `[${tag}] ${line}` : line);

const MODELS = {
  image: ["zimage-turbo-q4", "zimage-turbo-q8", "zimage-turbo-bf16", "ideogram4-q8", "qwen-image-rapid", "qwen-image-edit-rapid", "krea-2-turbo", "qwen-image-2.1-turbo"],
  // ltx-2.3-distilled-q4 is the fast tier: a pre-distilled Q4_K_M DiT skips the
  // ~60s distill fold the dev ids pay and streams 14GB instead of 23GB per step.
  // ltx-2.3-dev-q4 (Q4 dev + fold) stays CLI-only: it pays Q4 quality AND the
  // fold. Which checkpoints back these ids is the user's weight-sources choice.
  video: ["fastwan-ti2v-5b", "fastwan2.1-t2v-1.3b", "wan2.1-t2v-1.3b", "mobilewan", "wan2.2-t2v-a14b", "anyflow-t2v-14b", "hunyuan-video-1.5-t2v", "hunyuan-video-1.5-ti2v", "ltx-2.3-distilled", "ltx-2.3-distilled-q4", "ltx-2.3-dev", "ltx2-rapid", "minimax-h3", "minimax-h3-turbo", "minimax-h3-turbo-ref", "fasth3-trim", "fasth3-v2", "fasth3-omni", "hyperflow-flash", "hyperflow-flash-ref"],
  // Face swap (its own JobSpec, FaceSwapSpec): HyperSwap / AlphaFace ONNX paste
  // the source face into every frame (no size / steps); DreamID-V is a diffusion swap.
  "face-swap": ["hyperswap-1a", "hyperswap-1b", "hyperswap-1c", "alphaface", "dreamid-v"],
  // Text (TextSpec): chat with an LLM; the reply streams in sealed pieces.
  text: ["gemma-4-26b-a4b", "qwen3.6-35b-a3b"],
  // Audio (AudioSpec): speech in a described voice (design) or a clip's voice
  // (clone), and sound effects from a description.
  audio: ["qwen3-tts-design", "qwen3-tts", "moss-sfx"],
  // Character (CharacterSpec): one part per job, each on top of a character
  // GLB: a body (words + photos), clothing, or a motion clip.
  character: ["anny", "anny-outfit", "kimodo-q4", "kimodo-q8", "mh-asset"],
  // Music (MusicSpec): a song from a description (the prompt) and lyrics.
  music: ["minimax-music3", "acestep-1.5-turbo", "acestep-1.5-xl-turbo"],
};
// Shown names where a license asks for the model's name.
const MODEL_LABEL = { "minimax-music3": "MiniMax-Music3", "acestep-1.5-turbo": "ACE-Step 1.5 turbo",
  "acestep-1.5-xl-turbo": "ACE-Step 1.5 XL turbo (larger, slower)",
};
// Music models that take a reference recording (and no guidance).
const isAceStep = (model) => model === "acestep-1.5-turbo" || model === "acestep-1.5-xl-turbo";

// Character models -> the part they make, and how the prompt reads for it.
const CHARACTER_PART = {
  anny: "body",
  "anny-outfit": "outfit",
  "kimodo-q4": "motion",
  "kimodo-q8": "motion",
  "mh-asset": "asset",
};
// Each part is its own design area (a tab): its own description box, and
// the model it runs (motion: the area's own model picker).
const charModel = (part) => ({ body: "anny", outfit: "anny-outfit", asset: "mh-asset" })[part] ?? $("char-motion-model").value;
// The description of `part`, from its own box (none for assets).
const charText = (part) => $(`char-desc-${part}`)?.value.trim() ?? "";
// What the job does to the character it starts from, per part.
const CHARACTER_ROLE = {
  body: ["reshape it", "Character to reshape (.glb)"],
  outfit: ["dress it", "Character to dress (.glb)"],
  motion: ["animate it", "Character to animate (.glb)"],
  asset: ["add the assets to it", "Character to add assets to (.glb)"],
};
// Character vault entries (MakeHuman asset zips) live under this model id,
// whatever part a job makes: a character wearing them needs the password.
const ASSET_VAULT = "mh-asset";

// Audio models: speech that takes a written voice (`instruct`) vs a voice
// clip, sound models (a description -> a clip of `seconds`), and the
// `language` values speech accepts (`auto` = detect from the text).
const VOICE_CLONE_MODELS = new Set(["qwen3-tts"]);
const SOUND_MODELS = new Set(["moss-sfx"]);
const isSound = (kind, model) => kind === "audio" && SOUND_MODELS.has(model);
const TTS_LANGUAGES = [
  "auto",
  "english",
  "chinese",
  "japanese",
  "korean",
  "german",
  "french",
  "russian",
  "portuguese",
  "spanish",
  "italian",
];
$("language").replaceChildren(
  ...TTS_LANGUAGES.map((l) => {
    const o = document.createElement("option");
    o.value = l;
    o.textContent = l;
    return o;
  }),
);

// The text kind's reply constraint (wire `TextFormat`), or undefined for free text.
function textFormat() {
  const type = $("text-format").value;
  const body = $("text-format-body").value;
  if (!type || type === "decision") return undefined;
  if (type === "lark") return { type, grammar: body };
  try {
    return { type, schema: JSON.parse(body) };
  } catch (e) {
    throw new Error(`Reply format: the JSON Schema does not parse (${e.message})`);
  }
}
// A decision's options (one per line), or undefined for a reply.
function textDecision() {
  if ($("text-format").value !== "decision") return undefined;
  const options = $("text-format-body")
    .value.split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  if (options.length < 2 || options.length > 26) throw new Error("Decision: give 2 to 26 options, one per line");
  return options;
}
// A decision reply (`{choice, probs, mass}`) as a readable line.
function decisionText(json, options) {
  try {
    const d = JSON.parse(json);
    const pct = (p) => `${Math.round(p * 100)}%`;
    const odds = options.map((o, i) => `${String.fromCharCode(65 + i)}. ${o} ${pct(d.probs[i])}`).join("\n");
    return `${options[d.choice]}\n\n${odds}\n(label mass ${pct(d.mass)}${d.mass < 0.5 ? ", unreliable" : ""})`;
  } catch {
    return json;
  }
}
$("text-format").addEventListener("change", () => {
  const type = $("text-format").value;
  $("text-format-field").hidden = !type;
  $("text-format-label").textContent =
    type === "decision" ? "Options, one per line (the model picks one)" : "Schema / grammar (applies after any thinking)";
});

// The chat transcript of the text kind: `{ role, content }` turns, oldest first.
// The server keeps no conversation, so every turn sends the whole history.
const chat = [];
function renderChat() {
  $("chat-out").replaceChildren(
    ...chat.map((m) => {
      const d = document.createElement("div");
      d.className = `msg ${m.role}`;
      d.textContent = m.content;
      return d;
    }),
  );
}
$("new-chat").addEventListener("click", () => {
  chat.length = 0;
  renderChat();
  dropSession();
});

// Opt-in server-held chat state (`/sessions`): `{ id, model, key, proof, node }`.
// The key lives only in this page; the server's copy of the state is sealed
// under it. `node` is the reply to continue from (null = send the whole
// history as a new root, e.g. after the server could not keep a node).
let session = null;
function dropSession() {
  const s = session;
  session = null;
  if (!s) return;
  fetch(`sessions/${s.id}`, {
    method: "DELETE",
    headers: authHeaders({ "x-session-key-sha256": s.proof }),
  }).catch(() => {});
  s.key.raw.fill(0);
}
$("session-keep").addEventListener("change", () => {
  if (!$("session-keep").checked) dropSession();
});
// The session for this turn (created on first use; one model per session).
async function ensureSession(model) {
  if (session && session.model !== model) dropSession();
  if (session) return session;
  const key = await newJobKey();
  const proof = await keyProof(key);
  const resp = await fetch("sessions", {
    method: "POST",
    headers: authHeaders({ "content-type": "application/json" }),
    body: JSON.stringify({ model, keyProof: proof }),
  });
  if (!resp.ok) throw new Error(`session: ${await errorText(resp)}`);
  session = { id: (await resp.json()).id, model, key, proof, node: null };
  return session;
}
// LTX-2.3 is a joint audio-video model with its own grid (/64 dims, 8k+1 frames).
// Its video VAE decode tiles to the VRAM budget, so larger dims are allowed (more
// tiles = slower; the temporal dim is whole, so keep clips short). Dims default
// to upstream's distilled 768x512 (3:2 landscape, what the model was distilled
// for); 256x256 is the explicit "fastest" floor -- below that the model is out of
// distribution and output is incoherent. LTX also exposes an Audio toggle.
// ltx-2.3-dev (dev DiT + distill fold) is byte-identical architecture, same grid
// + audio path, so it shares the whole LTX UI surface.
// ltx2-rapid (LTX-2 19B merge) shares the LTX grid + audio/VAE surface but is
// single-stage (no upscaler) and video-only for now; it matches neither existing
// prefix, so list it explicitly.
const isLtxModel = (model) => model.startsWith("ltx-2.3-") || model === "ltx2-rapid";
// ltx2-rapid is single-stage + video-only, and (post conditioning + VAE fixes) is
// in-distribution at its own low res, so it takes its own preset list + toggle
// defaults instead of the 22B two-stage LTX ones.
const isLtxRapid = (model) => model === "ltx2-rapid";
// MiniMax-H3: a 33B single-stream joint-AV model on its own /32 grid with a
// fixed 24 fps and a 17n+5 frame grid. It shares the LTX audio surface (an Audio
// toggle) but none of the LTX encoder/upscale knobs. Its packed sequence puts
// text, audio and video in ONE self-attention stream, so resolution and clip
// length trade against each other against a hard row cap -- hence its own
// preset ladder rather than a generic one. FastH3-Trim (its 8-step DMD
// distillation) rides the same pipeline and surface with a fixed schedule, as
// does FastH3 V2 (the full 50-block distill).
// FastH3-Omni (the reference-image distill) rides it too, plus reference images.
const isFastH3Model = (model) => model === "fasth3-trim" || model === "fasth3-v2" || model === "fasth3-omni";
const isHyperflowModel = (model) => model === "hyperflow-flash" || model === "hyperflow-flash-ref";
// The GGUF-block MiniMax models (INT8 GEMMs by default, bf16 opt-out).
const isTurboModel = (model) => model === "minimax-h3-turbo" || model === "minimax-h3-turbo-ref";
const isMinimaxGgufModel = (model) => model === "minimax-h3" || isTurboModel(model) || isHyperflowModel(model);
const isMinimaxModel = (model) => isMinimaxGgufModel(model) || isFastH3Model(model);
// The Ref2VA checkpoints: reference images the prompt can name.
const takesRefs = (model) =>
  model === "fasth3-omni" || model === "hyperflow-flash-ref" || model === "minimax-h3-turbo-ref";
// The FL2VA line: an optional first frame, and chained clips past ~15s.
const isMinimaxFl2va = (model) =>
  model === "minimax-h3" ||
  model === "minimax-h3-turbo" ||
  model === "fasth3-trim" ||
  model === "fasth3-v2" ||
  model === "hyperflow-flash";
// Wan2.2-T2V-A14B (MoE 14B): a heavier Wan-family tier with its own surface. It
// runs a fixed 4-step LightX2V distill schedule (the steps/sampler knobs do not
// apply) and only the full Wan2.1 VAE (no tiny-VAE path), so the Steps + Quality
// rows are hidden for it. Defaults to 832x480 (the industry-norm 480p distill
// regime). Longer clips up to the model's ~5s (81f) envelope are allowed via the
// duration field, but on the 8GB card the 14B self-attention is O(rows^2), so
// longer = slower (the default 33f ~2.1s is the longest length validated e2e).
const isWan22Model = (model) => model === "wan2.2-t2v-a14b";
// AnyFlow-Wan2.1-T2V-14B: any-step flow-map distill on the Wan2.1-14B backbone.
// Same 14B/Wan2.1-VAE surface as Wan2.2-A14B (832x480 default, full VAE only,
// /16 grid) EXCEPT the step count is the model's headline feature: the user
// picks it (2 = the fast play, more steps = steady quality gains), so the Steps
// row stays visible with no upper cap.
const isAnyflowModel = (model) => model === "anyflow-t2v-14b";
// The Wan2.1-T2V-1.3B DMD 3-step family (Wan2.1 VAE, /16 grid, 16fps, 832x448):
// FastWan2.1 (its own distill) and wan2.1-t2v-1.3b (stock or finetuned DiT + the
// CausVid distill LoRA, same schedule). Both fold base-Wan2.1-1.3B vault LoRAs.
const isFastwan21Model = (model) => model === "fastwan2.1-t2v-1.3b" || model === "wan2.1-t2v-1.3b";
// HunyuanVideo 1.5 T2V: its own pipeline (Qwen2.5-VL encoder, dual-stream MMDiT,
// causal-conv VAE). Fixed lightx2v 4-step flow-match schedule (the steps/sampler
// knobs do not apply) and its own VAE (no tiny path), so those rows are hidden.
// /16 grid, industry-norm 832x480 / 81f @ 16fps default.
const isHunyuanModel = (model) => model.startsWith("hunyuan-video-1.5");
const isHunyuanI2vModel = (model) => model === "hunyuan-video-1.5-ti2v";
// DreamID-V: the diffusion face swap (face-swap kind). Unlike HyperSwap it takes
// a working size, seed, steps and an image-CFG guidance scale; it makes its own
// face mask, so the HyperSwap compositing options do not apply. 832x480 default.
const isDreamidModel = (model) => model === "dreamid-v";
// Image models that edit a reference image instead of pure text-to-image: they
// REQUIRE an uploaded input image (mirrors the server's QwenImageEdit kind).
const EDIT_MODELS = new Set(["qwen-image-edit-rapid"]);
const isEditModel = (model) => EDIT_MODELS.has(model);
// Image models that take an OPTIONAL ordered list of input images (the
// reference picker): with them they edit / compose (the output keeps the last
// image's aspect), without them they are text-to-image.
const MULTI_IMAGE_MODELS = new Set(["qwen-image-2.1-turbo"]);
const isMultiImageModel = (model) => MULTI_IMAGE_MODELS.has(model);

// Z-Image variants whose DiT source is bf16 safetensors: they take the
// "Full precision" toggle (default off = load-time Q8 transcode, fast; on = bf16,
// slow, max precision). The GGUF variants are already quantized and ignore it.
const BF16_MODELS = new Set(["zimage-turbo-bf16"]);
const isBf16Model = (model) => BF16_MODELS.has(model);
// Image models that accept request-time user adapters (the encrypted LoRA
// vault), mirroring the server's `ImageModelId::supports_adapters`. Adapters are
// per-model, so the UI only lists/uses adapters stored for the selected model.
const ADAPTER_MODELS = new Set(["krea-2-turbo", "qwen-image-rapid", "qwen-image-edit-rapid", "qwen-image-2.1-turbo"]);
// Video models that fold vault LoRAs (diffusers-named Wan2.1 DiTs; the base-Wan2.1
// LoRA ecosystem transfers). Mirrors the server's
// `ImageModelId::supports_adapters` + `VideoModelId::supports_adapters`.
const VIDEO_ADAPTER_MODELS = new Set([
  "anyflow-t2v-14b",
  "fastwan2.1-t2v-1.3b",
  "wan2.1-t2v-1.3b",
  "minimax-h3",
  "minimax-h3-turbo",
  "minimax-h3-turbo-ref",
  "fasth3-trim",
  "fasth3-v2",
  "fasth3-omni",
  "hyperflow-flash",
  "hyperflow-flash-ref",
]);
const supportsAdapters = (kind, model) =>
  (kind === "image" && ADAPTER_MODELS.has(model)) || (kind === "video" && VIDEO_ADAPTER_MODELS.has(model));
// Fold any checked vault adapters into `spec` (mutated in place) plus the vault
// password. Shared by the image and adapter-video spec builders; a no-op when the
// model takes no adapters or none are checked.
function attachAdapters(spec, kind, model) {
  if (!supportsAdapters(kind, model)) return;
  const picks = [...document.querySelectorAll(".adapter-pick")].filter((cb) => cb.checked);
  if (!picks.length) return;
  const password = vaultPassword();
  if (!password) throw new Error("enter the adapter password to use adapters");
  spec.lora = picks.map((cb) => {
    const w = document.querySelector(`.adapter-weight[data-id="${cb.dataset.id}"]`);
    const weight = floatOrNull(w?.value);
    return weight === null ? { id: cb.dataset.id } : { id: cb.dataset.id, weight };
  });
  spec.password = password;
}
// Size presets per kind. First entry is the default. Hand-typed dims are still
// allowed and flip the dropdown to "Custom". Dim rules differ by kind: image
// (Z-Image VAE) needs /16, video (Wan2.2 16x16x4 VAE + patch 2) needs /32 --
// `DIM_STEP` enforces it on both the presets and the number inputs.
// Video presets follow Wan2.2-TI2V-5B's trained aspects (720p is natively
// 1280x704 / 704x1280); the ladder steps down same-aspect for speed on the 8GB
// card. Avoid square for video -- it is off the trained aspect and degrades
// composition. Smaller = fewer latent tokens = faster (cost scales with w*h).
const DIM_STEP = { image: 16, video: 32 };
const PRESETS = {
  image: [
    { label: "768x768 (default)", width: 768, height: 768 },
    { label: "1024x1024 (max detail, slower)", width: 1024, height: 1024 },
    { label: "512x512 (fast)", width: 512, height: 512 },
    { label: "768x1024 portrait", width: 768, height: 1024 },
    { label: "1024x768 landscape", width: 1024, height: 768 },
  ],
  video: [
    { label: "540p landscape (960x544, default)", width: 960, height: 544 },
    { label: "720p landscape (1280x704, native, slowest)", width: 1280, height: 704 },
    { label: "480p landscape (832x480)", width: 832, height: 480 },
    { label: "small landscape (640x352, fast)", width: 640, height: 352 },
    { label: "tiny landscape (512x288, fastest)", width: 512, height: 288 },
    { label: "720p portrait (704x1280, native, slowest)", width: 704, height: 1280 },
    { label: "540p portrait (544x960)", width: 544, height: 960 },
    { label: "480p portrait (480x832)", width: 480, height: 832 },
  ],
};
// Image models authored at 1024 (resolution-aware schedules): Ideogram-4, both
// Qwen-Image-Rapid variants, and Krea 2 Turbo default to 1024x1024 (mirrors the
// server `ImageModelId::defaults`). Z-Image stays on the 768-led PRESETS.image.
const IMAGE_1024_MODELS = new Set(["ideogram4-q8", "qwen-image-rapid", "qwen-image-edit-rapid", "krea-2-turbo", "qwen-image-2.1-turbo"]);
const IMAGE_1024_PRESETS = [
  { label: "1024x1024 (default)", width: 1024, height: 1024 },
  { label: "768x768 (faster)", width: 768, height: 768 },
  { label: "512x512 (fastest)", width: 512, height: 512 },
  { label: "768x1024 portrait", width: 768, height: 1024 },
  { label: "1024x768 landscape", width: 1024, height: 768 },
];
// Qwen-Image-2.1-Turbo: /32 sides. Qwen's own presets are ~2K, but it also
// holds up well at 512 (user-tested), so the fast sizes stay.
const QWEN21_PRESETS = [
  { label: "1024x1024 (default)", width: 1024, height: 1024 },
  { label: "768x768 (faster)", width: 768, height: 768 },
  { label: "512x512 (fastest)", width: 512, height: 512 },
  { label: "1216x832 landscape", width: 1216, height: 832 },
  { label: "832x1216 portrait", width: 832, height: 1216 },
  { label: "1344x768 wide", width: 1344, height: 768 },
  { label: "1536x1536 (slower)", width: 1536, height: 1536 },
  { label: "2048x2048 (2K native, slowest)", width: 2048, height: 2048 },
];
// LTX-2.3 has its own grid: dims must be a multiple of 64 and at least 256 (the
// server rejects below 256). The decode tiles to the VRAM budget so larger dims
// are allowed. All /64.
//
// MEASURED 2026-09-06 (same prompt + seed, a distilled LTX-2.3 Q4_K_M DiT). Resolution here
// trades QUALITY against CLIP LENGTH, *not* against time -- every rung costs about
// the same ~400s because `ltx_max_frames` shrinks the clip as dims grow, so the
// token budget is roughly constant on an 8GB card:
//
//   1280x704  max 2.0s  399s  PHOTOREAL, best prompt adherence
//   1024x576  max 3.0s  392s  stylized 3D render
//   768x512   max 5.0s  418s  cartoon, weaker adherence
//   768x448+  shorter still in quality: anatomy degrades, then prompt is ignored
//
// RE-MEASURED 2026-09-06 at a FIXED 49 frames, so resolution is the only variable
// (the run above let the frame cap grow as dims shrank, which confounded
// resolution with clip length). What degrades below the floor is the SCENE, not
// the subject -- a bearded man with an umbrella renders at every rung, while the
// pier/lighthouse/storm behind him thins out, dissolves, and is finally replaced
// by an unrelated setting:
//
//   1280x704 901k px  513s  subject + pier
//   1024x576 590k px  362s  subject + pier
//    896x512 459k px  286s  photoreal, pier lost
//    768x512 393k px  254s  subject + pier + correct overcast sky   <- FLOOR
//    896x448 401k px  260s  CARTOON, scene gone (MORE px, short side 448)
//    640x512 328k px  227s  claymation, subject cropped (512 short side, too few px)
//    640x384 245k px  192s  scene dissolves to a blank void
//    512x320 164k px  153s  scene REPLACED (indoor shop, not a pier)
//
// So the floor is TWO conditions, area AND short side: 896x448 out-pixels the
// floor and still fails, 640x512 has the short side and still fails. 768x512 is
// the smallest /64 point meeting both, and the largest where a full 5s fits.
// NB adherence is not monotonic rung-to-rung at one seed (896x512 scored worse
// than the smaller 768x512), so these labels separate GROUPS, not neighbours.
// Labels state the LENGTH CAP, because that is the real cost of quality.
const LTX_MIN_DIM = 256;
// Adherence floor (mirrors `VideoModelId::LTX_ADHERENCE_FLOOR_PX` /
// `_MIN_SIDE`). BOTH conditions bind: 896x448 has more pixels than 768x512 and
// still goes cartoon (short side 448), while 640x512 has the 512 short side and
// still collapses (only 328k px).
const LTX_ADHERENCE_FLOOR_PX = 768 * 512;
const LTX_ADHERENCE_MIN_SIDE = 512;
const ltxDimsHoldAdherence = (w, h) =>
  w * h >= LTX_ADHERENCE_FLOOR_PX && Math.min(w, h) >= LTX_ADHERENCE_MIN_SIDE;
const LTX_PRESETS = [
  { label: "720p landscape (1280x704, default, best adherence - max ~2s clip)", width: 1280, height: 704 },
  { label: "1024x576 landscape (holds the scene - max ~3s clip)", width: 1024, height: 576 },
  { label: "896x512 landscape (holds the scene - max ~4s clip)", width: 896, height: 512 },
  { label: "768x512 landscape (adherence floor - full 5s clip)", width: 768, height: 512 },
  { label: "720p portrait (704x1280, max ~2s clip)", width: 704, height: 1280 },
  { label: "512x768 portrait (adherence floor, transposed)", width: 512, height: 768 },
  { label: "896x448 landscape (BELOW FLOOR: goes cartoon, scene lost)", width: 896, height: 448 },
  { label: "640x512 landscape (BELOW FLOOR: subject cropped, scene lost)", width: 640, height: 512 },
  { label: "640x384 landscape (BELOW FLOOR: background dissolves)", width: 640, height: 384 },
  { label: "512x320 landscape (BELOW FLOOR: wrong scene entirely)", width: 512, height: 320 },
];
// ltx2-rapid single-stage presets. Default is 768x512 (the v62 workflow's native
// res); 512x320 is the clean fast floor (in-distribution post the conditioning +
// VAE fixes). Higher res is single-stage here (no upscaler yet), so it is slower
// and labeled by cost, not by faithfulness. All /64, min 256.
const RAPID_PRESETS = [
  { label: "768x512 landscape (default)", width: 768, height: 512 },
  { label: "512x320 landscape (fastest, clean)", width: 512, height: 320 },
  { label: "960x544 landscape (slower)", width: 960, height: 544 },
  { label: "1280x704 landscape (slowest, near VRAM cap)", width: 1280, height: 704 },
];
// MiniMax-H3 / FastH3 size ladder (/32 grid: 16x VAE spatial compression x the
// (1,2,2) DiT patch). FastVideo runs FastH3 at 832x480 (480p) and H3's native
// 1344x768; below 480p is off-distribution (faces and fine detail fall apart).
// Every modality shares one packed self-attention sequence, capped per model
// (`max_packed_rows`: FastH3's row-chunked CUDA block 73728 rows, base H3
// 16384), so larger canvases fit shorter clips: a blank duration takes the
// longest default clip that fits (see `h3Seconds`). First = default.
const H3_PRESETS = [
  { label: "480p landscape (832x480, default)", width: 832, height: 480 },
  { label: "480p portrait (480x832)", width: 480, height: 832 },
  { label: "1024x576 landscape", width: 1024, height: 576 },
  { label: "1280x704 landscape", width: 1280, height: 704 },
  { label: "768p landscape (1344x768, native)", width: 1344, height: 768 },
  { label: "768p portrait (768x1344, native)", width: 768, height: 1344 },
  { label: "640x352 landscape (below 480p: weaker faces/detail)", width: 640, height: 352 },
];
// Wan2.2-T2V-A14B size ladder (/16 grid, the Wan2.1 VAE 8x + patch 2). The
// default is 832x480, the industry-norm 480p distill regime. (The earlier
// low-res default existed only to dodge a device-loss that turned out to be the
// 2s Windows GPU watchdog tripping on one long self-attention dispatch, now fixed
// by per-dispatch query chunking; it was never a resolution/VRAM ceiling.) Clip
// length is a wall-time choice now: the server defaults to 33f and allows up to
// the 81f envelope via the duration field. First = default.
const WAN22_PRESETS = [
  { label: "480p landscape (832x480, default)", width: 832, height: 480 },
  { label: "480p portrait (480x832)", width: 480, height: 832 },
  { label: "small landscape (640x384, faster)", width: 640, height: 384 },
  { label: "288p landscape (512x288, fastest)", width: 512, height: 288 },
  { label: "288p portrait (288x512)", width: 288, height: 512 },
];
// FastWan2.1-1.3B size ladder (/16 Wan2.1 grid) led by its 832x448 training res.
const FASTWAN21_PRESETS = [
  { label: "448p landscape (832x448, default)", width: 832, height: 448 },
  { label: "448p portrait (448x832)", width: 448, height: 832 },
  { label: "480p landscape (848x480)", width: 848, height: 480 },
  { label: "small landscape (640x352, faster)", width: 640, height: 352 },
];
// HunyuanVideo 1.5 size ladder (/16 grid: 16x spatial VAE, patch 1). Default =
// 832x480, the model's native 480p T2V regime. Smaller = fewer latent tokens =
// faster on the 8GB card (cost scales with w*h and frames).
const HUNYUAN_PRESETS = [
  { label: "480p landscape (832x480, default)", width: 832, height: 480 },
  { label: "480p portrait (480x832)", width: 480, height: 832 },
  { label: "small landscape (640x368, faster)", width: 640, height: 368 },
  { label: "288p landscape (512x288, fastest)", width: 512, height: 288 },
  { label: "288p portrait (288x512)", width: 288, height: 512 },
];
/// Size preset + grid step + min dim for a (kind, model): LTX overrides the video
/// defaults with its /64 grid and 256 floor; Wan2.2-A14B uses its /16 ladder led
/// by 832x480; everything else uses the per-kind presets (min = step).
function sizeSpec(kind, model) {
  if (kind === "video" && isLtxRapid(model)) return { presets: RAPID_PRESETS, step: 64, min: LTX_MIN_DIM };
  if (kind === "video" && isLtxModel(model)) return { presets: LTX_PRESETS, step: 64, min: LTX_MIN_DIM };
  if (kind === "video" && isWan22Model(model)) return { presets: WAN22_PRESETS, step: 16, min: 16 };
  if (kind === "video" && isMinimaxModel(model)) return { presets: H3_PRESETS, step: 32, min: 32 };
  // AnyFlow (Wan2.1 14B) and mobilewan (Wan2.2 5B) both run the /16 Wan grid led
  // by the industry-norm 832x480; the generic 960x544 /32 video ladder is wrong
  // for them (wrong default + a /32 step that rejects legal /16 dims).
  if (kind === "video" && (isAnyflowModel(model) || model === "mobilewan"))
    return { presets: WAN22_PRESETS, step: 16, min: 16 };
  if (kind === "video" && isFastwan21Model(model)) return { presets: FASTWAN21_PRESETS, step: 16, min: 16 };
  if (kind === "image" && model === "qwen-image-2.1-turbo")
    return { presets: QWEN21_PRESETS, step: 32, min: 32 };
  if (kind === "image" && IMAGE_1024_MODELS.has(model)) return { presets: IMAGE_1024_PRESETS, step: 16, min: 16 };
  if (kind === "video" && isHunyuanModel(model)) return { presets: HUNYUAN_PRESETS, step: 16, min: 16 };
  // DreamID-V: the /16 Wan2.1-VAE grid led by its 832x480 default (the target
  // clip is downsampled toward this area).
  if (kind === "face-swap" && isDreamidModel(model)) return { presets: HUNYUAN_PRESETS, step: 16, min: 16 };
  // Face-swap has no size (output matches the input video); fall back to the
  // video presets so populateSize has data, but the row is hidden in applyModel.
  const step = DIM_STEP[kind] ?? DIM_STEP.video;
  return { presets: PRESETS[kind] ?? PRESETS.video, step, min: step };
}

// Steps input config per kind. Image (Z-Image Turbo) defaults to 8, unbounded
// above. Video (FastWan UniPC, the served sampler) defaults to 4, capped at 8 --
// matching the public FastWan Spaces' 1..=8 slider. DMD (the parity sampler)
// ignores steps and is reachable from the CLI, not exposed here.
const STEPS = {
  image: { value: 8, min: 1, max: "" },
  video: { value: 4, min: 1, max: 8 },
};
// Per-model steps default, mirroring the server's `ModelId::defaults()`. Models
// not listed fall back to the kind default above. The 4-step distilled image
// models (ideogram4, qwen-edit) differ from Z-Image Turbo's 8.
const MODEL_STEPS = {
  "ideogram4-q8": 4,
  "qwen-image-rapid": 4,
  "qwen-image-edit-rapid": 4,
  "krea-2-turbo": 8,
  "qwen-image-2.1-turbo": 8,
  "dreamid-v": 16,
  // AnyFlow any-step flow map: 2 holds 4-step quality on our sweep and each step
  // re-streams the 15GB DiT, so 2 is the quality-neutral fast default.
  "anyflow-t2v-14b": 2,
};
// Default clip length (seconds) shown in the duration PLACEHOLDER per video
// model, mirroring the server's default_frames so a blank field advertises the
// REAL default. Blank -> the server uses its default; typing overrides. LTX is
// distilled for ~5s (121 frames), but on the 8GB card the per-resolution frame
// cap (see ltx_max_frames) sizes the real default by dims: at the 1280x704
// widescreen default that is 49 frames (~2s). Pick a lower-res preset for a
// longer clip (e.g. 1024x576 -> ~3s). This 2s is the default-resolution figure.
// Wan2.2-A14B: defaults to 33 frames (~2.1s @16fps) at 832x480, the longest
// length validated e2e. Longer (up to ~5s / 81f) is allowed by typing a duration;
// it runs progressively slower (the 14B self-attention is O(rows^2)).
const VIDEO_DURATION = {
  "fastwan-ti2v-5b": 5,
  "mobilewan": 5,
  "wan2.2-t2v-a14b": 2.1,
  // AnyFlow is NOT special-cased in the server's default_frames, so a blank field
  // yields snap_frames(5s*16fps)=81f ~= 5s at its 832x480 default (not 2.1s).
  "anyflow-t2v-14b": 5,
  // snap_frames(5s*16fps) = 81f at its 832x448 default.
  "fastwan2.1-t2v-1.3b": 5,
  "wan2.1-t2v-1.3b": 5,
  "ltx-2.3-distilled": 2,
  "ltx-2.3-distilled-q4": 2,
  "ltx-2.3-dev": 2,
  "ltx-2.3-dev-q4": 2,
  // rapid's blank default is 121f (LTX_DEFAULT_FRAMES, uncapped at its 768x512
  // default res) ~= 5s @ 24fps.
  "ltx2-rapid": 5,
  "hunyuan-video-1.5-t2v": 5,
  "hunyuan-video-1.5-ti2v": 5,
  // Default frames on the 17n+5 grid at a fixed 24 fps (56f base, 124f FastH3),
  // capped by the canvas: see `h3Seconds`.
  "minimax-h3": 2.3,
  "minimax-h3-turbo": 5.2,
  "minimax-h3-turbo-ref": 5.2,
  "fasth3-trim": 5.2,
  "fasth3-v2": 5.2,
  "fasth3-omni": 5.2,
  "hyperflow-flash": 5.2,
  "hyperflow-flash-ref": 5.2,
};

const subtle = globalThis.crypto?.subtle;
const SECURE = Boolean(subtle);
if (!SECURE) {
  log("ERROR: insecure context (http) - WebCrypto unavailable, so jobs cannot be encrypted and will not be sent. Use https or localhost.");
}

// --- base64 <-> bytes ---------------------------------------------------------
// Chunked: spreading a multi-MB array into fromCharCode overflows the stack.
const bytesToBase64 = (bytes) => {
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(bin);
};
const base64ToBytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));

// Read a picked File as raw base64 (FileReader yields a `data:...;base64,XXXX`
// data URL; strip the prefix to leave just the payload the server decodes).
const fileToBase64 = (file) =>
  new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onerror = () => reject(new Error("could not read the selected image"));
    r.onload = () => resolve(String(r.result).replace(/^data:[^,]*,/, ""));
    r.readAsDataURL(file);
  });

// The last generated image's PNG bytes, kept so a video (or an edit) can start
// from it without a download + re-upload round trip. Replaced by each new image.
let currentImageBytes = null;

// The single input-image slot (first frame / edit / condition image): a picked
// file, or the on-page image snapshotted as a file. Null when empty.
let inputImage = null;

// The input image, base64 (no data: prefix), or null.
async function inputImageBase64() {
  return inputImage ? fileToBase64(inputImage) : null;
}

// The on-page image as a file (a snapshot: a later generation does not change
// an image already chosen).
const currentImageFile = (name = "current image.png") =>
  new File([currentImageBytes], name, { type: "image/png" });

// Chosen images, one item per image (thumbnail, name, Remove). Shared by the
// single slot and Omni's ordered reference list so both read the same. A choice
// persists across generations, so a retry reuses it until it is removed.
const chosenUrls = new WeakMap();
function renderChosen(container, files, label, remove) {
  for (const url of chosenUrls.get(container) ?? []) URL.revokeObjectURL(url);
  const urls = files.map((f) => URL.createObjectURL(f));
  chosenUrls.set(container, urls);
  container.replaceChildren(
    ...files.map((f, i) => {
      const row = document.createElement("div");
      const thumb = document.createElement("img");
      thumb.className = "thumb";
      thumb.alt = "";
      thumb.src = urls[i];
      const name = document.createElement("span");
      name.className = "name";
      name.textContent = label(f, i);
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = "Remove";
      button.addEventListener("click", () => remove(i));
      row.append(thumb, name, button);
      return row;
    }),
  );
}

function renderInputImage() {
  renderChosen($("input-image-chosen"), inputImage ? [inputImage] : [], (f) => f.name, () => {
    inputImage = null;
    renderInputImage();
  });
}

// "Use current image" shows wherever an image input is, once there is one.
function refreshCurrentImageOption() {
  const have = currentImageBytes !== null;
  $("add-current-ref").hidden = !have;
  $("use-current-image").hidden = !have;
}
$("use-current-image").addEventListener("click", () => {
  if (!currentImageBytes) return;
  inputImage = currentImageFile();
  renderInputImage();
});
$("input-image").addEventListener("change", () => {
  const input = $("input-image");
  if (input.files[0]) inputImage = input.files[0];
  input.value = ""; // the chosen list shows the selection; re-picking works
  renderInputImage();
});

// `thinfer-<local yyyymmdd-hhmmss>-<4 hex>.<ext>`: unique, time-sortable.
function downloadName(ext) {
  const d = new Date();
  const p2 = (n) => String(n).padStart(2, "0");
  const stamp =
    `${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}-` +
    `${p2(d.getHours())}${p2(d.getMinutes())}${p2(d.getSeconds())}`;
  const tag = Array.from(crypto.getRandomValues(new Uint8Array(2)), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");
  return `thinfer-${stamp}-${tag}.${ext}`;
}

// Seal a media file (a video, a recording) under the job key and POST it to
// /uploads as a raw body (no base64, no JSON); returns its opaque id. The
// server stores only this ciphertext and cannot read it until the job's key
// arrives.
async function uploadMedia(file, jobKey, what) {
  return uploadBytes(new Uint8Array(await file.arrayBuffer()), jobKey, what);
}

// The same for bytes already in memory (the character shown).
async function uploadBytes(bytes, jobKey, what) {
  setStatus(`Encrypting + uploading ${what}…`);
  const sealed = await seal(jobKey, bytes);
  const resp = await fetch("uploads", {
    method: "POST",
    headers: authHeaders({ "content-type": "application/octet-stream" }),
    body: sealed,
  });
  if (!resp.ok) throw new Error(await errorText(resp));
  const { id } = await resp.json();
  return id;
}

// --- token persistence (this tab's session only) ------------------------------
const TOKEN_KEY = "thinfer_token";
$("token").value = sessionStorage.getItem(TOKEN_KEY) ?? "";
$("token").addEventListener("change", () => {
  const t = $("token").value.trim();
  if (t) sessionStorage.setItem(TOKEN_KEY, t);
  else sessionStorage.removeItem(TOKEN_KEY);
});
const authHeaders = (extra = {}) => {
  const t = $("token").value.trim();
  return t ? { ...extra, authorization: `Bearer ${t}` } : extra;
};

// --- per-job key (in-browser; sent only when the worker asks) -----------------
// `raw` is kept only to deliver the key and prove ownership of the result; it is
// zero-filled when the job ends. `key` is a non-extractable WebCrypto handle.
async function newJobKey() {
  const raw = crypto.getRandomValues(new Uint8Array(32));
  const key = await subtle.importKey("raw", raw, "AES-GCM", false, ["encrypt", "decrypt"]);
  return { raw, key };
}

// `[12-byte nonce][AES-GCM ciphertext+tag]` (thinfer_app::jobkey layout).
async function seal(jobKey, bytes) {
  const nonce = crypto.getRandomValues(new Uint8Array(12));
  const body = new Uint8Array(await subtle.encrypt({ name: "AES-GCM", iv: nonce }, jobKey.key, bytes));
  const out = new Uint8Array(12 + body.length);
  out.set(nonce, 0);
  out.set(body, 12);
  return out;
}

async function openSealed(jobKey, blob) {
  const plain = await subtle.decrypt({ name: "AES-GCM", iv: blob.subarray(0, 12) }, jobKey.key, blob.subarray(12));
  return new Uint8Array(plain);
}

// Base64 SHA-256 of the raw key: the result-fetch proof (reveals nothing of it).
async function keyProof(jobKey) {
  return bytesToBase64(new Uint8Array(await subtle.digest("SHA-256", jobKey.raw)));
}

// --- per-type form wiring -----------------------------------------------------
// Populate the size dropdown + dim grid for the active (kind, model). Kept
// separate from applyKind so a model switch (e.g. to LTX, /64 grid) re-grids the
// size controls without re-touching the rest of the form.
function populateSize(kind, model) {
  const { presets, step, min } = sizeSpec(kind, model);
  // Number inputs enforce this grid; presets all satisfy it.
  for (const id of ["width", "height"]) {
    $(id).step = step;
    $(id).min = min;
  }
  // Size dropdown: presets plus a trailing "Custom". The first preset is default.
  $("preset").replaceChildren(
    ...presets.map((p, i) => {
      const o = document.createElement("option");
      o.value = `${p.width}x${p.height}`;
      o.textContent = p.label;
      o.selected = i === 0;
      return o;
    }),
    new Option("Custom", "custom"),
  );
  $("width").value = presets[0].width;
  $("height").value = presets[0].height;
}

const DEFAULT_PROMPT = $("prompt").value;
function applyKind() {
  const kind = $("kind").value;
  document.body.className = `kind-${kind}`;
  // Text chats send a message (the image placeholder prompt would be odd).
  $("prompt-label").textContent = { text: "Message", audio: "Text to speak", music: "Music description" }[kind] ?? "Prompt";
  if (["text", "audio", "character", "music"].includes(kind) && $("prompt").value === DEFAULT_PROMPT) $("prompt").value = "";
  const model = $("model");
  model.replaceChildren(
    ...MODELS[kind].map((m, i) => {
      const o = document.createElement("option");
      o.value = m;
      o.textContent = MODEL_LABEL[m] ?? m;
      o.selected = i === 0;
      return o;
    }),
  );
  // Steps range is kind-specific (see STEPS); applyModel sets the per-model value.
  // Face-swap has no steps, so fall back to the video range (the row is hidden).
  const st = STEPS[kind] ?? STEPS.video;
  $("steps").min = st.min;
  $("steps").max = st.max;
  applyModel();
}
$("kind").addEventListener("change", applyKind);

// Music lyrics: written by the user, or described and written by a text model.
function applyLyricsSource() {
  const describe = $("lyrics-source").value === "describe";
  for (const el of document.querySelectorAll(".lyrics-write")) el.hidden = describe;
  for (const el of document.querySelectorAll(".lyrics-describe")) el.hidden = !describe;
}
$("lyrics-model").replaceChildren(
  ...MODELS.text.map((m) => {
    const o = document.createElement("option");
    o.value = m;
    o.textContent = MODEL_LABEL[m] ?? m;
    return o;
  }),
);
$("lyrics-source").addEventListener("change", applyLyricsSource);
applyLyricsSource();
$("lyrics-use").addEventListener("click", () => {
  $("lyrics").value = $("lyrics-written").value.trim();
  $("lyrics-source").value = "write";
  applyLyricsSource();
});
const growPrompt = () => {
  const el = $("prompt");
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight + 2, window.innerHeight * 0.6)}px`;
};
$("prompt").addEventListener("input", growPrompt);
// Reference images accumulate across picks (a file input replaces its
// selection on every pick, and phone pickers often allow only one), in pick
// order. The prompt names them by position, so the list shows which is which:
// FastH3-Omni as <Picture N> (up to 9), Qwen-Image-2.1 as image N (up to 10).
// Qwen-Image-Edit Rapid takes up to 3, as Picture N (the one input image
// alone when none are listed).
const maxRefImages = () => {
  const m = $("model").value;
  return isEditModel(m) ? 3 : isMultiImageModel(m) ? 10 : 9;
};
const refImageName = (i) => {
  const m = $("model").value;
  return isEditModel(m) ? `Picture ${i + 1}` : isMultiImageModel(m) ? `image ${i + 1}` : `<Picture ${i + 1}>`;
};
const refImages = [];
function renderRefImages() {
  renderChosen(
    $("ref-images-order"),
    refImages,
    (f, i) => `${refImageName(i)} = ${f.name}`,
    (i) => {
      refImages.splice(i, 1);
      renderRefImages();
    },
  );
}
// The image on the page joins the references like a picked file.
$("add-current-ref").addEventListener("click", () => {
  if (!currentImageBytes || refImages.length >= maxRefImages()) return;
  const n = refImages.filter((f) => f.name.startsWith("current image")).length;
  refImages.push(currentImageFile(`current image${n ? ` ${n + 1}` : ""}.png`));
  renderRefImages();
});
$("ref-images").addEventListener("change", () => {
  const input = $("ref-images");
  refImages.push(...[...input.files].slice(0, maxRefImages() - refImages.length));
  input.value = ""; // so re-picking the same file fires `change` again
  renderRefImages();
});

// Reference audio clips (reference-to-video models): the prompt names them
// <Audio N>, counted apart from the pictures.
const MAX_REF_AUDIOS = 3;
const refAudios = [];
function renderRefAudios() {
  renderChosen(
    $("ref-audios-order"),
    refAudios,
    (f, i) => `<Audio ${i + 1}> = ${f.name}`,
    (i) => {
      refAudios.splice(i, 1);
      renderRefAudios();
    },
  );
}
$("ref-audios").addEventListener("change", () => {
  const input = $("ref-audios");
  refAudios.push(...[...input.files].slice(0, MAX_REF_AUDIOS - refAudios.length));
  input.value = "";
  renderRefAudios();
});

// Re-grid the size controls + reference-image picker + steps for the selected
// model. LTX switches to its /64 preset grid; edit models reveal the image
// picker.
// --- character ------------------------------------------------------------------
// The character on the page (GLB bytes): the next part builds on it when
// "Build on the character shown" is ticked. Its viewer (viewer.js) loads on
// the first character result only.
let currentCharacterBytes = null;
// Parts whose description a text model reads (see readDescription), and the
// description last read: { part, prompt, data }.
const READ_PARTS = ["body", "outfit"];
// The body's controls always show (set by hand, or filled in by reading a
// description); an outfit's reading only moves its garments into the list.
const readings = { body: { part: "body", prompt: "", data: {} } };
let viewer = null;
function applyCharacter(model) {
  const part = CHARACTER_PART[model];
  for (const p of ["body", "outfit", "motion", "asset"]) {
    for (const el of document.querySelectorAll(`.char-${p}-only`)) el.hidden = p !== part;
  }
  for (const b of document.querySelectorAll(".char-tabs [data-part]")) {
    b.setAttribute("aria-selected", String(b.dataset.part === part));
  }
  if (part === "motion") $("char-motion-model").value = model;
  const [verb, baseLabel] = CHARACTER_ROLE[part];
  $("char-chain-label").textContent = `Use the character shown (${verb})`;
  $("char-base-label").textContent = baseLabel;
  const chained = currentCharacterBytes !== null;
  $("char-chain-row").hidden = !chained;
  $("char-reading-row").hidden = !READ_PARTS.includes(part);
  $("char-base-row").hidden = chained && $("char-chain").checked;
  renderReading();
}
$("char-chain").addEventListener("change", () => applyCharacter($("model").value));
for (const b of document.querySelectorAll(".char-tabs [data-part]")) {
  b.addEventListener("click", () => {
    $("model").value = charModel(b.dataset.part);
    applyModel();
  });
}
$("char-motion-model").addEventListener("change", () => {
  $("model").value = $("char-motion-model").value;
  applyModel();
});
// Lowest quality by default on phones and touch-first devices (even low
// brought a phone to a halt); anyone can change it.
$("char-quality").value =
  (navigator.userAgentData?.mobile ?? (/Android|iPhone|iPad|Mobile/i.test(navigator.userAgent) || matchMedia("(pointer: coarse)").matches))
    ? "lowest"
    : "high";
// View a local GLB: straight into the viewer, no job (it also becomes the
// character the next part builds on, as a result would).
$("char-view").addEventListener("change", async () => {
  const file = $("char-view").files[0];
  $("char-view").value = "";
  if (!file) return;
  try {
    await showCharacter(new Uint8Array(await file.arrayBuffer()));
    setStatus(`Showing ${file.name}.`);
  } catch (e) {
    setStatus(`Failed: ${e.message ?? e}`);
  }
});
// Before any job: whether the full-quality viewer can run here. Feature
// checks only: WebGPU, an adapter, and a device with the limits the renderer
// asks for (thinfer-render web.rs). Without them a character job asks first.
// Bounded: a phone's GPU request can hang, and Generate waits on this (it
// waited forever, silently). No answer in 5 s is unknown (null): Generate goes
// on without the no-WebGPU warning, which is only for a known `false`.
const viewerReady = Promise.race([
  (async () => {
    try {
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) return false;
      const device = await adapter.requestDevice({ requiredLimits: { maxTextureDimension2D: 8192 } });
      device.destroy();
      return true;
    } catch {
      return false;
    }
  })(),
  new Promise((resolve) => setTimeout(() => resolve(null), 5000)),
]);
viewerReady.then((ok) => ($("char-viewer-note").hidden = ok !== false));
const MAX_CHARACTER_PHOTOS = 4;
const charPhotos = [];
function renderCharPhotos() {
  renderChosen($("char-photos-order"), charPhotos, (f) => f.name, (i) => {
    charPhotos.splice(i, 1);
    renderCharPhotos();
  });
  // Face views belong to the first photo they were made from.
  if (faceViews.length && charPhotos[0] !== faceViewsPhoto) clearFaceViews();
}

// --- Face views: character step 1 ---------------------------------------------
// The server's recipe (catalog `character.faceViews`: model, size, prompts),
// fetched once. Views are ordinary sealed image jobs; their PNGs stay in page
// memory and go with every character job (`viewImages`) until the first
// photo changes, so the prompt can be reworked without remaking them.
let faceViewRecipe = null;
let faceViews = []; // { prompt, bytes, url, use, busy }
let faceViewsPhoto = null;
async function faceViewInfo() {
  if (faceViewRecipe) return faceViewRecipe;
  const resp = await fetch("models", { headers: authHeaders(), cache: "no-store" });
  if (!resp.ok) throw new Error(await errorText(resp));
  const list = await resp.json();
  const body = (list.models ?? list).find((m) => m.character?.faceViews);
  if (!body) throw new Error("this server publishes no face-view recipe");
  faceViewRecipe = body.character.faceViews;
  return faceViewRecipe;
}
function clearFaceViews() {
  for (const v of faceViews) if (v.url) URL.revokeObjectURL(v.url);
  faceViews = [];
  faceViewsPhoto = null;
  renderFaceViews();
}
function renderFaceViews() {
  const box = $("char-views");
  box.replaceChildren();
  $("char-views-clear").hidden = !faceViews.length;
  faceViews.forEach((v, i) => {
    const card = document.createElement("div");
    card.className = "view-card";
    const img = document.createElement("img");
    img.alt = `Face view ${i + 1}`;
    if (v.url) img.src = v.url;
    const model = document.createElement("small");
    model.textContent = v.busy ? "Making…" : `${faceViewRecipe.model}, ${faceViewRecipe.size} px`;
    const prompt = document.createElement("textarea");
    prompt.value = v.prompt;
    prompt.setAttribute("aria-label", `Face view ${i + 1} prompt`);
    prompt.addEventListener("input", () => (v.prompt = prompt.value));
    const row = document.createElement("div");
    row.className = "row";
    const use = document.createElement("label");
    const box2 = document.createElement("input");
    box2.type = "checkbox";
    box2.checked = v.use;
    box2.disabled = !v.bytes;
    box2.addEventListener("change", () => (v.use = box2.checked));
    use.append(box2, " Use");
    const redo = document.createElement("button");
    redo.type = "button";
    redo.className = "secondary";
    redo.textContent = v.bytes ? "Redo" : "Make";
    redo.disabled = faceViews.some((x) => x.busy);
    redo.addEventListener("click", () => void makeFaceView(i));
    row.append(use, redo);
    card.append(img, model, prompt, row);
    box.append(card);
  });
}
// One sealed job (any kind): submit, follow, open its result (bytes).
async function runSealedJob(spec, what) {
  const jobKey = await newJobKey();
  clockOn();
  try {
    const sealed = await seal(jobKey, new TextEncoder().encode(JSON.stringify(spec)));
    const proof = await keyProof(jobKey);
    const resp = await fetch("jobs", {
      method: "POST",
      headers: authHeaders({ "content-type": "application/json" }),
      body: JSON.stringify({ sealed: bytesToBase64(sealed), uploads: [], priority: 0, key: bytesToBase64(jobKey.raw) }),
    });
    if (!resp.ok) throw new Error(await errorText(resp));
    const { id } = await resp.json();
    jobLog(what, `Submitted job ${id} (sealed)`);
    const result = await streamEvents(id, jobKey, what);
    const r = await fetch(result.resultUrl.replace(/^\//, ""), {
      headers: authHeaders({ "x-job-key-sha256": proof }),
      cache: "no-store",
    });
    if (!r.ok) throw new Error(await errorText(r));
    return await openSealed(jobKey, new Uint8Array(await r.arrayBuffer()));
  } finally {
    clockOff();
    jobKey.raw.fill(0);
  }
}
async function makeFaceView(i) {
  const v = faceViews[i];
  const photo = charPhotos[0];
  if (!photo) throw new Error("add a photo of the person first");
  v.busy = true;
  renderFaceViews();
  try {
    const recipe = await faceViewInfo();
    setStatus(`Making face view ${i + 1}…`);
    const png = await runSealedJob({
      kind: "image",
      model: recipe.model,
      prompt: v.prompt,
      width: recipe.size,
      height: recipe.size,
      inputImages: [await fileToBase64(photo)],
      keepSize: true,
    }, `face view ${i + 1}`);
    if (v.url) URL.revokeObjectURL(v.url);
    v.bytes = png;
    v.url = URL.createObjectURL(new Blob([png], { type: "image/png" }));
    v.use = true;
    setStatus(`Face view ${i + 1} ready.`);
  } catch (e) {
    setStatus(`Failed: ${e.message ?? e}`);
    log(`Face view ${i + 1} failed: ${e.message ?? e}`);
  } finally {
    v.busy = false;
    renderFaceViews();
  }
}
$("char-views-make").addEventListener("click", async () => {
  if (!charPhotos.length) return setStatus("Add a photo of the person first.");
  const btn = $("char-views-make");
  btn.disabled = true;
  try {
    const recipe = await faceViewInfo();
    const count = Number($("char-face-views").value) || recipe.prompts.length;
    clearFaceViews();
    faceViewsPhoto = charPhotos[0];
    faceViews = recipe.prompts.slice(0, Math.max(count, 1)).map((prompt) => ({ prompt, bytes: null, url: null, use: true, busy: false }));
    for (const v of faceViews) v.busy = true;
    renderFaceViews();
    // One job for all of them: they run back to back on the server, without
    // this page (each view's redo button is its own job).
    setStatus(`Making ${faceViews.length} face view(s)…`);
    let packed;
    try {
      packed = await runSealedJob({
        kind: "character",
        model: "anny",
        part: "body",
        prompt: "",
        refImages: [await fileToBase64(charPhotos[0])],
        faceViews: faceViews.length,
        viewsOnly: true,
      }, "face views");
    } finally {
      for (const v of faceViews) v.busy = false;
    }
    // The result: each view as [u32 LE byte length][PNG], in order.
    const dv = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
    let at = 0;
    for (const v of faceViews) {
      if (at + 4 > packed.byteLength) throw new Error("the face views came back short");
      const len = dv.getUint32(at, true);
      v.bytes = packed.slice(at + 4, at + 4 + len);
      v.url = URL.createObjectURL(new Blob([v.bytes], { type: "image/png" }));
      v.use = true;
      at += 4 + len;
    }
    renderFaceViews();
    setStatus("Face views ready.");
  } catch (e) {
    renderFaceViews();
    setStatus(`Failed: ${e.message ?? e}`);
  } finally {
    btn.disabled = false;
  }
});
$("char-views-clear").addEventListener("click", clearFaceViews);
// --- Descriptions: read by a text model, never parsed in code ------------------
// A description-only character job returns the model's reading (JSON); it is
// shown here as editable controls and sent with Generate while the
// description is unchanged. Generate reads a description that has not been.
function readingFresh(part) {
  const r = readings[part];
  return !!r && r.prompt === charText(part);
}
async function readDescription() {
  const model = $("model").value;
  const part = CHARACTER_PART[model];
  const prompt = charText(part);
  if (!READ_PARTS.includes(part) || !prompt) return;
  setStatus("Interpreting the description…");
  const bytes = await runSealedJob({ kind: "character", model, part, prompt, describeOnly: true }, "description");
  readings[part] = { part, prompt, data: JSON.parse(new TextDecoder().decode(bytes)) };
  if (part === "body") takeDescribedParts(readings.body.data);
  else takeDescribedGarments(readings[part].data);
  renderReading();
  setStatus("Description interpreted: check what the model understood below.");
}
const toHex = (c) => "#" + c.map((v) => v.toString(16).padStart(2, "0")).join("");
const fromHex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
function readingItem(label, input) {
  const row = document.createElement("label");
  row.className = "item";
  const span = document.createElement("span");
  span.textContent = label;
  row.append(span, input);
  return row;
}
// Any decimal in range is valid (a step would make the browser refuse 0.11,
// and a model's f32 0.3 arrives as 0.30000001192092896); shown to 2 places.
function numberInput(value, min, max, set) {
  const el = document.createElement("input");
  el.type = "number";
  Object.assign(el, { min, max, step: "any" });
  el.value = value == null ? "" : String(Math.round(value * 100) / 100);
  el.placeholder = "not said";
  el.addEventListener("change", () => set(el.value === "" ? null : Math.min(max, Math.max(min, Number(el.value)))));
  return el;
}
function selectInput(options, value, set) {
  const el = document.createElement("select");
  for (const [v, text] of options) {
    const o = document.createElement("option");
    o.value = v;
    o.textContent = text;
    el.append(o);
  }
  el.value = value;
  el.addEventListener("change", () => set(el.value));
  return el;
}
function colorInput(value, set, optional) {
  const wrap = document.createElement("span");
  const el = document.createElement("input");
  el.type = "color";
  el.value = value ? toHex(value) : "#888888";
  el.disabled = optional && !value;
  el.addEventListener("input", () => set(fromHex(el.value)));
  wrap.append(el);
  if (optional) {
    const on = document.createElement("input");
    on.type = "checkbox";
    on.checked = !!value;
    on.title = "Set (else photos or defaults decide)";
    on.addEventListener("change", () => {
      el.disabled = !on.checked;
      set(on.checked ? fromHex(el.value) : null);
    });
    wrap.prepend(on);
  }
  return wrap;
}
const BODY_FIELDS = [
  ["gender", "Gender (0 male, 1 female)", 0, 1],
  ["ageYears", "Age (years)", 1, 100],
  ["heightCm", "Height (cm)", 50, 230],
  ["muscle", "Muscle (0 frail, 0.5 average, 1 bodybuilder)", 0, 1],
  ["weight", "Weight (0 very thin, 0.5 average, 1 heavy)", 0, 1],
  ["proportions", "Proportions (0.5 average, 1 idealized)", 0, 1],
  ["cupsize", "Bust size (0 small, 0.5 average, 1 large)", 0, 1],
  ["firmness", "Bust firmness (0 soft, 1 lifted)", 0, 1],
  ["african", "Ancestry: African", 0, 1],
  ["asian", "Ancestry: Asian", 0, 1],
  ["caucasian", "Ancestry: European", 0, 1],
  ["hairCurl", "Hair curl (0 straight)", 0, 1],
];
const HAIR_STYLES = ["bald", "buzz", "short", "medium", "long", "curly", "ponytail", "high ponytail", "bun", "high bun", "two buns"];
const GARMENT_KINDS = ["top", "bottom", "skirt", "dress", "bodysuit", "leotard", "overalls", "bra", "socks", "shoes"];
const PATTERNS = ["plain", "denim", "knit", "leather", "satin", "spandex", "stripes", "plaid", "floral", "fur", "fishnet", "lace"];
// Each kind's own measures (the server reads only these for it, with these
// ranges: a bottom's leg starts at 0.12, a skirt's length at 0.25), then
// what every kind has.
const GARMENT_FIELDS = {
  top: [["sleeve", "Sleeve (0 sleeveless, 1 wrist)", 0, 1], ["length", "Length (0 cropped, 1 hips, 1.4 thigh)", 0, 1.4], ["neck", "Neckline (0 crew, 1 deep scoop)", 0, 1], ["strap", "Straps if sleeveless (0 spaghetti, 1 wide)", 0, 1], ["ease", "Fit (0 skin-tight, 1 regular, 2 oversized)", 0, 2]],
  bottom: [["leg", "Leg length (0 high-cut briefs, 0.12 boy shorts, 1 ankle, 1.1 floor, 1.2 stacked)", 0, 1.2], ["ease", "Fit (0 skin-tight, 1.5 baggy)", 0, 1.5], ["low", "Top edge below the waist (0 waist, 0.5 low on the hips)", 0, 1], ["side", "Briefs' sides (0 strings, 1 full)", 0, 1], ["back", "Briefs' seat (0 thong, 0.5 cheeky, 1 full)", 0, 1]],
  skirt: [["length", "Length (0.25 mini, 1 ankle)", 0.25, 1], ["flare", "Flare (0 straight, 1 full)", 0, 1]],
  dress: [["sleeve", "Sleeve (0 straps, 1 wrist)", 0, 1], ["neck", "Neckline (0 crew, 1 deep scoop)", 0, 1], ["strap", "Straps if sleeveless (0 spaghetti, 1 wide)", 0, 1], ["length", "Length (0.25 mini, 0.5 knee, 1 ankle)", 0.25, 1], ["flare", "Flare (0 straight, 1 full)", 0, 1]],
  bodysuit: [],
  leotard: [["sleeve", "Sleeve (0 sleeveless, 1 wrist)", 0, 1], ["neck", "Neckline (0 crew, 1 deep scoop)", 0, 1], ["strap", "Straps if sleeveless (0 spaghetti, 1 wide)", 0, 1]],
  overalls: [["leg", "Leg length (0.12 briefs, 1 ankle)", 0.12, 1], ["ease", "Fit (0 skin-tight, 1.5 baggy)", 0, 1.5]],
  bra: [["cup", "Cup (0 demi, 1 full)", 0, 1], ["shape", "Cups (0 round, 1 triangles)", 0, 1], ["strap", "Straps (0 string, 1 wide)", 0, 1], ["band", "Band (0 string, 1 band)", 0, 1], ["halter", "Straps around the neck (halter)", "bool"]],
  socks: [["height", "Height (0 ankle, 1 knee, 1.75 thigh-high)", 0, 1.75]],
  shoes: [["height", "Height (0 ankle, 1 knee)", 0, 1]],
};
const GARMENT_COMMON = [
  ["thickness", "Thickness (0 thin, 1 heavy)", 0, 1],
  ["sheer", "See-through (0 opaque, 0.6 chiffon, 0.85 tulle)", 0, 0.95],
];
function renderReading() {
  const box = $("char-reading");
  box.replaceChildren();
  // Only the part on screen: a body reading under an outfit description read
  // as the outfit's form (it is kept, and comes back with the body model).
  const reading = readings[CHARACTER_PART[$("model").value]];
  if (!reading) return;
  const d = reading.data;
  const group = (text) => {
    const g = document.createElement("div");
    g.className = "group";
    g.textContent = text;
    box.append(g);
  };
  if (reading.prompt !== charText(reading.part)) {
    const s = document.createElement("div");
    s.className = "stale";
    s.textContent = reading.prompt
      ? "The description changed since it was read: Generate reads it again (or press Interpret description)."
      : "Generate reads the description into these controls first (Interpret description to see it now); clear the description to build from the controls as set.";
    box.append(s);
  }
  if (reading.part === "body") {
    group("Body");
    for (const [k, label, min, max] of BODY_FIELDS) {
      box.append(readingItem(label, numberInput(d[k], min, max, (v) => (d[k] = v))));
    }
    box.append(readingItem("Hair style", selectInput([["", "not said"], ...HAIR_STYLES.map((h) => [h, h])], d.hairStyle ?? "", (v) => (d.hairStyle = v || null))));
    box.append(
      readingItem(
        "Facial hair",
        selectInput([["", "not said"], ["true", "yes"], ["false", "clean-shaven"]], d.facialHair == null ? "" : String(d.facialHair), (v) => (d.facialHair = v === "" ? null : v === "true")),
      ),
    );
    box.append(
      readingItem(
        "Hair behind the ears",
        selectInput([["", "not said"], ["true", "yes"], ["false", "no"]], d.hairBehindEars == null ? "" : String(d.hairBehindEars), (v) => (d.hairBehindEars = v === "" ? null : v === "true")),
      ),
    );
    for (const [k, label] of [["skinColor", "Skin color"], ["eyeColor", "Eye color"], ["hairColor", "Hair color"]]) {
      box.append(readingItem(label, colorInput(d[k], (v) => (d[k] = v), true)));
    }
    const named = [...describedParts].length;
    group(named ? `Body parts: ${named} named, in Adjust body parts below` : "Body parts: none named");
  } else {
    const named = garments.filter((g) => g.described).length;
    group(named ? `Garments: ${named} read, in Garments below` : "Garments: none read");
  }
}

// --- Garments: the outfit's pieces in one list ---------------------------------
// Added by hand or read from the description (Interpret description moves the
// reading's pieces in, marked `described` until you edit them; a re-read
// replaces only those). What the list holds is what the job wears.
const garments = [];
const GARMENT_DEFAULTS = {
  top: { sleeve: 0.3, length: 0.8, neck: 0.2, strap: 0.5, ease: 1 },
  bottom: { leg: 1, ease: 0.6, side: 1, back: 1 },
  skirt: { length: 0.5, flare: 0.3 },
  dress: { sleeve: 0, neck: 0.4, length: 0.5, flare: 0.5, strap: 0.3 },
  bodysuit: {},
  leotard: { sleeve: 0, neck: 0.3, strap: 0.8 },
  overalls: { leg: 1, ease: 0.8 },
  bra: { cup: 0.5, strap: 0.3, shape: 0, band: 1, halter: false },
  socks: { height: 0.2 },
  shoes: { height: 0 },
};
function newGarment(kind) {
  return {
    name: "",
    kind,
    ...{ sleeve: 0, length: 0, neck: 0, leg: 0, ease: 0, low: 0, flare: 0, height: 0, cup: 0 },
    ...GARMENT_DEFAULTS[kind],
    thickness: 0.3,
    sheer: 0,
    color: [200, 200, 200],
    accent: [200, 200, 200],
    pattern: "plain",
    panel: false,
  };
}
function takeDescribedGarments(data) {
  for (let i = garments.length - 1; i >= 0; i--) if (garments[i].described) garments.splice(i, 1);
  for (const g of data.garments ?? []) garments.push({ ...g, described: true });
  data.garments = [];
  renderGarments();
}
function renderGarments() {
  const box = $("char-garments");
  box.replaceChildren();
  garments.forEach((g, i) => {
    const card = document.createElement("div");
    card.className = "reading garment";
    const head = document.createElement("div");
    head.className = "group";
    head.textContent = (g.name || `Garment ${i + 1}`) + (g.described ? " (from description)" : "");
    card.append(head);
    const edited = () => {
      if (g.described) {
        g.described = false;
        renderReading();
        renderGarments();
      }
    };
    const name = document.createElement("input");
    name.value = g.name;
    name.addEventListener("change", () => {
      g.name = name.value;
      edited();
    });
    card.append(readingItem("Name", name));
    card.append(
      readingItem(
        "Kind",
        selectInput(GARMENT_KINDS.map((k) => [k, k]), g.kind, (v) => {
          Object.assign(g, GARMENT_DEFAULTS[v], { kind: v });
          g.described = false;
          renderReading();
          renderGarments();
        }),
      ),
    );
    for (const [k, label, min, max] of [...GARMENT_FIELDS[g.kind], ...GARMENT_COMMON]) {
      if (min === "bool") {
        card.append(readingItem(label, selectInput([["false", "no"], ["true", "yes"]], String(!!g[k]), (v) => ((g[k] = v === "true"), edited()))));
        continue;
      }
      card.append(
        readingItem(
          label,
          numberInput(g[k], min, max, (v) => {
            g[k] = v ?? min;
            edited();
          }),
        ),
      );
    }
    card.append(readingItem("Color", colorInput(g.color, (v) => ((g.color = v), edited()), false)));
    card.append(readingItem("Second color", colorInput(g.accent, (v) => ((g.accent = v), edited()), false)));
    card.append(readingItem("Pattern", selectInput(PATTERNS.map((p) => [p, p]), g.pattern, (v) => ((g.pattern = v), edited()))));
    card.append(
      readingItem(
        "Front panel (second color)",
        selectInput([["false", "no"], ["true", "yes"]], String(!!g.panel), (v) => ((g.panel = v === "true"), edited())),
      ),
    );
    const del = document.createElement("button");
    del.type = "button";
    del.className = "secondary";
    del.textContent = "Drop from outfit";
    del.title = "Leaves this garment out of the outfit you are about to make (nothing runs; the character shown keeps what it wears).";
    del.addEventListener("click", () => {
      garments.splice(i, 1);
      renderReading();
      renderGarments();
    });
    card.append(del);
    box.append(card);
  });
}
$("char-garment-add").addEventListener("click", () => {
  garments.push(newGarment($("char-garment-kind").value));
  renderGarments();
});
$("char-read").addEventListener("click", async () => {
  const btn = $("char-read");
  btn.disabled = true;
  try {
    await readDescription();
  } catch (e) {
    setStatus(`Failed: ${e.message ?? e}`);
  } finally {
    btn.disabled = false;
  }
});
for (const box of document.querySelectorAll(".char-desc")) {
  box.addEventListener("input", () => {
    renderReading();
  });
}

// The kept views for the current first photo (base64), or null.
function keptFaceViews() {
  if (!faceViews.length || charPhotos[0] !== faceViewsPhoto) return null;
  const kept = faceViews.filter((v) => v.use && v.bytes);
  return kept.length ? kept.map((v) => bytesToBase64(v.bytes)) : null;
}
$("char-photos").addEventListener("change", () => {
  const input = $("char-photos");
  charPhotos.push(...[...input.files].slice(0, MAX_CHARACTER_PHOTOS - charPhotos.length));
  input.value = ""; // so re-picking the same file fires `change` again
  renderCharPhotos();
});
// `name=value, name=value` -> { name: value } (null when empty).
// --- Body parts: the body's local shapes, browsed by region -------------------
// The catalog comes from the server (`character/shapes`: name, region, title,
// the ends' words); chosen ones are sliders, sent as body controls.
let shapeCatalog = null;
// The one list of body parts shaped for this character: picked here or named
// by the description (Interpret description moves them in). Sent as controls,
// 0 included: a row at 0 means unchanged, whatever the description said.
const bodyParts = new Map(); // name -> value (-1..1; to +-2 when exaggerated)
const exaggeratedParts = new Set(); // names whose slider reaches past -1..1
const describedParts = new Set(); // names the latest reading put in the list
const editedParts = new Set(); // described names you changed since (kept on a re-read)

// Move a body reading's parts into the list: the previous reading's untouched
// rows give way to this one's; rows you picked or edited stay as you left them.
function takeDescribedParts(data) {
  for (const name of describedParts) {
    if (!editedParts.has(name)) {
      bodyParts.delete(name);
      exaggeratedParts.delete(name);
    }
  }
  describedParts.clear();
  for (const c of data.bodyShape ?? []) {
    describedParts.add(c.name);
    if (editedParts.has(c.name)) continue;
    bodyParts.set(c.name, c.amount);
    if (Math.abs(c.amount) > 1) exaggeratedParts.add(c.name);
  }
  // The list carries them now; the reading would only apply them a second time.
  data.bodyShape = [];
  renderParts();
  loadShapes().then(renderParts, () => {}); // titles for the new rows
}

async function loadShapes() {
  if (shapeCatalog) return shapeCatalog;
  const resp = await fetch("character/shapes", { headers: authHeaders() });
  if (!resp.ok) throw new Error(await errorText(resp));
  shapeCatalog = await resp.json();
  return shapeCatalog;
}

function renderPartsTree() {
  const box = $("char-parts-tree");
  box.replaceChildren();
  if (!shapeCatalog) return;
  const words = $("char-parts-filter").value.toLowerCase().split(/\s+/).filter(Boolean);
  const shown = shapeCatalog.filter((s) => !bodyParts.has(s.name) && words.every((w) => `${s.title} ${s.region}`.toLowerCase().includes(w)));
  const regions = [...new Set(shown.map((s) => s.region))];
  for (const region of regions) {
    const group = document.createElement("details");
    group.open = words.length > 0;
    const sum = document.createElement("summary");
    const items = shown.filter((s) => s.region === region);
    sum.textContent = `${region} (${items.length})`;
    group.append(sum);
    for (const s of items) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "secondary part-pick";
      b.textContent = s.title;
      b.title = `${s.less} .. ${s.more}`;
      b.addEventListener("click", () => {
        bodyParts.set(s.name, 0);
        renderParts();
        renderPartsTree();
      });
      group.append(b);
    }
    box.append(group);
  }
  if (!regions.length) box.textContent = "No shapes match.";
}

function renderParts() {
  const box = $("char-parts");
  box.replaceChildren();
  for (const [name, value] of bodyParts) {
    const s = shapeCatalog?.find((x) => x.name === name) ?? { title: name, less: "less", more: "more" };
    // Past MakeHuman's -1..1 only when this part is marked exaggerated
    // (to the server's EXAGGERATED, 2).
    const wide = exaggeratedParts.has(name) || Math.abs(value) > 1;
    const most = wide ? 2 : 1;
    const row = document.createElement("div");
    row.className = "part-row";

    const head = document.createElement("div");
    head.className = "part-head";
    const label = document.createElement("span");
    label.className = "part-title";
    label.textContent = s.title;
    head.append(label);
    if (describedParts.has(name) && !editedParts.has(name)) {
      const tag = document.createElement("small");
      tag.className = "part-source";
      tag.textContent = "from description";
      head.append(tag);
    }
    const amount = document.createElement("input");
    amount.type = "number";
    amount.className = "part-amount";
    Object.assign(amount, { min: -most, max: most, step: 0.05 });
    amount.value = String(value);
    amount.setAttribute("aria-label", `${s.title} amount`);
    const exaggerate = document.createElement("label");
    exaggerate.className = "part-exaggerate";
    const wideBox = document.createElement("input");
    wideBox.type = "checkbox";
    wideBox.checked = wide;
    exaggerate.append(wideBox, " exaggerate");
    const del = document.createElement("button");
    del.type = "button";
    del.className = "secondary";
    del.textContent = "✕";
    del.title = "Remove (unchanged)";
    head.append(amount, exaggerate, del);

    const track = document.createElement("div");
    track.className = "part-track";
    const lo = document.createElement("small");
    lo.textContent = s.less;
    const slider = document.createElement("input");
    slider.type = "range";
    Object.assign(slider, { min: -most, max: most, step: 0.05 });
    slider.value = String(value);
    slider.setAttribute("aria-label", s.title);
    const hi = document.createElement("small");
    hi.textContent = s.more;
    track.append(lo, slider, hi);

    const set = (v) => {
      bodyParts.set(name, v);
      if (describedParts.has(name)) editedParts.add(name);
      head.querySelector(".part-source")?.remove();
    };
    slider.addEventListener("input", () => {
      amount.value = slider.value;
      set(Number(slider.value));
    });
    amount.addEventListener("change", () => {
      const v = Math.max(-most, Math.min(most, Number(amount.value) || 0));
      amount.value = slider.value = String(v);
      set(v);
    });
    wideBox.addEventListener("change", () => {
      if (wideBox.checked) exaggeratedParts.add(name);
      else {
        exaggeratedParts.delete(name);
        bodyParts.set(name, Math.max(-1, Math.min(1, bodyParts.get(name))));
      }
      renderParts();
    });
    del.addEventListener("click", () => {
      bodyParts.delete(name);
      exaggeratedParts.delete(name);
      describedParts.delete(name);
      editedParts.delete(name);
      renderParts();
      renderPartsTree();
      renderReading();
    });
    row.append(head, track);
    box.append(row);
  }
}

$("char-parts-browse").addEventListener("toggle", async () => {
  if (!$("char-parts-browse").open) return;
  try {
    await loadShapes();
    renderPartsTree();
  } catch (e) {
    $("char-parts-tree").textContent = `Could not load the body's shapes: ${e.message ?? e}`;
  }
});
$("char-parts-filter").addEventListener("input", renderPartsTree);

// Whole-body values the request sets, outside the description (anny PHENOTYPES).
const OVERALL_BODY = ["gender", "age", "muscle", "weight", "height", "proportions", "cupsize", "firmness", "african", "asian", "caucasian"];
// The overall values typed with the listed body parts (0 included).
function bodyControls() {
  const typed = parseControls($("char-controls").value) ?? {};
  for (const k of Object.keys(typed)) {
    if (!OVERALL_BODY.includes(k)) throw new Error(`overall body "${k}": expected one of ${OVERALL_BODY.join(", ")} (body parts go in Adjust body parts)`);
  }
  for (const [k, v] of bodyParts) typed[k] = v;
  return Object.keys(typed).length ? typed : null;
}

function parseControls(text) {
  const out = {};
  for (const item of text.split(/[,;\n]/).map((s) => s.trim()).filter(Boolean)) {
    const [k, v] = item.split("=").map((s) => s.trim());
    const n = Number(v);
    if (!k || v === undefined || v === "" || !Number.isFinite(n)) throw new Error(`body control "${item}": expected name=number`);
    out[k] = n;
  }
  return Object.keys(out).length ? out : null;
}
// A voice sets the clip's length: the default seconds give way to it.
$("char-voice").addEventListener("change", () => {
  const sec = $("char-seconds");
  if ($("char-voice").files.length) {
    if (sec.value.trim() === "5") sec.value = "";
    sec.placeholder = "(as long as the voice)";
  } else {
    sec.placeholder = "";
    if (!sec.value.trim()) sec.value = "5";
  }
});

// Motion seconds: "5" (every sentence) or "3, 2, 4" (one per sentence).
function parseSeconds(text) {
  const parts = text.split(/[,;\s]+/).filter(Boolean);
  if (!parts.length) return null;
  const nums = parts.map((p) => {
    const n = Number(p);
    if (!Number.isFinite(n)) throw new Error(`seconds "${p}": expected a number`);
    return n;
  });
  return nums.length === 1 ? nums[0] : nums;
}
// Motion path: "seconds: x, z; ..." -> [{seconds, x, z}] (meters).
// A pair's touches: rows of a place on this character, one on the partner
// and when (shares of the clip). Read from the two motions' descriptions by
// the text model and editable; the parts and sides are the solver's own.
const TOUCH_PARTS = ["head", "neck", "chest", "belly", "waist", "hips", "shoulder-l", "shoulder-r", "upper-arm-l", "upper-arm-r", "forearm-l", "forearm-r", "hand-l", "hand-r", "thigh-l", "thigh-r", "shin-l", "shin-r", "foot-l", "foot-r"];
const TOUCH_FACES = ["front", "back", "left", "right", "top", "bottom", "inner", "outer", "palm"];
const partLabel = (p) => p.replace(/-l$/, " (left)").replace(/-r$/, " (right)").replace(/-/g, " ");
// The descriptions the rows were read for; "edited" once changed by hand.
let touchKey = null;
const touchDescriptions = () => `${charText("motion")}\u0000${$("char-partner-prompt").value.trim()}`;
// `part/face/along` -> {part, face, along}.
function parsePlace(s) {
  const [part, face, along] = s.split("/");
  return { part, face, along: along === undefined ? 0.5 : Number(along) };
}
// `LEAD:PARTNER[@START-END]` -> {lead, partner, start, end}.
function parseTouch(s) {
  const [places, times] = s.split("@");
  const [a, b] = places.split(":");
  const [start, end] = times ? times.split("-").map(Number) : [0, 1];
  return { lead: parsePlace(a), partner: parsePlace(b), start, end };
}
function numberBox(value, label, cls) {
  const n = document.createElement("input");
  n.type = "number";
  n.min = "0";
  n.max = "1";
  n.step = "0.05";
  n.value = String(value);
  n.className = cls;
  n.setAttribute("aria-label", label);
  return n;
}
function addTouchRow(t) {
  const row = document.createElement("div");
  row.className = "contact-row";
  for (const who of ["lead", "partner"]) {
    const name = who === "lead" ? "this" : "partner";
    const place = t[who];
    const part = document.createElement("select");
    part.className = `touch-${who}-part`;
    part.setAttribute("aria-label", `${name}: part`);
    for (const p of TOUCH_PARTS) part.append(new Option(`${name}: ${partLabel(p)}`, p));
    part.value = place.part;
    const face = document.createElement("select");
    face.className = `touch-${who}-face`;
    face.setAttribute("aria-label", `${name}: side`);
    for (const f of TOUCH_FACES) face.append(new Option(f, f));
    face.value = place.face;
    row.append(part, face, numberBox(place.along, `${name}: how far along`, `touch-${who}-along`));
  }
  row.append(numberBox(t.start, "starts (share of the clip)", "touch-start"), numberBox(t.end, "ends (share of the clip)", "touch-end"));
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "secondary";
  remove.textContent = "×";
  remove.setAttribute("aria-label", "Remove this touch");
  remove.addEventListener("click", () => {
    row.remove();
    touchKey = "edited";
  });
  row.append(remove);
  row.addEventListener("change", () => (touchKey = "edited"));
  $("char-contacts").append(row);
}
function renderContacts(list) {
  $("char-contacts").replaceChildren();
  for (const s of list) addTouchRow(parseTouch(s));
}
// The rows as `LEAD:PARTNER@START-END` (null when none).
function pickedContacts() {
  const out = [...$("char-contacts").querySelectorAll(".contact-row")].map((r) => {
    const v = (c) => r.querySelector(`.${c}`).value;
    const place = (who) => `${v(`touch-${who}-part`)}/${v(`touch-${who}-face`)}/${v(`touch-${who}-along`)}`;
    return `${place("lead")}:${place("partner")}@${v("touch-start")}-${v("touch-end")}`;
  });
  return out.length ? out : null;
}
async function readTouches() {
  const prompt = charText("motion");
  const partnerPrompt = $("char-partner-prompt").value.trim();
  if (!prompt || !partnerPrompt) throw new Error("describe both motions first");
  setStatus("Reading where the two touch…");
  const bytes = await runSealedJob({ kind: "character", model: $("model").value, part: "motion", prompt, describeOnly: true, pair: { partnerPrompt } }, "touches");
  const r = JSON.parse(new TextDecoder().decode(bytes));
  renderContacts(r.contacts || []);
  touchKey = touchDescriptions();
  setStatus(r.contacts?.length ? "Touches read: check them under Where they touch." : "The descriptions name no touch.");
}
$("char-touch-add").addEventListener("click", () => {
  addTouchRow({ lead: { part: "hand-r", face: "palm", along: 0.5 }, partner: { part: "chest", face: "back", along: 0.5 }, start: 0, end: 1 });
  touchKey = "edited";
});
$("char-touch-read").addEventListener("click", async () => {
  const btn = $("char-touch-read");
  btn.disabled = true;
  try {
    await readTouches();
  } catch (e) {
    setStatus(`Failed: ${e.message ?? e}`);
  } finally {
    btn.disabled = false;
  }
});
// The pair spec of a motion job (null when no partner is set up).
async function pickedPair() {
  const file = $("char-partner").files[0];
  const prompt = $("char-partner-prompt").value.trim();
  const contacts = pickedContacts();
  if (!file && !prompt && !contacts) return null;
  return { partner: file ? await fileToBase64(file) : null, partnerPrompt: prompt || null, contacts };
}
function parseWaypoints(text) {
  const out = [];
  for (const item of text.split(/[;\n]/).map((s) => s.trim()).filter(Boolean)) {
    const m = item.match(/^([^:]+):\s*([^,]+),\s*(.+)$/);
    const nums = m ? [m[1], m[2], m[3]].map(Number) : [];
    if (nums.length !== 3 || !nums.every(Number.isFinite)) {
      throw new Error(`path point "${item}": expected seconds: x, z`);
    }
    out.push({ seconds: nums[0], x: nums[1], z: nums[2] });
  }
  return out.length ? out : null;
}
// --- Items: what a character carries, each its own file -------------------------
// A character GLB keeps its document in the glTF's asset extras: the outfit
// (garments), the vault assets worn (props, hair, ...) and the motion clips.
// Each exports alone as an item file (JSON) to add to a character later.
const ITEM_VERSION = 1;
function characterDoc(bytes) {
  if (!isGlb(bytes)) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const len = view.getUint32(12, true);
  try {
    const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + len)));
    return json.asset?.extras?.thinferCharacter ?? null;
  } catch {
    return null;
  }
}
function saveItem(name, kind, body) {
  const a = document.createElement("a");
  const text = JSON.stringify({ thinferItem: ITEM_VERSION, kind, ...body }, null, 1);
  a.href = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  a.download = `${name.replace(/[^\w.-]+/g, "_")}.${kind}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
  log(`Exported ${a.download}`);
}
function renderItems(bytes) {
  const box = $("char-items");
  box.replaceChildren();
  const doc = characterDoc(bytes);
  box.hidden = !doc;
  if (!doc) return;
  const section = (title, rows, all) => {
    const h = document.createElement("div");
    h.className = "char-items-head";
    h.textContent = title;
    if (all) h.append(all);
    box.append(h);
    if (!rows.length) {
      const none = document.createElement("div");
      none.className = "hint";
      none.textContent = "none";
      box.append(none);
    }
    for (const [label, onExport] of rows) {
      const row = document.createElement("div");
      row.className = "char-item";
      const name = document.createElement("span");
      name.textContent = label;
      const button = (text, onClick) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "secondary";
        b.textContent = text;
        b.addEventListener("click", onClick);
        return b;
      };
      const actions = document.createElement("span");
      actions.className = "inline";
      const off = button("Take off now", () => takeOff(label));
      off.title = "Runs a job now: the character shown, without this (you stay on this step).";
      actions.append(button("Export", onExport), off);
      row.append(name, actions);
      box.append(row);
    }
  };
  const outfit = doc.outfit ?? [];
  let whole = null;
  if (outfit.length > 1) {
    whole = document.createElement("button");
    whole.type = "button";
    whole.className = "secondary";
    whole.textContent = "Export whole outfit";
    whole.addEventListener("click", () => saveItem("outfit", "outfit", { outfit }));
  }
  section(
    "Outfit",
    outfit.map((w) => [w.garment.name, () => saveItem(w.garment.name, "outfit", { outfit: [w] })]),
    whole,
  );
  section(
    "Props and assets",
    (doc.assets ?? []).map((a) => [a.name, () => saveItem(a.name, "asset", { asset: a })]),
  );
  section(
    "Motions",
    (doc.clips ?? []).map((c) => [c.name, () => saveItem(c.name, "clip", { clip: c })]),
  );
  box.append(windRow(doc.wind));
  if (outfit.length) box.append(clothRow(doc.cloth === true));
}
// Whether skirts and dresses hang as simulated cloth: shown, and changed by
// a job on the character shown (like the wind).
function clothRow(on) {
  const wrap = document.createElement("div");
  const head = document.createElement("div");
  head.className = "char-items-head";
  head.textContent = "Cloth";
  const row = document.createElement("div");
  row.className = "char-item";
  const label = document.createElement("label");
  const box = document.createElement("input");
  box.type = "checkbox";
  box.checked = on;
  label.append(box, " Simulated cloth (skirts and dresses hang in folds)");
  const apply = document.createElement("button");
  apply.type = "button";
  apply.className = "secondary";
  apply.textContent = "Apply";
  apply.title = "Re-run the character's clothing with cloth on or off (kept with the character).";
  const changed = () => {
    apply.disabled = box.checked === on;
  };
  box.addEventListener("change", changed);
  changed();
  apply.addEventListener("click", () => setCloth(box.checked));
  const controls = document.createElement("span");
  controls.className = "inline";
  controls.append(label, apply);
  row.append(controls);
  wrap.append(head, row);
  return wrap;
}
// The wind the hair and clothing move in: shown, and changed by a job that
// re-runs the character with it (nothing else changes).
const WIND_SPEEDS = [
  [0, "Still air"],
  [3, "Light breeze (3 m/s)"],
  [6, "Moderate breeze (6 m/s)"],
  [10, "Strong wind (10 m/s)"],
];
const WIND_FROM = [
  [0, "from the front"],
  [90, "from the left"],
  [180, "from behind"],
  [270, "from the right"],
];
function windRow(wind) {
  const wrap = document.createElement("div");
  const head = document.createElement("div");
  head.className = "char-items-head";
  head.textContent = "Wind";
  const row = document.createElement("div");
  row.className = "char-item";
  const select = (options, value, label) => {
    const s = document.createElement("select");
    s.setAttribute("aria-label", label);
    for (const [v, text] of options) s.add(new Option(text, String(v)));
    // A wind set elsewhere (the CLI) keeps its own value, listed as is.
    if (!options.some(([v]) => v === value)) s.add(new Option(`${value}`, String(value)));
    s.value = String(value);
    return s;
  };
  const speed = select(WIND_SPEEDS, wind?.speed ?? 0, "Wind speed");
  const from = select(WIND_FROM, wind?.from ?? 0, "Wind direction");
  const apply = document.createElement("button");
  apply.type = "button";
  apply.className = "secondary";
  apply.textContent = "Apply";
  apply.title = "Re-run the character's hair and clothing in this wind (kept with the character; Still air turns it off).";
  const changed = () => {
    apply.disabled = Number(speed.value) === (wind?.speed ?? 0) && (Number(speed.value) === 0 || Number(from.value) === (wind?.from ?? 0));
    from.disabled = Number(speed.value) === 0;
  };
  speed.addEventListener("change", changed);
  from.addEventListener("change", changed);
  changed();
  apply.addEventListener("click", () => setWind(Number(speed.value), Number(from.value)));
  const controls = document.createElement("span");
  controls.className = "inline";
  controls.append(speed, from, apply);
  row.append(controls);
  wrap.append(head, row);
  return wrap;
}
// A one-shot wind change (set here, taken by the next generate()).
let windRequest = null;
function setWind(speed, from) {
  windRequest = { speed, from };
  onShown("");
}
// A one-shot cloth change (set here, taken by the next generate()).
let clothRequest = null;
function setCloth(on) {
  clothRequest = on;
  onShown("");
}
// Take `name` off the shown character: an assets job on it, nothing else.
function takeOff(name) {
  onShown(name);
}
// Run an assets job on the shown character (taking `remove` off, or a
// one-shot change set before), then put the page back as it was: the step
// the user was on and "Use the character shown" as they left it.
function onShown(remove) {
  const back = {
    model: $("model").value,
    chain: $("char-chain").checked,
    remove: $("char-remove").value,
    picks: [...document.querySelectorAll(".asset-pick")].filter((cb) => cb.checked),
  };
  $("model").value = charModel("asset");
  applyModel();
  $("char-chain").checked = true;
  applyCharacter($("model").value);
  $("char-remove").value = remove;
  $("char-item-files").value = "";
  for (const cb of document.querySelectorAll(".asset-pick")) cb.checked = false;
  void generate().finally(() => {
    $("model").value = back.model;
    applyModel();
    $("char-chain").checked = back.chain;
    applyCharacter(back.model);
    $("char-remove").value = back.remove;
    for (const cb of back.picks) cb.checked = true;
  });
}
// A binary glTF: its "glTF" magic and room for the header.
const isGlb = (b) => b.byteLength >= 20 && b[0] === 0x67 && b[1] === 0x6c && b[2] === 0x54 && b[3] === 0x46;
async function showCharacter(bytes) {
  currentCharacterBytes = bytes;
  const out = $("character-out");
  out.hidden = false;
  viewer?.dispose();
  viewer = null;
  const { show } = await import("./viewer.js");
  viewer = await show(out, bytes, $("char-clips"), $("char-play"), $("char-still"), $("char-quality"));
  $("char-bvh").hidden = $("char-clips").hidden;
  renderItems(bytes);
  applyCharacter($("model").value);
}

// A one-shot export job (set by the button, taken by the next generate()):
// the shown character's selected clip as a file, not a new character.
let exportRequest = null;
$("char-bvh").addEventListener("click", () => {
  const clip = $("char-clips").selectedOptions[0]?.textContent ?? null;
  exportRequest = { format: "bvh", clip };
  void generate();
});

function applyModel() {
  const model = $("model").value;
  const kind = $("kind").value;
  const clone = kind === "audio" && VOICE_CLONE_MODELS.has(model);
  const sound = isSound(kind, model);
  $("instruct-row").hidden = clone || sound;
  $("voice-row").hidden = !clone;
  $("ref-text-row").hidden = !clone;
  for (const el of document.querySelectorAll(".speech-only")) el.hidden = sound;
  for (const el of document.querySelectorAll(".sound-only")) el.hidden = !sound;
  if (kind === "audio") $("prompt-label").textContent = sound ? "Sound to make" : "Text to speak";
  if (kind === "music") {
    const ace = isAceStep(model);
    $("music-reference-row").hidden = !ace;
    // A cover or repaint follows its source song: no plan.
    const source = ace && $("music-source").files.length > 0;
    const repaint = source && $("music-source-use").value === "repaint";
    $("music-source-row").hidden = !ace;
    $("music-source-use-row").hidden = !source;
    $("music-repaint-start-row").hidden = !repaint;
    $("music-repaint-end-row").hidden = !repaint;
    $("music-plan-row").hidden = !ace || source;
    $("music-keep-caption-row").hidden = !ace || source || !$("music-plan").checked;
    $("music-guidance-row").hidden = ace;
    $("music-steps").placeholder = ace ? "8 (model default)" : "30 (model default)";
    $("music-steps").max = ace ? "20" : "100";
    $("music-seconds").max = ace ? "600" : "360";
  }
  const edit = kind === "image" && isEditModel(model);
  const multiImage = kind === "image" && isMultiImageModel(model);
  // The causal Hunyuan TI2V optionally animates a first-frame image: same
  // picker as the image-edit models, but NOT required (no image = text-only).
  // FastH3-Trim / MiniMax-H3 take it as an FL2VA first frame; the Ref2VA
  // models as a pinned first frame (<Picture 1>, the references after it).
  const i2v =
    kind === "video" &&
    (isHunyuanI2vModel(model) || isLtxRapid(model) || isMinimaxFl2va(model) || takesRefs(model));
  $("input-image-row").hidden = !edit && !i2v;
  refreshCurrentImageOption();
  // Frame-0 strength: ltx2-rapid I2V only (optional image, so always visible for
  // rapid; server ignores it when no image is sent).
  $("strength-row").hidden = !(kind === "video" && isLtxRapid(model));
  // FastH3-Omni / Qwen-Image-2.1 reference images (optional; the prompt names
  // them). A list over the new model's cap keeps its first images.
  const omni = kind === "video" && takesRefs(model);
  $("ref-images-row").hidden = !omni && !multiImage && !edit;
  $("ref-audios-row").hidden = !omni;
  $("ref-image-size-row").hidden = !omni;
  $("ref-crop-row").hidden = !omni;
  refImages.splice(maxRefImages());
  renderRefImages();
  // Face swap consumes a source FACE image + a target VIDEO instead of a text
  // prompt; reveal those uploaders and drop the rows that do not apply.
  const faceSwap = kind === "face-swap";
  const dreamid = faceSwap && isDreamidModel(model);
  const hyperswap = faceSwap && !dreamid;
  $("source-image-row").hidden = !faceSwap;
  $("source-image").required = faceSwap;
  $("input-video-row").hidden = !faceSwap;
  $("input-video").required = faceSwap;
  // Mask compositing options are HyperSwap-path-only (DreamID-V has its own mask).
  $("occlusion-mask-row").hidden = !hyperswap;
  $("hyperswap-mask-row").hidden = !hyperswap;
  $("enhance-row").hidden = !hyperswap;
  // Full-precision (bf16 vs default Q8) toggle: only the bf16-source Z-Image
  // variant. GGUF variants are already quantized.
  $("full-precision-row").hidden = !(kind === "image" && isBf16Model(model));
  $("input-aspect-row").hidden = !multiImage;
  $("detect-stride-row").hidden = !hyperswap;
  $("bitrate-scale-row").hidden = !hyperswap;
  $("trim-start-row").hidden = !faceSwap;
  $("trim-end-row").hidden = !faceSwap;
  // Characters: each design area (tab) has its own description box.
  setLabeledHidden("prompt", faceSwap || kind === "character");
  $("prompt").required = !faceSwap && kind !== "character";
  setLabeledHidden("model", kind === "character");
  if (kind === "character") applyCharacter(model);
  $("guide-scale-row").hidden = !dreamid; // DreamID-V image-CFG guidance scale
  $("cfg-every-row").hidden = !dreamid;
  $("face-crop-row").hidden = !dreamid;
  // HyperSwap output tracks the input clip: no size / seed. DreamID-V keeps size
  // (its working resolution) and seed. Neither has a free-form duration.
  setLabeledHidden("preset", hyperswap);
  setLabeledHidden("width", hyperswap);
  setLabeledHidden("height", hyperswap);
  setLabeledHidden("seed", hyperswap);
  setLabeledHidden("duration", faceSwap);
  // Audio toggle + upscale toggle are LTX-only (Wan models are silent and have
  // no two-stage upscale path).
  const isLtxVideo = kind === "video" && isLtxModel(model);
  const rapid = isLtxRapid(model);
  // Audio is joint-AV for ALL LTX lines now, incl. rapid: its 19B DiT denoises the
  // audio stream too, decoded by the shared audio VAE + a plain-HiFiGAN vocoder
  // (16kHz). Upscale (two-stage) is 22B-only -- rapid ships no spatial upscaler.
  // MiniMax-H3 is joint-AV too, so it takes the Audio toggle -- but none of the
  // LTX-specific upscale / HQ-audio / encoder-quant knobs apply to it.
  const isMinimax = kind === "video" && isMinimaxModel(model);
  $("audio-row").hidden = !isLtxVideo && !isMinimax;
  // RelayVSR super-resolution runs on the H3 family's finished video.
  $("super-res-row").hidden = !isMinimax;
  $("last-frame-row").hidden = !isMinimax;
  $("upscale-row").hidden = !isLtxVideo || rapid;
  // HQ audio (finer denoise) applies to EVERY LTX line: the coarse distilled
  // sigma jumps under-resolve the joint audio residual on all of them. It refines
  // the single-stage schedule for rapid and BOTH stage schedules for the 22B
  // two-stage path. (It was rapid-only here, which made it dead for the 22B line
  // -- the one place speech gibberish is worst.)
  $("audio-hq-row").hidden = !isLtxVideo;
  // Text-encoder quant (q8/q4) is an LTX knob (shared Gemma encoder); rapid uses
  // the same encoder, so keep it for rapid too.
  $("encoder-row").hidden = !isLtxVideo;
  // Two-stage is the in-distribution path for the 22B LTX (the widescreen default
  // OOMs single-stage and low-res single-stage is OOD), so default it on there;
  // the user can still uncheck it for a fast low-res single-stage preview. rapid
  // is force-single-stage in the executor, so keep it off.
  $("upscale").checked = isLtxVideo && !rapid;
  // The tiny/full VAE choice does not apply to LTX (own full VAE) or to
  // Wan2.2-A14B (full Wan2.1 VAE only, no tiny path), so hide it rather than show
  // a misleading "Tiny VAE" default those models ignore. Hunyuan 1.5 HAS both (a
  // TAEHV tiny default + the conv3d full VAE), so it keeps the dropdown.
  const isWan22 = kind === "video" && isWan22Model(model);
  const isAnyflow = kind === "video" && isAnyflowModel(model);
  const isHunyuan = kind === "video" && isHunyuanModel(model);
  // AnyFlow keeps the dropdown: tiny = taew2_1 (Wan2.1 z16), full = the real
  // Wan2.1 VAE (parity path).
  $("vae-row").hidden = isLtxVideo || isWan22 || faceSwap;
  // The Hunyuan-tuned tiny VAE is a Hunyuan-only checkpoint; only offer it there.
  // If a non-Hunyuan model is selected while it was chosen, fall back to tiny.
  $("vae-opt-tiny-ft").hidden = !isHunyuan;
  if (!isHunyuan && $("vae").value === "tiny-ft") $("vae").value = "tiny";
  // MiniMax-H3 / FastH3 decode with FastVideo's NVFP4 decoder by default (the
  // server falls back to their fp16 VAE off Blackwell); "full" = that fp16 VAE,
  // "nvfp4-fast" = the 8-layer one. The tiny VAEs do not apply to them.
  $("vae-opt-tiny").hidden = isMinimax;
  $("vae-opt-nvfp4").hidden = !isMinimax;
  $("vae-opt-nvfp4-fast").hidden = !isMinimax;
  const vae = $("vae").value;
  if (isMinimax && (vae === "tiny" || vae === "tiny-ft")) $("vae").value = "nvfp4";
  if (!isMinimax && vae.startsWith("nvfp4")) $("vae").value = "tiny";
  // INT8 attention applies to the MiniMax-H3 family (FastH3's sparse attention,
  // the GGUF models' dense attention).
  $("attn-row").hidden = !(kind === "video" && isMinimaxModel(model));
  $("vae-encode-f32-row").hidden = $("attn-row").hidden;
  // The MiniMax-H3 GGUF models run INT8 GEMMs by default (not FastH3's NVFP4
  // block); this opts out.
  $("bf16-gemm-row").hidden = !(kind === "video" && isMinimaxGgufModel(model));
  // LTX runs a fixed distilled schedule (8 steps single-stage, or 8 + 3 = 11 when
  // upscaling), Wan2.2-A14B a fixed 4-step LightX2V distill, and Hunyuan 1.5 a
  // fixed lightx2v 4-step flow-match schedule; all ignore the steps/sampler knobs,
  // so hide the field for them.
  // MiniMax-H3 runs the lightx2v 4-step turbo distillation, which is a REQUIRED
  // part of its run path (the base checkpoint needs ~50 steps), so its step
  // count is fixed too.
  // FastWan2.1-1.3B runs its fixed DMD 3-step schedule (the server default
  // sampler for it), so steps do not apply either.
  const isFastwan21 = kind === "video" && isFastwan21Model(model);
  const fixedImageSteps = kind === "image" && model === "qwen-image-2.1-turbo";
  $("steps-row").hidden =
    isLtxVideo || isWan22 || isHunyuan || hyperswap || isMinimax || isFastwan21 || fixedImageSteps;
  // AnyFlow is ANY-step; DreamID-V runs a 16-step distill. Both exceed the FastWan
  // 1..=8 cap, so lift the max for them (else the pre-filled default is invalid and
  // the browser blocks Generate).
  if (isAnyflow || dreamid) {
    $("steps").max = "";
  }
  // Temporal attention window is a video-DiT perf knob: Wan2.2-14B long clips,
  // AnyFlow-14B (same Wan backbone), and Hunyuan 1.5 (joint windowed attention --
  // image queries see ±W latent frames + all text). 0 = full attention. Wan ships
  // an eyeballed W=3 default; Hunyuan and AnyFlow default to FULL attention
  // (blank field): W=3 broke multi-subject coherence on Hunyuan (second-cat spawn
  // at latent frame ~14, 2026-07-01 eyeball), so it is opt-in pending eyeballs.
  $("attn-window-row").hidden = !isWan22 && !isAnyflow && !(isHunyuan && !i2v);
  $("attn-window").value = isWan22 ? "3" : "";
  // Prompt rewrite (Hunyuan + ltx2-rapid): both are trained on detailed
  // captions, so the "Enhance prompt" toggle is on by default and shown for
  // them. The rewriter-model picker (Fast 4B / Full 8B) rides alongside it.
  // On Hunyuan TI2V the rewriter applies to text-only runs (skipped server-side
  // when an image is attached), so the toggle stays visible.
  const canRewrite = isHunyuan || rapid;
  $("rewrite-row").hidden = !canRewrite;
  $("rewrite-quality-row").hidden = !canRewrite;
  // Adapter (LoRA) vault: only image models that support adapters. Clear any
  // rendered list on a model switch so a stale other-model list can't linger
  // (adapters are per-model, so a fresh List is required after switching).
  // Characters use the same vault for their assets (any part: a character
  // wearing vault assets needs the password for every later part).
  const adapters = supportsAdapters(kind, model) || kind === "character";
  $("adapters-section").hidden = !adapters;
  $("adapters-title").textContent = kind === "character" ? "Vault assets (MakeHuman)" : "Adapters (LoRA)";
  $("adapters-refresh").textContent = kind === "character" ? "Open vault" : "List adapters";
  if (adapters) {
    $("adapters-list").replaceChildren();
    $("adapters-status").textContent = "";
  }
  $("library").hidden = kind !== "character";
  // Coopmat (tensor-core) only accelerates the Wan-family video DiT hot path; it
  // is inert for image, face-swap, LTX (own pipeline), and Hunyuan. Hide the
  // toggle where it does nothing rather than show a dead control. (The
  // /capabilities probe separately disables it on GPUs without support.)
  const usesCoopmat = kind === "video" && !isLtxModel(model) && !isHunyuanModel(model);
  const coopRow = $("coopmat-row");
  if (coopRow) coopRow.hidden = !usesCoopmat;
  populateSize(kind, model);
  // Steps default is per-model (mirrors the server): the 4-step distilled image
  // models start at 4, everything else at the kind default. LTX ignores steps
  // (fixed two-stage schedule); the field is hidden there.
  $("steps").value = MODEL_STEPS[model] ?? (STEPS[kind] ?? STEPS.video).value;
  // Show the real per-model default in the duration PLACEHOLDER (blank field ->
  // the server uses this default; typing overrides). Clear any value carried
  // over from a previous model so blank truly means "use the shown default".
  $("duration").value = "";
  refreshDurationPlaceholder();
  refreshDimsWarning();
}
$("model").addEventListener("change", applyModel);
$("music-plan").addEventListener("change", applyModel);
$("music-source").addEventListener("change", applyModel);
$("music-source-use").addEventListener("change", applyModel);

// The LTX default clip length is resolution-derived on the server
// (min(121, ltx_max_frames(w,h))): the 8GB activation envelope caps frames at
// high res, but low res (e.g. 512x320) fits the full 121f/~5s. Mirror that here
// so the blank-field placeholder tracks the SELECTED dims, not a static figure
// (a static "2s" was only right at the 1280x704 widescreen default). fps 24,
// VAE temporal factor 8, /32 latent grid, LTX_MAX_LATENT_CELLS 6300.
const ltxDefaultSeconds = (w, h) => {
  const cellsPerFrame = Math.max(1, Math.floor(h / 32)) * Math.max(1, Math.floor(w / 32));
  const maxFLat = Math.max(1, Math.floor(6300 / cellsPerFrame));
  const framesCap = 8 * (maxFLat - 1) + 1;
  const frames = Math.min(121, framesCap);
  return Math.round((frames / 24) * 10) / 10;
};
// MiniMax-H3 mirror of the server's row budget (`max_fitting_frames`): the
// longest 17n+5 clip whose packed rows (a 256-row prompt reserve + video
// (5n+2) x (h/32)(w/32) + 2 audio rows per 40 Hz latent) fit the model's row
// limit. `def` caps at the model default (a blank field), `max` at H3's ~15s
// design length as the server renders it (a 15s request rounds up the 17n+5
// grid to 362 frames, 15.1s). Seconds, or null.
const H3_MAX_FRAMES = 362;
const h3Seconds = (model, w, h) => {
  const fasth3 = isFastH3Model(model);
  const rowLimit = fasth3 ? 73728 : 16384;
  const perFrame = Math.floor(h / 32) * Math.floor(w / 32);
  const fit = (cap) => {
    let best = null;
    for (let n = 0; 17 * n + 5 <= cap; n++) {
      const frames = 17 * n + 5;
      const audio = 2 * Math.round((frames / 24) * 40);
      if (256 + (5 * n + 2) * perFrame + audio > rowLimit) break;
      best = frames;
    }
    return best == null ? null : Math.round((best / 24) * 10) / 10;
  };
  return { def: fit(fasth3 ? 124 : 56), max: fit(H3_MAX_FRAMES) };
};
function refreshDurationPlaceholder() {
  const model = $("model").value;
  if ($("kind").value !== "video") {
    $("duration").placeholder = "(seconds)";
    return;
  }
  const [w, h] = [Number($("width").value), Number($("height").value)];
  if (isMinimaxModel(model)) {
    const { def, max } = h3Seconds(model, w, h);
    // FL2VA models chain clips past one clip's length (each from the last frame).
    const past = isMinimaxFl2va(model) ? `; longer chains ${max}s clips` : `, max ${max}s`;
    $("duration").placeholder = def != null ? `${def}s (default${past})` : "too large";
    return;
  }
  const dur = isLtxModel(model) ? ltxDefaultSeconds(w, h) : VIDEO_DURATION[model];
  $("duration").placeholder = dur != null ? `${dur}s (default)` : "(seconds)";
}

// Show the adherence caveat whenever the chosen LTX dims fall under the floor.
// Mirrors the server-side warning in `request.rs::resolve_ltx` -- the server
// still warns on the job itself, but by then the user has already committed to a
// multi-minute run, so say it while the choice is still being made.
function refreshDimsWarning() {
  const el = $("dims-warning");
  const model = $("model").value;
  const w = Number($("width").value);
  const h = Number($("height").value);
  const under =
    $("kind").value === "video" &&
    isLtxModel(model) &&
    !isLtxRapid(model) &&
    w > 0 &&
    h > 0 &&
    !ltxDimsHoldAdherence(w, h);
  el.hidden = !under;
  if (under) {
    el.textContent =
      "Below the 768x512 prompt-adherence floor (needs both 393216+ pixels and " +
      "a short side of 512+). The clip will still look clean, but the SCENE is " +
      "what degrades: backgrounds thin out, then dissolve, then get replaced by " +
      "an unrelated setting, while the subject survives. It also drifts from " +
      "photoreal toward cartoon. Going lower gets you a LONGER clip, not a " +
      "materially faster one - the frame cap grows as the dims shrink, so the " +
      "clip lengthens and eats most of the saving.";
  }
}

// Picking a preset fills the dims; typing dims that match no preset flips the
// dropdown to "Custom" (hand-typed dims are always honored).
$("preset").addEventListener("change", () => {
  const v = $("preset").value;
  if (v === "custom") return;
  const [w, h] = v.split("x");
  $("width").value = w;
  $("height").value = h;
});
const syncPresetToDims = () => {
  const v = `${$("width").value}x${$("height").value}`;
  const sel = $("preset");
  sel.value = [...sel.options].some((o) => o.value === v) ? v : "custom";
};
$("width").addEventListener("input", syncPresetToDims);
$("height").addEventListener("input", syncPresetToDims);
// LTX's default clip length depends on the selected dims -> refresh the
// duration placeholder when either the preset or a typed dim changes.
$("preset").addEventListener("change", refreshDurationPlaceholder);
$("width").addEventListener("input", refreshDurationPlaceholder);
$("height").addEventListener("input", refreshDurationPlaceholder);
$("preset").addEventListener("change", refreshDimsWarning);
$("width").addEventListener("input", refreshDimsWarning);
$("height").addEventListener("input", refreshDimsWarning);

applyKind();

// Grey out the coopmat toggle on a server whose GPU can't accelerate it. Best
// effort: on any error (older server without /capabilities, auth not yet set)
// leave the toggle as-is (the server falls back gracefully regardless).
async function refreshCapabilities() {
  try {
    const resp = await fetch("capabilities", { headers: authHeaders() });
    if (!resp.ok) return;
    const caps = await resp.json();
    if (!caps.coopmat) {
      const cb = $("coopmat");
      cb.checked = false;
      cb.disabled = true;
      const row = $("coopmat-row");
      if (row) row.title = "This server's GPU has no tensor-core (coopmat) support.";
    }
  } catch {
    /* leave the toggle interactive; the backend degrades gracefully */
  }
}
refreshCapabilities();

// Checked character assets as wire refs (null when none).
function pickedAssets() {
  const picks = [...document.querySelectorAll(".asset-pick")].filter((cb) => cb.checked);
  const ground = $("char-held-ground").checked;
  const pair = $("char-held-pair").checked;
  const hex = $("char-asset-tint").value;
  const tint = $("char-asset-tint-on").checked ? [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) : null;
  return picks.length ? picks.map((cb) => ({ id: cb.dataset.id, item: cb.dataset.item, ground, pair, tint })) : null;
}
// The asset tab's summary of the vault items ticked (they live in the vault
// panel further down the page).
function renderPicks() {
  const names = [...document.querySelectorAll(".asset-pick")].filter((cb) => cb.checked).map((cb) => cb.labels[0]?.textContent ?? cb.dataset.item);
  $("char-picks").textContent = names.length ? names.join(", ") : "None picked.";
}
document.addEventListener("change", (e) => {
  if (e.target instanceof HTMLInputElement && e.target.classList.contains("asset-pick")) renderPicks();
});
$("char-picks-open").addEventListener("click", () => {
  const panel = $("adapters-section");
  panel.open = true;
  panel.scrollIntoView({ behavior: "smooth", block: "start" });
  if (!document.querySelector(".asset-pick")) $("vault-password").focus();
});
// "a, b" -> ["a", "b"] (null when empty).
function splitNames(text) {
  const out = text.split(/[,;\n]/).map((s) => s.trim()).filter(Boolean);
  return out.length ? out : null;
}

// --- adapter (LoRA) vault -----------------------------------------------------
// All three ops POST JSON to same-origin serve endpoints (through authHeaders,
// like the job calls) carrying the vault password. The server holds no key; the
// password unlocks the model's adapters for this call only.
function renderAdapters(adapters) {
  const box = $("adapters-list");
  box.replaceChildren();
  if (!adapters.length) {
    box.textContent = "No adapters stored for this model yet.";
    return;
  }
  if ($("kind").value === "character") {
    renderAssets(box, adapters);
    renderPicks();
    return;
  }
  for (const a of adapters) {
    const row = document.createElement("div");
    row.className = "adapter-item";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "adapter-pick";
    cb.dataset.id = a.id;
    cb.id = `adapter-${a.id}`;
    const label = document.createElement("label");
    label.htmlFor = cb.id;
    label.textContent = `${a.name} (${(a.size / (1024 * 1024)).toFixed(1)} MB)`;
    const weight = document.createElement("input");
    weight.type = "text";
    weight.inputMode = "decimal";
    weight.className = "adapter-weight";
    weight.dataset.id = a.id;
    weight.value = a.extra?.weight ?? "1.0";
    weight.size = 4;
    weight.title = "Blend weight for this adapter";
    const rm = document.createElement("button");
    rm.type = "button";
    rm.textContent = "✕";
    rm.title = "Remove from the vault";
    rm.addEventListener("click", () => void removeAdapter(a.id, a.name));
    row.append(cb, label, weight, rm);
    box.append(row);
  }
}

// Character vault entries: one checkbox per asset in each entry (a pack
// lists many; their paths ride in the entry's encrypted settings).
function renderAssets(box, entries) {
  for (const a of entries) {
    const items = (a.extra?.items ?? "").split("\n").filter(Boolean);
    const head = document.createElement("div");
    head.className = "adapter-item";
    const title = document.createElement("span");
    title.textContent = `${a.name} (${(a.size / (1024 * 1024)).toFixed(1)} MB)`;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.textContent = "✕";
    rm.title = "Remove from the vault";
    rm.addEventListener("click", () => void removeAdapter(a.id, a.name));
    head.append(title, rm);
    box.append(head);
    for (const item of items) {
      const row = document.createElement("div");
      row.className = "adapter-item asset-item";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.className = "asset-pick";
      cb.dataset.id = a.id;
      cb.dataset.item = item;
      cb.id = `asset-${a.id}-${item}`;
      const label = document.createElement("label");
      label.htmlFor = cb.id;
      label.textContent = item.split("/").pop().replace(/\.[^.]+$/, "");
      label.title = item;
      row.append(cb, label);
      box.append(row);
    }
    // Library assets under a license that asks for credit carry it.
    if (a.extra?.credit && a.extra?.license && a.extra.license.toUpperCase() !== "CC0") {
      const credit = document.createElement("div");
      credit.className = "hint";
      credit.textContent = `Credit: ${a.extra.credit}`;
      box.append(credit);
    }
  }
}

// --- MakeHuman library ---------------------------------------------------------
// The index is public and fetched per search (the server keeps no copy); the
// page keeps the last one while it is open. Thumbnails come through the
// server (the page's CSP allows no remote images) as blob: URLs.
let libraryIndex = null;
const libraryBlobs = [];

async function searchLibrary() {
  const status = $("library-status");
  status.textContent = libraryIndex ? "Searching…" : "Loading the library…";
  try {
    if (!libraryIndex) {
      const resp = await fetch("character/library", { headers: authHeaders() });
      if (!resp.ok) throw new Error(await errorText(resp));
      libraryIndex = await resp.json();
    }
    const words = $("library-query").value.toLowerCase().split(/\s+/).filter(Boolean);
    const kind = $("library-kind").value;
    const license = $("library-license").value;
    const matching = libraryIndex.filter((e) => {
      if (kind && e.kind !== kind) return false;
      const hay = `${e.title} ${e.category} ${e.author} ${e.description}`.toLowerCase();
      return words.every((w) => hay.includes(w));
    });
    const hits = license ? matching.filter((e) => e.license.toUpperCase() === license) : matching;
    renderLibrary(hits.slice(0, 48));
    // A license filter hiding every match says so (a bare 0 read as "nothing exists").
    const others = matching.length - hits.length;
    const hidden = others > 0 ? ` (${others} more under other licenses: set License to "any")` : "";
    status.textContent = `${hits.length} match(es)${hits.length > 48 ? ", first 48" : ""}${hidden}.`;
  } catch (e) {
    status.textContent = `Failed: ${e.message ?? e}`;
  }
}

function renderLibrary(entries) {
  for (const u of libraryBlobs.splice(0)) URL.revokeObjectURL(u);
  const box = $("library-results");
  box.replaceChildren();
  $("library-detail").replaceChildren();
  $("library-detail").hidden = true;
  for (const e of entries) {
    // The whole card opens its details; adding happens there, after seeing them.
    const card = document.createElement("button");
    card.type = "button";
    card.className = "library-card";
    const img = document.createElement("img");
    img.alt = "";
    const title = document.createElement("span");
    title.className = "title";
    title.textContent = e.title;
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = `${e.category || e.kind} · ${e.license}`;
    card.append(img, title, meta);
    card.addEventListener("click", () => {
      for (const c of box.children) c.classList.toggle("selected", c === card);
      showLibraryDetail(e);
    });
    box.append(card);
    if (e.thumb) void loadThumb(img, e.thumb);
  }
}

// What each file role brings, in words (roles not listed show as named).
const LIBRARY_PARTS = {
  mhclo: "fitted mesh",
  mhmat: "material",
  diffuse: "color texture",
  normals: "normal map",
  bump: "bump map",
  glossy: "gloss map",
  field_optional_roughness_map_tex: "roughness map",
};

function showLibraryDetail(e) {
  const box = $("library-detail");
  box.replaceChildren();
  box.hidden = false;
  const img = document.createElement("img");
  img.alt = "";
  const title = document.createElement("h3");
  title.textContent = e.title;
  const facts = document.createElement("dl");
  const fact = (label, value) => {
    if (!value) return;
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    facts.append(dt, dd);
  };
  fact("Type", e.category ? `${e.category} (${e.kind})` : e.kind);
  fact("By", e.author);
  fact("License", e.license.toUpperCase() === "CC0" ? "CC0 (no credit needed)" : `${e.license} (credit: "${e.title}" by ${e.author})`);
  fact("Updated", e.changed);
  fact("Made for", e.compatibility && `MakeHuman ${e.compatibility}`);
  const parts = (e.parts ?? []).filter((p) => !["thumb", "render", "obj"].includes(p)).map((p) => LIBRARY_PARTS[p] ?? p);
  fact("Comes with", parts.join(", "));
  const desc = document.createElement("p");
  desc.className = "description";
  desc.textContent = e.description ?? "";
  desc.hidden = !e.description;
  const add = document.createElement("button");
  add.type = "button";
  add.className = "secondary";
  add.textContent = "Add to vault";
  add.addEventListener("click", () => void addFromLibrary(e, add));
  box.append(img, title, facts, desc, add);
  const src = e.preview ?? e.thumb;
  if (src) void loadThumb(img, src);
  box.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

async function loadThumb(img, url) {
  try {
    const resp = await fetch(`character/library/thumb?url=${encodeURIComponent(url)}`, { headers: authHeaders() });
    if (!resp.ok) return;
    const blobUrl = URL.createObjectURL(await resp.blob());
    libraryBlobs.push(blobUrl);
    img.src = blobUrl;
  } catch {
    // A missing thumbnail leaves the placeholder.
  }
}

async function addFromLibrary(entry, btn) {
  const password = vaultPassword();
  if (!password) {
    $("library-status").textContent = "Enter the vault password first.";
    return;
  }
  btn.disabled = true;
  $("library-status").textContent = `Fetching "${entry.title}"…`;
  try {
    const resp = await vaultFetch("vault/adapters/add", { model: ASSET_VAULT, library: entry.id, password });
    const info = await resp.json();
    const credit = entry.license.toUpperCase() !== "CC0" ? ` Credit: "${entry.title}" by ${entry.author} (${entry.license}).` : "";
    $("library-status").textContent = `Added "${info.name}".${credit}`;
    await listAdapters();
  } catch (e) {
    $("library-status").textContent = `Add failed: ${e.message ?? e}`;
  } finally {
    btn.disabled = false;
  }
}

// The vault password from the adapters section (kept in memory only).
const vaultPassword = () => $("vault-password").value;
// The vault model the section works on: the chosen model's adapters, or the
// character assets.
const vaultModel = () => ($("kind").value === "character" ? ASSET_VAULT : $("model").value);

async function vaultFetch(path, body) {
  const resp = await fetch(path, {
    method: "POST",
    headers: authHeaders({ "content-type": "application/json" }),
    body: JSON.stringify(body),
  });
  if (!resp.ok) throw new Error(await errorText(resp));
  return resp;
}

async function listAdapters() {
  const password = vaultPassword();
  if (!password) {
    $("adapters-status").textContent = "Enter the adapter password first.";
    return;
  }
  $("adapters-status").textContent = "Loading…";
  try {
    const resp = await vaultFetch("vault/adapters/list", { model: vaultModel(), password });
    const { adapters } = await resp.json();
    renderAdapters(adapters);
    $("adapters-status").textContent = `${adapters.length} adapter(s).`;
  } catch (e) {
    $("adapters-status").textContent = `Failed: ${e.message ?? e}`;
  }
}

async function addAdapter() {
  const password = vaultPassword();
  const url = $("adapter-url").value.trim();
  if (!password) {
    $("adapters-status").textContent = "Enter the adapter password first.";
    return;
  }
  if (!url) {
    $("adapters-status").textContent = "Enter a download URL.";
    return;
  }
  const body = { model: vaultModel(), url, password };
  const token = $("adapter-token").value.trim();
  if (token) body.token = token;
  const name = $("adapter-name").value.trim();
  if (name) body.name = name;
  const weight = floatOrNull($("adapter-weight").value);
  if (weight !== null) body.weight = weight;

  const btn = $("adapter-add-btn");
  btn.disabled = true;
  $("adapters-status").textContent = "Downloading + encrypting…";
  try {
    const resp = await vaultFetch("vault/adapters/add", body);
    const info = await resp.json();
    $("adapter-url").value = "";
    $("adapter-token").value = "";
    $("adapter-name").value = "";
    $("adapter-weight").value = "";
    $("adapters-status").textContent = `Added "${info.name}".`;
    await listAdapters();
  } catch (e) {
    $("adapters-status").textContent = `Add failed: ${e.message ?? e}`;
  } finally {
    btn.disabled = false;
  }
}

async function removeAdapter(id, name) {
  const password = vaultPassword();
  if (!password) {
    $("adapters-status").textContent = "Enter the adapter password first.";
    return;
  }
  if (!globalThis.confirm(`Remove "${name}" from the vault? This cannot be undone.`)) return;
  try {
    await vaultFetch("vault/adapters/remove", { model: $("model").value, id, password });
    $("adapters-status").textContent = `Removed "${name}".`;
    await listAdapters();
  } catch (e) {
    $("adapters-status").textContent = `Remove failed: ${e.message ?? e}`;
  }
}

// The vault fields sit inside the generate form visually but belong to their
// own forms (`form=` attributes; HTML forbids nesting), so Enter in them submits
// the vault action, never a generation.
$("vault-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  void listAdapters();
});
$("adapter-add-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  void addAdapter();
});
$("library-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  void searchLibrary();
});

// --- spec building ------------------------------------------------------------
const intOrNull = (v) => {
  const s = String(v).trim();
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? Math.trunc(n) : null;
};
const floatOrNull = (v) => {
  const s = String(v).trim();
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
};

async function buildSpec(jobKey, exporting, wind) {
  const kind = $("kind").value;
  if (exporting) {
    if (!currentCharacterBytes) throw new Error("no character shown to export from");
    return {
      kind: "character",
      characterUpload: await uploadBytes(currentCharacterBytes, jobKey, "character"),
      clipName: exporting.clip,
      export: exporting.format,
    };
  }
  const seed = intOrNull($("seed").value);
  const width = intOrNull($("width").value);
  const height = intOrNull($("height").value);
  const model = $("model").value;
  // Face swap: source FACE image (small, base64 in the job body) + target
  // VIDEO (streamed to /uploads, referenced by id). No prompt. HyperSwap takes
  // its compositing options; DreamID-V its size / seed / steps / guidance.
  if (kind === "face-swap") {
    const face = $("source-image").files[0];
    const vid = $("input-video").files[0];
    if (!face) throw new Error("choose a source face image");
    if (!vid) throw new Error("choose a target video (mp4)");
    const spec = {
      kind: "faceSwap",
      model,
      sourceImageB64: await fileToBase64(face),
      inputVideoUpload: await uploadMedia(vid, jobKey, "video"),
      startSecs: floatOrNull($("trim-start").value),
      endSecs: floatOrNull($("trim-end").value),
    };
    if (isDreamidModel(model)) {
      return {
        ...spec,
        width,
        height,
        seed,
        steps: intOrNull($("steps").value),
        guideScale: floatOrNull($("guide-scale").value),
        cfgEvery: intOrNull($("cfg-every").value) ?? 1,
        faceCrop: $("face-crop").checked,
      };
    }
    return {
      ...spec,
      occlusionMask: $("occlusion-mask").checked,
      hyperswapMask: $("hyperswap-mask").checked,
      enhance: $("enhance").checked,
      detectStride: intOrNull($("detect-stride").value) ?? 1,
      bitrateScale: floatOrNull($("bitrate-scale").value) ?? 1.15,
    };
  }
  if (kind === "text") {
    const messages = [];
    const turns = chat.slice(0, -1).map(({ role, content }) => ({ role, content }));
    const keep = $("session-keep").checked ? await ensureSession(model) : null;
    if (keep?.node) {
      // The server holds everything up to the last reply: send the new turn only.
      messages.push(turns.at(-1));
    } else {
      const system = $("system").value.trim();
      if (system) messages.push({ role: "system", content: system });
      // The last turn is the pending assistant bubble: send everything before it.
      messages.push(...turns);
    }
    const sessionRef = keep ? { id: keep.id, from: keep.node, key: bytesToBase64(keep.key.raw) } : undefined;
    const decision = textDecision();
    if (decision && $("think").checked) throw new Error("Decision: turn off thinking");
    // Kept on the pending bubble to label the reply.
    if (decision) chat.at(-1).options = decision;
    return {
      decision,
      session: sessionRef,
      kind: "text",
      model,
      messages,
      maxTokens: intOrNull($("max-tokens").value),
      think: $("think").checked,
      temperature: floatOrNull($("temperature").value),
      topP: floatOrNull($("top-p").value),
      topK: intOrNull($("top-k").value),
      minP: floatOrNull($("min-p").value),
      presencePenalty: floatOrNull($("presence-penalty").value),
      repetitionPenalty: floatOrNull($("repetition-penalty").value),
      seed: intOrNull($("text-seed").value),
      format: textFormat(),
    };
  }
  if (isSound(kind, model)) {
    const text = $("prompt").value.trim();
    if (!text) throw new Error("describe the sound");
    return {
      kind: "audio",
      model,
      text,
      seconds: floatOrNull($("sound-seconds").value),
      loop: $("sound-loop").checked || undefined,
      steps: intOrNull($("sound-steps").value),
      guidance: floatOrNull($("sound-guidance").value),
      seed: intOrNull($("audio-seed").value),
    };
  }
  if (kind === "audio") {
    const text = $("prompt").value.trim();
    if (!text) throw new Error("type the text to speak");
    const clone = VOICE_CLONE_MODELS.has(model);
    const voice = $("voice").files[0];
    if (clone && !voice) throw new Error("choose a voice clip");
    const textOrNull = (id) => $(id).value.trim() || null;
    return {
      kind: "audio",
      model,
      text,
      instruct: clone ? null : textOrNull("instruct"),
      refAudios: clone ? [await fileToBase64(voice)] : null,
      refText: clone ? textOrNull("ref-text") : null,
      language: $("language").value,
      maxSeconds: floatOrNull($("max-seconds").value),
      seed: intOrNull($("audio-seed").value),
      temperature: floatOrNull($("audio-temperature").value),
      topK: intOrNull($("audio-top-k").value),
      topP: floatOrNull($("audio-top-p").value),
    };
  }
  if (kind === "music") {
    const description = $("prompt").value.trim();
    if (!description) throw new Error("describe the music");
    const describe = $("lyrics-source").value === "describe";
    const lyrics = describe ? "" : $("lyrics").value.trim();
    const lyricsPrompt = describe ? $("lyrics-prompt").value.trim() : "";
    if (describe && !lyricsPrompt) throw new Error("say what the song should be about");
    if (!describe && !lyrics) throw new Error("write the lyrics ([instrumental] for none)");
    // Written lyrics stream back into the "Written lyrics" box.
    $("lyrics-written").value = "";
    $("lyrics-written-row").hidden = true;
    const ace = isAceStep(model);
    const reference = ace ? $("music-reference").files[0] : null;
    const source = ace ? $("music-source").files[0] : null;
    // A repaint names its span (from 0 when blank); a source alone is a cover.
    const repaint = source && $("music-source-use").value === "repaint";
    const plan = ace && !source && $("music-plan").checked;
    return {
      kind: "music",
      model,
      description,
      lyrics,
      lyricsPrompt: describe ? lyricsPrompt : null,
      lyricsModel: describe ? $("lyrics-model").value : null,
      seconds: floatOrNull($("music-seconds").value),
      seed: intOrNull($("music-seed").value),
      steps: intOrNull($("music-steps").value),
      guidance: ace ? null : floatOrNull($("music-guidance").value),
      referenceAudioUpload: reference ? await uploadMedia(reference, jobKey, "recording") : null,
      plan: ace ? plan : null,
      keepCaption: plan ? $("music-keep-caption").checked : null,
      sourceAudioUpload: source ? await uploadMedia(source, jobKey, "source song") : null,
      repaintStart: repaint ? (floatOrNull($("music-repaint-start").value) ?? 0) : null,
      repaintEnd: repaint ? floatOrNull($("music-repaint-end").value) : null,
      format: $("music-format").value,
    };
  }
  if (kind === "character") {
    const part = CHARACTER_PART[model];
    const prompt = charText(part);
    if (part === "motion" && !prompt) throw new Error("describe the motion");
    if (part === "outfit" && !prompt && !garments.length) {
      throw new Error("add a garment, or describe the clothing");
    }
    const itemFiles = part === "asset" ? [...$("char-item-files").files] : [];
    if (part === "asset" && !wind && !pickedAssets() && !itemFiles.length && !splitNames($("char-remove").value)) {
      throw new Error("pick vault assets or item files to add, or name what to take off");
    }
    // Checked vault assets are worn by a new body too (not only the Asset part).
    const wears = ["asset", "body"].includes(part) && pickedAssets();
    if (wears && !vaultPassword()) throw new Error("enter the vault password");
    const file = $("char-base").files[0];
    const chained = currentCharacterBytes && $("char-chain").checked;
    const baseBytes = chained
      ? currentCharacterBytes
      : file
        ? new Uint8Array(await file.arrayBuffer())
        : null;
    // The server reads the character out of the GLB; say here which input
    // was not one (it failed only as "not a character GLB: no glTF header").
    if (baseBytes && !isGlb(baseBytes)) {
      throw new Error(
        chained
          ? `the shown character (${baseBytes.byteLength} bytes) is not a GLB: uncheck "Use the character shown" or view a .glb`
          : `the base character file "${file.name}" is not a GLB`,
      );
    }
    // Sealed and sent raw through /uploads (a character GLB of tens of MB
    // as base64 in the job's JSON passed its 32 MiB cap: 413).
    const base = baseBytes ? await uploadBytes(baseBytes, jobKey, "character") : null;
    if (part === "motion" && !base) log("No character given: the motion goes on a default body.");
    return {
      kind: "character",
      model,
      part,
      prompt,
      characterUpload: base,
      refImages: part === "body" && charPhotos.length ? await Promise.all(charPhotos.map(fileToBase64)) : null,
      faceViews: part === "body" ? Number($("char-face-views").value) : null,
      // Views made and reviewed in step 1: used instead of generating them.
      viewImages: part === "body" && charPhotos.length ? keptFaceViews() : null,
      // The description as the text model read it (and you edited it).
      reading: part === "body" && readingFresh("body") ? readings.body.data : null,
      garments: part === "outfit" && garments.length ? garments.map(({ described, ...g }) => g) : null,
      faceShape: part === "body" ? $("char-face-shape").value === "true" : null,
      headViews: part === "body" ? $("char-head-views").value === "true" : null,
      faceRefine: part === "body" ? $("char-face-refine").value === "true" : null,
      hairStrands: part === "body" && $("char-hair-strands").files.length ? await fileToBase64($("char-hair-strands").files[0]) : null,
      hairModel: part === "body" ? $("char-hair-model").value : null,
      portrait: part === "body" && !charPhotos.length ? $("char-portrait").value === "true" : null,
      controls: part === "body" ? bodyControls() : null,
      replace: part === "outfit" && $("char-replace").checked ? true : null,
      cloth: part === "outfit" ? $("char-cloth").checked : clothChange,
      seconds: part === "motion" ? parseSeconds($("char-seconds").value) : null,
      voice: part === "motion" && $("char-voice").files.length ? await fileToBase64($("char-voice").files[0]) : null,
      waypoints: part === "motion" ? parseWaypoints($("char-path").value) : null,
      pair: part === "motion" ? await pickedPair() : null,
      steps: part === "motion" ? intOrNull($("char-steps").value) : null,
      guidance: part === "motion" ? floatOrNull($("char-guidance").value) : null,
      clipName: part === "motion" ? $("char-clip").value.trim() || null : null,
      seed: intOrNull($("char-seed").value),
      assets: wears || null,
      removeAssets: part === "asset" ? splitNames($("char-remove").value) : null,
      items: itemFiles.length ? await Promise.all(itemFiles.map((f) => f.text())) : null,
      wind: wind ?? null,
      // Every part re-fits worn vault assets: send the password when given.
      password: vaultPassword() || null,
    };
  }
  if (kind === "image") {
    const spec = {
      kind: "image",
      model,
      prompt: $("prompt").value,
      width,
      height,
      steps: intOrNull($("steps").value),
      seed,
    };
    // Edit models (qwen-image-edit) consume the one input image; multi-image
    // models the ordered reference list. Base64, camelCase per the wire schema.
    if (isEditModel(model)) {
      // Several listed images edit together (Picture 1, 2, 3); else the one
      // input image.
      if (refImages.length) {
        spec.inputImages = await Promise.all(refImages.map(fileToBase64));
      } else {
        const image = await inputImageBase64();
        if (!image) throw new Error(`${model} requires a reference image; choose one first`);
        spec.inputImages = [image];
      }
    } else if (isMultiImageModel(model) && refImages.length) {
      spec.inputImages = await Promise.all(refImages.map(fileToBase64));
      // The size fields are always set, so the server keeps that size unless
      // asked to follow the input's aspect.
      if ($("input-aspect").checked) spec.keepSize = false;
    }
    // bf16 Z-Image variants: opt into full bf16 precision (default off = Q8).
    if (isBf16Model(model) && $("full-precision").checked) spec.fullPrecision = true;
    // Fold any checked vault adapters into the DiT (per-adapter weight).
    attachAdapters(spec, "image", model);
    return spec;
  }
  // The whole box is one prompt: splitting on newlines would turn one
  // multi-line prompt into extra prompts the server rejects.
  const prompts = [$("prompt").value.trim()];
  // One duration (seconds) covers the whole clip. Blank = the model default
  // (5s). fps is the model's native rate, so it is not exposed.
  const duration = floatOrNull($("duration").value);
  // MiniMax-H3 honors dims (its /32 grid), duration (the server snaps to the
  // 17n+5 frame grid), the Audio toggle and the decoder choice (its own fp16
  // VAE = "full", or the opt-in NVFP4 decoders). Its step count is fixed by the
  // required 4-step turbo distillation, its fps is fixed at 24, and it has no
  // upscale / encoder-quant / sampler knobs.
  if (isMinimaxModel(model)) {
    const spec = {
      kind: "video",
      model,
      prompts,
      width,
      height,
      durations: duration === null ? null : [duration],
      audio: $("audio").checked,
      vae: $("vae").value,
      seed,
    };
    if ($("super-res").value) spec.superRes = $("super-res").value;
    if (isMinimaxModel(model)) {
      spec.attn = $("attn").value;
      spec.vaeEncodeF32 = $("vae-encode-f32").checked;
    }
    if (isMinimaxGgufModel(model)) spec.bf16Gemm = $("bf16-gemm").checked;
    if (takesRefs(model)) {
      if (refImages.length) spec.refImages = await Promise.all(refImages.map(fileToBase64));
      if (refAudios.length) spec.refAudios = await Promise.all(refAudios.map(fileToBase64));
      spec.refImageSize = $("ref-image-size").value;
      spec.refCrop = $("ref-crop").value;
    }
    if (isMinimaxFl2va(model) || takesRefs(model)) {
      const image = await inputImageBase64();
      if (image) spec.inputImage = image;
    }
    if (isMinimaxModel(model) && $("last-frame").checked) spec.lastFrame = true;
    // Vault LoRAs, applied at runtime (stacked low-rank pairs, no refold).
    attachAdapters(spec, "video", model);
    return spec;
  }
  // LTX honors dims (its /64 grid, from the LTX presets), duration (server snaps
  // to 8k+1 frames then caps to the per-resolution 8GB frame budget), the Audio
  // toggle, and Upscale (two-stage, default-on). It ignores the Wan sampler/vae/
  // steps knobs, so omit them. Blank dims/duration -> the server's LTX defaults
  // (1280x704 two-stage, ~2s with audio).
  if (isLtxModel(model)) {
    const spec = {
      kind: "video",
      model,
      prompts,
      width,
      height,
      durations: duration === null ? null : [duration],
      // Audio is available for every LTX line (incl. rapid). Upscale is 22B-only
      // (rapid is single-stage); force it off for rapid regardless of stale state.
      audio: $("audio").checked,
      upscale: isLtxRapid(model) ? false : $("upscale").checked,
      // HQ audio applies to every LTX line: single-stage for rapid, both stage
      // schedules for the 22B two-stage path.
      audioHq: isLtxModel(model) ? $("audio-hq").checked : false,
      encoder: $("encoder").value,
      // Prompt rewrite: rapid only (the 22B path ignores it server-side and its
      // rewriter files are not in the LTX-2.3 fetch set).
      rewrite: isLtxRapid(model) ? $("rewrite").checked : false,
      rewriteQuality: $("rewrite-quality").value,
      seed,
    };
    // rapid native I2V: an optional first-frame image (with = I2V frame-0
    // anchor, without = t2v) + its conditioning strength.
    if (isLtxRapid(model)) {
      const image = await inputImageBase64();
      if (image) {
        spec.inputImage = image;
        spec.strength = floatOrNull($("strength").value) ?? 1.0;
      }
    }
    return spec;
  }
  // Wan2.2-A14B runs a fixed 4-step LightX2V distill (steps/sampler ignored) and
  // only the full Wan2.1 VAE, so omit steps and pin vae=full (sending vae=tiny
  // would trigger a pointless tiny-VAE fetch the server then ignores). The server
  // snaps duration to 4n+1 frames then caps to the per-resolution 8GB budget.
  if (isWan22Model(model)) {
    return {
      kind: "video",
      model,
      prompts,
      width,
      height,
      durations: duration === null ? null : [duration],
      vae: "full",
      // Temporal self-attention window radius in latent frames; blank = full
      // attention. Only the long-clip activation-tiled path honors it.
      attnWindow: intOrNull($("attn-window").value),
      seed,
    };
  }
  // FastWan2.1-1.3B: fixed DMD 3-step (the server's default sampler for it, so
  // no steps/sampler sent); VAE is the user's choice; folds vault LoRAs.
  if (isFastwan21Model(model)) {
    const spec = {
      kind: "video",
      model,
      prompts,
      width,
      height,
      durations: duration === null ? null : [duration],
      vae: $("vae").value,
      seed,
    };
    attachAdapters(spec, "video", model);
    return spec;
  }
  // AnyFlow: any-step flow-map schedule -- steps is the primary knob. VAE is
  // the user's choice (tiny = taew2_1 fast decode, full = parity Wan2.1 VAE);
  // attn-window is the opt-in perf lever (blank = full attention).
  if (isAnyflowModel(model)) {
    const spec = {
      kind: "video",
      model,
      prompts,
      width,
      height,
      durations: duration === null ? null : [duration],
      vae: $("vae").value,
      steps: intOrNull($("steps").value),
      attnWindow: intOrNull($("attn-window").value),
      seed,
    };
    // AnyFlow folds base-Wan2.1 vault LoRAs (per-adapter weight + password).
    attachAdapters(spec, "video", model);
    return spec;
  }
  // Causal Hunyuan TI2V: optional first-frame image (with = I2V, without =
  // text-only) + prompt; fixed 4-step chunked AR schedule (steps/sampler/
  // attn-window do not apply); the tiny/full VAE choice governs the decode;
  // the rewriter runs on text-only requests.
  if (isHunyuanI2vModel(model)) {
    const image = await inputImageBase64();
    const spec = {
      kind: "video",
      model,
      prompts,
      width,
      height,
      durations: duration === null ? null : [duration],
      vae: $("vae").value,
      rewrite: $("rewrite").checked,
      rewriteQuality: $("rewrite-quality").value,
      seed,
    };
    if (image) spec.inputImage = image;
    return spec;
  }
  // HunyuanVideo 1.5 runs a fixed lightx2v 4-step flow-match schedule (steps/
  // sampler ignored) but DOES honor the tiny/full VAE choice (Tiny TAEHV is the
  // fast default; Full is the conv3d parity VAE).
  if (isHunyuanModel(model)) {
    return {
      kind: "video",
      model,
      prompts,
      width,
      height,
      durations: duration === null ? null : [duration],
      vae: $("vae").value,
      // Temporal joint-windowed attention radius in latent frames; blank = full
      // attention (the O(frames²)→O(frames·W) DiT lever). Was MISSING here, so
      // the web field was silently dropped and Hunyuan always ran full attention.
      attnWindow: intOrNull($("attn-window").value),
      // Expand a short prompt into a detailed, structured caption before
      // encoding (the model is trained on long captions; raw short prompts are
      // out-of-distribution). Needs the rewrite endpoint running; serve falls
      // back to the raw prompt if it is unreachable.
      rewrite: $("rewrite").checked,
      // Which rewriter model: fast (4B, default) or full (8B, slower).
      rewriteQuality: $("rewrite-quality").value,
      seed,
    };
  }
  return {
    kind: "video",
    model,
    prompts,
    width,
    height,
    durations: duration === null ? null : [duration],
    // FastWan UniPC step count (1..=8). Server default sampler is UniPC.
    steps: intOrNull($("steps").value),
    vae: $("vae").value,
    seed,
  };
}

// --- progress rendering (mirrors the CLI wording) -----------------------------
function progressText(stage) {
  switch (stage.stage) {
    case "loading":
      return "Loading model";
    case "textEncode":
      return "Encoding prompt";
    case "step":
      return `Denoising step ${stage.i}/${stage.n}`;
    case "chunkStep":
      return `Denoising chunk ${stage.chunk}/${stage.numChunks} step ${stage.step}/${stage.numSteps}`;
    case "vaeDecode":
      return "Decoding latents (VAE)";
    case "frameSwapped":
      return `Swapped frame ${stage.done}/${stage.total}`;
    case "audio":
      return `Generated ${(stage.ms / 1000).toFixed(1)}s of audio`;
    case "bake":
      return "Building the character";
    default:
      return JSON.stringify(stage);
  }
}

// --- SSE over fetch -----------------------------------------------------------
// Reads the event body as a stream, splitting on blank-line frame boundaries and
// JSON-parsing each frame's data: payload (one JobEvent). Resolves with the
// `done` result, rejects on error/cancel. Phones drop the stream whenever the
// tab backgrounds or the screen locks while the job keeps running, so a dropped
// stream reconnects with `Last-Event-ID` (the server replays what was missed)
// instead of failing; only a run of failed reconnects gives up.
const RECONNECT_TRIES = 30;
// The server sends a keep-alive comment every 15 s, so this much silence is a
// dead connection the browser has not noticed (common after the tab sleeps).
const STREAM_SILENCE_MS = 35_000;
// The open streams' cursors: coming back to the tab (or the network coming
// back) drops them and reconnects at once instead of waiting to notice. All
// of them: a description read alongside face views kept only the newest, and
// the older job's stream (its key with it) sat dead for minutes.
const liveStreams = new Set();
const kickStreams = () => liveStreams.forEach((c) => c.kick());
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") kickStreams();
});
window.addEventListener("online", kickStreams);
async function streamEvents(id, jobKey, tag = "") {
  const cursor = { lastId: null, fails: 0, kicked: false, stop: null, tag };
  cursor.kick = () => {
    cursor.kicked = true;
    cursor.stop?.();
  };
  liveStreams.add(cursor);
  try {
    for (;;) {
      try {
        return await streamOnce(id, jobKey, cursor);
      } catch (e) {
        if (!(e instanceof StreamDropped)) throw e;
        // What the page said before the drop: shown again once the stream is
        // back (a long step sends nothing new to replace "Reconnecting").
        cursor.resumeStatus ??= $("status").textContent;
        if (cursor.kicked) {
          cursor.kicked = false;
          setStatus("Reconnecting…");
          continue;
        }
        if (++cursor.fails > RECONNECT_TRIES) throw e;
        setStatus("Connection lost, reconnecting…");
        await new Promise((r) => {
          const t = setTimeout(r, Math.min(500 * 2 ** cursor.fails, 8000));
          cursor.stop = () => {
            clearTimeout(t);
            r();
          };
        });
        cursor.stop = null;
        cursor.kicked = false;
      }
    }
  } finally {
    liveStreams.delete(cursor);
  }
}

// A network-level drop (fetch/read failed or the body ended early): retryable,
// unlike a server error status or a terminal job event.
class StreamDropped extends Error {}

async function streamOnce(id, jobKey, cursor) {
  const headers = cursor.lastId == null ? authHeaders() : authHeaders({ "last-event-id": cursor.lastId });
  // Aborted by the silence watchdog or a kick: either surfaces as a drop.
  const ctl = new AbortController();
  cursor.stop = () => ctl.abort();
  let silence;
  const watch = () => {
    clearTimeout(silence);
    silence = setTimeout(() => ctl.abort(), STREAM_SILENCE_MS);
  };
  watch();
  try {
    return await readStream(id, jobKey, cursor, headers, ctl.signal, watch);
  } finally {
    clearTimeout(silence);
    cursor.stop = null;
  }
}

async function readStream(id, jobKey, cursor, headers, signal, watch) {
  let resp;
  try {
    resp = await fetch(`jobs/${id}/events`, { headers, signal });
  } catch (e) {
    throw new StreamDropped(e.message ?? String(e));
  }
  if (!resp.ok) throw new Error(await errorText(resp));
  if (cursor.resumeStatus != null) {
    setStatus(cursor.resumeStatus);
    cursor.resumeStatus = null;
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    let chunk;
    try {
      chunk = await reader.read();
    } catch (e) {
      throw new StreamDropped(e.message ?? String(e));
    }
    if (chunk.done) break;
    watch();
    buf += decoder.decode(chunk.value, { stream: true });
    let sep;
    while ((sep = firstSep(buf)) !== -1) {
      const frame = buf.slice(0, sep.at);
      buf = buf.slice(sep.at + sep.len);
      const parsed = parseFrame(frame);
      if (!parsed) continue;
      cursor.lastId = parsed.id ?? cursor.lastId;
      cursor.fails = 0;
      const ev = parsed.event;
      if (ev.type === "text") {
        // A sealed piece of the reply: open it and grow the assistant bubble.
        const piece = await openSealed(jobKey, base64ToBytes(ev.sealed));
        if ($("kind").value === "music") {
          // A music job's written lyrics, ahead of the song.
          $("lyrics-written-row").hidden = false;
          $("lyrics-written").value += new TextDecoder().decode(piece);
          continue;
        }
        const last = chat.at(-1);
        if (last?.role === "assistant") {
          last.content += new TextDecoder().decode(piece);
          renderChat();
        }
        continue;
      }
      const result = handleEvent(ev, cursor.tag);
      if (result !== undefined) return result;
    }
  }
  throw new StreamDropped("event stream ended before the job finished");
}

function firstSep(buf) {
  const lf = buf.indexOf("\n\n");
  const crlf = buf.indexOf("\r\n\r\n");
  if (crlf !== -1 && (lf === -1 || crlf < lf)) return { at: crlf, len: 4 };
  if (lf !== -1) return { at: lf, len: 2 };
  return -1;
}

// One SSE frame -> `{ id, event }` (id = the frame's `id:` sequence, the
// reconnect cursor), or null for keep-alive/comment frames.
function parseFrame(frame) {
  const lines = frame.split(/\r?\n/);
  const field = (name) =>
    lines.filter((l) => l.startsWith(`${name}:`)).map((l) => l.slice(name.length + 1).replace(/^ /, ""));
  const data = field("data").join("\n");
  if (!data) return null;
  return { id: field("id").at(-1) ?? null, event: JSON.parse(data) };
}

// Each job's last progress line (by its log tag).
const lastProgress = new Map();
// Returns the `done` result to stop streaming, throws on terminal failure, or
// returns undefined to keep going.
function handleEvent(ev, tag) {
  switch (ev.type) {
    case "queued": {
      // Position counts the jobs waiting ahead, not the one running: name
      // this page's other jobs it may be waiting behind.
      const others = [...liveStreams].map((c) => c.tag).filter((t) => t && t !== tag);
      const behind = others.length ? ` (this page's ${others.join(", ")} job may be running)` : "";
      const text = ev.position === 0
        ? `Queued: next, once the server is free${behind}`
        : `Queued: ${ev.position} job(s) ahead${behind}`;
      setStatus(text);
      jobLog(tag, text);
      return undefined;
    }
    case "started":
      lastProgress.delete(tag);
      setStatus("Started");
      void refreshPausable();
      return undefined;
    case "paused":
      showPause(false);
      if (ev.held) {
        setStatus("Paused. Resume when ready (it continues from its last finished step).");
        jobLog(tag, "Paused and held");
        showResume(true);
      } else {
        setStatus("Paused; back in the queue.");
        jobLog(tag, "Paused; back in the queue");
      }
      return undefined;
    case "progress": {
      // The server and the model may each report the same stage (the
      // worker's "loading" before the model's own): log it once.
      const text = progressText(ev.stage);
      setStatus(text);
      if (lastProgress.get(tag) !== text) jobLog(tag, text);
      lastProgress.set(tag, text);
      return undefined;
    }
    case "log":
      jobLog(tag, ev.message);
      return undefined;
    case "done":
      return ev.result;
    case "error":
      throw new Error(ev.message);
    case "cancelled":
      throw new Error("job was cancelled");
    default:
      return undefined;
  }
}

async function errorText(resp) {
  const body = await resp.text().catch(() => "");
  try {
    const j = JSON.parse(body);
    if (j.error) return `server returned ${resp.status}: ${j.error}`;
  } catch {
    /* not JSON */
  }
  return `server returned ${resp.status}: ${body || resp.statusText}`;
}

// --- result rendering (fetch ciphertext -> open -> in-memory blob) ------------
async function showResult(kind, result, jobKey, exporting) {
  const resp = await fetch(result.resultUrl.replace(/^\//, ""), {
    headers: authHeaders({ "x-job-key-sha256": await keyProof(jobKey) }),
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(await errorText(resp));
  const bytes = await openSealed(jobKey, new Uint8Array(await resp.arrayBuffer()));
  if (exporting) {
    // A file to save; the shown character (and its download link) stays.
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([bytes], { type: "text/plain" }));
    a.download = `${(exporting.clip ?? "motion").replace(/[^\w.-]+/g, "_")}.${exporting.format}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 60_000);
    log(`Exported ${a.download}`);
    return;
  }
  if (kind === "text") {
    // The sealed reply artifact is authoritative (the stream is best effort).
    const last = chat.at(-1);
    if (last?.role === "assistant") {
      const reply = new TextDecoder().decode(bytes);
      last.content = last.options ? decisionText(reply, last.options) : reply;
      delete last.options;
    }
    renderChat();
    bytes.fill(0);
    return;
  }
  const { mime, ext } = {
    image: { mime: "image/png", ext: "png" },
    audio: { mime: "audio/wav", ext: "wav" },
    // A song is WAV ("RIFF") or M4A (an MP4 box).
    music: bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46
      ? { mime: "audio/wav", ext: "wav" }
      : { mime: "audio/mp4", ext: "m4a" },
    character: { mime: "model/gltf-binary", ext: "glb" },
  }[kind] ?? { mime: "video/mp4", ext: "mp4" };
  const url = URL.createObjectURL(new Blob([bytes], { type: mime }));
  // A real download link with an explicit filename (saving the blob: URL
  // directly would drop the extension), offered before the result is shown:
  // a viewer that fails to load never costs the file.
  const filename = downloadName(ext);
  const dl = $("download");
  dl.href = url;
  dl.download = filename;
  dl.textContent = `Download ${filename}`;
  dl.hidden = false;
  const img = $("image-out");
  const video = $("video-out");
  const audio = $("audio-out");
  for (const el of [img, video, audio]) {
    if (el.src) URL.revokeObjectURL(el.src);
    el.removeAttribute("src");
    el.hidden = true;
  }
  if (kind !== "character") $("character-out").hidden = true;
  if (kind === "character") {
    await showCharacter(bytes);
  } else if (kind === "audio" || kind === "music") {
    audio.src = url;
    audio.hidden = false;
  } else if (kind === "image") {
    if (img.src) URL.revokeObjectURL(img.src);
    img.src = url;
    img.hidden = false;
    video.hidden = true;
    currentImageBytes = bytes;
    refreshCurrentImageOption();
  } else {
    if (video.src) URL.revokeObjectURL(video.src);
    // Diagnostics: an inline-playback failure often surfaces NOTHING (0:00 white
    // frame) rather than a MediaError -- e.g. Safari/WebKit refusing a blob: video
    // URL. Log the container sniff + the load lifecycle so the failure mode is
    // visible in the on-page log (the file may still download + play fine).
    const isMp4 = bytes.length > 12 && String.fromCharCode(...bytes.subarray(4, 8)) === "ftyp";
    log(
      `result: ${(bytes.length / 1e6).toFixed(1)}MB, ${mime}, ftyp=${isMp4}; ua=${navigator.userAgent}`,
    );
    const CODES = { 1: "ABORTED", 2: "NETWORK", 3: "DECODE", 4: "SRC_NOT_SUPPORTED" };
    video.onerror = () => {
      const e = video.error;
      log(`video error: code ${e?.code ?? "?"} (${CODES[e?.code] ?? "?"})${e?.message ? ` - ${e.message}` : ""}`);
    };
    video.onloadedmetadata = () =>
      log(`video metadata: duration=${video.duration.toFixed(2)}s ${video.videoWidth}x${video.videoHeight}`);
    video.onstalled = () => log("video stalled (source not delivering data)");
    video.src = url;
    video.load();
    video.hidden = false;
    img.hidden = true;
  }
}

// --- submit -------------------------------------------------------------------
$("form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  void generate();
});
// The browser refuses a form with an invalid field before `submit`, and says
// nothing when that field is hidden or scrolled away: name it in the status
// and bring it into view, so Generate never just does nothing.
$("form").addEventListener(
  "invalid",
  (ev) => {
    const el = ev.target;
    const label = (el.labels?.[0]?.textContent ?? el.getAttribute("aria-label") ?? el.id ?? "a field").trim();
    const where = el.offsetParent === null ? " (a hidden field)" : "";
    setStatus(`Cannot generate: ${label}${where}: ${el.validationMessage}`);
    if (!where) el.scrollIntoView({ block: "center" });
  },
  true,
);

// Job id of the in-flight run, for the Cancel button. Null when idle. Also
// remembered in localStorage so a reloaded page (phones discard backgrounded
// tabs) can still cancel it; the result itself is lost with the old page's key.
let currentJobId = null;
// Its key proof (base64 SHA-256 of the key; reveals nothing of it): cancel
// needs it because the job declared it at submit.
let currentJobProof = null;
// True while `generate()` owns a job: leaving the page then loses the result
// (its key lives only here), so ask first. Browsers show their own wording,
// and phones often skip the prompt; the orphan watcher below covers those.
let ownJobRunning = false;
window.addEventListener("beforeunload", (ev) => {
  if (ownJobRunning) ev.preventDefault();
});
const ACTIVE_JOB_KEY = "thinfer.activeJob";
function rememberJob(id, proof) {
  try {
    if (id) localStorage.setItem(ACTIVE_JOB_KEY, JSON.stringify({ id, proof }));
    else localStorage.removeItem(ACTIVE_JOB_KEY);
  } catch {
    /* storage unavailable: cancel still works for this page's own job */
  }
}
function showCancel(show) {
  const btn = $("cancel");
  btn.disabled = false;
  btn.hidden = !show;
}
function showPause(show) {
  for (const id of ["pause", "pause-now"]) {
    $(id).disabled = false;
    $(id).hidden = !show;
  }
}
function showResume(show) {
  $("resume").disabled = false;
  $("resume").hidden = !show;
}

// Offer Pause while the job runs a model that can pause.
async function refreshPausable() {
  const id = currentJobId;
  if (!id) return;
  try {
    const resp = await fetch(`jobs/${id}`, { headers: authHeaders() });
    if (resp.ok && currentJobId === id) showPause((await resp.json()).pausable === true);
  } catch {
    /* no Pause offered; Cancel still works */
  }
}

// Pause / resume the current job (it declared its key proof at submit).
async function jobAction(action, body) {
  const proof = currentJobProof ? { "x-job-key-sha256": currentJobProof } : {};
  const resp = await fetch(`jobs/${currentJobId}/${action}`, {
    method: "POST",
    headers: authHeaders({ ...proof, "content-type": "application/json" }),
    body: JSON.stringify(body),
  });
  if (!resp.ok) throw new Error(await errorText(resp));
}
for (const [id, mode] of [
  ["pause", "stepEnd"],
  ["pause-now", "now"],
]) {
  $(id).addEventListener("click", async () => {
    if (!currentJobId) return;
    showPause(false);
    setStatus(mode === "now" ? "Pausing now…" : "Pausing after this step…");
    try {
      await jobAction("pause", { mode, hold: true });
    } catch (e) {
      log(`Pause request failed: ${e.message ?? e}`);
      setStatus(`Pause failed: ${e.message ?? e}`);
      showPause(true);
    }
  });
}
$("resume").addEventListener("click", async () => {
  if (!currentJobId) return;
  showResume(false);
  setStatus("Resuming…");
  try {
    await jobAction("resume", { priority: intOrNull($("priority").value) ?? undefined });
  } catch (e) {
    log(`Resume request failed: ${e.message ?? e}`);
    setStatus(`Resume failed: ${e.message ?? e}`);
    showResume(true);
  }
});

$("cancel").addEventListener("click", async () => {
  if (!currentJobId) return;
  $("cancel").disabled = true;
  setStatus("Cancelling…");
  try {
    // A queued job is dropped immediately; a running one is flagged and stops
    // at the next block or phase boundary. The events stream then ends in
    // `cancelled` and `generate()`'s catch reports it.
    const proof = currentJobProof ? { "x-job-key-sha256": currentJobProof } : {};
    const resp = await fetch(`jobs/${currentJobId}/cancel`, {
      method: "POST",
      headers: authHeaders(proof),
    });
    if (!resp.ok) throw new Error(await errorText(resp));
  } catch (e) {
    log(`Cancel request failed: ${e.message ?? e}`);
    setStatus(`Cancel failed: ${e.message ?? e}`);
    $("cancel").disabled = false;
  }
});

// After a reload: offer Cancel for a job the previous page left running, and
// watch it until it ends. Skipped while this page has its own job.
async function resumeOrphanJob() {
  let id = null;
  let proof = null;
  try {
    ({ id, proof } = JSON.parse(localStorage.getItem(ACTIVE_JOB_KEY) ?? "{}"));
  } catch {
    return;
  }
  if (!id) return;
  for (;;) {
    if (currentJobId && currentJobId !== id) return;
    let state;
    try {
      const resp = await fetch(`jobs/${id}`, { headers: authHeaders() });
      state = resp.ok ? (await resp.json()).state : "gone";
    } catch {
      state = "unreachable";
    }
    if (!["queued", "starting", "running", "paused"].includes(state)) {
      if (currentJobId === id) {
        currentJobId = null;
        showCancel(false);
        setStatus(`Earlier job ended (${state}).`);
      }
      rememberJob(null);
      return;
    }
    if (currentJobId !== id) {
      currentJobId = id;
      currentJobProof = proof ?? null;
      showCancel(true);
      setStatus("A job from before this page loaded is still running (its result can't be shown here).");
    }
    await new Promise((r) => setTimeout(r, 3000));
  }
}
resumeOrphanJob();

async function generate() {
  const exporting = exportRequest;
  exportRequest = null;
  const wind = windRequest;
  windRequest = null;
  const clothChange = clothRequest;
  clothRequest = null;
  const kind = exporting ? "character" : $("kind").value;
  if (
    kind === "character" &&
    !exporting &&
    (await viewerReady) === false &&
    !confirm("This browser has no usable WebGPU, so the character will only show in the basic viewer (no skin, eye or hair rendering). Chrome or Edge show it in full. Generate anyway?")
  )
    return;
  $("fields").disabled = true;
  const t0 = performance.now();
  clockOn(true); // stamp every log line with elapsed-from-submit (see `stamp`)
  setStatus("Submitting…");
  let jobKey = null;
  let streamGaveUp = false;
  try {
    if (!SECURE) throw new Error("insecure context: open this page over https (or localhost) so jobs can be encrypted");
    jobKey = await newJobKey();
    // A description not read yet is read first (and shown), then built from.
    if (kind === "character" && !exporting) {
      const part = CHARACTER_PART[$("model").value];
      // An outfit with garments listed is built from the list as is: reading
      // here would add the model's pieces to ones picked by hand (press
      // Interpret description to read on purpose).
      const listed = part === "outfit" && garments.length > 0;
      if (READ_PARTS.includes(part) && charText(part) && !readingFresh(part) && !listed) await readDescription();
      // A pair's touches not read for these descriptions (nor set by hand)
      // are read first, and shown.
      if (part === "motion" && $("char-partner-prompt").value.trim() && touchKey !== "edited" && touchKey !== touchDescriptions()) await readTouches();
    }
    if (kind === "text") {
      const msg = $("prompt").value.trim();
      if (!msg) throw new Error("type a message");
      chat.push({ role: "user", content: msg }, { role: "assistant", content: "" });
      renderChat();
      $("prompt").value = "";
    }
    const spec = await buildSpec(jobKey, exporting, wind);
    // Coopmat is opt-OUT: only send the flag when the user unticked it (the
    // server treats absent as "use default"). A no-op on GPUs without support.
    if (!$("coopmat").checked) spec.disableCoopmat = true;
    const sealed = await seal(jobKey, new TextEncoder().encode(JSON.stringify(spec)));
    const proof = await keyProof(jobKey);
    const resp = await fetch("jobs", {
      method: "POST",
      headers: authHeaders({ "content-type": "application/json" }),
      // Upload ids ride in the clear so the server holds them while the job queues.
      body: JSON.stringify({
        sealed: bytesToBase64(sealed),
        uploads: [spec.inputVideoUpload, spec.referenceAudioUpload, spec.sourceAudioUpload, spec.characterUpload].filter(Boolean),
        priority: intOrNull($("priority").value) ?? 0,
        key: bytesToBase64(jobKey.raw),
        preempt: $("preempt").checked ? "stepEnd" : undefined,
      }),
    });
    if (!resp.ok) throw new Error(await errorText(resp));
    const { id } = await resp.json();
    currentJobId = id;
    currentJobProof = proof;
    ownJobRunning = true;
    rememberJob(id, proof);
    showCancel(true);
    log(`Submitted job ${id} (sealed)`);
    const result = await streamEvents(id, jobKey);
    // The reply's node is where the next turn continues (none kept: the next
    // turn re-sends the history as a new root).
    if (kind === "text" && session) session.node = result.text?.sessionNode ?? null;
    await showResult(kind, result, jobKey, exporting);
    // The lossless last frame becomes the next clip's first frame.
    if (result.lastFrame) {
      const png = await openSealed(jobKey, base64ToBytes(result.lastFrame));
      inputImage = new File([png], "last frame.png", { type: "image/png" });
      renderInputImage();
      log("Last frame kept as the next clip's first frame (16-bit PNG)");
    }
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    const seed = result.seed != null ? `seed ${result.seed}, ` : "";
    const t = result.text;
    const speed = t
      ? `${t.promptTokens} prompt tokens (${t.prefillSecs.toFixed(1)}s), ${t.generatedTokens} generated at ${(Math.max(t.generatedTokens - 1, 0) / Math.max(t.decodeSecs, 1e-9)).toFixed(1)} tok/s, `
      : "";
    const a = result.audio;
    const clip = a ? `${a.seconds.toFixed(1)}s of audio at ${a.sampleRate / 1000} kHz, ` : "";
    setStatus(`Done: ${speed}${clip}${seed}${secs}s.`);
  } catch (e) {
    streamGaveUp = e instanceof StreamDropped;
    // A failed session turn (node evicted, session expired): start over from
    // the full history next turn, in a fresh session if this one is gone.
    if (kind === "text" && session) {
      if (/unknown session/.test(String(e.message ?? e))) session = null;
      else session.node = null;
    }
    // A failed text turn leaves no half reply in the transcript.
    if (kind === "text" && chat.at(-1)?.role === "assistant") {
      chat.splice(-2, 2);
      renderChat();
    }
    // A failed job leaves no earlier result on show as if it were this one's.
    if (kind !== "text") {
      // A failed character part keeps the character shown: the next try builds on it.
      for (const id of ["image-out", "video-out", "audio-out", "download"]) $(id).hidden = true;
    }
    setStatus(`Failed: ${e.message ?? e}`);
    log(`Failed: ${e.message ?? e}`);
  } finally {
    jobKey?.raw.fill(0); // wipe the raw key; the CryptoKey handle is dropped with it
    $("fields").disabled = false;
    clockOff();
    ownJobRunning = false;
    // Forget the job only once it reached a terminal state (or never got an
    // id); a stream that gave up leaves it remembered so a reload can cancel.
    if (currentJobId && !streamGaveUp) rememberJob(null);
    currentJobId = null;
    currentJobProof = null;
    showCancel(false);
    showPause(false);
    showResume(false);
    if (streamGaveUp) resumeOrphanJob();
  }
}
