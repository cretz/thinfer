// Character viewer: a GLB (skinned body, garments, hair, animation clips) in
// a three.js scene with orbit controls. Loaded on demand by app.js (only the
// Character type pulls three.js in). The GLB is the decrypted result bytes;
// nothing leaves the page (embedded textures go through blob: URLs).

import * as THREE from "./vendor/three-r170/three.module.min.js";
import { GLTFLoader } from "./vendor/three-r170/GLTFLoader.js";
import { OrbitControls } from "./vendor/three-r170/OrbitControls.js";
import { RoomEnvironment } from "./vendor/three-r170/RoomEnvironment.js";
import { clipVoices } from "./viewer.js";

// Skin: three.js has no KHR_materials_diffuse_transmission, so a material
// asking for it gets wrapped diffuse lighting that bleeds the transmission
// color past the terminator (cheap subsurface look).
function scatter(material, ext) {
  const c = ext.diffuseTransmissionColorFactor ?? [1, 0.4, 0.25];
  const k = ext.diffuseTransmissionFactor ?? 0.3;
  material.onBeforeCompile = (shader) => {
    shader.uniforms.sssWrap = { value: new THREE.Vector3(c[0] * k, c[1] * k, c[2] * k) };
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\nuniform vec3 sssWrap;")
      .replace(
        "#include <lights_physical_pars_fragment>",
        THREE.ShaderChunk.lights_physical_pars_fragment.replace(
          "vec3 irradiance = dotNL * directLight.color;",
          "float nl = dot( geometryNormal, directLight.direction );\n" +
            "\tvec3 irradiance = saturate( ( vec3( nl ) + sssWrap ) / ( 1.0 + sssWrap ) ) * directLight.color;",
        ),
      );
  };
  material.customProgramCacheKey = () => "sss";
}

// The path tracer (Render button), loaded on first use.
const PATHTRACER = "./vendor/three-gpu-pathtracer-0.0.23/three-gpu-pathtracer.module.js";
// Samples a still accumulates before it stops (each one a full frame).
const STILL_SAMPLES = 256;

// A studio as an equirect environment for the path tracer: a dim gradient
// plus round softboxes (soft shadows) where the live view's lights are.
// `boxes`: { dir: Vector3, radius (rad), color: Color, irradiance } where
// irradiance matches a directional light of that intensity head on.
function studioEnvironment(boxes) {
  const w = 512;
  const h = 256;
  const data = new Float32Array(w * h * 4);
  const lit = boxes.map((b) => {
    const solid = 2 * Math.PI * (1 - Math.cos(b.radius));
    return { d: b.dir.clone().normalize(), cos: Math.cos(b.radius), c: b.color.clone().multiplyScalar(b.irradiance / solid) };
  });
  const d = new THREE.Vector3();
  for (let y = 0; y < h; y++) {
    // The tracer's layout: row 0 looks straight down, u wraps atan2(z, x).
    const phi = (1 - (y + 0.5) / h) * Math.PI;
    for (let x = 0; x < w; x++) {
      const theta = ((x + 0.5) / w - 0.5) * 2 * Math.PI;
      d.set(Math.sin(phi) * Math.cos(theta), Math.cos(phi), Math.sin(phi) * Math.sin(theta));
      const up = d.y;
      const g = up > 0 ? 0.16 + 0.1 * up : 0.1 + 0.06 * up;
      let r = g * 1.02;
      let gg = g;
      let b = g * 1.04;
      for (const l of lit) {
        const c = d.dot(l.d);
        if (c > l.cos) {
          // A soft-edged box: full inside, fading over its last tenth.
          const t = Math.min(1, (c - l.cos) / ((1 - l.cos) * 0.2));
          r += l.c.r * t;
          gg += l.c.g * t;
          b += l.c.b * t;
        }
      }
      const i = 4 * (y * w + x);
      data[i] = r;
      data[i + 1] = gg;
      data[i + 2] = b;
      data[i + 3] = 1;
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.FloatType);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

// Show `bytes` (a GLB) in `container`, replacing what it showed. `clips` is a
// <select> to fill with the animation clips (hidden when there are none),
// `play` a button toggling playback and `still` (optional) a button that
// path-traces the current view. Returns { dispose, trace(on), samples() }.
export async function show(container, bytes, clips, play, still) {
  const gltf = await new Promise((resolve, reject) =>
    new GLTFLoader().parse(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), "", resolve, reject),
  );

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  // Neutral keeps skin hue (ACES pushes it orange).
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = 1.0;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.replaceChildren(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x2a2d33);
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = env;
  scene.environmentIntensity = 0.55;
  // Warm key (soft shadows), cool fill, and a rim from behind.
  const key = new THREE.DirectionalLight(0xfff1e0, 2.4);
  key.position.set(1.6, 3, 2.6);
  key.castShadow = true;
  key.shadow.mapSize.set(4096, 4096);
  key.shadow.bias = -0.0002;
  key.shadow.normalBias = 0.01;
  key.shadow.radius = 3;
  Object.assign(key.shadow.camera, { left: -1.5, right: 1.5, top: 2.5, bottom: -0.5, near: 0.1, far: 10 });
  scene.add(key, key.target);
  const fill = new THREE.DirectionalLight(0xdbe6ff, 0.5);
  fill.position.set(-2.2, 1.4, 1.2);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xe8f0ff, 1.6);
  rim.position.set(-1.2, 2.4, -3);
  scene.add(rim);

  const model = gltf.scene;
  const cards = [];
  model.traverse((o) => {
    if (o.isMesh) {
      o.castShadow = true;
      o.receiveShadow = true;
      // Skinned bounds follow the rest pose; an animated limb may leave them.
      o.frustumCulled = false;
      for (const m of [o.material].flat()) {
        const ext = m.userData?.gltfExtensions?.KHR_materials_diffuse_transmission;
        if (ext) scatter(m, ext);
      }
      if ([o.material].flat().some((m) => m.alphaTest > 0)) cards.push(o);
    }
  });
  // Cutout cards (hair, brows, lashes) in two passes: an opaque core (high
  // alpha test, writes depth) and the same mesh blended over it for the soft
  // strand ends a hard cutoff would tear.
  const fringes = [];
  for (const o of cards) {
    const core = [o.material].flat();
    for (const m of core) {
      m.alphaTest = Math.max(m.alphaTest, 0.5);
      m.alphaToCoverage = true;
    }
    const fringe = o.clone();
    const soft = core.map((m) => {
      const f = m.clone();
      f.alphaTest = 0.02;
      f.alphaToCoverage = false;
      f.transparent = true;
      f.depthWrite = false;
      return f;
    });
    fringe.material = Array.isArray(o.material) ? soft : soft[0];
    fringe.castShadow = false;
    fringe.renderOrder = 1;
    o.parent.add(fringe);
    fringes.push(fringe);
  }
  scene.add(model);
  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(3, 64).rotateX(-Math.PI / 2),
    new THREE.ShadowMaterial({ opacity: 0.35 }),
  );
  ground.receiveShadow = true;
  scene.add(ground);

  // Frame the rest pose: feet on the ground, the whole figure in view.
  const box = new THREE.Box3().setFromObject(model);
  const size = box.getSize(new THREE.Vector3());
  const center = box.getCenter(new THREE.Vector3());
  ground.position.y = box.min.y;
  const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
  const dist = (size.y * 0.62) / Math.tan(THREE.MathUtils.degToRad(15));
  camera.position.set(center.x, center.y + size.y * 0.05, center.z + dist);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(center);
  controls.enableDamping = true;
  controls.update();

  const mixer = new THREE.AnimationMixer(model);
  let action = null;
  let playing = true;
  // Talking clips' voices: playing, the voice keeps the clip's time.
  const voices = clipVoices(bytes);
  let audio = null;
  const start = (i) => {
    action?.stop();
    action = gltf.animations[i] ? mixer.clipAction(gltf.animations[i]).play() : null;
    if (action) action.paused = !playing;
    audio?.pause();
    audio = null;
    const url = gltf.animations[i] && voices.get(gltf.animations[i].name);
    if (url) {
      audio = new Audio(url);
      audio.loop = true;
      if (playing) audio.play().catch(() => {});
    }
  };
  clips.replaceChildren(
    ...gltf.animations.map((a, i) => {
      const o = document.createElement("option");
      o.value = String(i);
      o.textContent = a.name || `clip ${i + 1}`;
      return o;
    }),
  );
  const animated = gltf.animations.length > 0;
  clips.hidden = !animated;
  play.hidden = !animated;
  const onClip = () => start(Number(clips.value));
  const onPlay = () => {
    playing = !playing;
    if (action) action.paused = !playing;
    if (audio) {
      if (playing) audio.play().catch(() => {});
      else audio.pause();
    }
    play.textContent = playing ? "Pause" : "Play";
  };
  clips.addEventListener("change", onClip);
  play.addEventListener("click", onPlay);
  play.textContent = "Pause";
  // The newest clip is the one just made.
  if (animated) {
    clips.value = String(gltf.animations.length - 1);
    start(gltf.animations.length - 1);
  }

  // The path tracer (Render), made on first use; see `trace` below.
  let tracer = null;
  let tracing = false;
  const resize = () => {
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    if (tracing && tracer) tracer.updateCamera();
  };
  const ro = new ResizeObserver(resize);
  ro.observe(container);
  resize();

  // Path-traced still: the studio environment instead of the lights, a
  // matte floor for contact shadows, the hair's opaque core only (its soft
  // edge texels are near black; the live view blends them in a second
  // pass). Any camera move, clip or play drops back to live.
  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(3, 64).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0x2a2d33, roughness: 1 }),
  );
  floor.position.y = box.min.y;
  floor.visible = false;
  scene.add(floor);
  let studio = null;
  const lights = [key, fill, rim];
  const trace = async (on) => {
    if (on === tracing) return;
    tracing = on;
    if (on) {
      studio ??= studioEnvironment(
        lights.map((l, i) => ({
          dir: l.position.clone(),
          radius: [0.42, 0.6, 0.3][i],
          color: l.color,
          irradiance: l.intensity,
        })),
      );
      if (!tracer) {
        const { WebGLPathTracer } = await import(PATHTRACER);
        tracer = new WebGLPathTracer(renderer);
        tracer.minSamples = 1;
        tracer.renderDelay = 0;
        tracer.fadeDuration = 0;
        // Textures are packed at this size (the default 1024 blurs the face).
        tracer.textureSize.set(2048, 2048);
        // Rays cross many hair cards (the default 10 blacks dense hair out).
        tracer.transmissiveBounces = 40;
      }
      if (!tracing) return;
      if (action) action.paused = true;
    }
    scene.environment = on ? studio : env;
    scene.environmentIntensity = on ? 1 : 0.55;
    for (const l of lights) l.visible = !on;
    ground.visible = !on;
    floor.visible = on;
    for (const f of fringes) f.visible = !on;
    if (on) {
      mixer.update(0);
      tracer.setScene(scene, camera);
    } else if (action) {
      action.paused = !playing;
    }
    if (still) still.textContent = tracing ? "Live view" : "Photo render";
  };
  const onStill = () => trace(!tracing);
  const stop = () => trace(false);
  still?.addEventListener("click", onStill);
  if (still) {
    still.hidden = false;
    still.textContent = "Photo render";
  }
  controls.addEventListener("start", stop);
  clips.addEventListener("change", stop);
  play.addEventListener("click", stop);

  const clock = new THREE.Clock();
  renderer.setAnimationLoop(() => {
    const dt = clock.getDelta();
    controls.update();
    if (tracing && tracer) {
      if (tracer.samples < STILL_SAMPLES) tracer.renderSample();
      return;
    }
    if (action && audio && !audio.paused) {
      action.time = audio.currentTime % action.getClip().duration;
      mixer.update(0);
    } else mixer.update(dt);
    renderer.render(scene, camera);
  });

  return {
    trace,
    samples: () => (tracing && tracer ? tracer.samples : 0),
    dispose() {
      renderer.setAnimationLoop(null);
      audio?.pause();
      for (const url of voices.values()) URL.revokeObjectURL(url);
      ro.disconnect();
      clips.removeEventListener("change", onClip);
      play.removeEventListener("click", onPlay);
      clips.removeEventListener("change", stop);
      play.removeEventListener("click", stop);
      still?.removeEventListener("click", onStill);
      controls.removeEventListener("start", stop);
      tracer?.dispose();
      studio?.dispose();
      controls.dispose();
      mixer.stopAllAction();
      scene.traverse((o) => {
        o.geometry?.dispose();
        for (const m of [o.material].flat()) {
          if (!m) continue;
          for (const v of Object.values(m)) if (v?.isTexture) v.dispose();
          m.dispose();
        }
      });
      env.dispose();
      pmrem.dispose();
      renderer.dispose();
      container.replaceChildren();
    },
  };
}
