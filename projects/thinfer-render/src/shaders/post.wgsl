// Screen passes: GTAO, separable subsurface scattering, accumulation, tonemap.

const PI: f32 = 3.14159265;
const SSS_TAPS: u32 = 25u;

struct Post {
  inv_proj: mat4x4f,
  viewport: vec4f,   // w, h, 1/w, 1/h
  proj: vec4f,       // focal px (y), ao radius (m), frame index, accumulated count
  dir: vec4f,        // sss step direction (px), sss width scale, what hair passes on (0..1)
  tone: vec4f,       // exposure, srgb encode (1), ao slices, ao steps per side
  light: vec4f,      // key light direction (view space), contact shadow reach (m)
  kernel: array<vec4f, 25>, // rgb weight, offset (mm)
}

@group(0) @binding(0) var<uniform> post: Post;
@group(0) @binding(1) var t_depth: texture_depth_2d;
@group(0) @binding(2) var t_a: texture_2d<f32>;
@group(0) @binding(3) var t_b: texture_2d<f32>;
@group(0) @binding(4) var t_c: texture_2d<f32>;
@group(0) @binding(5) var t_d: texture_2d<f32>;

struct FsIn {
  @builtin(position) pos: vec4f,
}

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> FsIn {
  var o: FsIn;
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  o.pos = vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
  return o;
}

fn view_pos(p: vec2i) -> vec3f {
  let d = textureLoad(t_depth, p, 0);
  let ndc = vec2f((f32(p.x) + 0.5) * post.viewport.z * 2.0 - 1.0, 1.0 - (f32(p.y) + 0.5) * post.viewport.w * 2.0);
  let v = post.inv_proj * vec4f(ndc, d, 1.0);
  return v.xyz / v.w;
}

fn hash3(p: vec3u) -> f32 {
  var v = p.x * 1664525u + p.y * 1013904223u + p.z * 2654435769u;
  v ^= v >> 16u; v *= 0x7feb352du; v ^= v >> 15u; v *= 0x846ca68bu; v ^= v >> 16u;
  return f32(v >> 8u) / 16777216.0;
}

// The prepass's role tags (alpha: role + 1, as common.wgsl numbers roles).
const TAG_SKIN: u32 = 1u;
const TAG_EYE: u32 = 2u;
const TAG_STRAND: u32 = 3u;
const TAG_CARD: u32 = 4u;
fn tag(q: vec2i) -> u32 {
  return u32(textureLoad(t_a, q, 0).a + 0.5);
}
// How much of what a sample hides it really blocks: hair passes on light by
// its fibers' color (as the key's deep shadow takes it); taken as a solid,
// the fibers beside a cheek darkened it in a hard patch.
fn blocks(q: vec2i) -> f32 {
  let t = tag(q);
  return select(1.0, 1.0 - post.dir.w, t == TAG_STRAND || t == TAG_CARD);
}

// The lid margin's thickness (m, anatomical ~2 mm): its front edge stands
// this far off the eyeball. Base meshes model a lid as a sheet lying on
// the ball, so to an eye pixel skin counts as lifted this far along the
// eye's normal: the occlusion and the key's shadow along the opening come
// from the real lid outline, not from paint.
const LID_MARGIN: f32 = 0.002;

// A sample's view position as an eye pixel (`lift`: the eye's normal times
// LID_MARGIN, zero elsewhere) sees it.
fn occluder_pos(q: vec2i, lift: vec3f) -> vec3f {
  return view_pos(q) + select(vec3f(0.0), lift, tag(q) == TAG_SKIN);
}

// Contact shadow toward the key (screen-space ray march on the depth
// buffer): occluders a few millimeters off (a lid over the eyeball, its
// lashes) that the shadow map's texels are too coarse to resolve. 1 = lit.
// An occluder must rise above the receiver's tangent plane (`n`): a smooth
// convex surface never does, its own horizon is the area light's falloff
// (`area_nol`). Counted here too, binary, it laid a flat hard-edged shadow
// over every surface turning from the key (a far cheek, under the jaw):
// the renders' cel-shaded look.
const CONTACT_STEPS: u32 = 12u;
// Depth (m) a surface in front of the ray may span and still shadow it
// (thicker reads as a separate surface behind which the ray passes).
const CONTACT_THICKNESS: f32 = 0.004;
// Height (m) over the tangent plane an occluder must reach: the depth
// buffer's own noise.
const CONTACT_RISE: f32 = 0.0003;
fn contact(p: vec3f, n: vec3f, px0: vec2f, jit: f32, lift: vec3f) -> f32 {
  let l = normalize(post.light.xyz);
  let focal = post.proj.x;
  let c = 0.5 * post.viewport.xy;
  var lit = 1.0;
  for (var k = 0u; k < CONTACT_STEPS; k++) {
    let t = (f32(k) + jit) / f32(CONTACT_STEPS) * post.light.w;
    let s = p + l * t;
    if (s.z >= -1e-3) { break; }
    let q = vec2i(c + vec2f(s.x, -s.y) * focal / -s.z);
    if (q.x < 0 || q.y < 0 || q.x >= i32(post.viewport.x) || q.y >= i32(post.viewport.y)) { break; }
    if (all(q == vec2i(px0))) { continue; }
    if (textureLoad(t_depth, q, 0) >= 1.0) { continue; }
    let o = occluder_pos(q, lift);
    let front = o.z - s.z;
    // Bias grows along the ray (depth texel slope); a lifted lid spans its
    // margin too.
    if (front > 0.0002 + 0.05 * t && front < CONTACT_THICKNESS + LID_MARGIN
        && dot(o - p, n) > CONTACT_RISE) {
      lit = min(lit, 1.0 - blocks(q));
      if (lit <= 0.0) { break; }
    }
  }
  return lit;
}

// Ground-truth ambient occlusion (Jimenez 2016), 2 slices x 2 x 10 steps,
// rotated per pixel and frame (accumulation converges it); green: the
// key's contact shadow.
@fragment
fn fs_gtao(i: FsIn) -> @location(0) vec4f {
  let px = vec2i(i.pos.xy);
  let d = textureLoad(t_depth, px, 0);
  if (d >= 1.0) { return vec4f(1.0); }
  let p = view_pos(px);
  let n = normalize(textureLoad(t_a, px, 0).xyz);
  let lift = select(vec3f(0.0), n * LID_MARGIN, tag(px) == TAG_EYE);
  let v = normalize(-p);
  let radius_px = post.proj.y * post.proj.x / max(-p.z, 1e-3);
  if (radius_px < 1.0) { return vec4f(1.0); }
  let steps = u32(post.tone.w);
  let fr = u32(post.proj.z);
  let rot = hash3(vec3u(vec2u(px), fr)) * PI;
  let jit = hash3(vec3u(vec2u(px), fr + 913u));
  var vis = 0.0;
  let slices = u32(post.tone.z);
  for (var s = 0u; s < slices; s++) {
    let ang = rot + f32(s) * PI / f32(slices);
    let dir2 = vec2f(cos(ang), sin(ang));
    // Screen direction -> view direction (screen y down, view y up).
    let dv = vec3f(dir2.x, -dir2.y, 0.0);
    let ortho = dv - v * dot(dv, v);
    let axis = normalize(cross(dv, v));
    let pn = n - axis * dot(n, axis);
    let plen = length(pn) + 1e-5;
    let cos_n = clamp(dot(pn, v) / plen, -1.0, 1.0);
    let ang_n = sign(dot(ortho, pn)) * acos(cos_n);
    var h = vec2f(-1.0, -1.0);
    for (var side = 0u; side < 2u; side++) {
      let sd = select(-1.0, 1.0, side == 0u);
      for (var k = 0u; k < steps; k++) {
        let t = (f32(k) + jit) / f32(steps);
        let off = dir2 * sd * max(t * t * radius_px, 1.0 + f32(k));
        let q = vec2i(i.pos.xy + off);
        if (q.x < 0 || q.y < 0 || q.x >= i32(post.viewport.x) || q.y >= i32(post.viewport.y)) { break; }
        let sp = occluder_pos(q, lift) - p;
        let dist = length(sp);
        let c = dot(sp / max(dist, 1e-6), v);
        let fall = clamp(1.0 - dist / post.proj.y, 0.0, 1.0) * blocks(q);
        let cw = mix(-1.0, c, fall);
        if (side == 0u) { h.x = max(h.x, cw); } else { h.y = max(h.y, cw); }
      }
    }
    // h.x along +dir, h.y along -dir.
    var h1 = acos(clamp(h.x, -1.0, 1.0));
    var h0 = -acos(clamp(h.y, -1.0, 1.0));
    h0 = ang_n + max(h0 - ang_n, -PI / 2.0);
    h1 = ang_n + min(h1 - ang_n, PI / 2.0);
    let sn = sin(ang_n);
    let a0 = 0.25 * (-cos(2.0 * h0 - ang_n) + cos_n + 2.0 * h0 * sn);
    let a1 = 0.25 * (-cos(2.0 * h1 - ang_n) + cos_n + 2.0 * h1 * sn);
    vis += plen * (a0 + a1);
  }
  return vec4f(clamp(vis / f32(slices), 0.0, 1.0), contact(p, n, i.pos.xy, jit, lift), 0.0, 1.0);
}

// Separable screen-space subsurface scattering (Jimenez 2015): a skin
// diffusion profile along `dir`, scaled by the pixel's distance, following
// the surface (taps across depth discontinuities fall back to the center).
@fragment
fn fs_sss(i: FsIn) -> @location(0) vec4f {
  let px = vec2i(i.pos.xy);
  let c = textureLoad(t_a, px, 0);
  if (c.a <= 0.0) { return c; }
  let d = textureLoad(t_depth, px, 0);
  let z = -view_pos(px).z;
  // Pixels per millimeter at this depth.
  let ppm = post.proj.x * 0.001 / max(z, 1e-3) * post.dir.z;
  var acc = vec3f(0.0);
  for (var k = 0u; k < SSS_TAPS; k++) {
    let kk = post.kernel[k];
    let off = post.dir.xy * kk.w * ppm;
    let q = clamp(vec2i(i.pos.xy + off), vec2i(0), vec2i(post.viewport.xy) - 1);
    var s = textureLoad(t_a, q, 0);
    let zq = -view_pos(q).z;
    // Follow the surface: blend toward the center across depth jumps (> 2 mm per mm of offset).
    let w = clamp(abs(zq - z) * 1000.0 / max(abs(kk.w), 0.5) - 1.0, 0.0, 1.0);
    var col = mix(s.rgb, c.rgb, w);
    if (s.a <= 0.0) { col = c.rgb; }
    acc += kk.rgb * col;
  }
  return vec4f(acc, c.a);
}

// Combine, then running average into the accumulation target.
// t_a color, t_b blurred irradiance, t_c skin albedo, t_d previous accumulation.
@fragment
fn fs_compose(i: FsIn) -> @location(0) vec4f {
  let px = vec2i(i.pos.xy);
  let col = textureLoad(t_a, px, 0).rgb;
  let irr = textureLoad(t_b, px, 0);
  let alb = textureLoad(t_c, px, 0).rgb;
  let cur = col + irr.rgb * alb;
  let n = post.proj.w;
  if (n < 0.5) { return vec4f(cur, 1.0); }
  let prev = textureLoad(t_d, px, 0).rgb;
  return vec4f(prev + (cur - prev) / (n + 1.0), 1.0);
}

// Khronos PBR Neutral tone mapping (keeps skin hue), then sRGB if needed.
// Its toe takes a black level off (Khronos's: 0.04, less as the darkest
// channel nears black) from the luminance, scaling the channels together:
// taken off each channel, as Khronos does, it removed the most from the
// smallest (blue), which saturated dark colors (skin B/R 0.155 in the
// texture, 0.094 on screen; renders' skin saturation 0.61 against sJ's
// photo's 0.56, 0.37 against sD's 0.32). Sized by the luminance instead of
// the darkest channel, the toe steepened dark skin's fine contrast (sD's
// sub-pixel band 0.081 -> 0.112, photo 0.063).
fn neutral(c0: vec3f) -> vec3f {
  let start = 0.8 - 0.04;
  let desat = 0.15;
  var c = c0;
  let y = dot(c, vec3f(0.2126, 0.7152, 0.0722));
  let x = min(c.r, min(c.g, c.b));
  let off = select(0.04, x - 6.25 * x * x, x < 0.08);
  c *= max(y - off, 0.0) / max(y, 1e-6);
  let peak = max(c.r, max(c.g, c.b));
  if (peak < start) { return c; }
  let d = 1.0 - start;
  let np = 1.0 - d * d / (peak + d - start);
  c *= np / peak;
  let g = 1.0 - 1.0 / (desat * (peak - np) + 1.0);
  return mix(c, vec3f(np), g);
}

fn srgb(c: vec3f) -> vec3f {
  return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}

@fragment
fn fs_tonemap(i: FsIn) -> @location(0) vec4f {
  let c = textureLoad(t_a, vec2i(i.pos.xy), 0).rgb * post.tone.x;
  var m = clamp(neutral(c), vec3f(0.0), vec3f(1.0));
  if (post.tone.y > 0.5) { m = srgb(m); }
  return vec4f(m, 1.0);
}
