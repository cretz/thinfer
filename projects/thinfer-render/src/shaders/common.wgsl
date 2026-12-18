// Shared by every scene pass: frame uniforms, material uniforms, BRDF helpers.

const PI: f32 = 3.14159265;
// Debug view: 0 off, 1 albedo, 2 screen AO, 3 key shadow, 4 diffuse light (white albedo).
const DEBUG: u32 = 0u;
const MAX_BOXES: u32 = 4u;

struct Box {
  dir: vec4f,       // xyz to the box, w = angular radius
  irradiance: vec4f, // rgb, w = 1 when it casts shadows
}

struct Frame {
  view_proj: mat4x4f,
  view: mat4x4f,
  proj: mat4x4f,
  inv_view_proj: mat4x4f,
  shadow_vp: mat4x4f,
  cam_pos: vec4f,
  viewport: vec4f,      // w, h, 1/w, 1/h
  jitter: vec4f,        // ndc jitter xy, frame index, unused
  shadow: vec4f,        // texel (uv), depth range (m), hair density (1/m), blocker search radius (uv)
  shadow2: vec4f,       // texel (m), what the hair passes on (0..1), unused x2
  env: vec4f,           // spec intensity, prefiltered mip count, diffuse intensity, box count
  background: vec4f,
  boxes: array<Box, 4>,
  sh: array<vec4f, 9>,
  // Sheen's directional albedo: SHEEN_MU view cosines (0..1) per row, a row
  // per SHEEN_ROUGH roughness (0..1), four to a vec4.
  sheen_e: array<vec4f, 32>,
}

const SHEEN_MU: u32 = 16u;
const SHEEN_ROUGH: u32 = 8u;

struct Eye {
  center: vec4f,   // xyz, radius
  axis: vec4f,     // xyz, k (texture radius per radian)
  e1: vec4f,
  e2: vec4f,
  uv: vec4f,       // center uv, half extent uv
}

struct Mat {
  color: vec4f,
  p0: vec4f,       // roughness, metallic, specular, alpha cutoff (<0 = opaque)
  p1: vec4f,       // role, normal scale, occlusion strength, has tangents
  p2: vec4f,       // clearcoat, clearcoat roughness, transmission, anisotropy
  tint: vec4f,     // transmission color, eye count
  sheen: vec4f,
  eyes: array<Eye, 2>,
}

const ROLE_SKIN: u32 = 0u;
const ROLE_EYE: u32 = 1u;
const ROLE_STRAND: u32 = 2u;
const ROLE_CARD: u32 = 3u;
const ROLE_LASH: u32 = 4u;
const ROLE_PBR: u32 = 5u;

@group(0) @binding(0) var<uniform> frame: Frame;

@group(1) @binding(0) var<uniform> mat: Mat;
@group(1) @binding(1) var t_base: texture_2d<f32>;
@group(1) @binding(2) var t_normal: texture_2d<f32>;
@group(1) @binding(3) var t_orm: texture_2d<f32>;
@group(1) @binding(4) var t_occ: texture_2d<f32>;
@group(1) @binding(5) var s_mat: sampler;

struct VIn {
  @location(0) pos: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) tan: vec4f,
}

struct VOut {
  @builtin(position) clip: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) tan: vec4f,
  // Fibers: bent normal; unused elsewhere.
  @location(4) extra: vec4f,
}

fn role() -> u32 { return u32(mat.p1.x + 0.5); }

// Hash in [0, 1) of a pixel and frame (stochastic transparency threshold).
fn hash3(p: vec3u) -> f32 {
  var v = p.x * 1664525u + p.y * 1013904223u + p.z * 2654435769u;
  v ^= v >> 16u; v *= 0x7feb352du; v ^= v >> 15u; v *= 0x846ca68bu; v ^= v >> 16u;
  return f32(v >> 8u) / 16777216.0;
}

// Alpha test shared by every pass: strands and lashes use stochastic
// coverage (resolved by accumulation), cards their glTF cutoff.
// `seed` decorrelates overlapping layers (each fiber its own threshold, so
// coverage compounds as 1 - prod(1 - a) instead of max(a)).
fn alpha_keep(alpha: f32, frag: vec2f, seed: u32) -> bool {
  let cut = mat.p0.w;
  if (cut < 0.0) { return true; }
  let r = role();
  if (r == ROLE_STRAND || r == ROLE_LASH || cut == 0.0) {
    let h = hash3(vec3u(vec2u(frag), u32(frame.jitter.z) * 747796405u + seed));
    return alpha > h;
  }
  return alpha >= cut;
}

fn layer_seed(p: vec3f) -> u32 {
  return bitcast<u32>(p.x) ^ (bitcast<u32>(p.y) * 3u) ^ (bitcast<u32>(p.z) * 7u);
}

fn base_alpha(uv: vec2f) -> f32 {
  return textureSample(t_base, s_mat, uv).a * mat.color.a;
}

// --- BRDF ---

fn d_ggx(noh: f32, a: f32) -> f32 {
  let a2 = a * a;
  let d = noh * noh * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d);
}

fn v_smith(nov: f32, nol: f32, a: f32) -> f32 {
  let a2 = a * a;
  let gv = nol * sqrt(nov * nov * (1.0 - a2) + a2);
  let gl = nov * sqrt(nol * nol * (1.0 - a2) + a2);
  return 0.5 / max(gv + gl, 1e-5);
}

fn f_schlick(f0: vec3f, voh: f32) -> vec3f {
  return f0 + (1.0 - f0) * pow(1.0 - voh, 5.0);
}

fn spec_ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f) -> vec3f {
  let h = normalize(v + l);
  let nol = max(dot(n, l), 0.0);
  let nov = max(dot(n, v), 1e-4);
  let a = max(rough * rough, 2e-3);
  return d_ggx(max(dot(n, h), 0.0), a) * v_smith(nov, nol, a) * f_schlick(f0, max(dot(v, h), 0.0)) * nol;
}

// Split-sum environment BRDF (Karis' analytic fit).
fn env_brdf(f0: vec3f, rough: f32, nov: f32) -> vec3f {
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let r = rough * c0 + c1;
  let a004 = min(r.x * r.x, exp2(-9.28 * nov)) * r.x + r.y;
  let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + ab.y;
}

// --- Environment ---

fn sh_irradiance(n: vec3f) -> vec3f {
  let s = frame.sh;
  var c = s[0].rgb * 0.282095;
  c += s[1].rgb * 0.488603 * n.y + s[2].rgb * 0.488603 * n.z + s[3].rgb * 0.488603 * n.x;
  c += s[4].rgb * 1.092548 * n.x * n.y + s[5].rgb * 1.092548 * n.y * n.z;
  c += s[6].rgb * 0.315392 * (3.0 * n.z * n.z - 1.0);
  c += s[7].rgb * 1.092548 * n.x * n.z + s[8].rgb * 0.546274 * (n.x * n.x - n.y * n.y);
  return max(c, vec3f(0.0)) * frame.env.z;
}

// KHR_materials_sheen's directional albedo (Charlie distribution, Ashikhmin
// visibility) at a view cosine and sheen roughness, from the frame's table.
fn sheen_albedo(nov: f32, rough: f32) -> f32 {
  let x = clamp(nov, 0.0, 1.0) * f32(SHEEN_MU - 1u);
  let y = clamp(rough, 0.0, 1.0) * f32(SHEEN_ROUGH - 1u);
  let i0 = min(u32(x), SHEEN_MU - 2u);
  let j0 = min(u32(y), SHEEN_ROUGH - 2u);
  let fx = x - f32(i0);
  let fy = y - f32(j0);
  let k00 = j0 * SHEEN_MU + i0;
  let k10 = k00 + 1u;
  let k01 = k00 + SHEEN_MU;
  let k11 = k01 + 1u;
  let e00 = frame.sheen_e[k00 / 4u][k00 % 4u];
  let e10 = frame.sheen_e[k10 / 4u][k10 % 4u];
  let e01 = frame.sheen_e[k01 / 4u][k01 % 4u];
  let e11 = frame.sheen_e[k11 / 4u][k11 % 4u];
  return mix(mix(e00, e10, fx), mix(e01, e11, fx), fy);
}

struct TangentFrame {
  t: vec3f,
  b: vec3f,
}

// The surface's tangent (along UV u) and bitangent: from the vertex tangent
// when present, else from screen derivatives (call in uniform control flow).
fn tangent_frame(n: vec3f, tan: vec4f, p: vec3f, uv: vec2f) -> TangentFrame {
  var t: vec3f;
  var b: vec3f;
  let dp1 = dpdx(p);
  let dp2 = dpdy(p);
  let du1 = dpdx(uv);
  let du2 = dpdy(uv);
  if (mat.p1.w > 0.5 && dot(tan.xyz, tan.xyz) > 0.01) {
    t = normalize(tan.xyz - n * dot(n, tan.xyz));
    b = cross(n, t) * tan.w;
  } else {
    let dp2p = cross(dp2, n);
    let dp1p = cross(n, dp1);
    t = dp2p * du1.x + dp1p * du2.x;
    b = dp2p * du1.y + dp1p * du2.y;
    let inv = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
    t *= inv;
    b *= inv;
  }
  return TangentFrame(t, b);
}

// Perturbed normal from a tangent-space map.
fn perturb(n: vec3f, tan: vec4f, p: vec3f, uv: vec2f, tn: vec3f) -> vec3f {
  let f = tangent_frame(n, tan, p, uv);
  return normalize(f.t * tn.x + f.b * tn.y + n * tn.z);
}
