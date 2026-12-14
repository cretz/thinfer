// GGX-prefiltered environment mips (split-sum), one dispatch per mip.

const PI: f32 = 3.14159265;

struct Params {
  size: u32,
  samples: u32,
  rough: f32,
  src_size: f32,
}

@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var t_src: texture_cube<f32>;
@group(0) @binding(2) var s_src: sampler;
@group(0) @binding(3) var t_dst: texture_storage_2d_array<rgba16float, write>;

fn cube_dir(face: u32, u: f32, v: f32) -> vec3f {
  switch face {
    case 0u: { return vec3f(1.0, -v, -u); }
    case 1u: { return vec3f(-1.0, -v, u); }
    case 2u: { return vec3f(u, 1.0, v); }
    case 3u: { return vec3f(u, -1.0, -v); }
    case 4u: { return vec3f(u, -v, 1.0); }
    default: { return vec3f(-u, -v, -1.0); }
  }
}

fn hammersley(i: u32, n: u32) -> vec2f {
  var b = (i << 16u) | (i >> 16u);
  b = ((b & 0x55555555u) << 1u) | ((b & 0xAAAAAAAAu) >> 1u);
  b = ((b & 0x33333333u) << 2u) | ((b & 0xCCCCCCCCu) >> 2u);
  b = ((b & 0x0F0F0F0Fu) << 4u) | ((b & 0xF0F0F0F0u) >> 4u);
  b = ((b & 0x00FF00FFu) << 8u) | ((b & 0xFF00FF00u) >> 8u);
  return vec2f(f32(i) / f32(n), f32(b) * 2.3283064365386963e-10);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= prm.size || id.y >= prm.size) { return; }
  let u = (f32(id.x) + 0.5) / f32(prm.size) * 2.0 - 1.0;
  let v = (f32(id.y) + 0.5) / f32(prm.size) * 2.0 - 1.0;
  let n = normalize(cube_dir(id.z, u, v));
  let up = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(n.z) > 0.999);
  let tx = normalize(cross(up, n));
  let ty = cross(n, tx);
  let a = max(prm.rough * prm.rough, 1e-3);
  var acc = vec3f(0.0);
  var wsum = 0.0;
  for (var i = 0u; i < prm.samples; i++) {
    let xi = hammersley(i, prm.samples);
    let phi = 2.0 * PI * xi.x;
    let ct = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let st = sqrt(1.0 - ct * ct);
    let h = tx * (st * cos(phi)) + ty * (st * sin(phi)) + n * ct;
    let l = 2.0 * dot(n, h) * h - n;
    let nol = dot(n, l);
    if (nol > 0.0) {
      // Filtered importance sampling: source lod from the sample's solid angle.
      let noh = ct;
      let d = a * a / (PI * pow(noh * noh * (a * a - 1.0) + 1.0, 2.0));
      let pdf = d / 4.0;
      let omega_s = 1.0 / (f32(prm.samples) * pdf + 1e-6);
      let omega_p = 4.0 * PI / (6.0 * prm.src_size * prm.src_size);
      let lod = max(0.5 * log2(omega_s / omega_p) + 1.0, 0.0);
      acc += textureSampleLevel(t_src, s_src, l, lod).rgb * nol;
      wsum += nol;
    }
  }
  textureStore(t_dst, vec2u(id.xy), id.z, vec4f(acc / max(wsum, 1e-6), 1.0));
}
