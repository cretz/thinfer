//! WGSL kernels for the ONNX executor.
//!
//! Self-contained (not the `ops/` trait kernels, which are tuned for the
//! hand-coded LLM/diffusion models): all f32 storage, straightforward index
//! math, one kernel per ONNX op family. Binding convention per kernel:
//! storage-read inputs at 0.., the read_write output next, the uniform last.
//!
//! Perf note: `CONV2D`/`CONVT2D` here are the direct (one thread per output
//! element) fallbacks. The executor routes every plain (group=1, dilation=1)
//! conv - the HyperSwap/ArcFace bulk - through the tuned implicit-GEMM in
//! `ops/conv2d.rs` (see `dispatch_node`), so this direct kernel now only serves
//! grouped/dilated convs (none in the current face-swap models).

// Every elementwise kernel below recovers a linear element index from a 2D
// workgroup grid (WebGPU caps each grid dim at 65535) via
// `let i = gid.y * (ng.x * 64u) + gid.x;`, paired with `linear_workgroups(n, 64)`.

/// Direct NCHW conv2d with groups, dilation, stride, pad, bias.
/// Bindings: 0=x, 1=w, 2=bias, 3=out, 4=uniform.
pub const CONV2D: &str = r#"
struct U {
  n: u32, cin: u32, cout: u32, h: u32, w: u32, ho: u32, wo: u32,
  kh: u32, kw: u32, stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32,
  dil_h: u32, dil_w: u32, group: u32,
};
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> wgt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  let total = u.n * u.cout * u.ho * u.wo;
  if (i >= total) { return; }
  let ow = i % u.wo;
  let oh = (i / u.wo) % u.ho;
  let co = (i / (u.wo * u.ho)) % u.cout;
  let no = i / (u.wo * u.ho * u.cout);
  let cin_g = u.cin / u.group;
  let cout_g = u.cout / u.group;
  let g = co / cout_g;
  let ci0 = g * cin_g;
  var acc: f32 = bias[co];
  for (var cc: u32 = 0u; cc < cin_g; cc = cc + 1u) {
    let ci = ci0 + cc;
    for (var r: u32 = 0u; r < u.kh; r = r + 1u) {
      let ih_s = i32(oh * u.stride_h + r * u.dil_h) - i32(u.pad_h);
      if (ih_s < 0 || ih_s >= i32(u.h)) { continue; }
      let ih = u32(ih_s);
      for (var s: u32 = 0u; s < u.kw; s = s + 1u) {
        let iw_s = i32(ow * u.stride_w + s * u.dil_w) - i32(u.pad_w);
        if (iw_s < 0 || iw_s >= i32(u.w)) { continue; }
        let iw = u32(iw_s);
        let xv = x[((no * u.cin + ci) * u.h + ih) * u.w + iw];
        let wv = wgt[(((co * cin_g + cc) * u.kh + r) * u.kw + s)];
        acc = fma(xv, wv, acc);
      }
    }
  }
  out[i] = acc;
}
"#;

/// Direct NCHW conv-transpose (gather form) with groups, dilation, stride, pad,
/// output_padding, bias. Weight layout `[Cin, Cout/group, kH, kW]`.
/// Bindings: 0=x, 1=w, 2=bias, 3=out, 4=uniform.
pub const CONVT2D: &str = r#"
struct U {
  n: u32, cin: u32, cout: u32, h: u32, w: u32, ho: u32, wo: u32,
  kh: u32, kw: u32, stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32,
  dil_h: u32, dil_w: u32, group: u32,
};
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> wgt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  let total = u.n * u.cout * u.ho * u.wo;
  if (i >= total) { return; }
  let ow = i % u.wo;
  let oh = (i / u.wo) % u.ho;
  let co = (i / (u.wo * u.ho)) % u.cout;
  let no = i / (u.wo * u.ho * u.cout);
  let cin_g = u.cin / u.group;
  let cout_g = u.cout / u.group;
  let g = co / cout_g;
  let co_in_g = co % cout_g;
  let ci0 = g * cin_g;
  var acc: f32 = bias[co];
  for (var cc: u32 = 0u; cc < cin_g; cc = cc + 1u) {
    let ci = ci0 + cc;
    for (var r: u32 = 0u; r < u.kh; r = r + 1u) {
      let num_h = i32(oh + u.pad_h) - i32(r * u.dil_h);
      if (num_h < 0) { continue; }
      if (u32(num_h) % u.stride_h != 0u) { continue; }
      let ih = u32(num_h) / u.stride_h;
      if (ih >= u.h) { continue; }
      for (var s: u32 = 0u; s < u.kw; s = s + 1u) {
        let num_w = i32(ow + u.pad_w) - i32(s * u.dil_w);
        if (num_w < 0) { continue; }
        if (u32(num_w) % u.stride_w != 0u) { continue; }
        let iw = u32(num_w) / u.stride_w;
        if (iw >= u.w) { continue; }
        let xv = x[((no * u.cin + ci) * u.h + ih) * u.w + iw];
        let wv = wgt[(((ci * cout_g + co_in_g) * u.kh + r) * u.kw + s)];
        acc = fma(xv, wv, acc);
      }
    }
  }
  out[i] = acc;
}
"#;

/// Gemm: `out[M,N] = A[M,K] @ B + C`, batched over the dispatch's z (A and
/// out contiguous per batch; B advances `b_bstride` elements per batch, 0 =
/// one B shared by every batch). `trans_b`: B is `[N,K]` (1) or `[K,N]` (0).
/// `has_bias`: add per-N bias C (broadcast over M). alpha/beta fixed to 1.
/// 128x64 output tiles through k-major workgroup memory, 8x4 outputs per
/// thread held in eight vec4 accumulators (no dynamically indexed arrays:
/// those spill; measured on an RTX 5070 Laptop, 4.5 TFLOP/s against 1.3 for
/// 64x64 tiles of scalar 4x4 and 3.5 for 128x128 of 8x8, which ran out of
/// registers); dispatch with `exec::gemm_workgroups`. Bindings: 0=a, 1=b,
/// 2=bias, 3=out, 4=uniform.
pub const GEMM: &str = r#"
struct U { m: u32, n: u32, k: u32, trans_b: u32, has_bias: u32, b_bstride: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
// k-major tiles: [16 k][128 rows] of A and [16 k][64 cols] of B, so a
// thread's 8 rows and its 4 columns sit together (vector reads).
var<workgroup> ta: array<f32, 2048>;
var<workgroup> tb: array<f32, 1024>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row0 = wid.y * 128u;
  let col0 = wid.x * 64u;
  let a_off = wid.z * u.m * u.k;
  let b_off = wid.z * u.b_bstride;
  let o_off = wid.z * u.m * u.n;
  let t = lid.y * 16u + lid.x;
  // This thread's outputs: rows 8 ty .. +8, columns 4 tx .. +4.
  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);
  var acc4 = vec4<f32>(0.0);
  var acc5 = vec4<f32>(0.0);
  var acc6 = vec4<f32>(0.0);
  var acc7 = vec4<f32>(0.0);
  // Loads: A's rows t / 4 and 64 + t / 4, k 4 (t % 4) .. +4; B's k t / 16,
  // columns 4 (t % 16) .. +4 (or for B [N, K]: column t / 4, k 4 (t % 4)).
  let lr = t / 4u;
  let lk = 4u * (t % 4u);
  let bk = t / 16u;
  let bc = 4u * (t % 16u);
  for (var k0: u32 = 0u; k0 < u.k; k0 = k0 + 16u) {
    for (var h: u32 = 0u; h < 2u; h = h + 1u) {
      let r = lr + 64u * h;
      let gr = row0 + r;
      for (var e: u32 = 0u; e < 4u; e = e + 1u) {
        var v: f32 = 0.0;
        if (gr < u.m && k0 + lk + e < u.k) { v = a[a_off + gr * u.k + k0 + lk + e]; }
        ta[(lk + e) * 128u + r] = v;
      }
    }
    if (u.trans_b == 1u) {
      let gc = col0 + lr;
      for (var e: u32 = 0u; e < 4u; e = e + 1u) {
        var v: f32 = 0.0;
        if (gc < u.n && k0 + lk + e < u.k) { v = b[b_off + gc * u.k + k0 + lk + e]; }
        tb[(lk + e) * 64u + lr] = v;
      }
    } else {
      let gk = k0 + bk;
      for (var e: u32 = 0u; e < 4u; e = e + 1u) {
        var v: f32 = 0.0;
        if (gk < u.k && col0 + bc + e < u.n) { v = b[b_off + gk * u.n + col0 + bc + e]; }
        tb[bk * 64u + bc + e] = v;
      }
    }
    workgroupBarrier();
    let ra = 8u * lid.y;
    let cb = 4u * lid.x;
    for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
      let ai = kk * 128u + ra;
      let bi = kk * 64u + cb;
      let a0 = vec4<f32>(ta[ai], ta[ai + 1u], ta[ai + 2u], ta[ai + 3u]);
      let a1 = vec4<f32>(ta[ai + 4u], ta[ai + 5u], ta[ai + 6u], ta[ai + 7u]);
      let bv = vec4<f32>(tb[bi], tb[bi + 1u], tb[bi + 2u], tb[bi + 3u]);
      acc0 = fma(vec4<f32>(a0.x), bv, acc0);
      acc1 = fma(vec4<f32>(a0.y), bv, acc1);
      acc2 = fma(vec4<f32>(a0.z), bv, acc2);
      acc3 = fma(vec4<f32>(a0.w), bv, acc3);
      acc4 = fma(vec4<f32>(a1.x), bv, acc4);
      acc5 = fma(vec4<f32>(a1.y), bv, acc5);
      acc6 = fma(vec4<f32>(a1.z), bv, acc6);
      acc7 = fma(vec4<f32>(a1.w), bv, acc7);
    }
    workgroupBarrier();
  }
  let rows = array<vec4<f32>, 8>(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let row = row0 + 8u * lid.y + i;
    if (row >= u.m) { continue; }
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
      let col = col0 + 4u * lid.x + j;
      if (col < u.n) {
        var v = rows[i][j];
        if (u.has_bias == 1u) { v = v + bias[col]; }
        out[o_off + row * u.n + col] = v;
      }
    }
  }
}
"#;

/// InstanceNormalization: per (n, c) normalize over H*W, then `scale[c]*xn +
/// bias[c]`. One workgroup (64 threads) per channel.
/// Bindings: 0=x, 1=scale, 2=bias, 3=out, 4=uniform.
pub const INSTANCE_NORM: &str = r#"
struct U { n: u32, c: u32, hw: u32, eps: f32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
var<workgroup> red_sum: array<f32, 64>;
var<workgroup> red_sq: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let chan = wid.x;            // 0 .. n*c
  let c = chan % u.c;
  let base = chan * u.hw;
  let tid = lid.x;
  var s: f32 = 0.0;
  var sq: f32 = 0.0;
  for (var j: u32 = tid; j < u.hw; j = j + 64u) {
    let v = x[base + j];
    s = s + v;
    sq = sq + v * v;
  }
  red_sum[tid] = s;
  red_sq[tid] = sq;
  workgroupBarrier();
  var stride: u32 = 32u;
  loop {
    if (tid < stride) {
      red_sum[tid] = red_sum[tid] + red_sum[tid + stride];
      red_sq[tid] = red_sq[tid] + red_sq[tid + stride];
    }
    workgroupBarrier();
    if (stride == 1u) { break; }
    stride = stride / 2u;
  }
  let mean = red_sum[0] / f32(u.hw);
  let var_ = red_sq[0] / f32(u.hw) - mean * mean;
  let inv = inverseSqrt(var_ + u.eps);
  let sc = scale[c];
  let bi = bias[c];
  for (var j: u32 = tid; j < u.hw; j = j + 64u) {
    out[base + j] = (x[base + j] - mean) * inv * sc + bi;
  }
}
"#;

/// Per-channel affine `out = x * a[c] + b[c]` over NCHW. Used for folded
/// BatchNormalization (a, b precomputed on host).
/// Bindings: 0=x, 1=a, 2=b, 3=out, 4=uniform.
pub const CHANNEL_AFFINE: &str = r#"
struct U { total: u32, c: u32, hw: u32, _p: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let c = (i / u.hw) % u.c;
  out[i] = x[i] * a[c] + b[c];
}
"#;

/// PRelu with per-channel slope: `x>0 ? x : slope[c]*x`.
/// Bindings: 0=x, 1=slope, 2=out, 3=uniform.
pub const PRELU: &str = r#"
struct U { total: u32, c: u32, hw: u32, slope_len: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> slope: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let c = (i / u.hw) % u.c;
  let s = select(slope[c], slope[0], u.slope_len == 1u);
  let v = x[i];
  out[i] = select(s * v, v, v > 0.0);
}
"#;

/// Elementwise unary activation. `kind`: 0 relu, 1 sigmoid, 2 tanh, 3 leakyrelu
/// (alpha), 4 identity-clip[0,1], 5 sqrt, 6 hardsigmoid (clip(alpha*x+beta,0,1)),
/// 7 clip (clamp to [alpha, beta]), 8 reciprocal, 9 exp, 10 erf. Bindings:
/// 0=x, 1=out, 2=uniform.
pub const UNARY: &str = r#"
// Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7).
fn erf_f32(v: f32) -> f32 {
  let x = abs(v);
  let t = 1.0 / (1.0 + 0.3275911 * x);
  let p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign(v) * (1.0 - p * exp(-x * x));
}
struct U { total: u32, kind: u32, alpha: f32, beta: f32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let v = x[i];
  var r: f32 = v;
  switch (u.kind) {
    case 0u: { r = max(v, 0.0); }
    case 1u: { r = 1.0 / (1.0 + exp(-v)); }
    case 2u: { r = tanh(v); }
    case 3u: { r = select(u.alpha * v, v, v > 0.0); }
    case 4u: { r = clamp(v, 0.0, 1.0); }
    case 5u: { r = sqrt(v); }
    case 6u: { r = clamp(u.alpha * v + u.beta, 0.0, 1.0); }
    case 8u: { r = 1.0 / v; }
    case 9u: { r = exp(v); }
    case 10u: { r = erf_f32(v); }
    case 11u: {
      // Range-reduced first (2 pi split in two, Cody-Waite): sin of large
      // arguments loses precision on GPUs.
      let k = round(v * 0.15915494);
      r = sin((v - k * 6.28125) - k * 0.0019353072);
    }
    default: { r = clamp(v, u.alpha, u.beta); }
  }
  out[i] = r;
}
"#;

/// Gather along one axis with (const) integer indices. Flattened as
/// `out[outer, k, inner] = data[outer, idx[k], inner]`. `idx` is a u32 buffer.
/// Bindings: 0=data, 1=idx, 2=out, 3=uniform.
pub const GATHER: &str = r#"
struct U { total: u32, outer: u32, n_idx: u32, inner: u32, axis_len: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> data: array<f32>;
@group(0) @binding(1) var<storage, read> idx: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let inner_i = i % u.inner;
  let t = i / u.inner;
  let k = t % u.n_idx;
  let outer_i = t / u.n_idx;
  let src = (outer_i * u.axis_len + idx[k]) * u.inner + inner_i;
  out[i] = data[src];
}
"#;

/// ConstantOfShape: fill an output of `total` elements with a scalar `val`.
/// No input operand. Bindings: 0=out, 1=uniform.
pub const CONST_FILL: &str = r#"
struct U { total: u32, val: f32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@group(0) @binding(1) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  out[i] = u.val;
}
"#;

/// Tile: repeat an up-to-4D input `rep` times per axis. Output coord maps to
/// input coord by per-axis modulo (`ic = oc % id`). Bindings: 0=x, 1=out, 2=uniform.
pub const TILE: &str = r#"
struct U { total: u32, _p0: u32, _p1: u32, _p2: u32, id: vec4<u32>, od: vec4<u32> };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let oc3 = i % u.od.w;
  let oc2 = (i / u.od.w) % u.od.z;
  let oc1 = (i / (u.od.w * u.od.z)) % u.od.y;
  let oc0 = i / (u.od.w * u.od.z * u.od.y);
  let ic0 = oc0 % u.id.x;
  let ic1 = oc1 % u.id.y;
  let ic2 = oc2 % u.id.z;
  let ic3 = oc3 % u.id.w;
  out[i] = x[((ic0 * u.id.y + ic1) * u.id.z + ic2) * u.id.w + ic3];
}
"#;

/// Constant-value Pad over up-to-4D NCHW. Output coord `oc` maps to input coord
/// `oc - begin[k]`; out-of-range coords take `val`. `begin` is the per-axis
/// leading pad. Bindings: 0=x, 1=out, 2=uniform.
pub const PAD: &str = r#"
struct U { total: u32, val: f32, mode: u32, _p1: u32, id: vec4<u32>, od: vec4<u32>, begin: vec4<u32> };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
// mode 1 reflect (no edge repeat), 2 edge (clamp); in-range coords unchanged.
// Reflect folds over the period 2(n-1), so pads wider than the axis reflect
// repeatedly (numpy/ORT); a length-1 axis always maps to 0.
fn wrap(c: i32, n: u32) -> i32 {
  let m = i32(n);
  if (u.mode == 1u) {
    if (m == 1) { return 0; }
    let p = 2 * (m - 1);
    var r = c % p;
    if (r < 0) { r = r + p; }
    if (r >= m) { r = p - r; }
    return r;
  }
  return clamp(c, 0, m - 1);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let oc3 = i % u.od.w;
  let oc2 = (i / u.od.w) % u.od.z;
  let oc1 = (i / (u.od.w * u.od.z)) % u.od.y;
  let oc0 = i / (u.od.w * u.od.z * u.od.y);
  // Signed input coord = out coord - leading pad; out-of-range -> constant.
  var ic0 = i32(oc0) - i32(u.begin.x);
  var ic1 = i32(oc1) - i32(u.begin.y);
  var ic2 = i32(oc2) - i32(u.begin.z);
  var ic3 = i32(oc3) - i32(u.begin.w);
  if (u.mode != 0u) {
    ic0 = wrap(ic0, u.id.x);
    ic1 = wrap(ic1, u.id.y);
    ic2 = wrap(ic2, u.id.z);
    ic3 = wrap(ic3, u.id.w);
  }
  if (ic0 < 0 || ic0 >= i32(u.id.x) || ic1 < 0 || ic1 >= i32(u.id.y) ||
      ic2 < 0 || ic2 >= i32(u.id.z) || ic3 < 0 || ic3 >= i32(u.id.w)) {
    out[i] = u.val;
    return;
  }
  let src = ((u32(ic0) * u.id.y + u32(ic1)) * u.id.z + u32(ic2)) * u.id.w + u32(ic3);
  out[i] = x[src];
}
"#;

/// Strided slice / gather over up-to-4D NCHW. Output coord `oc` maps to input
/// coord `start[k] + oc[k]*step[k]`. Also serves ONNX Split (one dispatch per
/// output block). Bindings: 0=x, 1=out, 2=uniform.
pub const SLICE: &str = r#"
struct U { total: u32, _p0: u32, _p1: u32, _p2: u32, id: vec4<u32>, od: vec4<u32>, start: vec4<u32>, step: vec4<u32> };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let oc3 = i % u.od.w;
  let oc2 = (i / u.od.w) % u.od.z;
  let oc1 = (i / (u.od.w * u.od.z)) % u.od.y;
  let oc0 = i / (u.od.w * u.od.z * u.od.y);
  let ic0 = u.start.x + oc0 * u.step.x;
  let ic1 = u.start.y + oc1 * u.step.y;
  let ic2 = u.start.z + oc2 * u.step.z;
  let ic3 = u.start.w + oc3 * u.step.w;
  out[i] = x[((ic0 * u.id.y + ic1) * u.id.z + ic2) * u.id.w + ic3];
}
"#;

/// GlobalAveragePool (NCHW): mean over H*W -> `[N, C, 1, 1]`. One thread per
/// (n, c) output. Bindings: 0=x, 1=out, 2=uniform.
pub const GLOBAL_AVG_POOL: &str = r#"
struct U { nc: u32, hw: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.nc) { return; }
  let base = i * u.hw;
  var s: f32 = 0.0;
  for (var j: u32 = 0u; j < u.hw; j = j + 1u) { s = s + x[base + j]; }
  out[i] = s / f32(u.hw);
}
"#;

/// ReduceSum over a single axis (keepdims), on an up-to-4D tensor. `axis` is the
/// reduced axis; `astride`/`alen` are that axis's stride and length; the output
/// has that axis collapsed to 1. One thread per output element. Bindings: 0=x,
/// 1=out, 2=uniform.
pub const REDUCE_SUM: &str = r#"
struct U { total: u32, alen: u32, astride: u32, mode: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  // Base input index: split the output linear index around the (collapsed) axis.
  let inner = i % u.astride;
  let outer = i / u.astride;
  let base = outer * u.alen * u.astride + inner;
  var s: f32 = 0.0;
  // mode 0 sum, 1 mean, 2 L2 norm, 3 max.
  if (u.mode == 3u) {
    var mx: f32 = x[base];
    for (var j: u32 = 1u; j < u.alen; j = j + 1u) { mx = max(mx, x[base + j * u.astride]); }
    out[i] = mx;
    return;
  }
  if (u.mode == 2u) {
    for (var j: u32 = 0u; j < u.alen; j = j + 1u) { let v = x[base + j * u.astride]; s = s + v * v; }
    out[i] = sqrt(s);
    return;
  }
  for (var j: u32 = 0u; j < u.alen; j = j + 1u) { s = s + x[base + j * u.astride]; }
  if (u.mode == 1u) { s = s / f32(u.alen); }
  out[i] = s;
}
"#;

/// Broadcasting binary elementwise over up-to-4D NCHW (right-aligned). `op`:
/// 0 add, 1 sub, 2 mul, 3 div. Operand dims of 1 broadcast (stride 0).
/// Bindings: 0=a, 1=b, 2=out, 3=uniform.
pub const BINARY: &str = r#"
struct U {
  op: u32, total: u32, _p0: u32, _p1: u32,
  od: vec4<u32>,   // output dims (d0,d1,d2,d3)
  ad: vec4<u32>,   // operand A dims
  bd: vec4<u32>,   // operand B dims
};
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> u: U;
fn lin(d: vec4<u32>, c: vec4<u32>) -> u32 {
  // index with broadcast: where dim==1, force coord 0.
  let i0 = select(c.x, 0u, d.x == 1u);
  let i1 = select(c.y, 0u, d.y == 1u);
  let i2 = select(c.z, 0u, d.z == 1u);
  let i3 = select(c.w, 0u, d.w == 1u);
  return ((i0 * d.y + i1) * d.z + i2) * d.w + i3;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let c3 = i % u.od.w;
  let c2 = (i / u.od.w) % u.od.z;
  let c1 = (i / (u.od.w * u.od.z)) % u.od.y;
  let c0 = i / (u.od.w * u.od.z * u.od.y);
  let coord = vec4<u32>(c0, c1, c2, c3);
  let av = a[lin(u.ad, coord)];
  let bv = b[lin(u.bd, coord)];
  var r: f32;
  switch (u.op) {
    case 0u: { r = av + bv; }
    case 1u: { r = av - bv; }
    case 2u: { r = av * bv; }
    case 4u: { r = max(av, bv); }
    case 5u: { r = min(av, bv); }
    case 6u: {
      // Pow. WGSL pow() is NaN for a negative base; special-case the integer/half
      // exponents that appear in norms (x^2 variance, x^0.5) so signed inputs work.
      if (bv == 2.0) { r = av * av; }
      else if (bv == 0.5) { r = sqrt(av); }
      else { r = pow(av, bv); }
    }
    default: { r = av / bv; }
  }
  out[i] = r;
}
"#;

/// Broadcast-copy (Expand): replicate input (4D, dims-of-1 broadcast) into the
/// output shape. Bindings: 0=x, 1=out, 2=uniform.
pub const EXPAND: &str = r#"
struct U { total: u32, _p0: u32, _p1: u32, _p2: u32, od: vec4<u32>, xd: vec4<u32> };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let c3 = i % u.od.w;
  let c2 = (i / u.od.w) % u.od.z;
  let c1 = (i / (u.od.w * u.od.z)) % u.od.y;
  let c0 = i / (u.od.w * u.od.z * u.od.y);
  let i0 = select(c0, 0u, u.xd.x == 1u);
  let i1 = select(c1, 0u, u.xd.y == 1u);
  let i2 = select(c2, 0u, u.xd.z == 1u);
  let i3 = select(c3, 0u, u.xd.w == 1u);
  out[i] = x[((i0 * u.xd.y + i1) * u.xd.z + i2) * u.xd.w + i3];
}
"#;

/// General 4D transpose by `perm`. Input dims `id`, output dims `od = id[perm]`.
/// `inv[k]` = which output axis the input axis k went to (so we can map an
/// output coord back to an input linear index). Bindings: 0=x, 1=out, 2=uniform.
pub const TRANSPOSE: &str = r#"
struct U { total: u32, _p0: u32, _p1: u32, _p2: u32, id: vec4<u32>, od: vec4<u32>, perm: vec4<u32> };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let oc3 = i % u.od.w;
  let oc2 = (i / u.od.w) % u.od.z;
  let oc1 = (i / (u.od.w * u.od.z)) % u.od.y;
  let oc0 = i / (u.od.w * u.od.z * u.od.y);
  let oc = array<u32, 4>(oc0, oc1, oc2, oc3);
  // output axis a came from input axis perm[a]; scatter the output coords back.
  var ic = array<u32, 4>(0u, 0u, 0u, 0u);
  ic[u.perm.x] = oc[0];
  ic[u.perm.y] = oc[1];
  ic[u.perm.z] = oc[2];
  ic[u.perm.w] = oc[3];
  let idx = ((ic[0] * u.id.y + ic[1]) * u.id.z + ic[2]) * u.id.w + ic[3];
  out[i] = x[idx];
}
"#;

/// DepthToSpace. `mode`: 0 DCR (default), 1 CRD. Output `[N, C/(b*b), H*b,
/// W*b]`. Bindings: 0=x, 1=out, 2=uniform.
pub const DEPTH_TO_SPACE: &str = r#"
struct U { total: u32, n: u32, oc: u32, oh: u32, ow: u32, ic: u32, ih: u32, iw: u32, b: u32, mode: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let ow = i % u.ow;
  let oh = (i / u.ow) % u.oh;
  let oc = (i / (u.ow * u.oh)) % u.oc;
  let no = i / (u.ow * u.oh * u.oc);
  let bh = oh % u.b;
  let bw = ow % u.b;
  let ih = oh / u.b;
  let iw = ow / u.b;
  var ici: u32;
  if (u.mode == 0u) { ici = (bh * u.b + bw) * u.oc + oc; }   // DCR
  else { ici = oc * (u.b * u.b) + (bh * u.b + bw); }          // CRD
  out[i] = x[((no * u.ic + ici) * u.ih + ih) * u.iw + iw];
}
"#;

/// Resize (2D, NCHW). `mode`: 0 nearest, 1 bilinear. `coord`: 0 asymmetric,
/// 1 half_pixel. Bindings: 0=x, 1=out, 2=uniform.
pub const RESIZE: &str = r#"
struct U { total: u32, n: u32, c: u32, ih: u32, iw: u32, oh: u32, ow: u32, mode: u32, coord: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
fn src_coord(o: u32, scale: f32, coord: u32) -> f32 {
  if (coord == 1u) { return (f32(o) + 0.5) / scale - 0.5; }  // half_pixel
  return f32(o) / scale;                                      // asymmetric
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let ow = i % u.ow;
  let oh = (i / u.ow) % u.oh;
  let c = (i / (u.ow * u.oh)) % u.c;
  let no = i / (u.ow * u.oh * u.c);
  let base = (no * u.c + c) * u.ih * u.iw;
  let scale_h = f32(u.oh) / f32(u.ih);
  let scale_w = f32(u.ow) / f32(u.iw);
  let fy = src_coord(oh, scale_h, u.coord);
  let fx = src_coord(ow, scale_w, u.coord);
  if (u.mode == 0u) {
    let sy = clamp(i32(floor(fy)), 0, i32(u.ih) - 1);
    let sx = clamp(i32(floor(fx)), 0, i32(u.iw) - 1);
    out[i] = x[base + u32(sy) * u.iw + u32(sx)];
  } else {
    let y0 = floor(fy);
    let x0 = floor(fx);
    let dy = fy - y0;
    let dx = fx - x0;
    let iy0 = clamp(i32(y0), 0, i32(u.ih) - 1);
    let iy1 = clamp(i32(y0) + 1, 0, i32(u.ih) - 1);
    let ix0 = clamp(i32(x0), 0, i32(u.iw) - 1);
    let ix1 = clamp(i32(x0) + 1, 0, i32(u.iw) - 1);
    let v00 = x[base + u32(iy0) * u.iw + u32(ix0)];
    let v01 = x[base + u32(iy0) * u.iw + u32(ix1)];
    let v10 = x[base + u32(iy1) * u.iw + u32(ix0)];
    let v11 = x[base + u32(iy1) * u.iw + u32(ix1)];
    let top = mix(v00, v01, dx);
    let bot = mix(v10, v11, dx);
    out[i] = mix(top, bot, dy);
  }
}
"#;

/// Concat of two NCHW tensors along `axis` (0..3). Output `[od]`; `a` occupies
/// `[0, a_axis)` along `axis`, `b` the rest. Batch-safe (the contiguous-copy
/// path in exec only holds at batch 1). Bindings: 0=a, 1=b, 2=out, 3=uniform.
pub const CONCAT2: &str = r#"
struct U { total: u32, axis: u32, a_axis: u32, _p: u32, od: vec4<u32>, ad: vec4<u32>, bd: vec4<u32> };
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> u: U;
fn lin(d: vec4<u32>, c: vec4<u32>) -> u32 {
  return ((c.x * d.y + c.y) * d.z + c.z) * d.w + c.w;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let c3 = i % u.od.w;
  let c2 = (i / u.od.w) % u.od.z;
  let c1 = (i / (u.od.w * u.od.z)) % u.od.y;
  let c0 = i / (u.od.w * u.od.z * u.od.y);
  var coord = vec4<u32>(c0, c1, c2, c3);
  let ax = coord[u.axis];
  if (ax < u.a_axis) {
    out[i] = a[lin(u.ad, coord)];
  } else {
    coord[u.axis] = ax - u.a_axis;
    out[i] = b[lin(u.bd, coord)];
  }
}
"#;

/// Zero-upsample (NCHW): place each input pixel at `(y*s_h, x*s_w)` in a larger
/// grid `[(h-1)*s_h+1, (w-1)*s_w+1]`, zeros elsewhere. Used to turn a strided
/// ConvTranspose into a stride-1 conv (with a flipped/transposed kernel), so it
/// can run through the tuned conv path. Bindings: 0=x, 1=out, 2=uniform.
pub const ZERO_UPSAMPLE: &str = r#"
struct U { total: u32, n: u32, c: u32, h: u32, w: u32, oh: u32, ow: u32, s_h: u32, s_w: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let ow = i % u.ow;
  let oh = (i / u.ow) % u.oh;
  let c = (i / (u.ow * u.oh)) % u.c;
  let no = i / (u.ow * u.oh * u.c);
  if (ow % u.s_w == 0u && oh % u.s_h == 0u) {
    let ih = oh / u.s_h;
    let iw = ow / u.s_w;
    out[i] = x[((no * u.c + c) * u.h + ih) * u.w + iw];
  } else {
    out[i] = 0.0;
  }
}
"#;

/// AveragePool 2D (NCHW) with kernel/stride/pad (no dilation, floor mode).
/// `count_include_pad` 1 divides by the full window. Bindings: 0=x, 1=out,
/// 2=uniform.
pub const AVGPOOL: &str = r#"
struct U {
  total: u32, n: u32, c: u32, h: u32, w: u32, ho: u32, wo: u32,
  kh: u32, kw: u32, stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32,
  include_pad: u32, _p: u32,
};
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let ow = i % u.wo;
  let oh = (i / u.wo) % u.ho;
  let c = (i / (u.wo * u.ho)) % u.c;
  let no = i / (u.wo * u.ho * u.c);
  let base = (no * u.c + c) * u.h * u.w;
  var acc: f32 = 0.0;
  var cnt: u32 = 0u;
  for (var r: u32 = 0u; r < u.kh; r = r + 1u) {
    let ih_s = i32(oh * u.stride_h + r) - i32(u.pad_h);
    if (ih_s < 0 || ih_s >= i32(u.h)) { continue; }
    for (var s: u32 = 0u; s < u.kw; s = s + 1u) {
      let iw_s = i32(ow * u.stride_w + s) - i32(u.pad_w);
      if (iw_s < 0 || iw_s >= i32(u.w)) { continue; }
      acc = acc + x[base + u32(ih_s) * u.w + u32(iw_s)];
      cnt = cnt + 1u;
    }
  }
  if (u.include_pad != 0u) { cnt = u.kh * u.kw; }
  out[i] = acc / f32(max(cnt, 1u));
}
"#;

/// MaxPool 2D (NCHW) with kernel/stride/pad/dilation. Bindings: 0=x, 1=out,
/// 2=uniform.
pub const MAXPOOL: &str = r#"
struct U {
  total: u32, n: u32, c: u32, h: u32, w: u32, ho: u32, wo: u32,
  kh: u32, kw: u32, stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32,
  dil_h: u32, dil_w: u32,
};
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let ow = i % u.wo;
  let oh = (i / u.wo) % u.ho;
  let c = (i / (u.wo * u.ho)) % u.c;
  let no = i / (u.wo * u.ho * u.c);
  let base = (no * u.c + c) * u.h * u.w;
  var m: f32 = -3.4e38;
  for (var r: u32 = 0u; r < u.kh; r = r + 1u) {
    let ih_s = i32(oh * u.stride_h + r * u.dil_h) - i32(u.pad_h);
    if (ih_s < 0 || ih_s >= i32(u.h)) { continue; }
    for (var s: u32 = 0u; s < u.kw; s = s + 1u) {
      let iw_s = i32(ow * u.stride_w + s * u.dil_w) - i32(u.pad_w);
      if (iw_s < 0 || iw_s >= i32(u.w)) { continue; }
      m = max(m, x[base + u32(ih_s) * u.w + u32(iw_s)]);
    }
  }
  out[i] = m;
}
"#;

/// Softmax over the last axis: one 256-thread workgroup per row (max, sum of
/// exponentials, normalize: three passes over the row, the last two reading
/// it from cache). Rows index `wid.x + 65535 * wid.y`.
/// Bindings: 0=x, 1=out, 2=uniform `{rows, n}`.
pub const SOFTMAX: &str = r#"
struct U { rows: u32, n: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> u: U;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + 65535u * wid.y;
  if (row >= u.rows) { return; }
  let base = row * u.n;
  let t = lid.x;
  var m: f32 = -3.4e38;
  for (var i: u32 = t; i < u.n; i = i + 256u) { m = max(m, x[base + i]); }
  red[t] = m;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { red[t] = max(red[t], red[t + s]); }
    workgroupBarrier();
  }
  let mx = red[0];
  workgroupBarrier();
  var acc: f32 = 0.0;
  for (var i: u32 = t; i < u.n; i = i + 256u) { acc = acc + exp(x[base + i] - mx); }
  red[t] = acc;
  workgroupBarrier();
  for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { red[t] = red[t] + red[t + s]; }
    workgroupBarrier();
  }
  let inv = 1.0 / red[0];
  for (var i: u32 = t; i < u.n; i = i + 256u) { out[base + i] = exp(x[base + i] - mx) * inv; }
}
"#;

/// LayerNormalization / RMSNormalization over the last axis: rows of `tpr`
/// threads (a power of two, 32..256, the row length rounded up), `256 / tpr`
/// rows per workgroup, so short rows (DiffLocks' 64-wide q / k heads) keep
/// every thread busy. Per row: mean, then the mean square of the deviations,
/// then `(x - mean) / sqrt(var + eps) * scale + bias` (the last two passes
/// read the row from cache). `flags`: bit 0 = scale, bit 1 = bias present
/// (absent ones are bound to `x` and unread), bit 2 = RMS (no mean taken).
/// Workgroups index `wid.x + 65535 * wid.y`.
/// Bindings: 0=x, 1=scale, 2=bias, 3=out, 4=uniform `{rows, n, eps, flags, tpr}`.
pub const LAYER_NORM: &str = r#"
struct U { rows: u32, n: u32, eps: f32, flags: u32, tpr: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
var<workgroup> red: array<f32, 256>;
// Sum over this thread's row segment (`seg0` .. + tpr) of red; every thread
// of the workgroup takes part in the barriers.
fn total(t: u32, seg0: u32, v: f32) -> f32 {
  red[t] = v;
  workgroupBarrier();
  for (var s: u32 = u.tpr / 2u; s > 0u; s = s >> 1u) {
    if (t - seg0 < s) { red[t] = red[t] + red[t + s]; }
    workgroupBarrier();
  }
  let r = red[seg0];
  workgroupBarrier();
  return r;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  let lt = t % u.tpr;
  let seg0 = t - lt;
  let row = (wid.x + 65535u * wid.y) * (256u / u.tpr) + t / u.tpr;
  let live = row < u.rows;
  let base = row * u.n;
  let inv_n = 1.0 / f32(u.n);
  var acc: f32 = 0.0;
  if (live) { for (var i: u32 = lt; i < u.n; i = i + u.tpr) { acc = acc + x[base + i]; } }
  var mean = total(t, seg0, acc) * inv_n;
  if ((u.flags & 4u) != 0u) { mean = 0.0; }
  acc = 0.0;
  if (live) {
    for (var i: u32 = lt; i < u.n; i = i + u.tpr) { let d = x[base + i] - mean; acc = acc + d * d; }
  }
  let sd = sqrt(total(t, seg0, acc) * inv_n + u.eps);
  if (!live) { return; }
  for (var i: u32 = lt; i < u.n; i = i + u.tpr) {
    var y = (x[base + i] - mean) / sd;
    if ((u.flags & 1u) != 0u) { y = y * scale[i]; }
    if ((u.flags & 2u) != 0u) { y = y + bias[i]; }
    out[base + i] = y;
  }
}
"#;

/// Rotary embedding, rotate-half form, of x's first `2 * half` dims (the
/// rest pass through): with `x1, x2` its two halves, `y1 = x1 c - x2 s`,
/// `y2 = x2 c + x1 s`. Rows = every leading index of x; `c`, `s` hold `half`
/// values per row (per token and head: tables need not be shared across
/// heads). One thread per output element.
/// Bindings: 0=x, 1=cos, 2=sin, 3=out, 4=uniform `{total, d, half}`.
pub const ROTARY: &str = r#"
struct U { total: u32, d: u32, half: u32 };
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> c: array<f32>;
@group(0) @binding(2) var<storage, read> s: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
  let i = gid.y * (ng.x * 64u) + gid.x;
  if (i >= u.total) { return; }
  let r = i / u.d;
  let e = i - r * u.d;
  let base = r * u.d;
  if (e < u.half) {
    let t = r * u.half + e;
    out[i] = x[i] * c[t] - x[base + e + u.half] * s[t];
  } else if (e < 2u * u.half) {
    let j = e - u.half;
    let t = r * u.half + j;
    out[i] = x[i] * c[t] + x[base + j] * s[t];
  } else {
    out[i] = x[i];
  }
}
"#;

/// 2D neighborhood attention (Hassani et al.; NATTEN's `na2d`): every query
/// cell attends to the `ks x ks` window around it, shifted inside the grid at
/// the borders; scale 1 (the caller scales q and k). q, k, v, out:
/// `[h, w, heads, d]`. One workgroup per (cell, head); `ks * ks <= 64`,
/// `d <= 128`.
pub const NEIGHBORHOOD_ATTENTION: &str = r#"
struct U { h: u32, w: u32, heads: u32, d: u32, ks: u32, rows: u32 };
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
var<workgroup> qs: array<f32, 128>;
var<workgroup> lg: array<f32, 64>;
var<workgroup> base: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + 65535u * wid.y;
  if (row >= u.rows) { return; }
  let t = lid.x;
  let head = row % u.heads;
  let pix = row / u.heads;
  let y = i32(pix / u.w);
  let x = i32(pix % u.w);
  let half = i32(u.ks / 2u);
  let sy = u32(clamp(y - half, 0, i32(u.h) - i32(u.ks)));
  let sx = u32(clamp(x - half, 0, i32(u.w) - i32(u.ks)));
  let qb = (pix * u.heads + head) * u.d;
  for (var e: u32 = t; e < u.d; e = e + 64u) { qs[e] = q[qb + e]; }
  let n = u.ks * u.ks;
  if (t < n) {
    let kp = (sy + t / u.ks) * u.w + sx + t % u.ks;
    base[t] = (kp * u.heads + head) * u.d;
  }
  workgroupBarrier();
  if (t < n) {
    var s: f32 = 0.0;
    let kb = base[t];
    for (var e: u32 = 0u; e < u.d; e = e + 1u) { s = s + qs[e] * k[kb + e]; }
    lg[t] = s;
  }
  workgroupBarrier();
  if (t == 0u) {
    var m: f32 = -3.4e38;
    for (var i: u32 = 0u; i < n; i = i + 1u) { m = max(m, lg[i]); }
    var z: f32 = 0.0;
    for (var i: u32 = 0u; i < n; i = i + 1u) { let p = exp(lg[i] - m); lg[i] = p; z = z + p; }
    let inv = 1.0 / z;
    for (var i: u32 = 0u; i < n; i = i + 1u) { lg[i] = lg[i] * inv; }
  }
  workgroupBarrier();
  for (var e: u32 = t; e < u.d; e = e + 64u) {
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < n; i = i + 1u) { acc = acc + lg[i] * v[base[i] + e]; }
    out[qb + e] = acc;
  }
}
"#;

/// Largest head dim [`attention`] takes: its output accumulators are
/// registers (4 rows x `d` rounded up to the v slices, per 16 threads), past
/// this they spill.
pub const ATTENTION_MAX_D: u32 = 160;

/// Fused attention (online softmax, FlashAttention-2 style) for head dim
/// `d`: ONNX `Attention`'s 3-D form, `q [b, tq, heads * d]` over
/// `k, v [b, tk, heads * d]` to `[b, tq, heads * d]`, no mask; no score map
/// is ever stored. One 16x16 workgroup per 64 query rows of one head
/// (x = row tile, y = head, z = batch). Per 64-key block: scores as a 64x64
/// tile GEMM over 16-deep slices of q and k (4x4 per thread), the row max and
/// sum over the 16 threads sharing a row, the probabilities to workgroup
/// memory, then `o += p v` over 64-column slices of v (the last 32 or 16
/// when that holds the remainder), each thread holding 4 rows x 4 (2, 1) columns of every slice
/// in named registers (generated per `d`). Workgroup memory 32 KiB.
/// Bindings: 0=q, 1=k, 2=v, 3=out, 4=uniform `{tq, tk, heads, scale}`.
pub fn attention(d: u32) -> String {
    const ROWS: [&str; 4] = ["x", "y", "z", "w"];
    const LANES: [&str; 4] = ["x", "y", "z", "w"];
    let (mut decl, mut rescale, mut pv, mut store) =
        (String::new(), String::new(), String::new(), String::new());
    let (mut c, mut c0) = (0, 0);
    while c0 < d {
        // Slice width: 64 columns, the last one only as wide as it must be
        // (80 = 64 + 16). Never more slices than that: each re-reads p and
        // costs two barriers (d 40 as 32 + 16 ran 36% slower than one 64).
        let w = match d - c0 {
            r if r > 32 => 64,
            r if r > 16 => 32,
            _ => 16,
        };
        let n = w / 16; // columns per thread
        let ty = if n == 1 {
            "f32".to_string()
        } else {
            format!("vec{n}<f32>")
        };
        let per = w / 4; // staged values per thread
        for (i, r) in ROWS.iter().enumerate() {
            decl += &format!("  var o{c}_{i} = {ty}(0.0);\n");
            rescale += &format!("    o{c}_{i} = o{c}_{i} * al.{r};\n");
            store += &format!(
                "  {{ let r = row0 + 4u * ty + {i}u;\n    if (r < u.tq) {{\n      \
                 let de = {c0}u + {n}u * tx;\n      let ob = qb + r * hd + de;\n"
            );
            for (j, lane) in LANES.iter().take(n as usize).enumerate() {
                let o = if n == 1 {
                    format!("o{c}_{i}")
                } else {
                    format!("o{c}_{i}.{lane}")
                };
                store +=
                    &format!("      if (de + {j}u < D) {{ out[ob + {j}u] = {o} * inv.{r}; }}\n");
            }
            store += "    }\n  }\n";
        }
        let vv = (0..n)
            .map(|j| format!("vs[vi + {j}u]"))
            .collect::<Vec<_>>()
            .join(", ");
        pv += &format!(
            "    for (var e: u32 = 0u; e < {per}u; e = e + 1u) {{\n      \
             let vc = {per}u * (t % 4u) + e;\n      let de = {c0}u + vc;\n      \
             var x: f32 = 0.0;\n      \
             if (vk < u.tk && de < D) {{ x = v[kb + vk * hd + de]; }}\n      \
             vs[vr * {w}u + vc] = x;\n    }}\n    workgroupBarrier();\n    \
             for (var kk: u32 = 0u; kk < 64u; kk = kk + 1u) {{\n      \
             let pi = kk * 64u + 4u * ty;\n      \
             let pr = vec4<f32>(sh[pi], sh[pi + 1u], sh[pi + 2u], sh[pi + 3u]);\n      \
             let vi = kk * {w}u + {n}u * tx;\n      let vv = {ty}({vv});\n      \
             o{c}_0 = fma({ty}(pr.x), vv, o{c}_0);\n      \
             o{c}_1 = fma({ty}(pr.y), vv, o{c}_1);\n      \
             o{c}_2 = fma({ty}(pr.z), vv, o{c}_2);\n      \
             o{c}_3 = fma({ty}(pr.w), vv, o{c}_3);\n    }}\n    workgroupBarrier();\n"
        );
        c += 1;
        c0 += w;
    }
    ATTENTION
        .replace("__D__", &d.to_string())
        .replace("__DECL__", &decl)
        .replace("__RESCALE__", &rescale)
        .replace("__PV__", &pv)
        .replace("__STORE__", &store)
}

const ATTENTION: &str = r#"
struct U { tq: u32, tk: u32, heads: u32, scale: f32 };
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> u: U;
const D: u32 = __D__u;
// Scores phase: q slice [16 d][64 rows] at 0, k slice [16 d][64 keys] at
// 1024. Then the block's probabilities [64 keys][64 rows].
var<workgroup> sh: array<f32, 4096>;
// The row reductions' partials [64 rows][16 threads], then a v slice
// [64 keys][64 or 32 columns].
var<workgroup> vs: array<f32, 4096>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tx = lid.x;
  let ty = lid.y;
  let t = ty * 16u + tx;
  let row0 = wid.x * 64u;
  let hd = u.heads * D;
  let qb = wid.z * u.tq * hd + wid.y * D;
  let kb = wid.z * u.tk * hd + wid.y * D;
  // Staging: q / k row t / 4, d 4 (t % 4) .. +4; v key t / 4.
  let lr = t / 4u;
  let lk = 4u * (t % 4u);
  let vr = t / 4u;
  let lo = vec4<f32>(-3.0e38);
  var m = lo;
  var l = vec4<f32>(0.0);
__DECL__
  for (var k0: u32 = 0u; k0 < u.tk; k0 = k0 + 64u) {
    var s0 = vec4<f32>(0.0);
    var s1 = vec4<f32>(0.0);
    var s2 = vec4<f32>(0.0);
    var s3 = vec4<f32>(0.0);
    for (var d0: u32 = 0u; d0 < D; d0 = d0 + 16u) {
      let qr = row0 + lr;
      let kr = k0 + lr;
      for (var e: u32 = 0u; e < 4u; e = e + 1u) {
        let de = d0 + lk + e;
        var a: f32 = 0.0;
        var b: f32 = 0.0;
        if (de < D) {
          if (qr < u.tq) { a = q[qb + qr * hd + de] * u.scale; }
          if (kr < u.tk) { b = k[kb + kr * hd + de]; }
        }
        sh[(lk + e) * 64u + lr] = a;
        sh[1024u + (lk + e) * 64u + lr] = b;
      }
      workgroupBarrier();
      for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
        let ai = kk * 64u + 4u * ty;
        let bi = 1024u + kk * 64u + 4u * tx;
        let av = vec4<f32>(sh[ai], sh[ai + 1u], sh[ai + 2u], sh[ai + 3u]);
        let bv = vec4<f32>(sh[bi], sh[bi + 1u], sh[bi + 2u], sh[bi + 3u]);
        s0 = fma(vec4<f32>(av.x), bv, s0);
        s1 = fma(vec4<f32>(av.y), bv, s1);
        s2 = fma(vec4<f32>(av.z), bv, s2);
        s3 = fma(vec4<f32>(av.w), bv, s3);
      }
      workgroupBarrier();
    }
    // Keys past the end score as nothing.
    let kc = k0 + 4u * tx;
    let live = vec4<bool>(kc < u.tk, kc + 1u < u.tk, kc + 2u < u.tk, kc + 3u < u.tk);
    s0 = select(lo, s0, live);
    s1 = select(lo, s1, live);
    s2 = select(lo, s2, live);
    s3 = select(lo, s3, live);
    let rb = 64u * ty + tx;
    vs[rb] = max(max(s0.x, s0.y), max(s0.z, s0.w));
    vs[rb + 16u] = max(max(s1.x, s1.y), max(s1.z, s1.w));
    vs[rb + 32u] = max(max(s2.x, s2.y), max(s2.z, s2.w));
    vs[rb + 48u] = max(max(s3.x, s3.y), max(s3.z, s3.w));
    workgroupBarrier();
    var bm = lo;
    for (var j: u32 = 0u; j < 16u; j = j + 1u) {
      let ri = 64u * ty + j;
      bm = max(bm, vec4<f32>(vs[ri], vs[ri + 16u], vs[ri + 32u], vs[ri + 48u]));
    }
    workgroupBarrier();
    let mn = max(m, bm);
    let al = exp(m - mn);
    m = mn;
    let p0 = exp(s0 - vec4<f32>(mn.x));
    let p1 = exp(s1 - vec4<f32>(mn.y));
    let p2 = exp(s2 - vec4<f32>(mn.z));
    let p3 = exp(s3 - vec4<f32>(mn.w));
    vs[rb] = p0.x + p0.y + p0.z + p0.w;
    vs[rb + 16u] = p1.x + p1.y + p1.z + p1.w;
    vs[rb + 32u] = p2.x + p2.y + p2.z + p2.w;
    vs[rb + 48u] = p3.x + p3.y + p3.z + p3.w;
    // Probabilities [key][row]: this thread's keys 4 tx .. +4, rows 4 ty .. +4.
    let c0 = 4u * tx * 64u + 4u * ty;
    sh[c0] = p0.x;
    sh[c0 + 1u] = p1.x;
    sh[c0 + 2u] = p2.x;
    sh[c0 + 3u] = p3.x;
    sh[c0 + 64u] = p0.y;
    sh[c0 + 65u] = p1.y;
    sh[c0 + 66u] = p2.y;
    sh[c0 + 67u] = p3.y;
    sh[c0 + 128u] = p0.z;
    sh[c0 + 129u] = p1.z;
    sh[c0 + 130u] = p2.z;
    sh[c0 + 131u] = p3.z;
    sh[c0 + 192u] = p0.w;
    sh[c0 + 193u] = p1.w;
    sh[c0 + 194u] = p2.w;
    sh[c0 + 195u] = p3.w;
    workgroupBarrier();
    var bs = vec4<f32>(0.0);
    for (var j: u32 = 0u; j < 16u; j = j + 1u) {
      let ri = 64u * ty + j;
      bs = bs + vec4<f32>(vs[ri], vs[ri + 16u], vs[ri + 32u], vs[ri + 48u]);
    }
    l = l * al + bs;
    // The sums are read before v's first slice overwrites them.
    workgroupBarrier();
__RESCALE__
    let vk = k0 + vr;
__PV__
  }
  let inv = 1.0 / l;
__STORE__
}
"#;
