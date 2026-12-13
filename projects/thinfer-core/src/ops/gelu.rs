use super::{ActDtype, Op, WgslConfig};
use crate::backend::{BindingKind, BindingLayout};
use crate::tensor::F32;
use crate::{act_bf16_prelude, act_f16_prelude, act_store_bf16q, act_store_f32};

// Plain (non-gated) GELU: `out[i] = gate(x[i])`, two gates sharing the bodies:
//
// - [`GeluF32`]: `gelu_new`, the tanh approximation (HF `NewGELUActivation`,
//   torch `F.gelu(.., approximate="tanh")`):
//     0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//   The Wan / SkyReels-V2 DiT feed-forward is `proj_out(gelu_new(proj_in(x)))`
//   (diffusers `activation_fn="gelu-approximate"`), the umT5 gated FFN's
//   nonlinearity without the `* up` gate; single-input sibling of
//   [`super::gelu_mul::GeluMulF32`].
// - [`GeluErfF32`]: exact GELU, torch's default `F.gelu` /
//   `nn.TransformerEncoderLayer(activation="gelu")`:
//     0.5 * x * (1 + erf(x / sqrt(2)))
//   WGSL has no `erf`: Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7).
//
// Every variant promotes to f32 for the gate math and narrows only on the
// final store (the f16-IO / f32-accum pattern), matching `gelu_mul`.

// The gates, evaluated in f32. Local literal-producing macros so they compose
// inside `concat!` (which rejects const idents), mirroring `gelu_mul`.
macro_rules! gelu_fn {
    () => {
        r#"
fn gate(x: f32) -> f32 {
    let c = 0.7978845608028654; // sqrt(2/pi)
    let inner = c * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(inner));
}
"#
    };
}

macro_rules! gelu_erf_fn {
    () => {
        r#"
fn erf_as(z: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.3275911 * abs(z));
    let p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign(z) * (1.0 - p * exp(-z * z));
}
fn gate(x: f32) -> f32 {
    return 0.5 * x * (1.0 + erf_as(x * 0.7071067811865476));
}
"#
    };
}

// f32 / bf16-writes share one body (both store through `act_store`); the two
// consts differ only in the `act_store` prelude.
macro_rules! f32_body {
    () => {
        r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let i = gid.y * (ng.x * 64u) + gid.x;
    if (i >= arrayLength(&out)) { return; }
    out[i] = act_store(gate(x[i]));
}
"#
    };
}

macro_rules! bf16_packed_body {
    () => {
        r#"
@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let w = gid.y * (ng.x * 64u) + gid.x;
    if (w >= arrayLength(&out)) { return; }
    let xv = unpack_bf16x2(x[w]);
    out[w] = pack_bf16x2(gate(xv.x), gate(xv.y));
}
"#
    };
}

// Native f16 storage, f32 gate compute (promote inputs, narrow only on store).
macro_rules! f16_packed_body {
    () => {
        r#"
@group(0) @binding(0) var<storage, read> x: array<vec2<f16>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<f16>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let w = gid.y * (ng.x * 64u) + gid.x;
    if (w >= arrayLength(&out)) { return; }
    let xv = unpack_f16x2_f32(x[w]);
    out[w] = pack_f32_to_f16x2(gate(xv.x), gate(xv.y));
}
"#
    };
}

const LAYOUT: &[BindingLayout] = &[
    BindingLayout {
        slot: 0,
        kind: BindingKind::StorageRead,
    },
    BindingLayout {
        slot: 1,
        kind: BindingKind::StorageReadWrite,
    },
];

/// One GELU op per gate: the four act-dtype shaders of `$gate`.
macro_rules! gelu_op {
    ($name:ident, $id:literal, $gate:ident) => {
        pub struct $name;

        impl Op for $name {
            const KERNEL_ID: &'static str = $id;
            type Dtype = F32;
            const INPUTS: &'static [&'static str] = &["gelu/x"];
            const OUTPUT: &'static str = "gelu/out";
            fn wgsl(cfg: &WgslConfig) -> &'static str {
                match (cfg.act_dtype, cfg.bf16_quant_writes) {
                    (ActDtype::F32, false) => concat!(act_store_f32!(), $gate!(), f32_body!()),
                    (ActDtype::F32, true) => concat!(act_store_bf16q!(), $gate!(), f32_body!()),
                    (ActDtype::Bf16, _) => {
                        concat!(act_bf16_prelude!(), $gate!(), bf16_packed_body!())
                    }
                    (ActDtype::F16, _) => {
                        concat!(act_f16_prelude!(), $gate!(), f16_packed_body!())
                    }
                    (ActDtype::I8, _) => {
                        unreachable!("ActDtype::I8 is never a block-level act dtype")
                    }
                }
            }
            fn layout() -> &'static [BindingLayout] {
                LAYOUT
            }
        }
    };
}

gelu_op!(GeluF32, "gelu.f32", gelu_fn);
gelu_op!(GeluErfF32, "gelu_erf.f32", gelu_erf_fn);
