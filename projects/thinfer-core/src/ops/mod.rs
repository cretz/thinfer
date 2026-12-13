use crate::backend::{Backend, Binding, BindingLayout, BufRef};
use crate::tensor::ComputeDtype;

/// Block size for I8 activation scale granularity. One `(scale_f16, zero_f16)`
/// parameter pair per `BK_I8`-element chunk along the dim axis (4 bytes per
/// block, matching the old f32-scale-only layout, but now carrying both an
/// asymmetric scale and zero point - llama.cpp Q8_1 style). Matches
/// `matmul_i8`'s `BK=32` so producer kernels emit matmul-ready params
/// directly (no transcode).
pub const BK_I8: u32 = 32;

pub mod act_quant;
pub mod add;
pub mod avgdown3d;
pub mod bcast_add;
pub mod bcast_affine;
pub mod bcast_fma;
pub mod bcast_modulate;
pub mod bcast_mul;
pub mod bf16_block_sum;
pub mod cast_act;
pub mod concat_time;
pub mod conv1d;
pub mod conv2d;
pub mod conv3d;
pub mod conv_transpose1d;
pub mod depth_to_space3d;
pub mod dequant;
pub mod dequant_i8;
pub mod dupup3d;
pub mod gated_head_mul;
pub mod gelu;
pub mod gelu_mul;
pub mod group_norm;
pub mod hadamard;
pub mod hunyuan_upsample3d;
pub mod layernorm;
pub mod leaky_relu;
pub mod llm;
pub mod matmul;
pub mod matmul_coopmat;
pub mod matmul_i8;
pub mod matmul_i8_bf16;
pub mod memcat;
pub mod mul;
pub mod nvfp4;
pub mod pixel_norm3d;
pub mod qkv_split;
pub mod rehyat;
pub mod relpos_bias;
pub mod relu;
pub mod replicate_pad1d;
pub mod rmsnorm;
pub mod rmsnorm3d;
pub mod rmsnorm_gemma;
pub mod rope;
pub mod scale;
pub mod scatter_pad_rows;
pub mod sdpa;
pub mod sdpa_i8;
pub mod sigmoid_mul;
pub mod silu;
pub mod silu_mul;
pub mod silu_mul_fused;
pub mod snake_beta;
pub mod softmax;
pub mod tanh;
pub mod transpose12;
pub mod upsample2d_nearest;
pub mod weight_prep;
pub mod window_attn;

pub use add::AddF32;
pub(crate) use avgdown3d::dispatch_avgdown3d;
pub use avgdown3d::{AvgDown3dBufs, AvgDown3dF32, AvgDown3dOp};
pub(crate) use bcast_add::dispatch_bcast_add;
pub use bcast_add::{BcastAddBufs, BcastAddF32, BcastAddOp};
pub(crate) use bcast_affine::dispatch_bcast_affine;
pub use bcast_affine::{BcastAffineBufs, BcastAffineF32, BcastAffineOp};
pub(crate) use bcast_fma::dispatch_bcast_fma;
pub use bcast_fma::{BcastFmaBufs, BcastFmaF32, BcastFmaOp};
pub(crate) use bcast_modulate::dispatch_bcast_modulate;
pub use bcast_modulate::{BcastModulateBufs, BcastModulateF32, BcastModulateOp};
pub use bcast_mul::BcastMulF32;
pub use cast_act::{Bf16ToF16, Bf16ToF32, F16ToBf16, F32ToBf16};
pub(crate) use concat_time::dispatch_concat_time;
pub use concat_time::{ConcatTimeBufs, ConcatTimeF32, ConcatTimeOp};
pub(crate) use conv_transpose1d::dispatch_conv_transpose1d;
pub use conv_transpose1d::{
    ConvTranspose1dBufs, ConvTranspose1dF32, ConvTranspose1dOp, conv_transpose1d_lout,
};
pub(crate) use conv1d::dispatch_conv1d;
pub use conv1d::{Conv1dBufs, Conv1dF32, Conv1dOp, conv1d_lout, conv1d_uniform_bytes};
pub(crate) use conv2d::dispatch_conv2d;
pub use conv2d::{Conv2dBufs, Conv2dConfig, Conv2dF32, Conv2dOp};
pub(crate) use conv3d::dispatch_conv3d;
pub use conv3d::{Conv3dBufs, Conv3dConfig, Conv3dF32, Conv3dOp};
pub(crate) use depth_to_space3d::dispatch_depth_to_space3d;
pub use depth_to_space3d::{DepthToSpace3dBufs, DepthToSpace3dF32, DepthToSpace3dOp};
pub use dequant::{DequantBufs, DequantScheme, dispatch_dequant};
pub(crate) use dupup3d::dispatch_dupup3d;
pub use dupup3d::{DupUp3dBufs, DupUp3dF32, DupUp3dOp};
pub use gated_head_mul::GatedHeadMulF32;
pub use gelu::{GeluErfF32, GeluF32};
pub use gelu_mul::GeluMulF32;
pub(crate) use group_norm::dispatch_group_norm;
pub use group_norm::{GroupNormBufs, GroupNormF32, GroupNormOp};
pub(crate) use hunyuan_upsample3d::dispatch_hunyuan_upsample3d;
pub use hunyuan_upsample3d::{HunyuanUpsample3dBufs, HunyuanUpsample3dF32, HunyuanUpsample3dOp};
pub(crate) use layernorm::dispatch_layernorm;
pub use layernorm::{LayerNormBufs, LayerNormF32, LayerNormOp};
pub(crate) use leaky_relu::dispatch_leaky_relu;
pub use leaky_relu::{LeakyReluBufs, LeakyReluF32, LeakyReluOp, leaky_relu_uniform_bytes};
pub use matmul::{
    GemmDesc, GemmType, MatMulConfig, MatMulF32, MatmulBufs, MatmulOp, dispatch_matmul,
};
pub(crate) use memcat::dispatch_memcat;
pub use memcat::{MemCatBufs, MemCatF32, MemCatOp};
pub use mul::MulF32;
pub(crate) use pixel_norm3d::dispatch_pixel_norm3d;
pub use pixel_norm3d::{PixelNorm3dBufs, PixelNorm3dF32, PixelNorm3dOp};
pub(crate) use qkv_split::dispatch_qkv_split;
pub use qkv_split::{QkvSplitBufs, QkvSplitF32, QkvSplitHeadwiseF32, QkvSplitOp};
pub use rehyat::{
    GroupedMatmulBufs, GroupedMatmulF32, GroupedMatmulOp, PolyExpandBufs, PolyExpandF32,
    PolyExpandOp, RehyatAttnBufs, RehyatAttnF32, RehyatAttnOp, RehyatStateUpdateBufs,
    RehyatStateUpdateF32, RehyatStateUpdateOp,
};
pub(crate) use rehyat::{
    dispatch_grouped_matmul, dispatch_poly_expand, dispatch_rehyat_attn,
    dispatch_rehyat_state_update,
};
pub(crate) use relpos_bias::dispatch_relpos_bias;
pub use relpos_bias::{
    RelposBiasBufs, RelposBiasF32, RelposBiasOp, relative_position_bucket, relpos_bucket_map,
};
pub use relu::ReluF32;
pub(crate) use replicate_pad1d::dispatch_replicate_pad1d;
pub use replicate_pad1d::{
    ReplicatePad1dBufs, ReplicatePad1dF32, ReplicatePad1dOp, crop1d_uniform_bytes,
    replicate_pad1d_uniform_bytes,
};
pub(crate) use rmsnorm::dispatch_rmsnorm;
pub use rmsnorm::{RmsNormBufs, RmsNormF32, RmsNormOp};
pub use rmsnorm_gemma::RmsNormGemmaF32;
pub(crate) use rmsnorm3d::dispatch_rmsnorm3d;
pub use rmsnorm3d::{RmsNorm3dBufs, RmsNorm3dF32, RmsNorm3dOp};
pub(crate) use rope::dispatch_rope;
pub use rope::{RopeBufs, RopeF32, RopeF32HalfRot, RopeF32HalfRotPartial, RopeF32Mrope, RopeOp};
pub(crate) use scale::dispatch_scale;
pub use scale::{ScaleBufs, ScaleF32, ScaleOp, scale_uniform_bytes};
pub(crate) use scatter_pad_rows::dispatch_scatter_pad_rows;
pub use scatter_pad_rows::{ScatterPadRowsBufs, ScatterPadRowsF32, ScatterPadRowsOp};
pub use sdpa::{
    SdpaBufs, SdpaDecode, SdpaF32, SdpaF32LargeD, SdpaF32LargeDCausal, SdpaOp, build_f16_sg_wgsl,
    build_f16_sg_windowed_wgsl, f16_sg_workgroups,
};
pub(crate) use sdpa::{dispatch_sdpa, dispatch_sdpa_f16_sg};
pub use sigmoid_mul::SigmoidMulF32;
pub use silu::SiluF32;
pub use silu_mul::SiluMulF32;
#[cfg(feature = "conformance")]
pub(crate) use silu_mul_fused::dispatch_silu_mul_fused;
pub use silu_mul_fused::{SiluMulFusedBufs, SiluMulFusedF32, SiluMulFusedOp};
pub(crate) use snake_beta::dispatch_snake_beta;
pub use snake_beta::{
    SnakeBetaBufs, SnakeBetaF32, SnakeBetaOp, SnakeF32, snake_beta_uniform_bytes,
};
#[cfg(feature = "conformance")]
pub(crate) use softmax::dispatch_softmax;
pub use softmax::{SoftmaxBufs, SoftmaxF32, SoftmaxOp};
pub use tanh::TanhF32;
pub(crate) use transpose12::dispatch_transpose12;
pub use transpose12::{Transpose12Bufs, Transpose12F32, Transpose12Op};
pub(crate) use upsample2d_nearest::dispatch_upsample2d_nearest;
pub use upsample2d_nearest::{Upsample2dNearestBufs, Upsample2dNearestF32, Upsample2dNearestOp};

/// WebGPU caps dispatch size at 65535 per dimension. For elementwise kernels
/// with `wgsize` invocations per workgroup operating on N elements, we need
/// ceil(N/wgsize) workgroups; once that exceeds 65535 we have to distribute
/// across the Y dimension. Shaders that consume the result use the
/// `LINEAR_INDEX_PREAMBLE` snippet (or its equivalent) to recover the linear
/// element index. Pass `wgsize` matching the shader's `@workgroup_size`.
pub fn linear_workgroups(n: u32, wgsize: u32) -> [u32; 3] {
    const MAX_DIM: u32 = 65535;
    let total = n.div_ceil(wgsize);
    if total <= MAX_DIM {
        [total, 1, 1]
    } else {
        let y = total.div_ceil(MAX_DIM);
        [MAX_DIM, y, 1]
    }
}

/// Drop-in WGSL preamble for kernels that index a flat output array. Replaces
/// `let i = gid.x;` with a 2D-aware computation. Requires the shader's `main`
/// to declare `@builtin(num_workgroups) ng: vec3<u32>` alongside `gid`.
/// `WG_X` is the shader's `@workgroup_size(X)` (almost always 64).
pub const LINEAR_INDEX_64: &str = "let i = gid.y * (ng.x * 64u) + gid.x;";

/// On-GPU storage layout for weight bindings. F32: declared `array<f32>`,
/// read directly. Bf16: declared `array<u32>` with 2 bf16 elements packed
/// per word, unpacked via a per-binding `load_*` helper that bitcasts the
/// upper-16 bits into f32. Compute is always fp32 in M1; this only affects
/// memory layout and the load path.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WeightDtype {
    #[default]
    F32,
    Bf16,
    /// Native f16 weight storage (`array<vec2<f16>>`, paired along K). Used as
    /// the dense workspace target for the dequant-once Quant path when the
    /// adapter exposes `SHADER_F16`. Two K-adjacent elements per word, matching
    /// the F16-act `tile_b` layout so the matmul B-load skips the
    /// bf16-unpack -> f32 -> f16-narrow round-trip the Bf16 workspace forces.
    /// Magnitude-unsafe for raw bf16-trained safetensors (Z-Image values
    /// exceed 65504); only set when the upstream producer (dequant kernel)
    /// guarantees in-range values, e.g. Q-block scales.
    F16,
    /// Block-quantized weight (GGUF lineage). The scheme carries layout
    /// constants + WGSL helpers via [`crate::quant::QuantKind`].
    Quant(crate::quant::QuantKind),
}

impl WeightDtype {
    pub fn hint(&self) -> &'static str {
        match self {
            Self::F32 => "wf32",
            Self::Bf16 => "wbf16",
            Self::F16 => "wf16",
            Self::Quant(crate::quant::QuantKind::Q8_0) => "wq80",
            Self::Quant(crate::quant::QuantKind::Q4_0) => "wq40",
            Self::Quant(crate::quant::QuantKind::Q5_0) => "wq50",
            Self::Quant(crate::quant::QuantKind::Q5_1) => "wq51",
            Self::Quant(crate::quant::QuantKind::Q4_K) => "wq4k",
            Self::Quant(crate::quant::QuantKind::Q5_K) => "wq5k",
            Self::Quant(crate::quant::QuantKind::Q6_K) => "wq6k",
        }
    }
}

/// On-GPU storage layout for activation tensors (kernel inputs/outputs that
/// are not weights). Decouples activation storage encoding from compute dtype:
/// kernels stay fp32-compute, only the load/store path changes.
///
/// - `F32`: `array<f32>` storage, one element per word. Baseline.
/// - `Bf16`: `array<u32>` storage with K=2 bf16 elements packed per word.
///   Implies RNE rounding on every activation-producing store (the packed
///   format is itself the rounded value).
/// - `F16`: `array<vec2<f16>>` native storage. 4-byte stride (same as
///   Bf16-packed) but typed — kernels read `vec2<f16>` directly, no
///   bitcast. Requires the wgpu `SHADER_F16` feature (WGSL `enable f16;`).
///   Pure-pointwise ops compute in `vec2<f16>` for native SIMD throughput
///   on Apple Silicon / Intel Xe / vec2-aware discrete GPUs. Ops that
///   reduce (matmul, sdpa, rmsnorm, layernorm) widen to f32 internally —
///   f16 mantissa (10 bits) loses too many bits across K=3840 / K=10240
///   dot products and softmax `exp()` saturates at ~65504. The widen
///   happens at the reduction boundary, not at every op boundary.
///
/// Designed extensibly: the per-word element count (`elems_per_word`) covers
/// future fp16-packed (K=2) and fp8-packed (K=4) variants. Kernels generate
/// their main loop over K consecutive elements per thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ActDtype {
    #[default]
    F32,
    Bf16,
    F16,
    /// Packed int8 activation storage (`array<u32>`, 4 i8 elements per word)
    /// paired with a sibling per-(rows, dim/`BK_I8`) parameter buffer
    /// `array<vec2<f16>>` carrying `(scale_f16, zero_f16)` per block
    /// (llama.cpp Q8_1-style asymmetric). Same total bytes as the old
    /// scale-only layout (4 B per block); halves activation VRAM versus
    /// F16/Bf16.
    ///
    /// Cross-op contract: every i8 activation binding is a pair
    /// `(data: array<u32>, params: array<vec2<f16>>)` where `params.len() ==
    /// rows * (dim / BK_I8)`. Each `params[i]` is `vec2<f16>(scale, zero)`;
    /// dequant is `q * scale + zero`. Producer kernels emit matmul-ready
    /// params directly, so there is no transcode at the matmul boundary.
    /// The same granularity flows through pointwise, reduction, qkv-split,
    /// rope, and sdpa.
    ///
    /// Asymmetric (not symmetric amax-only) so the heavy-tailed late-block
    /// residual stream does not accumulate RTNE bias across 30 DiT blocks;
    /// symmetric quant is unbiased on symmetric distributions but biased on
    /// skewed ones (the bias compounds through the residual and matmul
    /// per-column mean asymmetry, degrading the output by block 28).
    ///
    /// Only valid when the adapter exposes `Packed4x8IntegerDotProduct` and
    /// `SHADER_F16` (the latter for vec2<f16> mask in sdpa_i8), and only
    /// when weights are also Quant (the DP4A matmul path) - F32/Bf16/F16
    /// weight paths don't benefit and would accumulate quant noise for no
    /// VRAM win.
    I8,
}

impl ActDtype {
    pub const fn bytes_per_elem(&self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::Bf16 => 2,
            Self::F16 => 2,
            Self::I8 => 1,
        }
    }
    /// Elements packed per 4-byte storage word. Drives the per-thread output
    /// count in elementwise kernels.
    pub const fn elems_per_word(&self) -> u32 {
        match self {
            Self::F32 => 1,
            Self::Bf16 => 2,
            Self::F16 => 2,
            Self::I8 => 4,
        }
    }
    pub fn hint(&self) -> &'static str {
        match self {
            Self::F32 => "af32",
            Self::Bf16 => "abf16",
            Self::F16 => "af16",
            Self::I8 => "ai8",
        }
    }
    /// True when this dtype implies packed `array<u32>` storage (multiple
    /// elements per word). Drives kernel-side dispatch shape decisions that
    /// are shared across Bf16-packed, F16-packed, and I8-packed paths.
    pub const fn is_packed(&self) -> bool {
        matches!(self, Self::Bf16 | Self::F16 | Self::I8)
    }
    /// Size of the paired per-(rows, dim/`BK_I8`) f32 scale buffer for an
    /// `[rows, dim]` activation. Zero for non-I8 dtypes (scale is implicit
    /// in the storage encoding). For I8, one f32 scale per 32-element block
    /// per row, matching the cross-op contract.
    pub const fn scale_bytes(&self, rows: u64, dim: u64) -> u64 {
        match self {
            Self::I8 => {
                let bk = BK_I8 as u64;
                assert!(dim.is_multiple_of(bk), "I8 dim must be multiple of BK_I8");
                rows * (dim / bk) * 4
            }
            _ => 0,
        }
    }
    /// Scale-buffer element count (f32 elements) for an `[rows, dim]` I8
    /// activation. Convenience over `scale_bytes / 4`.
    pub const fn scale_len(&self, rows: u64, dim: u64) -> u64 {
        match self {
            Self::I8 => {
                let bk = BK_I8 as u64;
                assert!(dim.is_multiple_of(bk), "I8 dim must be multiple of BK_I8");
                rows * (dim / bk)
            }
            _ => 0,
        }
    }
}

/// Selects which compiled variant of an op's WGSL to use. Each op trait's
/// `wgsl(&WgslConfig)` returns a single `&'static str`.
///
/// `bf16_quant_writes`: round every activation-producing store to bf16 precision
/// (RNE, NaN/inf passthrough) while keeping `array<f32>` storage layout. Compute
/// and accumulator state stay fp32. The intermediate "rounded but not packed"
/// mode; matches PyTorch's bf16 dtype semantics for diff-against-reference.
/// Ignored / redundant when `act_dtype == ActDtype::Bf16` (packed storage is
/// itself the rounded value).
///
/// `act_dtype`: on-GPU storage layout for activation buffers. Orthogonal to
/// `bf16_quant_writes`; `Bf16` halves activation VRAM and bandwidth. See
/// [`ActDtype`].
///
/// `weight_dtype`: on-GPU storage format for weight bindings. See
/// [`WeightDtype`]. Ops without weight bindings ignore this.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WgslConfig {
    pub bf16_quant_writes: bool,
    pub act_dtype: ActDtype,
    pub weight_dtype: WeightDtype,
}

impl WgslConfig {
    pub const FP32: Self = Self {
        bf16_quant_writes: false,
        act_dtype: ActDtype::F32,
        weight_dtype: WeightDtype::F32,
    };
    pub const BF16_QUANT_WRITES: Self = Self {
        bf16_quant_writes: true,
        act_dtype: ActDtype::F32,
        weight_dtype: WeightDtype::F32,
    };
    /// Packed-bf16 activation storage. Pairs with bf16 weights since this is
    /// the production config; the conformance bf16p fixture also stores all
    /// weight tensors as native bf16.
    pub const BF16_PACKED: Self = Self {
        bf16_quant_writes: false,
        act_dtype: ActDtype::Bf16,
        weight_dtype: WeightDtype::Bf16,
    };
    /// Native f16 activation storage (`array<vec2<f16>>`), bf16 weights.
    /// Used when SHADER_F16 is available; pairs naturally with the Quant
    /// matmul path (dequant -> f32 accum -> narrow to f16) and with the
    /// bf16-weight ops in the DiT block (adaLN matmul, refiners,
    /// embedders, norms, biases).
    pub const F16_NATIVE_WBF16: Self = Self {
        bf16_quant_writes: false,
        act_dtype: ActDtype::F16,
        weight_dtype: WeightDtype::Bf16,
    };
    /// Packed-i8 activation storage with per-row f16 scale, paired with bf16
    /// weights (in-block bf16 ops: adaLN modulation, biases, refiners). The
    /// matmul Quant-weight pairing is constructed dynamically at the call
    /// site via `WgslConfig { act_dtype: I8, weight_dtype: Quant(kind), .. }`.
    pub const I8_PACKED_WBF16: Self = Self {
        bf16_quant_writes: false,
        act_dtype: ActDtype::I8,
        weight_dtype: WeightDtype::Bf16,
    };

    /// Short tag for `KernelKey` hints and pipeline-cache disambiguation.
    /// Must change whenever any cfg field changes - the same kernel id with
    /// different `WgslConfig` values needs distinct cache entries.
    ///
    /// Quant variants short-circuit through the component hint to keep the
    /// match arm count linear instead of cartesian. Existing legacy strings
    /// for the F32/Bf16 cartesian are preserved verbatim so prior pipeline
    /// cache keys remain stable.
    pub fn hint(&self) -> String {
        if let WeightDtype::Quant(_) = self.weight_dtype {
            // Quant-weights kernels: combine component hints. bf16_quant_writes
            // is meaningful only when act_dtype is F32.
            let q = if self.bf16_quant_writes && self.act_dtype == ActDtype::F32 {
                "bf16q-"
            } else {
                ""
            };
            return format!(
                "{}{}-{}",
                q,
                self.act_dtype.hint(),
                self.weight_dtype.hint()
            );
        }
        let legacy = match (self.bf16_quant_writes, self.act_dtype, self.weight_dtype) {
            (false, ActDtype::F32, WeightDtype::F32) => "",
            (true, ActDtype::F32, WeightDtype::F32) => "bf16q",
            (false, ActDtype::F32, WeightDtype::Bf16) => "wbf16",
            (true, ActDtype::F32, WeightDtype::Bf16) => "bf16q-wbf16",
            (_, ActDtype::Bf16, WeightDtype::F32) => "abf16-wf32",
            (_, ActDtype::Bf16, WeightDtype::Bf16) => "abf16",
            // F16 acts: bf16_quant_writes is meaningless (storage is itself
            // f16-rounded). The same hint covers both `bf16_quant_writes`
            // values. Pair across the two weight types we exercise (F32
            // and Bf16); F16+Quant is handled by the Quant branch above.
            (_, ActDtype::F16, WeightDtype::F32) => "af16-wf32",
            (_, ActDtype::F16, WeightDtype::Bf16) => "af16-wbf16",
            (_, ActDtype::F16, WeightDtype::F16) => "af16-wf16",
            (_, ActDtype::F32, WeightDtype::F16) => "af32-wf16",
            (_, ActDtype::Bf16, WeightDtype::F16) => "abf16-wf16",
            // I8 acts: bf16_quant_writes is meaningless (i8 storage is itself
            // lossy and recomputes scale at every producing store). Pair
            // across the non-Quant weight dtypes; I8+Quant routes through the
            // Quant branch above.
            (_, ActDtype::I8, WeightDtype::F32) => "ai8-wf32",
            (_, ActDtype::I8, WeightDtype::Bf16) => "ai8-wbf16",
            (_, ActDtype::I8, WeightDtype::F16) => "ai8-wf16",
            (_, _, WeightDtype::Quant(_)) => unreachable!("handled above"),
        };
        legacy.to_string()
    }
}

/// WGSL prelude for packed-bf16 activation storage. Defines:
/// - `unpack_bf16x2(w: u32) -> vec2<f32>` reads two bf16 elements from a word.
/// - `round_bf16(x: f32) -> u32` RNE-rounds f32 to bf16 bits (low 16, NaN/inf
///   passthrough).
/// - `pack_bf16x2(lo: f32, hi: f32) -> u32` packs two f32 values to a word.
///
/// Inlined via `concat!` into every kernel whose `WgslConfig.act_dtype ==
/// ActDtype::Bf16`. Reads stay fp32-compute; only the load/store path packs.
/// Declared as a macro so `concat!` callers can splice it.
/// WGSL prelude for native f16 activation storage. Emits:
/// - `enable f16;` directive (must precede every other declaration).
/// - `unpack_f16x2_f32(v: vec2<f16>) -> vec2<f32>` — widen for mixed-dtype
///   compute (e.g. f16 act + bf16 weight bias add).
/// - `pack_f32_to_f16x2(lo: f32, hi: f32) -> vec2<f16>` — narrow at the
///   reduction boundary (matmul output, sdpa output).
///
/// Pure-pointwise kernels (silu, mul, add, tanh, bcast_fma, silu_mul,
/// qkv_split, scatter_pad_rows) do NOT widen — they compute in `vec2<f16>`
/// directly for native SIMD throughput on Apple Silicon / Intel Xe / vec2-
/// aware discrete GPUs. The widen helpers are only used by ops that mix
/// f16 activations with bf16 weights or that reduce internally.
/// WGSL prelude for packed-i8 activation storage with per-block
/// `(scale_f16, zero_f16)` params (llama.cpp Q8_1-style asymmetric quant).
/// Emits `enable f16;` so kernels can declare the params buffer as
/// `array<vec2<f16>>` directly. Helpers:
/// - `unpack_i8x4_aff(w: u32, p: vec2<f16>) -> vec4<f32>` - sign-extend 4
///   packed bytes and reconstruct `q * scale + zero`.
/// - `params_from_minmax(mn: f32, mx: f32) -> vec2<f16>` - build
///   `(scale, zero)` such that x=mn maps to q=-127 and x=mx maps to q=+127.
///   `scale = (mx-mn)/254` (signed-i8 [-127, 127] range, 254 levels keeps
///   DP4A `dot4I8Packed` overflow-safe). Degenerate range emits a tiny
///   non-zero scale + zero=mn so dequant returns mn (no NaN from zero scale).
/// - `pack_f32x4_aff_to_i8(v: vec4<f32>, p: vec2<f16>) -> u32` - saturating
///   round-to-nearest of `(x - zero) / scale`, clamped to `[-127, 127]`.
///
/// Per-block (min, max) REDUCTION is kernel-specific (depends on workgroup
/// shape and how the workgroup spans rows/blocks). It does NOT live in the
/// prelude. Each producing op runs its own reduction then calls
/// `params_from_minmax` + `pack_f32x4_aff_to_i8`.
#[macro_export]
macro_rules! act_i8_prelude {
    () => {
        concat!(
            "enable f16;\n",
            "fn unpack_i8x4_aff(w: u32, p: vec2<f16>) -> vec4<f32> {\n",
            "  let b0 = i32(w << 24u) >> 24u;\n",
            "  let b1 = i32(w << 16u) >> 24u;\n",
            "  let b2 = i32(w <<  8u) >> 24u;\n",
            "  let b3 = i32(w       ) >> 24u;\n",
            "  let s = f32(p.x);\n",
            "  let z = f32(p.y);\n",
            "  return vec4<f32>(f32(b0), f32(b1), f32(b2), f32(b3)) * s + vec4<f32>(z);\n",
            "}\n",
            "fn params_from_minmax(mn: f32, mx: f32) -> vec2<f16> {\n",
            "  let range = mx - mn;\n",
            "  let s = select(range / 254.0, 1.0e-30, range <= 0.0);\n",
            "  let z = mn + 127.0 * s;\n",
            "  return vec2<f16>(f16(s), f16(z));\n",
            "}\n",
            "fn pack_f32x4_aff_to_i8(v: vec4<f32>, p: vec2<f16>) -> u32 {\n",
            "  let s = f32(p.x);\n",
            "  let z = f32(p.y);\n",
            "  let inv = 1.0 / s;\n",
            "  let q = clamp(round((v - vec4<f32>(z)) * inv), vec4<f32>(-127.0), vec4<f32>(127.0));\n",
            "  let b0 = u32(i32(q.x)) & 0xFFu;\n",
            "  let b1 = u32(i32(q.y)) & 0xFFu;\n",
            "  let b2 = u32(i32(q.z)) & 0xFFu;\n",
            "  let b3 = u32(i32(q.w)) & 0xFFu;\n",
            "  return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);\n",
            "}\n",
            // f32-arg variants for kernels (e.g. sdpa_i8) whose fused buffer
            // is bound as `array<u32>` and reads params via unpack2x16float.
            "fn unpack_i8x4_aff_raw(w: u32, s: f32, z: f32) -> vec4<f32> {\n",
            "  let b0 = i32(w << 24u) >> 24u;\n",
            "  let b1 = i32(w << 16u) >> 24u;\n",
            "  let b2 = i32(w <<  8u) >> 24u;\n",
            "  let b3 = i32(w       ) >> 24u;\n",
            "  return vec4<f32>(f32(b0), f32(b1), f32(b2), f32(b3)) * s + vec4<f32>(z);\n",
            "}\n",
            "fn pack_f32x4_aff_to_i8_raw(v: vec4<f32>, s: f32, z: f32) -> u32 {\n",
            "  let inv = 1.0 / s;\n",
            "  let q = clamp(round((v - vec4<f32>(z)) * inv), vec4<f32>(-127.0), vec4<f32>(127.0));\n",
            "  let b0 = u32(i32(q.x)) & 0xFFu;\n",
            "  let b1 = u32(i32(q.y)) & 0xFFu;\n",
            "  let b2 = u32(i32(q.z)) & 0xFFu;\n",
            "  let b3 = u32(i32(q.w)) & 0xFFu;\n",
            "  return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);\n",
            "}\n",
        )
    };
}

#[macro_export]
macro_rules! act_f16_prelude {
    () => {
        concat!(
            "enable f16;\n",
            "fn unpack_f16x2_f32(v: vec2<f16>) -> vec2<f32> { return vec2<f32>(v); }\n",
            "fn pack_f32_to_f16x2(lo: f32, hi: f32) -> vec2<f16> { return vec2<f16>(f16(lo), f16(hi)); }\n",
        )
    };
}

#[macro_export]
macro_rules! act_bf16_prelude {
    () => {
        concat!(
            "fn unpack_bf16x2(w: u32) -> vec2<f32> {\n",
            "  let lo = bitcast<f32>((w & 0xFFFFu) << 16u);\n",
            "  let hi = bitcast<f32>(w & 0xFFFF0000u);\n",
            "  return vec2<f32>(lo, hi);\n",
            "}\n",
            "fn round_bf16(x: f32) -> u32 {\n",
            "  let b = bitcast<u32>(x);\n",
            "  if ((b & 0x7F800000u) == 0x7F800000u) { return (b >> 16u) & 0xFFFFu; }\n",
            "  let l = (b >> 16u) & 1u;\n",
            "  return ((b + 0x7FFFu + l) >> 16u) & 0xFFFFu;\n",
            "}\n",
            "fn pack_bf16x2(lo: f32, hi: f32) -> u32 {\n",
            "  return round_bf16(lo) | (round_bf16(hi) << 16u);\n",
            "}\n",
        )
    };
}

/// WGSL prelude defining `act_store(x)`. Identity in the f32 path; RNE-round
/// to bf16 (NaN/inf passthrough) in the `bf16_quant_writes` path. Used as a
/// literal-producing macro so it composes with `concat!`.
#[macro_export]
macro_rules! act_store_f32 {
    () => {
        "fn act_store(x: f32) -> f32 { return x; }\n"
    };
}
#[macro_export]
macro_rules! act_store_bf16q {
    () => {
        concat!(
            "fn act_store(x: f32) -> f32 { ",
            "let b = bitcast<u32>(x); ",
            "if ((b & 0x7F800000u) == 0x7F800000u) { return x; } ",
            "let l = (b >> 16u) & 1u; ",
            "return bitcast<f32>((b + 0x7FFFu + l) & 0xFFFF0000u); ",
            "}\n",
        )
    };
}

/// Emits a pair of `&'static str` consts from a single WGSL body literal:
/// the fp32 variant and the bf16-quantized-writes variant. Body uses
/// `act_store(x)` placeholders at activation-producing stores. No weight
/// bindings - for ops with weights, see `weight_op_wgsl!` which threads
/// both `act_store` and the `load_*` weight-binding helper.
#[macro_export]
macro_rules! wgsl_with_bf16_variant {
    ($vis:vis $fp32:ident, $bf16q:ident = $body:expr) => {
        $vis const $fp32: &str = concat!($crate::act_store_f32!(), $body);
        $vis const $bf16q: &str = concat!($crate::act_store_bf16q!(), $body);
    };
}

/// Emits 4 `&'static str` consts covering the cross-product of
/// `bf16_quant_writes` x `weight_dtype`. Each op passes raw string literal
/// chunks for the WGSL @compute body plus the per-encoding binding-and-helper
/// preamble. Caller's `wgsl()` matches on `WgslConfig` to pick the variant.
///
/// `body` must reference `act_store(x)` at output stores and `load_<name>(i)`
/// when reading a weight binding. `f32_bindings` and `bf16_bindings` declare
/// the matching `@binding(...) ...` and the corresponding `load_*` helpers.
#[macro_export]
macro_rules! weight_op_wgsl {
    (
        $vis:vis ($f32:ident, $bf16q:ident, $wbf16:ident, $bf16q_wbf16:ident);
        body = $body:expr;
        f32_bindings = $f32b:expr;
        bf16_bindings = $bf16b:expr;
    ) => {
        $vis const $f32: &str = concat!($crate::act_store_f32!(), $f32b, $body);
        $vis const $bf16q: &str = concat!($crate::act_store_bf16q!(), $f32b, $body);
        $vis const $wbf16: &str = concat!($crate::act_store_f32!(), $bf16b, $body);
        $vis const $bf16q_wbf16: &str = concat!($crate::act_store_bf16q!(), $bf16b, $body);
    };
}

/// All an op declares is static metadata + WGSL. `dispatch_op` is generic over
/// this trait — adding a new (elementwise / single-output) op is wgsl + a few
/// const lines, no per-op glue.
///
/// Constraints assumed by `dispatch_op`:
/// - Input slots are 0..INPUTS.len(); output slot is INPUTS.len() (last).
/// - All bindings are storage buffers in `Self::Dtype`'s storage layout.
///
/// Ops that need uniforms, weights, dynamic shape, or multi-output get a
/// second trait when we hit one.
pub trait Op {
    const KERNEL_ID: &'static str;
    type Dtype: ComputeDtype;
    const INPUTS: &'static [&'static str];
    const OUTPUT: &'static str;

    fn wgsl(cfg: &WgslConfig) -> &'static str;
    fn layout() -> &'static [BindingLayout];

    fn workgroups(n: u32) -> [u32; 3] {
        linear_workgroups(n, 64)
    }

    /// Compile-time variants (workgroup, tile, fusion). Empty when unique per kernel id.
    fn hint() -> &'static str {
        ""
    }
}

/// Generic dispatch — works for any `Op`. Caller owns the encoder and the
/// pipeline (looked up via the runtime's `PipelineCache`). Sync; no awaits.
pub(crate) fn dispatch_op<O: Op, B: Backend>(
    backend: &B,
    encoder: &mut B::CommandEncoder,
    pipeline: &B::Pipeline,
    inputs: &[BufRef],
    output: BufRef,
) -> Result<(), B::Error> {
    debug_assert_eq!(inputs.len(), O::INPUTS.len());
    let n_elems = (output.len / O::Dtype::SIZE as u64) as u32;
    let mut bindings: Vec<Binding> = inputs
        .iter()
        .enumerate()
        .map(|(i, b)| b.binding(i as u32))
        .collect();
    bindings.push(output.binding(inputs.len() as u32));
    backend.dispatch(encoder, pipeline, &bindings, O::workgroups(n_elems))
}
