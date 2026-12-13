use crate::mem::{MemAccount, VramCategory};
use crate::tensor::GpuBufferId;
use core::future::Future;
use std::sync::Arc;

mod poll;
pub mod wgpu;
pub use wgpu::{
    CommandEncoderState, ExternalAllocator, ExternalBuffer, PowerPreference, WgpuBackend,
    WgpuConfig, WgpuError, WgpuPipeline,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingKind {
    StorageRead,
    StorageReadWrite,
    Uniform,
}

#[derive(Clone, Copy, Debug)]
pub struct BindingLayout {
    pub slot: u32,
    pub kind: BindingKind,
}

#[derive(Clone, Copy, Debug)]
pub struct Binding {
    pub slot: u32,
    pub buffer: GpuBufferId,
    pub offset: u64,
    pub size: u64,
}

/// `(buffer, offset, byte_len)` triple — caller-built once at allocation or
/// sub-allocation, threaded through dispatch helpers so they build `Binding`s
/// without re-querying lengths. `offset != 0` is used by `Workspace` (and
/// future buffer-pool tiers) to slice multiple activations out of one backing
/// buffer; whole-buffer callers use `BufRef::new` and get `offset == 0`.
#[derive(Clone, Copy, Debug)]
pub struct BufRef {
    pub id: GpuBufferId,
    pub offset: u64,
    pub len: u64,
}

impl BufRef {
    pub fn new(id: GpuBufferId, len: u64) -> Self {
        Self { id, offset: 0, len }
    }
    pub fn view(id: GpuBufferId, offset: u64, len: u64) -> Self {
        Self { id, offset, len }
    }
    pub fn binding(&self, slot: u32) -> Binding {
        Binding {
            slot,
            buffer: self.id,
            offset: self.offset,
            size: self.len,
        }
    }
}

/// GPU-side weight preparation performed by `Backend::weight_prep` at upload
/// time (residency miss path). Shapes describe the raw bf16 source as
/// `[n, k]` row-major. See `ops::weight_prep` for the kernels.
#[derive(Clone, Copy, Debug)]
pub enum WeightPrep {
    /// bf16 -> GGUF Q8_0 block stream, same element order (`k % 32 == 0`,
    /// even total block count).
    Q8_0FromBf16 { n: u32, k: u32 },
    /// bf16 `[n, k]` -> `[k, n]` (nn.Linear upload transpose).
    TransposeBf16 { n: u32, k: u32 },
    /// f16 `[n, k]` -> bf16 `[k, n]`: exact f16 decode + RNE narrow fused with
    /// the nn.Linear transpose. Replaces the CPU decode + transpose pair on f16
    /// sources (the MiniMax-H3 video VAE: ~0.8s of host time per decoder block,
    /// ~27s a decode, while the GPU idled). Same geometry as `TransposeBf16`.
    TransposeF16 { n: u32, k: u32 },
    /// f32 `[n, k]` row-major -> bf16 `[k, n]`: fused RNE narrow + nn.Linear
    /// upload transpose. Replaces the CPU `narrow_f32_to_bf16` +
    /// `transpose_bf16_cpu` pair on the f32 (safetensors) weight path, which
    /// dominates cold text-encode / denoise wall time (~1.4s per umT5 layer,
    /// single-threaded, while the GPU idles). Bit-exact vs `half::bf16::from_f32`.
    ///
    /// Banded: `n` is the global row count (the output `[k, n]` column stride);
    /// the source is just rows `[n0, n0 + band_n)` of `[n, k]`, so the f32
    /// staging buffer is bounded to one band instead of the whole tensor (a
    /// whole-tensor f32 spike busts the VRAM budget - 2x the bf16 footprint).
    /// `n` even and `n0`, `band_n` even keep output u32 writes (two rows each)
    /// from straddling adjacent threads / bands.
    NarrowTransposeF32 {
        n: u32,
        k: u32,
        n0: u32,
        band_n: u32,
    },
}

/// Compute backend abstraction. v1 carries a single bind group (group 0); the
/// concept generalizes when we hit a kernel that wants more.
pub trait Backend: 'static {
    type Error: core::fmt::Debug + Send + 'static;
    type CommandEncoder;
    type Pipeline;
    /// Staging memory handed out by [`Self::stage_write`].
    type StagedWrite: StagedWrite;

    fn allocate(&self, bytes: u64) -> Result<GpuBufferId, Self::Error>;

    /// Construct the backend's "allocation refused by the budget" error for a
    /// `bytes`-sized request, WITHOUT touching the device. Used by strict-budget
    /// workspace allocs (the arbiter's reclaim chain ran dry) so a hard-ceiling
    /// caller fails at the budget boundary instead of overshooting into a real
    /// device OOM. Callers that recover (e.g. the VAE tiler) match the same
    /// variant they match for a device OOM.
    fn budget_oom_error(&self, bytes: u64) -> Self::Error;
    /// Categorized allocation. Default implementation ignores the category
    /// (test mocks). Real backends override to attribute the bytes to the
    /// right `MemAccount` counter so eviction policy and budget assertions
    /// see the correct picture.
    fn allocate_in(&self, bytes: u64, _cat: VramCategory) -> Result<GpuBufferId, Self::Error> {
        self.allocate(bytes)
    }
    fn free(&self, id: GpuBufferId);

    /// Shared memory accountant. Backends own one `MemAccount` for their
    /// lifetime; this hands out a clone of the `Arc` so residency, workspace,
    /// and budget assertions see the same counters. Test mocks hold a
    /// throwaway `MemAccount` in a field.
    fn mem_account(&self) -> &Arc<MemAccount>;

    /// Host bytes → GPU buffer. Test inputs and weight uploads land here; on
    /// web, weight bytes arrive in bounded chunks (residency streams through
    /// a fixed scratch; tensor-sized wasm allocations are banned). `dst_offset`
    /// and `src.len()` must be 4-byte aligned (wgpu `COPY_BUFFER_ALIGNMENT`).
    fn write_buffer(
        &self,
        dst: GpuBufferId,
        dst_offset: u64,
        src: &[u8],
    ) -> Result<(), Self::Error>;

    /// [`Self::write_buffer`] filled in place: stage `len` bytes for
    /// `dst[dst_offset..]` and hand back the staging memory. The caller writes
    /// it through [`StagedWrite::bytes`] (one copy, instead of filling a host
    /// buffer that `write_buffer` copies again); dropping the guard schedules
    /// the transfer exactly as `write_buffer` would. Same alignment rules.
    fn stage_write(
        &self,
        dst: GpuBufferId,
        dst_offset: u64,
        len: u64,
    ) -> Result<Self::StagedWrite, Self::Error>;

    fn create_command_encoder(&self) -> Self::CommandEncoder;

    fn dispatch(
        &self,
        encoder: &mut Self::CommandEncoder,
        pipeline: &Self::Pipeline,
        bindings: &[Binding],
        workgroups: [u32; 3],
    ) -> Result<(), Self::Error>;

    fn copy_buffer_to_buffer(
        &self,
        encoder: &mut Self::CommandEncoder,
        src: GpuBufferId,
        src_offset: u64,
        dst: GpuBufferId,
        dst_offset: u64,
        len: u64,
    ) -> Result<(), Self::Error>;

    fn submit(
        &self,
        encoder: Self::CommandEncoder,
    ) -> impl Future<Output = Result<(), Self::Error>>;

    /// Submit `encoder`'s accumulated commands as a standalone command buffer
    /// WITHOUT awaiting GPU completion, error-scope capture, or timestamp
    /// resolution. Used to break one logical scope into several command buffers
    /// so no single submit's GPU time exceeds the OS GPU watchdog (~2s Windows
    /// TDR) — e.g. a video DiT's multi-second self-attention. The caller
    /// installs a fresh encoder and keeps the scope's buffer guards alive, so
    /// the flushed work reads valid resources; any device-loss surfaces at the
    /// next awaited [`Self::submit`].
    fn flush_encoder(&self, encoder: Self::CommandEncoder) -> Result<(), Self::Error>;

    /// `label` names the pipeline for telemetry (compile/dispatch events,
    /// rollup tables) and backend debug labels; `entry` stays the WGSL entry
    /// point (almost always "main").
    fn create_pipeline(
        &self,
        label: &str,
        wgsl: &str,
        entry: &str,
        layout: &[BindingLayout],
    ) -> impl Future<Output = Result<Self::Pipeline, Self::Error>>;

    fn read_buffer(
        &self,
        src: GpuBufferId,
        offset: u64,
        len: u64,
    ) -> impl Future<Output = Result<Vec<u8>, Self::Error>>;

    /// Whether `weight_prep` implements `op` on the GPU. Residency checks
    /// this before reading any bytes: a supported op streams the raw source
    /// straight into a staging buffer (bounded host scratch), an unsupported
    /// one (test mocks) takes the CPU transform path.
    fn supports_weight_prep(&self, _op: WeightPrep) -> bool {
        false
    }

    /// Run the `op` prep kernel over `staging` (raw on-disk bytes, uploaded
    /// by the caller, who owns its alloc/free) into `dst`. Only called when
    /// `supports_weight_prep(op)`.
    fn weight_prep(
        &self,
        _op: WeightPrep,
        _staging: &BufRef,
        _dst: &BufRef,
    ) -> impl Future<Output = Result<(), Self::Error>> {
        async { unreachable!("weight_prep called without supports_weight_prep") }
    }

    /// Optional out-of-band executor for hot ops (see [`Accelerator`]). `None`
    /// (the default, and always on web) means every op runs on this backend.
    fn accelerator(&self) -> Option<&dyn Accelerator> {
        None
    }

    /// The accelerator's address of `buf` (external-memory buffers only).
    fn device_address(&self, _buf: &BufRef) -> Option<u64> {
        None
    }

    /// Block until all submitted GPU work has completed. Orders backend work
    /// before an [`Accelerator`] op that reads its results.
    fn wait_idle(&self) {}

    /// The dense-matmul contract `p` was compiled with (from its WGSL), if it
    /// is one an [`Accelerator`] may run in its place.
    fn pipeline_gemm(&self, _p: &Self::Pipeline) -> Option<crate::ops::GemmDesc> {
        None
    }
}

/// Writable staging memory for one [`Backend::stage_write`]; dropping it
/// schedules the transfer.
pub trait StagedWrite {
    fn bytes(&mut self) -> &mut [u8];
}

/// A host buffer stands in where the backend has no mapped staging path.
impl StagedWrite for Vec<u8> {
    fn bytes(&mut self) -> &mut [u8] {
        self
    }
}

/// An optional out-of-band executor (native CUDA) for hot ops on the same VRAM
/// the backend owns, addressed by [`Backend::device_address`]. Purely an
/// optimization: every method may decline (`Ok(false)`), and the caller then
/// runs the backend's own op unchanged. Implementations run synchronously: the
/// result is complete in VRAM when the call returns.
pub trait Accelerator: Send + Sync {
    /// Cheap host-side precheck for [`Self::sdpa_f16`], before the caller pays
    /// to flush and drain the GPU. `uniform_len` distinguishes the plain `sdpa_sg`
    /// uniform from the windowed one; `head_dim` is the call's head dimension.
    fn accepts_sdpa_f16(&self, uniform_len: u64, head_dim: u32) -> bool;

    /// Fused f16 attention with exactly the `sdpa_sg` contract (BSHD f16 Q/K/V/
    /// out, GQA, mask modes 0/1/2, f32 softmax; shapes read from the uniform).
    /// Inputs must be complete in VRAM (the caller drained the GPU).
    fn sdpa_f16(&self, a: &SdpaAddrs) -> Result<bool, String>;

    /// Window attention with exactly the `ops::window_attn` contract on f16
    /// Q/K/V/out (shapes in `u`). Inputs must be complete in VRAM (the caller
    /// drained the GPU). Enqueued in stream order without a wait: outside a
    /// deferred scope the caller syncs before reading `out`. `Ok(false)` =
    /// declined.
    fn window_attn_f16(
        &self,
        _u: &crate::ops::window_attn::WindowAttnUniform,
        _a: &WindowAttnAddrs,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// 8-bit tensor-core GEMM `out = bf16(acc * sa[m] * sb[n] + bias[n])`
    /// over per-row quantized operands ([`GemmQ8Addrs`], `[m, k]` x n-major
    /// `[n, k]`), enqueued in stream order. `Ok(false)` = declined.
    fn gemm_q8(&self, _a: &GemmQ8Addrs, _m: u32, _n: u32, _k: u32) -> Result<bool, String> {
        Ok(false)
    }

    /// Per-row 8-bit quantization of a bf16 `[rows, k]` `x` into `q` and
    /// `scale` (f32 `[rows]`, `max|row|` over the format's max), enqueued in
    /// stream order. `Ok(false)` = declined.
    fn quant_rows_q8(
        &self,
        _format: Q8,
        _x: u64,
        _q: u64,
        _scale: u64,
        _rows: u32,
        _k: u32,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Unmasked f16 attention ([`DenseAttention`]) enqueued in stream order,
    /// for deferred mode: no wait before or after. `Ok(false)` = declined
    /// (nothing enqueued).
    fn dense_attention_f16(&self, _a: &DenseAttention) -> Result<bool, String> {
        Ok(false)
    }

    /// Host-side precheck for [`Self::dense_attention_f16`] at `head_dim`.
    fn accepts_dense_attention(&self, _head_dim: u32) -> bool {
        false
    }

    /// Cheap host-side precheck for [`Self::gemm`] (before the flush + drain).
    fn accepts_gemm(&self, desc: &crate::ops::GemmDesc, m: u32, n: u32) -> bool;

    /// Dense 16-bit matmul with exactly the `desc` contract (see
    /// [`crate::ops::GemmDesc`]); `k` is read from the dims uniform. Inputs
    /// must be complete in VRAM (the caller drained the GPU).
    fn gemm(&self, desc: &crate::ops::GemmDesc, a: &GemmAddrs) -> Result<bool, String>;

    /// Cheap host-side precheck for [`Self::gemm_nvfp4`]; also sizes the
    /// caller's scratch (`Some(bytes)` = accepted).
    fn accepts_gemm_nvfp4(&self, _m: u32, _n: u32, _k: u32) -> Option<u64> {
        None
    }

    /// W4A4 matmul against an NVFP4 composite weight (`crate::ops::nvfp4`):
    /// bf16 A `[M,K]`, bf16 out `[M,N]`, activations quantized with the
    /// composite's static input scale (the checkpoint's own numerics). Inputs
    /// must be complete in VRAM (the caller drained the GPU).
    fn gemm_nvfp4(&self, _a: &GemmNvfp4Addrs) -> Result<bool, String> {
        Ok(false)
    }

    /// Cheap host-side precheck for [`Self::vsa`]; `Some(scratch sizes)` =
    /// accepted.
    fn accepts_vsa(&self, _s: &VsaShape) -> Option<VsaScratch> {
        None
    }

    /// Tile-sparse attention with the gated compression branch (MiniMax-H3
    /// VSA) over bf16 `[rows, H, D]` Q/K/V/gate/out; see [`VsaShape`]. Inputs
    /// must be complete in VRAM (the caller drained the GPU).
    fn vsa(&self, _s: &VsaShape, _a: &VsaAddrs) -> Result<bool, String> {
        Ok(false)
    }

    /// One part of [`Self::vsa`] (see [`VsaPart`]). Enqueued only.
    fn vsa_part(&self, _s: &VsaShape, _part: VsaPart, _a: &VsaAddrs) -> Result<bool, String> {
        Ok(false)
    }

    /// Cheap host-side precheck for [`Self::tile_attention`].
    fn accepts_tile_attention(&self, _head_dim: u32) -> bool {
        false
    }

    /// Block-sparse attention over 64-row tiles with caller-built key-tile
    /// lists (e.g. block-diagonal: batched attention within each item), bf16
    /// `[rows, H, D]` q/k/v/out. Enqueued only, like [`Self::vsa`].
    fn tile_attention(&self, _s: &TileAttnShape, _a: &TileAttnAddrs) -> Result<bool, String> {
        Ok(false)
    }

    /// One-image 2D convolution with exactly the f32-act `conv3d` op's
    /// contract at `T = 1` (see [`Conv2dAddrs`]). Enqueued only, like
    /// [`Self::vsa`]. `Ok(false)` = not covered (the caller runs the op).
    fn conv2d(&self, _a: &Conv2dAddrs) -> Result<bool, String> {
        Ok(false)
    }

    /// Whether [`Self::conv2d`] covers every valid shape (kernels compiled),
    /// so a caller may enqueue a whole conv network deferred.
    fn accepts_conv2d(&self) -> bool {
        false
    }

    /// A 3D convolution with exactly the f16-act `conv3d` op's contract (see
    /// [`Conv3dAddrs`]). Enqueued only. `Ok(false)` = not covered.
    fn conv3d_f16(&self, _a: &Conv3dAddrs) -> Result<bool, String> {
        Ok(false)
    }

    /// An f32-act 1D convolution or transposed convolution (see
    /// [`Conv1dAddrs`]). Enqueued only. `Ok(false)` = not covered.
    fn conv1d(&self, _a: &Conv1dAddrs) -> Result<bool, String> {
        Ok(false)
    }

    /// Whether [`Self::conv1d`] covers every groups-1 shape (kernels
    /// compiled), so a caller may enqueue a whole conv tower deferred.
    fn accepts_conv1d(&self) -> bool {
        false
    }

    /// Whether [`Self::elementwise`] is available at all (kernels compiled).
    fn accepts_elementwise(&self) -> bool {
        false
    }

    /// Enqueue one [`ElementwiseOp`]; complete after [`Self::sync`].
    fn elementwise(&self, _op: &ElementwiseOp) -> Result<bool, String> {
        Ok(false)
    }

    /// Without blocking: a future that resolves once everything enqueued so
    /// far has run, reporting what [`Self::sync`] would. `None` = not
    /// supported (the caller syncs).
    fn fence(&self) -> Result<Option<AccelFence>, String> {
        Ok(None)
    }

    /// Whether [`Self::llm`] runs every [`crate::ops::llm::LlmOp`] (kernels
    /// compiled), so a caller may enqueue a whole LLM forward deferred.
    fn accepts_llm(&self) -> bool {
        false
    }

    /// Enqueue one LLM kernel. `Ok(false)` = declined (nothing enqueued).
    fn llm(&self, _op: &crate::ops::llm::LlmOp) -> Result<bool, String> {
        Ok(false)
    }

    /// Page-locked host memory the accelerator's kernels can read in place
    /// (zero-copy over the bus). `Ok(None)` = unsupported.
    fn host_alloc(&self, _bytes: u64) -> Result<Option<Box<dyn MappedHost>>, String> {
        Ok(None)
    }

    /// Enqueue a copy of `len` bytes between device addresses (either side may
    /// be mapped host memory), in stream order.
    fn copy(&self, _dst: u64, _src: u64, _len: u64) -> Result<bool, String> {
        Ok(false)
    }

    /// [`Self::copy`] on a side stream that runs concurrently with the main
    /// one (unordered with main-stream work either way), e.g. weights for the
    /// next layer while this one computes. [`Self::join_ahead`] orders later
    /// main-stream work after it; [`Self::sync`] waits for it too. `Ok(false)`
    /// = unsupported (nothing enqueued).
    fn copy_ahead(&self, _dst: u64, _src: u64, _len: u64) -> Result<bool, String> {
        Ok(false)
    }

    /// Main-stream work enqueued from now on runs after every
    /// [`Self::copy_ahead`] so far.
    fn join_ahead(&self) -> Result<(), String> {
        Ok(())
    }

    /// Enqueue a write of `bytes` (copied before returning) to device `dst`,
    /// in stream order.
    fn write(&self, _dst: u64, _bytes: &[u8]) -> Result<bool, String> {
        Ok(false)
    }

    /// Wait for everything enqueued, then copy `dst.len()` bytes from device
    /// `src` into `dst`.
    fn read(&self, _src: u64, _dst: &mut [u8]) -> Result<bool, String> {
        Ok(false)
    }

    /// Wait for every op this accelerator has enqueued. [`Self::gemm_nvfp4`],
    /// [`Self::vsa`] and [`Self::elementwise`] only ENQUEUE (in order, on one
    /// stream); the caller syncs before anything else reads their outputs or
    /// recycles their buffers.
    fn sync(&self) -> Result<(), String> {
        Ok(())
    }
}

/// Page-locked host memory from [`Accelerator::host_alloc`]: writable from
/// the host, readable by accelerator kernels at [`Self::device_addr`]. Freed
/// on drop.
pub trait MappedHost: Send + Sync {
    fn bytes(&mut self) -> &mut [u8];
    fn device_addr(&self) -> u64;
}

/// See [`Accelerator::fence`].
pub type AccelFence = core::pin::Pin<Box<dyn Future<Output = Result<(), String>>>>;

#[derive(Clone, Copy, Debug)]
pub struct TileAttnShape {
    pub rows: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub n_tiles: u32,
    pub scale: f32,
}

/// `geometry` as for [`VsaAddrs`]; `lists` = per (head, query tile) `n_tiles`
/// u32 key-tile ids, then `heads * n_tiles` u32 counts.
#[derive(Clone, Copy, Debug)]
pub struct TileAttnAddrs {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub out: u64,
    pub geometry: u64,
    pub lists: u64,
}

/// [`Accelerator::conv2d`]: `out[co, ho, wo] = bias[co] + sum over (ci, dh,
/// dw) of w[co, ci, dh, dw] * x[ci, hi, wi]`, `hi = ho * stride + dh - pad`
/// (likewise `wi`), out-of-range indices reflected (`-i`, `2n - 2 - i`) when
/// `reflect`, else zero. `x` / `out` f32 `[c, h, w]`, `w` / `bias` bf16
/// (`w` as `[cout, cin * k * k]`). Each output sums its terms in that index
/// order with fused multiply-adds, then adds the bias, as the WGSL op does.
#[derive(Clone, Copy, Debug)]
pub struct Conv2dAddrs {
    pub x: u64,
    pub w: u64,
    pub bias: u64,
    pub out: u64,
    pub shape: Conv2dShape,
}

/// [`Accelerator::conv1d`] over one batch, f32 `x` `[cin, lin]` / `out`
/// `[cout, lout]`, weights + bias f32 or bf16 (`w_bf16`). Plain:
/// `out[co, lo] = bias[co] + sum over (ci, t) of w[co, ci, t] *
/// x[ci, lo * stride + t * dilation - pad]` (`w` `[cout, cin, k]`).
/// Transposed (`ConvTranspose1d`, `w` `[cin, cout, k]`, dilation 1):
/// `out[co, lo] = bias[co] + sum over (ci, t) with (lo + pad - t) a
/// non-negative multiple of `stride` of `w[ci, co, t] * x[ci, (lo + pad - t) /
/// stride]`. Out-of-range inputs are zero; `lout` may include an
/// `output_padding`. f32 accumulate, not the WGSL op's summation order.
#[derive(Clone, Copy, Debug)]
pub struct Conv1dAddrs {
    pub x: u64,
    pub w: u64,
    pub bias: u64,
    pub out: u64,
    pub shape: Conv1dShape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv1dShape {
    pub cin: u32,
    pub cout: u32,
    pub lin: u32,
    pub lout: u32,
    pub k: u32,
    pub stride: u32,
    pub dilation: u32,
    pub pad: u32,
    pub transposed: bool,
    pub w_bf16: bool,
}

/// [`Accelerator::conv3d_f16`]: `out[b, co, to, ho, wo] = bias[co] + sum over
/// (ci, dt, dh, dw) of w[co, ci, dt, dh, dw] * x[b, ci, ti, hi, wi]`, with
/// `ti = to * stride_t + dt - pad_t` (likewise `hi`, `wi`), out-of-range
/// indices zero. `x` / `out` f16 NCTHW, `w` / `bias` bf16 (`w` as
/// `[cout, cin * kt * kh * kw]`). Each output sums its terms in that index order with fused
/// multiply-adds in f32, adds the bias, then stores f16 (clamped to the f16
/// range, round to nearest even), as the WGSL op does.
#[derive(Clone, Copy, Debug)]
pub struct Conv3dAddrs {
    pub x: u64,
    pub w: u64,
    pub bias: u64,
    pub out: u64,
    pub shape: Conv3dShape,
}

/// The geometry of a [`Conv3dAddrs`] convolution, `[kernel]`/`[pad]`/`[stride]`
/// as `(t, h, w)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv3dShape {
    pub b: u32,
    pub cin: u32,
    pub cout: u32,
    pub t: u32,
    pub h: u32,
    pub w: u32,
    pub t_out: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub kernel: [u32; 3],
    pub pad: [u32; 3],
    pub stride: [u32; 3],
}

/// The geometry of a [`Conv2dAddrs`] convolution.
#[derive(Clone, Copy, Debug)]
pub struct Conv2dShape {
    pub cin: u32,
    pub cout: u32,
    pub h: u32,
    pub w: u32,
    pub h_out: u32,
    pub w_out: u32,
    pub k: u32,
    pub stride: u32,
    pub pad: u32,
    pub reflect: bool,
    /// Multiply in bf16 on tensor cores (input rounded to bf16, f32
    /// accumulate): an opt-in faster form, not the WGSL op's bits.
    pub bf16: bool,
}

/// Row segments for the per-segment ops in [`ElementwiseOp`]: rows
/// `[end[i-1], end[i])` read the i-th `a` / `b` vectors. A reference-image
/// request splits its text span by tag (labels vs vision blocks) and adds a
/// pinned-timestep segment per block, so this leaves room for several.
/// (The CUDA kernels' `MAX_SEG` must match.)
pub const MAX_SEGMENTS: usize = 16;

#[derive(Clone, Copy, Debug, Default)]
pub struct RowSegments {
    pub n: u32,
    pub end: [u32; MAX_SEGMENTS],
    pub a: [u64; MAX_SEGMENTS],
    pub b: [u64; MAX_SEGMENTS],
}

/// Elements of one [`ElementwiseOp::GroupNormF32`] partial-statistics part.
pub const GROUP_NORM_PART: u32 = 4096;

/// Scratch bytes of [`ElementwiseOp::GroupNormF32`]: per (group, part) mean
/// and M2, then per group mean and inverse std (f32 pairs).
pub fn group_norm_scratch_bytes(c: u32, hw: u32, groups: u32) -> u64 {
    let parts = (c / groups * hw).div_ceil(GROUP_NORM_PART) as u64;
    8 * groups as u64 * (parts + 1)
}

/// The non-matmul ops of a MiniMax-H3 block, on bf16 activations (device
/// addresses), each matching the wgpu op it replaces including its bf16
/// rounding points; and the f32 ones of the H3 VAE encoder (same math as
/// their WGSL ops, not bit-identical: reduction order and `exp` differ).
#[derive(Clone, Copy, Debug)]
pub enum ElementwiseOp {
    /// `out = bf16(bf16(rmsnorm(x) * w) * (1 + a[seg]) + b[seg])` over
    /// `[rows, dim]`: RMSNorm then AdaLN modulation (`a` = scale, `b` = shift).
    NormModulate {
        x: u64,
        w: u64,
        out: u64,
        rows: u32,
        dim: u32,
        eps: f32,
        seg: RowSegments,
    },
    /// Fused `[rows, 3 * heads * head_dim]` qkv -> per-head RMSNorm of q and k
    /// (gains `q_norm` / `k_norm`; address 0 = unaffine), partial half-rot
    /// RoPE over the leading `2 * rot_pairs` channels (bf16 `(cos, sin)` pairs,
    /// `rot_pairs` per row), and v copied out. Row layout `[q | k | v]` slabs,
    /// or `headwise`: `[q_h | k_h | v_h]` per head.
    QkNormRope {
        /// RMSNorm q and k first; `false` ropes them as they are.
        norm: bool,
        headwise: bool,
        /// `qkv` holds only the q projection (`[rows, heads * head_dim]`,
        /// slab layout); `k` / `v` / `k_norm` are ignored.
        q_only: bool,
        qkv: u64,
        q_norm: u64,
        k_norm: u64,
        freqs: u64,
        q: u64,
        k: u64,
        v: u64,
        rows: u32,
        heads: u32,
        head_dim: u32,
        rot_pairs: u32,
        eps: f32,
    },
    /// `out = bf16(x + a[seg] * y)` over `[rows, dim]`.
    GateAdd {
        x: u64,
        y: u64,
        out: u64,
        rows: u32,
        dim: u32,
        seg: RowSegments,
    },
    /// `out = bf16(bf16(bf16(layernorm(x)) * w) + b)` over `[rows, dim]`
    /// (biased variance, bf16 gains `w` and bias `b`): an affine LayerNorm
    /// rounded where its three wgpu ops (norm, scale, shift) round.
    LnAffine {
        x: u64,
        w: u64,
        b: u64,
        out: u64,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// `out = bf16(x + y)` over `n` elements.
    Add { x: u64, y: u64, out: u64, n: u32 },
    /// GGUF Q8_0 `[n, k]` (34-byte blocks: f16 scale, 32 x i8) to f16
    /// `[n, k]`, `f16(d * q)` like the backend's dequant.
    DequantQ8_0F16 { src: u64, dst: u64, n: u32, k: u32 },
    /// `out = bf16(x)` over `n` f32 (round to nearest even).
    F32ToBf16 { x: u64, out: u64, n: u32 },
    /// `out = bf16(silu(gate) * value)` over `n` elements (two buffers).
    SiluMul {
        gate: u64,
        value: u64,
        out: u64,
        n: u32,
    },
    /// `out = bf16(x + bias[c])` over `[rows, dim]`. `out` may alias `x`.
    AddBias {
        x: u64,
        bias: u64,
        out: u64,
        rows: u32,
        dim: u32,
    },
    /// `out[r, c] = silu(x[r, c]) * x[r, h + c]` for `x` `[rows, 2h]`.
    SiluMulFused { x: u64, out: u64, rows: u32, h: u32 },
    /// GroupNorm of f32 `[c, hw]` over `groups` contiguous channel groups
    /// (biased variance), bf16 affine `w` / `bias` per channel, then SiLU
    /// when `silu`. `scratch` holds [`group_norm_scratch_bytes`].
    GroupNormF32 {
        x: u64,
        w: u64,
        bias: u64,
        out: u64,
        scratch: u64,
        c: u32,
        hw: u32,
        groups: u32,
        eps: f32,
        silu: bool,
    },
    /// `out = x + y` over `n` f32.
    AddF32 { x: u64, y: u64, out: u64, n: u32 },
    /// Snake over f32 `[channels, inner]`: `out = x + 1 / (b + eps) *
    /// sin(a * x)^2` with `a`, `b` = `exp(alpha[c])`, `exp(beta[c])` when
    /// `log_scale` (the WGSL `snake_beta` op), else `alpha[c]`, `beta[c]`
    /// (the WGSL `snake` op), f32 `[channels]`.
    SnakeF32 {
        x: u64,
        alpha: u64,
        beta: u64,
        out: u64,
        channels: u32,
        inner: u32,
        eps: f32,
        log_scale: bool,
    },
    /// The Wan DiT's f16 norm + AdaLN: `n = f16(layernorm(x))` (no affine,
    /// biased variance) then `out = f16(n * (1 + scale[c]) + shift[c])`, over
    /// `[rows, dim]`; `scale` / `shift` f16 `[dim]` activations.
    LayerNormModulateF16 {
        x: u64,
        scale: u64,
        shift: u64,
        out: u64,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// The Wan DiT's f16 interleaved-pair RoPE: per row and head, pair
    /// `(x[2p], x[2p+1])` rotates by the row's f16 `(cos, sin)` pair `p`
    /// (`freqs` `[rows, pairs]` pairs), in f16 arithmetic like the WGSL op.
    RopeF16 {
        x: u64,
        freqs: u64,
        out: u64,
        rows: u32,
        heads: u32,
        pairs: u32,
    },
    /// The Wan DiT's f16 RMSNorm with a bf16 gain `w` `[dim]`:
    /// `out = f16(x * rsqrt(mean(x^2) + eps) * w)` over `[rows, dim]`.
    RmsNormF16 {
        x: u64,
        w: u64,
        out: u64,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// The Wan DiT's f16 affine LayerNorm (bf16 `w` / `b`), `[rows, dim]`.
    LayerNormAffineF16 {
        x: u64,
        w: u64,
        b: u64,
        out: u64,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// `out = f16(x + bias[c])`, f16 `x`, bf16 `bias` `[dim]`.
    AddBiasF16 {
        x: u64,
        bias: u64,
        out: u64,
        rows: u32,
        dim: u32,
    },
    /// `out = f16(layernorm(x))` (no affine, biased variance), `[rows, dim]`.
    LayerNormF16 {
        x: u64,
        out: u64,
        rows: u32,
        dim: u32,
        eps: f32,
    },
    /// `out = f16(x * (1 + scale[c]) + shift[c])`, f16 `[dim]` `scale` /
    /// `shift` activations, over `[rows, dim]`.
    ModulateF16 {
        x: u64,
        scale: u64,
        shift: u64,
        out: u64,
        rows: u32,
        dim: u32,
    },
    /// `out = f16(x * w[c])`, bf16 `w` `[dim]`, over `[rows, dim]`.
    MulWeightF16 {
        x: u64,
        w: u64,
        out: u64,
        rows: u32,
        dim: u32,
    },
    /// `out = f16(x + y)` over `n` f16.
    AddF16 { x: u64, y: u64, out: u64, n: u32 },
    /// The Wan VAE's f16 channel RMSNorm over `[b, channels, stride]`:
    /// `out = f16(x * (sqrt(channels) / max(|x|, 1e-12)) * gamma[c])`, the
    /// norm over each position's channels (bf16 `gamma` `[channels]`).
    RmsNorm3dF16 {
        x: u64,
        gamma: u64,
        out: u64,
        n_pos: u32,
        channels: u32,
        stride: u32,
    },
    /// `out = f16(x / (1 + exp(-x)))` over `n` f16.
    SiluF16 { x: u64, out: u64, n: u32 },
    /// `out = f16(silu(g) * u)` over `n` f16 (separate gate / up buffers).
    SiluMulF16 { g: u64, u: u64, out: u64, n: u32 },
    /// `crate::ops::hadamard` out of place: every 256-wide group of the f16
    /// `[rows, k]` `x` becomes `group @ H` (normalized regular Hadamard,
    /// f32 math, one rounding) in `out`. `out` may alias `x`.
    HadamardF16 { x: u64, out: u64, rows: u32, k: u32 },
    /// The Wan VAE's f16 time concat over `[b, c, t, hw]`: output frame `to`
    /// is `a[a_start + to]` (zero with `a_zero`) for `to < a_count`, else
    /// `b[b_start + to - a_count]`; `a` / `b` hold `a_t` / `b_t` frames.
    ConcatTimeF16 {
        a: u64,
        b: u64,
        out: u64,
        bc: u32,
        hw: u32,
        a_t: u32,
        b_t: u32,
        a_start: u32,
        a_count: u32,
        b_start: u32,
        b_count: u32,
        a_zero: u32,
    },
    /// `out = f16(gelu_tanh(x))` over `n` f16.
    GeluTanhF16 { x: u64, out: u64, n: u32 },
    /// The Wan DiT's f16 gated residual `out = f16(x + gate[c] * y)` over
    /// `[rows, dim]`; `gate` an f16 `[dim]` activation.
    GateAddF16 {
        x: u64,
        gate: u64,
        y: u64,
        out: u64,
        rows: u32,
        dim: u32,
    },
    /// `bytes` from `src` to `dst` (non-overlapping), in stream order.
    Copy { src: u64, dst: u64, bytes: u64 },
    /// A GGUF block-quant `[n, k]` weight (row-contiguous blocks) into its
    /// bf16 N-major image, with the arithmetic of `crate::quant`'s CPU
    /// reference and one bf16 rounding.
    Dequant {
        kind: crate::quant::QuantKind,
        src: u64,
        out: u64,
        n: u32,
        k: u32,
    },
    /// A 16-bit `[rows, cols]` matrix into `out` as `[cols, rows]` (no
    /// aliasing).
    Transpose16 {
        x: u64,
        out: u64,
        rows: u32,
        cols: u32,
    },
    /// `out = f16(x)` over `n` bf16; `out` may alias `x`.
    Bf16ToF16 { x: u64, out: u64, n: u32 },
    /// `out = bf16(x)` over `n` f16; `out` may alias `x`.
    F16ToBf16 { x: u64, out: u64, n: u32 },
}

/// Shapes for [`Accelerator::vsa`]. Tiles are 64 rows: the first `n_prefix`
/// are dense (their queries see every key), the rest are video tiles whose
/// queries see every prefix tile plus their `topk` best video tiles.
#[derive(Clone, Copy, Debug)]
pub struct VsaShape {
    pub rows: u32,
    pub heads: u32,
    pub head_dim: u32,
    /// Rows per tile (64 or 128).
    pub tile: u32,
    /// QK^T in INT8 (K smoothed by its per-head mean, per-tile scales; P.V
    /// stays bf16): SageAttention-style, not bit-identical to the bf16 path.
    pub int8_qk: bool,
    /// With [`Self::int8_qk`]: P.V in FP8 e4m3 too (SageAttention2-style:
    /// P scaled by 448, V per-tile scales, f32 accumulate across stages).
    pub fp8_pv: bool,
    pub n_tiles: u32,
    pub n_prefix: u32,
    pub topk: u32,
    pub scale: f32,
    /// Most tiles one [`VsaPart::Pool`] / [`VsaPart::Attend`] slab covers
    /// (sizes the INT8 Q); `n_tiles` for a whole-sequence call.
    pub slab_tiles: u32,
}

/// A run of whole tiles whose rows are the contiguous packed rows starting
/// at `row0`: the query side's unit when the forward runs in parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VsaSlab {
    pub tile0: u32,
    pub tiles: u32,
    pub row0: u32,
}

impl VsaSlab {
    /// Every tile, rows from 0.
    pub fn whole(s: &VsaShape) -> Self {
        Self {
            tile0: 0,
            tiles: s.n_tiles,
            row0: 0,
        }
    }
}

/// [`Accelerator::vsa`] in parts, for a caller that never holds the whole
/// sequence's queries: `Pool` each slab as its rows exist (`q` = the slab's
/// rows, `k` / `v` every row), `Select` once all are pooled (tile scores,
/// key-tile lists, INT8 K), then `Attend` each slab (`q` / `gate` / `out` =
/// the slab's rows). The tables persist in `scratch` between parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VsaPart {
    Pool(VsaSlab),
    Select,
    Attend(VsaSlab),
}

/// Device addresses for [`Accelerator::vsa`]. `gate == 0` = no compression
/// branch. `geometry` = `n_tiles * tile` u32 row ids then `n_tiles` u32 sizes.
#[derive(Clone, Copy, Debug)]
pub struct VsaAddrs {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub gate: u64,
    pub out: u64,
    pub geometry: u64,
    pub scratch: u64,
    /// INT8 path only ([`VsaShape::int8_qk`]): the quantized Q/K region,
    /// [`VsaScratch::qk_i8`] bytes. Unused (0) on the bf16 path.
    pub qk_i8: u64,
}

/// Scratch [`Accelerator::vsa`] needs, in bytes: `scratch` for its tables and
/// `qk_i8` for the INT8 path's quantized Q/K (0 on the bf16 path). Separate
/// so the caller can place the large `qk_i8` in memory dead during the call.
#[derive(Clone, Copy, Debug)]
pub struct VsaScratch {
    pub scratch: u64,
    pub qk_i8: u64,
}

/// Device addresses + shape for [`Accelerator::gemm_nvfp4`].
#[derive(Clone, Copy, Debug)]
pub struct GemmNvfp4Addrs {
    pub a: u64,
    pub w: u64,
    pub out: u64,
    pub scratch: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// Optional low-rank term added in the epilogue (`lora.rank == 0` =
    /// none): `out += mid @ bt`, `mid` bf16 `[m, rank]`, `bt` bf16 `[rank,
    /// n]` (a runtime adapter's second factor, pre-transposed).
    pub lora: Nvfp4Lora,
    pub format: Nvfp4Format,
    /// Multiply only weight rows `[base, base + n)` of a composite with
    /// `total` rows (`base` a multiple of 128); `None` = the whole composite
    /// (`n` rows). The low-rank `bt` is then `[rank, total]`, read at `base`.
    pub rows: Option<Nvfp4Rows>,
    /// Optional bf16 bias per composite row (0 = none), added to the product
    /// as [`ElementwiseOp::AddBias`] would (bit-identical), before the
    /// epilogue.
    pub bias: u64,
    pub epilogue: Nvfp4Epilogue,
}

/// What the NVFP4 GEMM stores.
#[derive(Clone, Copy, Debug, Default)]
#[expect(
    clippy::large_enum_variant,
    reason = "a per-call stack value inside the Copy GemmNvfp4Addrs"
)]
pub enum Nvfp4Epilogue {
    /// The bf16 product.
    #[default]
    Store,
    /// A gated residual on the bf16 product (see [`Nvfp4GateAdd`]).
    GateAdd(Nvfp4GateAdd),
    /// `w` is a `[gate; value]` composite of `2n` rows and `out[m, n] =
    /// bf16(silu(gate) * value)` of the bf16 products: bit-identical to the
    /// `[m, 2n]` GEMM then [`ElementwiseOp::SiluMulFused`], without that
    /// intermediate. The low-rank `bt` is `[rank, 2n]`. Not with `rows`.
    SwiGlu,
    /// The product's per-head norm + rope (see [`Nvfp4QkNormRope`]); `out`
    /// is not written.
    QkNormRope(Nvfp4QkNormRope),
}

/// [`ElementwiseOp::QkNormRope`] (slab layout, not `headwise`) of a `[q; k;
/// v]` composite's product, bit-identical to the GEMM then that op, without
/// the `[m, n]` product round trip. Covers head_dim 128 with up to 64 pairs
/// rotated; the call's weight rows (its [`Nvfp4Rows`] range, which may be
/// the q rows alone) start on a 256-row boundary.
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4QkNormRope {
    pub q_norm: u64,
    pub k_norm: u64,
    pub freqs: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    /// Width of one projection (`heads * 128`).
    pub inner: u32,
    pub rot_pairs: u32,
    pub eps: f32,
}

/// `out = bf16(residual + a[seg] * bf16(acc))`: [`ElementwiseOp::GateAdd`]
/// over the GEMM's own output, with the same two roundings (bit-identical to
/// the separate pass, without its `[m, n]` round trip). `residual` is `[m,
/// n]` bf16 and must not alias `out`; `seg` rows are the GEMM's rows.
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4GateAdd {
    pub residual: u64,
    pub seg: RowSegments,
}

/// A 128-row-aligned weight-row range of an NVFP4 composite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4Rows {
    pub base: u32,
    pub total: u32,
}

/// How a checkpoint's NVFP4 weights expect their activations quantized.
/// Default = FastVideo / FlashInfer: low nibble = even `k`, the composite's
/// static `input_sf`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nvfp4Format {
    /// Activation global scale from this call's `amax(|a|)` (Comfy PTQ:
    /// `scale = bf16(amax / (448 * 6))`) instead of the static `input_sf`.
    pub dynamic_act_scale: bool,
    /// Weight codes packed HIGH nibble = even `k` (Comfy). The activations
    /// are packed the same way, which permutes `k` within each byte on both
    /// operands and leaves the product (and every 16-wide scale block) as is.
    pub hi_first: bool,
}

/// The low-rank epilogue term of [`GemmNvfp4Addrs`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Nvfp4Lora {
    pub mid: u64,
    pub bt: u64,
    pub rank: u32,
}

/// Largest adapter rank [`Accelerator::gemm_nvfp4`] fuses (the term's tiles
/// reuse the main loop's shared memory); see [`nvfp4_fuses_lora_rank`].
pub const NVFP4_FUSED_LORA_MAX_RANK: u32 = 64;

/// Whether [`Accelerator::gemm_nvfp4`] takes a low-rank term of this rank:
/// whole k16 MMA steps up to [`NVFP4_FUSED_LORA_MAX_RANK`]. Other adapters run
/// as separate GEMMs.
pub fn nvfp4_fuses_lora_rank(rank: u32) -> bool {
    rank > 0 && rank.is_multiple_of(16) && rank <= NVFP4_FUSED_LORA_MAX_RANK
}

/// The 8-bit format of a [`Accelerator::gemm_q8`]'s operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q8 {
    /// int8, `max|row| / 127` scales, int32 accumulate (exact).
    I8,
    /// FP8 e4m3, `max|row| / 16` scales, k-128 partials in f16 then summed in
    /// f32 (sm_89+).
    E4m3,
}

/// Device addresses of one [`Accelerator::gemm_q8`]: 8-bit `a` `[m, k]` with
/// f32 per-row scales `sa` `[m]`, 8-bit n-major `b` `[n, k]` with `sb` `[n]`,
/// bf16 `out` `[m, n]`, bf16 `bias` `[n]` (0 = none), both in `format`.
#[derive(Clone, Copy, Debug)]
pub struct GemmQ8Addrs {
    pub format: Q8,
    pub a: u64,
    pub sa: u64,
    pub b: u64,
    pub sb: u64,
    pub out: u64,
    pub bias: u64,
}

/// Device addresses + launch shape for [`Accelerator::gemm`] (same roles as
/// `MatmulBufs`).
#[derive(Clone, Copy, Debug)]
pub struct GemmAddrs {
    pub a: u64,
    pub b: u64,
    pub out: u64,
    /// The `(m, n, k, _)` uniform, read for `k` when `k == 0`. A host `k`
    /// avoids that device read, which would wait for every enqueued op.
    pub dims: u64,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub epilogue: GemmEpilogue,
    /// Verify an f16 narrowing of the B operand per call (a blocking read;
    /// an overflow declines the call). Unchecked calls (deferred scopes)
    /// leave an overflow for [`Accelerator::sync`] to report as an error.
    pub checked: bool,
}

/// Fused GEMM epilogue on device addresses, each part optional (0 = absent):
/// `out = residual + gate[n] * (acc + bias[n])`, one rounding. `bias` and
/// `gate` are per-output-column vectors, `residual` is `[m, n]` like `out` and
/// may alias it (an in-place accumulate). bf16-output GEMMs only; any other
/// output type declines a non-empty epilogue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GemmEpilogue {
    pub bias: u64,
    pub residual: u64,
    pub gate: u64,
}

impl GemmEpilogue {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// [`Accelerator::dense_attention_f16`]: the `sdpa_sg` math with no mask on
/// one batch of BSHD f16 tensors, `q` / `out` `[s_q, heads, head_dim]` (a row
/// range of a longer sequence when offset), `k` / `v` `[s_k, kv_heads,
/// head_dim]`. `out` may alias `q`: each query tile reads its rows before it
/// writes them, and no other tile reads them.
#[derive(Clone, Copy, Debug)]
pub struct DenseAttention {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub out: u64,
    pub s_q: u32,
    pub s_k: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
}

/// Device addresses for [`Accelerator::window_attn_f16`].
#[derive(Clone, Copy, Debug)]
pub struct WindowAttnAddrs {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub out: u64,
}

/// Device addresses for [`Accelerator::sdpa_f16`] (same roles as `SdpaBufs`).
#[derive(Clone, Copy, Debug)]
pub struct SdpaAddrs {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub mask: u64,
    pub out: u64,
    pub uniform: u64,
}
