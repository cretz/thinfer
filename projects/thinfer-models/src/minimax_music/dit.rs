//! The flow-matching DiT (`MiniMaxMusic3Transformer1DModel`): velocity over
//! one window of Flow-VAE latents, conditioned on the frame-aligned hidden
//! states.
//!
//! Per forward (`B` batches of `L` latent rows each, the CFG pair as two
//! batches):
//! - input rows `[latent (128) | zeros (128) | condition (2048)]`, plus a
//!   1x1 conv of themselves, through `proj_in` to 2048;
//! - the timestep's Fourier features (a trained `[128]` projection) through
//!   `time_embed` become one extra token at position 0 of each batch;
//! - 36 blocks: affine LayerNorm (eps 1e-5), attention (32 heads x 64, no
//!   biases, no q/k norm, rope on the first 32 dims of each head, half-split
//!   pairing, theta 1e4, positions counting the time token), affine
//!   LayerNorm, `ff_out(value * silu(gate))` with `ff_in = [value | gate]`;
//! - the time token dropped, `proj_out` to 128, plus a 1x1 conv of itself.
//!
//! Block matmuls run the Q8_0 sites (tensor cores where compiled), the
//! top-level linears the Q8 `Adaln` site, the f32 1x1 convs the dense bf16
//! module site. bf16 activations.

use thinfer_core::backend::{Backend, BufRef, ElementwiseOp, WgpuBackend, WgpuError, WgpuPipeline};
use thinfer_core::ops::{
    ActDtype, BcastAddF32, BcastMulF32, LayerNormF32, MatMulF32, RopeF32HalfRotPartial, RopeOp,
    SiluF32, SiluMulF32, WeightDtype, WgslConfig,
};
use thinfer_core::quant::QuantKind;
use thinfer_core::residency::{GpuView, ResidencyError, WeightHandle, WeightResidency};
use thinfer_core::weight::{WeightId, WeightSource};
use thinfer_core::workspace::{BatchBuf, BatchScope, Workspace};

use super::source::{DIT_FF, DIT_LAYERS, FfHalf, dit_block, ff_in_half};
use crate::common::block::{
    ActBuf, Block, BlockPipelines, BlockWgslConfigs, CoopmatSites, DenseActSites, alloc_act,
    alloc_matmul_out_buf, op_add, op_sdpa_f16,
};
use crate::common::loader::{
    LoadError, register_linear, register_linear_flatten, register_passthrough,
};
use crate::common::seq::{act_readback_to_f32, act_upload_bytes};
use crate::llm::dense::tensor_f32;

/// Latent channels.
pub const LATENT: u32 = 128;
/// Condition width (the condition encoder's output).
pub const COND: u32 = 2048;
/// Input row width: latent, zeros, condition.
const CAT: u32 = 2 * LATENT + COND;
pub const DIM: u32 = 2048;
const HEADS: u32 = 32;
const HEAD_DIM: u32 = 64;
/// Rotary pairs per head (`rotary_dim` 32).
const ROT_PAIRS: u32 = 16;
const ROPE_THETA: f64 = 10_000.0;
const FF: u32 = DIT_FF as u32;
/// `fourier_embedding_dim`: cos and sin of 128 trained frequencies.
const FOURIER: u32 = 256;
/// `nn.LayerNorm`'s default.
const LN_EPS: f32 = 1e-5;

/// The DiT's kernel set: the shared block pipelines plus the partial
/// half-split rope.
pub struct DitPipelines {
    pub block: BlockPipelines,
    rope_partial: WgpuPipeline,
}

/// bf16 activations; Q8_0 block and top-level linears (dequant-once or
/// tensor cores); full-attention f16 SDPA.
pub fn block_cfgs(quant: QuantKind) -> BlockWgslConfigs {
    let ops = WgslConfig {
        bf16_quant_writes: false,
        act_dtype: ActDtype::Bf16,
        weight_dtype: WeightDtype::Bf16,
    };
    let q = WgslConfig {
        weight_dtype: WeightDtype::Quant(quant),
        ..ops
    };
    BlockWgslConfigs {
        matmul_qkv: q,
        matmul_qkv_self: q,
        matmul_proj: q,
        matmul_ffn_up: q,
        matmul_ffn_down: q,
        matmul_adaln: q,
        ops,
        i8_sdpa: false,
        dense_acts: DenseActSites::default(),
        coopmat_acts: CoopmatSites {
            proj: true,
            ffn_down: true,
            qkv: true,
            ffn_up: true,
        },
        large_d_sdpa: false,
        fast_sdpa: true,
        decode_sdpa: false,
    }
}

impl DitPipelines {
    pub async fn compile(backend: &WgpuBackend, quant: QuantKind) -> Result<Self, WgpuError> {
        let cfgs = block_cfgs(quant);
        let block = BlockPipelines::compile(backend, &cfgs).await?;
        let rope_partial = backend
            .create_pipeline(
                "music_rope_halfrot_partial",
                <RopeF32HalfRotPartial as RopeOp>::wgsl(&cfgs.ops),
                "main",
                <RopeF32HalfRotPartial as RopeOp>::layout(),
            )
            .await?;
        Ok(Self {
            block,
            rope_partial,
        })
    }
}

#[derive(Clone, Copy)]
struct Lin {
    weight: WeightHandle,
    bias: Option<WeightHandle>,
}

struct BlockH {
    norm1: Lin,
    q: Lin,
    k: Lin,
    v: Lin,
    out: Lin,
    norm2: Lin,
    value: Lin,
    gate: Lin,
    ff_out: Lin,
}

impl BlockH {
    fn all(&self) -> [Lin; 9] {
        [
            self.norm1,
            self.q,
            self.k,
            self.v,
            self.out,
            self.norm2,
            self.value,
            self.gate,
            self.ff_out,
        ]
    }
}

/// Which compiled matmul a linear routes through.
#[derive(Clone, Copy)]
enum Site {
    Qkv,
    Proj,
    FfnUp,
    FfnDown,
    /// The Q8 top-level linears.
    Top,
}

#[derive(Debug)]
pub enum DitError<SE: core::fmt::Debug> {
    Wgpu(WgpuError),
    Residency(ResidencyError<SE, WgpuError>),
}

impl<SE: core::fmt::Debug> From<WgpuError> for DitError<SE> {
    fn from(e: WgpuError) -> Self {
        Self::Wgpu(e)
    }
}

impl<SE: core::fmt::Debug> From<ResidencyError<SE, WgpuError>> for DitError<SE> {
    fn from(e: ResidencyError<SE, WgpuError>) -> Self {
        Self::Residency(e)
    }
}

/// Why the DiT's weights did not load.
#[derive(Debug)]
pub enum DitLoadError {
    Register(LoadError),
    Read(String),
}

impl From<LoadError> for DitLoadError {
    fn from(e: LoadError) -> Self {
        Self::Register(e)
    }
}

pub struct Dit {
    blocks: Vec<BlockH>,
    preprocess: WeightHandle,
    proj_in: WeightHandle,
    time1: Lin,
    time2: Lin,
    proj_out: WeightHandle,
    postprocess: WeightHandle,
    /// `time_proj.weight` `[128]`: the Fourier frequencies.
    fourier: Vec<f32>,
}

fn id(s: &str) -> WeightId {
    WeightId(s.to_string())
}

fn linear<S: WeightSource>(
    res: &WeightResidency<S>,
    w: &str,
    b: Option<&str>,
) -> Result<Lin, LoadError> {
    Ok(Lin {
        weight: register_linear(res, &id(w))?,
        bias: b.map(|b| register_passthrough(res, &id(b))).transpose()?,
    })
}

fn norm<S: WeightSource>(res: &WeightResidency<S>, prefix: &str) -> Result<Lin, LoadError> {
    Ok(Lin {
        weight: register_passthrough(res, &id(&format!("{prefix}.weight")))?,
        bias: Some(register_passthrough(res, &id(&format!("{prefix}.bias")))?),
    })
}

impl Dit {
    pub async fn new<S: WeightSource>(res: &WeightResidency<S>) -> Result<Self, DitLoadError> {
        let mut blocks = Vec::with_capacity(DIT_LAYERS);
        for i in 0..DIT_LAYERS {
            let b = |n: &str| dit_block(i, n);
            let half = |h: FfHalf| -> Result<Lin, LoadError> {
                linear(
                    res,
                    &ff_in_half(i, h, "weight"),
                    Some(&ff_in_half(i, h, "bias")),
                )
            };
            blocks.push(BlockH {
                norm1: norm(res, &b("norm1"))?,
                q: linear(res, &b("attn.to_q.weight"), None)?,
                k: linear(res, &b("attn.to_k.weight"), None)?,
                v: linear(res, &b("attn.to_v.weight"), None)?,
                out: linear(res, &b("attn.to_out.0.weight"), None)?,
                norm2: norm(res, &b("norm2"))?,
                value: half(FfHalf::Value)?,
                gate: half(FfHalf::Gate)?,
                ff_out: linear(res, &b("ff_out.weight"), Some(&b("ff_out.bias")))?,
            });
        }
        let fourier = tensor_f32(res.source(), "dit.time_proj.weight")
            .await
            .map_err(|e| DitLoadError::Read(format!("{e:?}")))?;
        Ok(Self {
            blocks,
            preprocess: register_linear_flatten(res, &id("dit.preprocess_conv.weight"))?,
            proj_in: register_linear(res, &id("dit.proj_in.weight"))?,
            time1: linear(
                res,
                "dit.time_embed.linear_1.weight",
                Some("dit.time_embed.linear_1.bias"),
            )?,
            time2: linear(
                res,
                "dit.time_embed.linear_2.weight",
                Some("dit.time_embed.linear_2.bias"),
            )?,
            proj_out: register_linear(res, &id("dit.proj_out.weight"))?,
            postprocess: register_linear_flatten(res, &id("dit.postprocess_conv.weight"))?,
            fourier,
        })
    }

    /// The timestep's Fourier features: `[cos(2 pi t w), sin(2 pi t w)]`.
    fn fourier_features(&self, t: f32) -> Vec<f32> {
        let angles: Vec<f64> = self
            .fourier
            .iter()
            .map(|&w| 2.0 * std::f64::consts::PI * t as f64 * w as f64)
            .collect();
        angles
            .iter()
            .map(|a| a.cos() as f32)
            .chain(angles.iter().map(|a| a.sin() as f32))
            .collect()
    }

    /// Velocity `[b, l, 128]` for input rows `x` (`[b, l, CAT]`, host f32) at
    /// flow time `t` (0 noise .. 1 data).
    #[allow(clippy::too_many_arguments)]
    pub async fn forward<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        p: &DitPipelines,
        x: &[f32],
        t: f32,
        b: u32,
        l: u32,
    ) -> Result<Vec<f32>, DitError<S::Error>> {
        assert_eq!(x.len(), (b * l * CAT) as usize, "input rows");
        let bp = &p.block;
        let act = bp.act_dtype;
        let s = l + 1;
        let rows = b * s;
        let seq_bytes = bp.act_bytes(rows * DIM);
        let upload = |v: &[f32]| -> Result<_, WgpuError> {
            let bytes = act_upload_bytes(act, v);
            let buf = ws.alloc(bytes.len() as u64)?;
            backend.write_buffer(buf.id(), 0, &bytes)?;
            Ok(buf)
        };
        let x_in = upload(x)?;
        let fourier = upload(&self.fourier_features(t))?;
        // Rope table: every row of every batch (positions restart per batch).
        let mut freqs = Vec::with_capacity((rows * 2 * ROT_PAIRS) as usize);
        for _ in 0..b {
            for pos in 0..s {
                for j in 0..ROT_PAIRS {
                    let inv = 1.0 / ROPE_THETA.powf(2.0 * j as f64 / (2 * ROT_PAIRS) as f64);
                    let a = pos as f64 * inv;
                    freqs.push(a.cos() as f32);
                    freqs.push(a.sin() as f32);
                }
            }
        }
        let freqs = upload(&freqs)?;
        let seq = ws.alloc(seq_bytes)?;

        // Embedding: [time token; proj_in(pre(x) + x)] per batch.
        {
            let pre = res.acquire(self.preprocess, backend).await?;
            let pin = res.acquire(self.proj_in, backend).await?;
            let t1 = acquire_lin(self.time1, res, backend).await?;
            let t2 = acquire_lin(self.time2, res, backend).await?;
            let sc = ws.batch();
            let xi = ActBuf::dense(sc.import_copy(x_in.as_buf_ref()));
            let conv = module_linear(&sc, bp, xi, pre.buf(), b * l, CAT, CAT)?;
            let h = alloc_act(&sc, bp, b * l, CAT)?;
            op_add(&sc, bp, conv, xi, h)?;
            let lat = site_linear(&sc, bp, h, pin.buf(), None, b * l, DIM, CAT, Site::Top)?;
            let fi = ActBuf::dense(sc.import_copy(fourier.as_buf_ref()));
            let e1 = site_linear(&sc, bp, fi, t1.0, t1.1, 1, DIM, FOURIER, Site::Top)?;
            let e1s = alloc_act(&sc, bp, 1, DIM)?;
            sc.dispatch_op::<SiluF32>(&bp.silu, &[e1.data], e1s.data)?;
            let temb = site_linear(&sc, bp, e1s, t2.0, t2.1, 1, DIM, DIM, Site::Top)?;
            let dst = sc.import_copy(seq.as_buf_ref());
            let row = bp.act_bytes(DIM);
            for q in 0..b {
                let at = (q * s) as u64 * row;
                sc.copy_buffer_to_buffer(temb.data, 0, dst, at, row)?;
                sc.copy_buffer_to_buffer(
                    lat.data,
                    (q * l) as u64 * row,
                    dst,
                    at + row,
                    l as u64 * row,
                )?;
            }
            sc.submit_void().await?;
        }

        // Blocks, one submit each (weights pinned for that submit only).
        for blk in &self.blocks {
            let mut pins = Vec::new();
            let w: Vec<LinBufs> = {
                let mut v = Vec::with_capacity(9);
                for lin in blk.all() {
                    v.push(acquire_lin_into(lin, res, backend, &mut pins).await?);
                }
                v
            };
            let [n1, wq, wk, wv, wo, n2, value, gate, ff_out] = w.try_into().expect("9 linears");
            let sc = ws.batch();
            // The block on the accelerator's stream where it covers the op
            // (one engine crossing per block, not one per matmul); any op it
            // declines runs on the backend, the scope ordering the two.
            sc.accel_begin_mixed();
            let x0 = ActBuf::dense(sc.import_copy(seq.as_buf_ref()));
            let fr = sc.import_copy(freqs.as_buf_ref());
            let h1 = layer_norm(&sc, bp, x0, n1, rows)?;
            let mut qk = Vec::with_capacity(2);
            for wt in [wq, wk] {
                let pr = site_linear(&sc, bp, h1, wt.0, None, rows, DIM, DIM, Site::Qkv)?;
                let roped = rope(&sc, p, pr, fr, rows)?;
                qk.push(roped);
            }
            let v = site_linear(&sc, bp, h1, wv.0, None, rows, DIM, DIM, Site::Qkv)?;
            let sa = alloc_act(&sc, bp, rows, DIM)?;
            // Full attention: the mask binding is unread at has_mask 0.
            op_sdpa_f16(
                &sc,
                bp,
                qk[0],
                qk[1],
                v,
                v.data,
                sa,
                b,
                s,
                s,
                HEADS,
                HEADS,
                HEAD_DIM,
                1.0 / (HEAD_DIM as f32).sqrt(),
                0,
            )?;
            let o = site_linear(&sc, bp, sa, wo.0, None, rows, DIM, DIM, Site::Proj)?;
            let x1 = add(&sc, bp, x0, o, rows * DIM)?;
            let h2 = layer_norm(&sc, bp, x1, n2, rows)?;
            let val = site_linear(&sc, bp, h2, value.0, value.1, rows, FF, DIM, Site::FfnUp)?;
            let gt = site_linear(&sc, bp, h2, gate.0, gate.1, rows, FF, DIM, Site::FfnUp)?;
            let a = silu_mul(&sc, bp, gt, val, rows * FF)?;
            let f = site_linear(&sc, bp, a, ff_out.0, ff_out.1, rows, DIM, FF, Site::FfnDown)?;
            let x2 = add(&sc, bp, x1, f, rows * DIM)?;
            let dst = sc.import_copy(seq.as_buf_ref());
            copy(&sc, x2.data, dst, seq_bytes)?;
            sc.submit_void().await?;
            drop(pins);
        }

        // Output: drop each batch's time token, proj_out, + post conv of itself.
        let out = ws.alloc(bp.act_bytes(b * l * LATENT))?;
        {
            let po = res.acquire(self.proj_out, backend).await?;
            let post = res.acquire(self.postprocess, backend).await?;
            let sc = ws.batch();
            let src = sc.import_copy(seq.as_buf_ref());
            let body = alloc_act(&sc, bp, b * l, DIM)?;
            let row = bp.act_bytes(DIM);
            for q in 0..b {
                sc.copy_buffer_to_buffer(
                    src,
                    ((q * s) + 1) as u64 * row,
                    body.data,
                    (q * l) as u64 * row,
                    l as u64 * row,
                )?;
            }
            let o = site_linear(&sc, bp, body, po.buf(), None, b * l, LATENT, DIM, Site::Top)?;
            let conv = module_linear(&sc, bp, o, post.buf(), b * l, LATENT, LATENT)?;
            let y = alloc_act(&sc, bp, b * l, LATENT)?;
            op_add(&sc, bp, conv, o, y)?;
            let dst = sc.import_copy(out.as_buf_ref());
            sc.copy_buffer_to_buffer(y.data, 0, dst, 0, bp.act_bytes(b * l * LATENT))?;
            sc.submit_void().await?;
        }
        let bytes = backend
            .read_buffer(out.id(), 0, bp.act_bytes(b * l * LATENT))
            .await?;
        Ok(act_readback_to_f32(act, &bytes, (b * l * LATENT) as usize))
    }
}

/// `(weight, bias)` views of one linear or norm.
type LinBufs = (BufRef, Option<BufRef>);

async fn acquire_lin<'r, S: WeightSource>(
    lin: Lin,
    res: &'r WeightResidency<S>,
    backend: &WgpuBackend,
) -> Result<(BufRef, Option<BufRef>, Vec<GpuView<'r>>), ResidencyError<S::Error, WgpuError>> {
    let mut pins = Vec::new();
    let (w, b) = acquire_lin_into(lin, res, backend, &mut pins).await?;
    Ok((w, b, pins))
}

async fn acquire_lin_into<'r, S: WeightSource>(
    lin: Lin,
    res: &'r WeightResidency<S>,
    backend: &WgpuBackend,
    pins: &mut Vec<GpuView<'r>>,
) -> Result<LinBufs, ResidencyError<S::Error, WgpuError>> {
    let w = res.acquire(lin.weight, backend).await?;
    let out_w = w.buf();
    pins.push(w);
    let out_b = match lin.bias {
        Some(h) => {
            let v = res.acquire(h, backend).await?;
            let b = v.buf();
            pins.push(v);
            Some(b)
        }
        None => None,
    };
    Ok((out_w, out_b))
}

/// `[rows, n] = x[rows, k] @ wT (+ bias)` through a Q8 site.
#[allow(clippy::too_many_arguments)]
fn site_linear<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    w: BufRef,
    bias: Option<BufRef>,
    rows: u32,
    n: u32,
    k: u32,
    site: Site,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_matmul_out_buf(sc, bp, rows * n)?;
    let dims = sc.u32x4_uniform(rows, n, k, 0)?;
    #[allow(clippy::type_complexity)]
    let (coopmat, dq, pipe, op) = match site {
        Site::Qkv => (
            bp.coopmat_qkv.as_ref(),
            bp.dequant_qkv.as_ref(),
            &bp.matmul_qkv,
            &bp.matmuls.qkv,
        ),
        Site::Proj => (
            bp.coopmat_proj.as_ref(),
            bp.dequant_proj.as_ref(),
            &bp.matmul_proj,
            &bp.matmuls.proj,
        ),
        Site::FfnUp => (
            bp.coopmat_ffn_up.as_ref(),
            bp.dequant_ffn_up.as_ref(),
            &bp.matmul_ffn_up,
            &bp.matmuls.ffn_up,
        ),
        Site::FfnDown => (
            bp.coopmat_ffn_down.as_ref(),
            bp.dequant_ffn_down.as_ref(),
            &bp.matmul_ffn_down,
            &bp.matmuls.ffn_down,
        ),
        Site::Top => (
            None,
            bp.dequant_adaln.as_ref(),
            &bp.matmul_adaln,
            &bp.matmuls.adaln,
        ),
    };
    let wv = sc.import_copy(w);
    Block::dispatch_matmul_site_coopmat(
        sc, bp, x, wv, out, dims, None, coopmat, None, None, dq, pipe, op, rows, n, k,
    )?;
    let Some(bias) = bias else {
        return Ok(ActBuf::dense(out));
    };
    let y = alloc_act(sc, bp, rows, n)?;
    let u = sc.u32x4_uniform(n, 0, 0, 0)?;
    sc.bcast_add::<BcastAddF32>(
        &bp.bcast_add,
        out,
        sc.import_copy(bias),
        u,
        y.data,
        rows * n,
    )?;
    Ok(y)
}

/// A dense bf16 module-site linear (the f32 1x1 convs, narrowed on upload).
fn module_linear<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    w: BufRef,
    rows: u32,
    n: u32,
    k: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_act(sc, bp, rows, n)?;
    let dims = sc.u32x4_uniform(rows, n, k, 0)?;
    let wv = sc.import_copy(w);
    sc.matmul::<MatMulF32>(
        &bp.matmul_module,
        &bp.matmuls.module,
        x.data,
        wv,
        dims,
        out.data,
        rows,
        n,
    )?;
    Ok(out)
}

/// Affine LayerNorm `LN(x) * w + b`.
/// Device address of `b` when the scope runs accelerator ops.
fn accel_addr<'w>(sc: &BatchScope<'w, WgpuBackend>, b: BatchBuf<'w>) -> Option<u64> {
    sc.is_deferred().then(|| sc.accel_addr(b)).flatten()
}

/// The affine LayerNorm of `x` (`[rows, DIM]`) by `w`: on the accelerator
/// when it takes it, else the backend's three ops.
fn layer_norm<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    w: LinBufs,
    rows: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_act(sc, bp, rows, DIM)?;
    let bias = sc.import_copy(w.1.expect("affine norm bias"));
    if let (Some(xa), Some(wa), Some(ba), Some(oa)) = (
        accel_addr(sc, x.data),
        accel_addr(sc, sc.import_copy(w.0)),
        accel_addr(sc, bias),
        accel_addr(sc, out.data),
    ) && sc.accel_elementwise(&ElementwiseOp::LnAffine {
        x: xa,
        w: wa,
        b: ba,
        out: oa,
        rows,
        dim: DIM,
        eps: LN_EPS,
    }) {
        return Ok(out);
    }
    affine_ln(sc, bp, x, w, rows, DIM)
}

/// Partial half-rot rope of a q or k projection (`[rows, HEADS * HEAD_DIM]`).
fn rope<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    p: &DitPipelines,
    x: ActBuf<'w>,
    freqs: BatchBuf<'w>,
    rows: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let bp = &p.block;
    let out = alloc_act(sc, bp, rows, DIM)?;
    if let (Some(xa), Some(fa), Some(oa)) = (
        accel_addr(sc, x.data),
        accel_addr(sc, freqs),
        accel_addr(sc, out.data),
    ) && sc.accel_elementwise(&ElementwiseOp::QkNormRope {
        norm: false,
        headwise: false,
        q_only: true,
        qkv: xa,
        q_norm: 0,
        k_norm: 0,
        freqs: fa,
        q: oa,
        k: 0,
        v: 0,
        rows,
        heads: HEADS,
        head_dim: HEAD_DIM,
        rot_pairs: ROT_PAIRS,
        eps: 0.0,
    }) {
        return Ok(out);
    }
    let u = sc.u32x4_uniform(rows, HEADS, HEAD_DIM / 2, ROT_PAIRS)?;
    sc.rope::<RopeF32HalfRotPartial>(
        &p.rope_partial,
        x.data,
        freqs,
        u,
        out.data,
        rows,
        HEADS,
        HEAD_DIM / 2,
    )?;
    Ok(out)
}

/// `x + y` over `n` elements.
fn add<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    y: ActBuf<'w>,
    n: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_act(sc, bp, n / DIM, DIM)?;
    if let (Some(xa), Some(ya), Some(oa)) = (
        accel_addr(sc, x.data),
        accel_addr(sc, y.data),
        accel_addr(sc, out.data),
    ) && sc.accel_elementwise(&ElementwiseOp::Add {
        x: xa,
        y: ya,
        out: oa,
        n,
    }) {
        return Ok(out);
    }
    op_add(sc, bp, x, y, out)?;
    Ok(out)
}

/// `value * silu(gate)` over `n` elements (`[rows, FF]`).
fn silu_mul<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    gate: ActBuf<'w>,
    value: ActBuf<'w>,
    n: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_act(sc, bp, n / FF, FF)?;
    if let (Some(ga), Some(va), Some(oa)) = (
        accel_addr(sc, gate.data),
        accel_addr(sc, value.data),
        accel_addr(sc, out.data),
    ) && sc.accel_elementwise(&ElementwiseOp::SiluMul {
        gate: ga,
        value: va,
        out: oa,
        n,
    }) {
        return Ok(out);
    }
    // The kernel takes the silu operand first.
    sc.dispatch_op::<SiluMulF32>(&bp.silu_mul, &[gate.data, value.data], out.data)?;
    Ok(out)
}

/// `len` bytes `src -> dst`, in the scope's order (accelerator or backend).
fn copy<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    src: BatchBuf<'w>,
    dst: BatchBuf<'w>,
    len: u64,
) -> Result<(), WgpuError> {
    if sc.is_deferred() && sc.accel_copy(dst, src, len) {
        return Ok(());
    }
    sc.copy_buffer_to_buffer(src, 0, dst, 0, len)
}

fn affine_ln<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    w: LinBufs,
    rows: u32,
    dim: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let normed: BatchBuf<'w> = sc.alloc(bp.act_bytes(rows * dim))?;
    let lu = sc.u32x4_uniform(rows, dim, LN_EPS.to_bits(), 0)?;
    sc.layernorm::<LayerNormF32>(&bp.layernorm, x.data, lu, normed, rows)?;
    let scaled = sc.alloc(bp.act_bytes(rows * dim))?;
    let au = sc.u32x4_uniform(dim, 0, 0, 0)?;
    sc.bcast_add::<BcastMulF32>(
        &bp.bcast_mul,
        normed,
        sc.import_copy(w.0),
        au,
        scaled,
        rows * dim,
    )?;
    let out = alloc_act(sc, bp, rows, dim)?;
    let bu = sc.u32x4_uniform(dim, 0, 0, 0)?;
    let bias = w.1.expect("affine norm bias");
    sc.bcast_add::<BcastAddF32>(
        &bp.bcast_add,
        scaled,
        sc.import_copy(bias),
        bu,
        out.data,
        rows * dim,
    )?;
    Ok(out)
}
