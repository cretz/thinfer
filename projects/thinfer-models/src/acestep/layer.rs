//! The transformer layer every ACE-Step stack shares (`AceStepEncoderLayer`,
//! `AceStepDiTLayer`): RMSNorm, attention (16 query / 8 key-value heads of
//! 128, per-head q/k RMSNorm, half-split rope, theta 1e6; bidirectional,
//! keys within 128 rows on the sliding layers), a residual; RMSNorm, a SwiGLU
//! MLP, a residual. The DiT's layers modulate both norms by its timestep
//! (`norm * (1 + scale) + shift`), gate both residuals, and cross-attend to
//! the condition between them (no rope, plain residual).
//!
//! On the block kernels: bf16 activations, bf16 weights read in place
//! (`[K, N]`), the f16 subgroup SDPA (its windowed twin on sliding layers).

use thinfer_core::backend::{Backend, BufRef, WgpuBackend, WgpuError};
use thinfer_core::ops::{ActDtype, BcastAddF32, MatMulF32, WeightDtype, WgslConfig};
use thinfer_core::residency::{GpuView, ResidencyError, WeightHandle, WeightResidency};
use thinfer_core::weight::{WeightId, WeightSource};
use thinfer_core::workspace::{BatchBuf, BatchScope, Workspace, WsBuf};
use zeroize::Zeroizing;

use super::{AceError, Dims, HEAD_DIM, KV_HEADS, RMS_EPS, ROPE_THETA, SLIDING_WINDOW, err};
use crate::common::block::{
    ActBuf, BlockPipelines, BlockWgslConfigs, CoopmatSites, DenseActSites, alloc_act, op_add,
    op_rmsnorm, op_rope_halfrot, op_sdpa_f16, op_sdpa_f16_win, op_silu_mul,
};
use crate::common::loader::{LoadError, register_linear, register_passthrough};
use crate::common::seq::{act_readback_to_f32, act_upload_bytes};
use crate::wan::dit_block::{op_gate_residual, op_modulate};

const KVW: u32 = (KV_HEADS * HEAD_DIM) as u32;

/// bf16 activations (Qwen-style residual streams carry outliers f16 would
/// clip), bf16 weights, the f16 subgroup SDPA for the normed q/k.
pub fn block_cfgs() -> BlockWgslConfigs {
    let ops = WgslConfig {
        bf16_quant_writes: false,
        act_dtype: ActDtype::Bf16,
        weight_dtype: WeightDtype::Bf16,
    };
    BlockWgslConfigs {
        matmul_qkv: ops,
        matmul_qkv_self: ops,
        matmul_proj: ops,
        matmul_ffn_up: ops,
        matmul_ffn_down: ops,
        matmul_adaln: ops,
        ops,
        i8_sdpa: false,
        dense_acts: DenseActSites::default(),
        coopmat_acts: CoopmatSites::default(),
        large_d_sdpa: false,
        fast_sdpa: true,
        decode_sdpa: false,
    }
}

fn id(s: &str) -> WeightId {
    WeightId(s.to_string())
}

/// A linear: its `[out, in]` weight and optional bias.
#[derive(Clone, Copy)]
pub struct Lin {
    pub w: WeightHandle,
    pub b: Option<WeightHandle>,
}

impl Lin {
    pub fn new<S: WeightSource>(
        res: &WeightResidency<S>,
        stem: &str,
        bias: bool,
    ) -> Result<Self, LoadError> {
        Ok(Self {
            w: register_linear(res, &id(&format!("{stem}.weight")))?,
            b: bias
                .then(|| register_passthrough(res, &id(&format!("{stem}.bias"))))
                .transpose()?,
        })
    }

    fn handles(&self, out: &mut Vec<WeightHandle>) {
        out.push(self.w);
        out.extend(self.b);
    }
}

/// An RMSNorm gain.
pub fn norm<S: WeightSource>(
    res: &WeightResidency<S>,
    stem: &str,
) -> Result<WeightHandle, LoadError> {
    register_passthrough(res, &id(&format!("{stem}.weight")))
}

/// One attention's projections and per-head norms.
struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    q_norm: WeightHandle,
    k_norm: WeightHandle,
}

impl Attn {
    fn new<S: WeightSource>(res: &WeightResidency<S>, stem: &str) -> Result<Self, LoadError> {
        let lin = |p: &str| Lin::new(res, &format!("{stem}.{p}"), false);
        Ok(Self {
            q: lin("q_proj")?,
            k: lin("k_proj")?,
            v: lin("v_proj")?,
            o: lin("o_proj")?,
            q_norm: norm(res, &format!("{stem}.q_norm"))?,
            k_norm: norm(res, &format!("{stem}.k_norm"))?,
        })
    }

    fn handles(&self, out: &mut Vec<WeightHandle>) {
        for l in [&self.q, &self.k, &self.v, &self.o] {
            l.handles(out);
        }
        out.extend([self.q_norm, self.k_norm]);
    }
}

/// Which stack a layer belongs to (its tensor names and extras).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The lyric / timbre encoders, pooler and detokenizer.
    Encoder,
    /// The DiT: modulated norms, gated residuals, cross-attention.
    Dit,
}

pub struct Layer {
    norm1: WeightHandle,
    attn: Attn,
    /// The DiT's cross-attention norm and projections.
    cross: Option<(WeightHandle, Attn)>,
    norm2: WeightHandle,
    gate: Lin,
    up: Lin,
    down: Lin,
    /// Keys within [`SLIDING_WINDOW`] rows only (even layers).
    pub sliding: bool,
    d: Dims,
}

impl Layer {
    /// Layer `i` of the stack at `prefix` (`{prefix}.layers.{i}`), `d` wide.
    pub fn new<S: WeightSource>(
        res: &WeightResidency<S>,
        prefix: &str,
        i: usize,
        kind: Kind,
        d: Dims,
    ) -> Result<Self, LoadError> {
        let p = format!("{prefix}.layers.{i}");
        let mlp = |n: &str| Lin::new(res, &format!("{p}.mlp.{n}"), false);
        let (n1, n2) = match kind {
            Kind::Encoder => ("input_layernorm", "post_attention_layernorm"),
            Kind::Dit => ("self_attn_norm", "mlp_norm"),
        };
        let cross = match kind {
            Kind::Encoder => None,
            Kind::Dit => Some((
                norm(res, &format!("{p}.cross_attn_norm"))?,
                Attn::new(res, &format!("{p}.cross_attn"))?,
            )),
        };
        Ok(Self {
            norm1: norm(res, &format!("{p}.{n1}"))?,
            attn: Attn::new(res, &format!("{p}.self_attn"))?,
            cross,
            norm2: norm(res, &format!("{p}.{n2}"))?,
            gate: mlp("gate_proj")?,
            up: mlp("up_proj")?,
            down: mlp("down_proj")?,
            sliding: i.is_multiple_of(2),
            d,
        })
    }

    /// Every weight, in the order [`Self::forward`] reads `w`.
    pub fn handles(&self) -> Vec<WeightHandle> {
        let mut v = vec![self.norm1];
        self.attn.handles(&mut v);
        if let Some((n, a)) = &self.cross {
            v.push(*n);
            a.handles(&mut v);
        }
        v.push(self.norm2);
        for l in [&self.gate, &self.up, &self.down] {
            l.handles(&mut v);
        }
        v
    }

    /// The cross-attention's key and value projections and key norm (the
    /// condition's keys and values are the same every step).
    pub fn cross_kv(&self) -> Option<[Lin; 2]> {
        self.cross.as_ref().map(|(_, a)| [a.k, a.v])
    }

    pub fn cross_k_norm(&self) -> Option<WeightHandle> {
        self.cross.as_ref().map(|(_, a)| a.k_norm)
    }

    /// One forward of `x` (`[rows, hidden]`: `seqs` sequences of equal
    /// length one after another, attention within each), `w` the views of
    /// [`Self::handles`]. `freqs`: the rope table of the rows. `mods`: the
    /// DiT's modulation rows. `cross`: the condition's keys and values (one
    /// sequence).
    #[allow(clippy::too_many_arguments)]
    pub fn forward<'w>(
        &self,
        sc: &BatchScope<'w, WgpuBackend>,
        bp: &BlockPipelines,
        w: &[BufRef],
        x: ActBuf<'w>,
        rows: u32,
        seqs: u32,
        freqs: BatchBuf<'w>,
        mods: Option<&Mods<'w>>,
        cross: Option<&Cross<'w>>,
    ) -> Result<ActBuf<'w>, WgpuError> {
        let Dims {
            hidden: dim,
            ffn: ff,
            heads,
        } = self.d;
        let qw = self.d.qw();
        // Weights in `handles` order.
        let it = &mut w.iter().map(|&b| sc.import_copy(b));
        let n1 = one(it);
        let sa = AttnBufs::take(&self.attn, it);
        let ca = self
            .cross
            .as_ref()
            .map(|(_, a)| (one(it), AttnBufs::take(a, it)));
        let n2 = one(it);
        let gate = take_lin(it, &self.gate);
        let up = take_lin(it, &self.up);
        let down = take_lin(it, &self.down);

        // Self-attention.
        let mut h = rmsnorm(sc, bp, x, n1, rows, dim)?;
        if let Some(m) = mods {
            let o = alloc_act(sc, bp, rows, dim)?;
            op_modulate(sc, bp, h, m.scale, m.shift, o, rows, dim)?;
            h = o;
        }
        let q = linear(sc, bp, h, sa.q, rows, qw, dim)?;
        let q = head_norm(sc, bp, q, sa.q_norm, rows * heads)?;
        let q = rope(sc, bp, q, freqs, rows, heads)?;
        let k = linear(sc, bp, h, sa.k, rows, KVW, dim)?;
        let k = head_norm(sc, bp, k, sa.k_norm, rows * KV_HEADS as u32)?;
        let k = rope(sc, bp, k, freqs, rows, KV_HEADS as u32)?;
        let v = linear(sc, bp, h, sa.v, rows, KVW, dim)?;
        let per = rows / seqs;
        let a = attention(sc, bp, q, k, v, heads, seqs, per, per, self.sliding)?;
        let o = linear(sc, bp, a, sa.o, rows, dim, qw)?;
        let mut x = residual(sc, bp, x, o, mods.map(|m| m.gate), rows, dim)?;

        // Cross-attention to the condition.
        if let (Some((cn, ca)), Some(c)) = (ca, cross) {
            assert_eq!(seqs, 1, "cross-attention over one sequence");
            let h = rmsnorm(sc, bp, x, cn, rows, dim)?;
            let q = linear(sc, bp, h, ca.q, rows, qw, dim)?;
            let q = head_norm(sc, bp, q, ca.q_norm, rows * heads)?;
            let a = attention(
                sc,
                bp,
                q,
                ActBuf::dense(c.k),
                ActBuf::dense(c.v),
                heads,
                1,
                rows,
                c.len,
                false,
            )?;
            let o = linear(sc, bp, a, ca.o, rows, dim, qw)?;
            x = residual(sc, bp, x, o, None, rows, dim)?;
        }

        // MLP.
        let mut h = rmsnorm(sc, bp, x, n2, rows, dim)?;
        if let Some(m) = mods {
            let o = alloc_act(sc, bp, rows, dim)?;
            op_modulate(sc, bp, h, m.c_scale, m.c_shift, o, rows, dim)?;
            h = o;
        }
        let g = linear(sc, bp, h, gate, rows, ff, dim)?;
        let u = linear(sc, bp, h, up, rows, ff, dim)?;
        let gu = alloc_act(sc, bp, rows, ff)?;
        op_silu_mul(sc, bp, g, u, gu)?;
        let d = linear(sc, bp, gu, down, rows, dim, ff)?;
        residual(sc, bp, x, d, mods.map(|m| m.c_gate), rows, dim)
    }
}

/// The DiT's per-layer modulation rows (`scale_shift_table + timestep_proj`,
/// each `[hidden]` in the act dtype).
pub struct Mods<'w> {
    pub shift: BatchBuf<'w>,
    pub scale: BatchBuf<'w>,
    pub gate: BatchBuf<'w>,
    pub c_shift: BatchBuf<'w>,
    pub c_scale: BatchBuf<'w>,
    pub c_gate: BatchBuf<'w>,
}

impl<'w> Mods<'w> {
    /// The six rows of a `[6, dim]` buffer, in the reference's chunk
    /// order (shift, scale, gate; then the MLP's).
    pub fn rows(
        sc: &BatchScope<'w, WgpuBackend>,
        bp: &BlockPipelines,
        buf: BatchBuf<'w>,
        dim: u32,
    ) -> Self {
        let row = bp.act_bytes(dim);
        let r = |i: u64| sc.subview(&buf, i * row, row);
        Self {
            shift: r(0),
            scale: r(1),
            gate: r(2),
            c_shift: r(3),
            c_scale: r(4),
            c_gate: r(5),
        }
    }
}

/// The condition's keys (normed) and values for one layer's
/// cross-attention, `[len, KV_HEADS * HEAD_DIM]` each.
pub struct Cross<'w> {
    pub k: BatchBuf<'w>,
    pub v: BatchBuf<'w>,
    pub len: u32,
}

/// A linear's weight and bias views in a scope.
#[derive(Clone, Copy)]
pub struct LinBufs<'w> {
    pub w: BatchBuf<'w>,
    pub b: Option<BatchBuf<'w>>,
}

struct AttnBufs<'w> {
    q: LinBufs<'w>,
    k: LinBufs<'w>,
    v: LinBufs<'w>,
    o: LinBufs<'w>,
    q_norm: BatchBuf<'w>,
    k_norm: BatchBuf<'w>,
}

impl<'w> AttnBufs<'w> {
    /// The views of [`Attn::handles`], in order.
    fn take(a: &Attn, it: &mut impl Iterator<Item = BatchBuf<'w>>) -> Self {
        Self {
            q: take_lin(it, &a.q),
            k: take_lin(it, &a.k),
            v: take_lin(it, &a.v),
            o: take_lin(it, &a.o),
            q_norm: one(it),
            k_norm: one(it),
        }
    }
}

fn one<'w>(it: &mut impl Iterator<Item = BatchBuf<'w>>) -> BatchBuf<'w> {
    it.next().expect("layer weights")
}

/// The views of [`Lin::handles`].
fn take_lin<'w>(it: &mut impl Iterator<Item = BatchBuf<'w>>, l: &Lin) -> LinBufs<'w> {
    LinBufs {
        w: one(it),
        b: l.b.map(|_| one(it)),
    }
}

/// A linear's handles: weight, then bias when there is one.
pub fn lin_handles(l: &Lin) -> Vec<WeightHandle> {
    let mut v = vec![l.w];
    v.extend(l.b);
    v
}

/// A linear's views from `w` (weight, then bias when there is one).
pub fn lin_bufs<'w>(sc: &BatchScope<'w, WgpuBackend>, w: &[BufRef]) -> LinBufs<'w> {
    LinBufs {
        w: sc.import_copy(w[0]),
        b: w.get(1).map(|&b| sc.import_copy(b)),
    }
}

/// `v` in the act dtype, in a new workspace buffer.
pub fn upload(
    backend: &WgpuBackend,
    ws: &Workspace<WgpuBackend>,
    bp: &BlockPipelines,
    v: &[f32],
) -> Result<WsBuf<WgpuBackend>, AceError> {
    let bytes = Zeroizing::new(act_upload_bytes(bp.act_dtype, v));
    let buf = ws.alloc(bytes.len() as u64).map_err(err)?;
    backend.write_buffer(buf.id(), 0, &bytes).map_err(err)?;
    Ok(buf)
}

/// `bytes` of `y` into `dst`.
pub fn copy_out<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    y: ActBuf<'w>,
    dst: &WsBuf<WgpuBackend>,
    bytes: u64,
) -> Result<(), AceError> {
    let d = sc.import_copy(dst.as_buf_ref());
    sc.copy_buffer_to_buffer(y.data, 0, d, 0, bytes)
        .map_err(err)
}

/// `n` act-dtype values of `buf`, as f32.
pub async fn read(
    backend: &WgpuBackend,
    bp: &BlockPipelines,
    buf: &WsBuf<WgpuBackend>,
    n: usize,
) -> Result<Vec<f32>, AceError> {
    let bytes = backend
        .read_buffer(buf.id(), 0, bp.act_bytes(n as u32))
        .await
        .map_err(err)?;
    Ok(act_readback_to_f32(bp.act_dtype, &bytes, n))
}

/// Acquire `handles` (resident while `pins` lives) and their views.
pub async fn acquire<'r, S: WeightSource>(
    res: &'r WeightResidency<S>,
    backend: &WgpuBackend,
    handles: &[WeightHandle],
    pins: &mut Vec<GpuView<'r>>,
) -> Result<Vec<BufRef>, ResidencyError<S::Error, WgpuError>> {
    let mut out = Vec::with_capacity(handles.len());
    for &h in handles {
        let v = res.acquire(h, backend).await?;
        out.push(v.buf());
        pins.push(v);
    }
    Ok(out)
}

/// `x [rows, k] @ W [k, n] (+ bias)`.
pub fn linear<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    w: LinBufs<'w>,
    rows: u32,
    n: u32,
    k: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_act(sc, bp, rows, n)?;
    let dims = sc.u32x4_uniform(rows, n, k, 0)?;
    sc.matmul::<MatMulF32>(
        &bp.matmul_module,
        &bp.matmuls.module,
        x.data,
        w.w,
        dims,
        out.data,
        rows,
        n,
    )?;
    let Some(bias) = w.b else {
        return Ok(out);
    };
    let y = alloc_act(sc, bp, rows, n)?;
    let u = sc.u32x4_uniform(n, 0, 0, 0)?;
    sc.bcast_add::<BcastAddF32>(&bp.bcast_add, out.data, bias, u, y.data, rows * n)?;
    Ok(y)
}

/// RMSNorm of `rows` rows of `dim` by gain `w`.
pub fn rmsnorm<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    w: BatchBuf<'w>,
    rows: u32,
    dim: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_act(sc, bp, rows, dim)?;
    op_rmsnorm(sc, bp, x, w, out, rows, dim, RMS_EPS)?;
    Ok(out)
}

/// Per-head RMSNorm: `head_rows` rows of `HEAD_DIM`.
fn head_norm<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    w: BatchBuf<'w>,
    head_rows: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    rmsnorm(sc, bp, x, w, head_rows, HEAD_DIM as u32)
}

fn rope<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    freqs: BatchBuf<'w>,
    rows: u32,
    heads: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_act(sc, bp, rows, heads * HEAD_DIM as u32)?;
    op_rope_halfrot(sc, bp, x, freqs, out, rows, heads, HEAD_DIM as u32)?;
    Ok(out)
}

/// GQA attention of `rows` queries (`h` heads) over `keys` keys: bidirectional, within
/// [`SLIDING_WINDOW`] rows when `sliding`.
#[allow(clippy::too_many_arguments)]
fn attention<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    q: ActBuf<'w>,
    k: ActBuf<'w>,
    v: ActBuf<'w>,
    h: u32,
    seqs: u32,
    rows: u32,
    keys: u32,
    sliding: bool,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_act(sc, bp, seqs * rows, h * HEAD_DIM as u32)?;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let (kvh, d) = (KV_HEADS as u32, HEAD_DIM as u32);
    // The mask binding is unread at has_mask 0.
    if sliding && keys > SLIDING_WINDOW as u32 {
        assert_eq!(seqs, 1, "windowed attention over one sequence");
        op_sdpa_f16_win(
            sc,
            bp,
            q,
            k,
            v,
            v.data,
            out,
            1,
            rows,
            keys,
            h,
            kvh,
            d,
            scale,
            0,
            1,
            SLIDING_WINDOW as u32,
            keys,
        )?;
    } else {
        op_sdpa_f16(
            sc, bp, q, k, v, v.data, out, seqs, rows, keys, h, kvh, d, scale, 0,
        )?;
    }
    Ok(out)
}

/// `x + y`, or `x + gate * y`.
fn residual<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    y: ActBuf<'w>,
    gate: Option<BatchBuf<'w>>,
    rows: u32,
    dim: u32,
) -> Result<ActBuf<'w>, WgpuError> {
    let out = alloc_act(sc, bp, rows, dim)?;
    match gate {
        Some(g) => op_gate_residual(sc, bp, x, g, y, out, rows, dim)?,
        None => op_add(sc, bp, x, y, out)?,
    }
    Ok(out)
}

/// The rope table of `rows` positions from 0: per row, per pair `j`, `(cos,
/// sin)` of `pos * theta^(-2j / HEAD_DIM)` (half-split pairing).
pub fn rope_table(rows: usize) -> Vec<f32> {
    rope_table_seqs(rows, rows)
}

/// [`rope_table`] of `rows` rows in sequences of `per` (positions restart
/// at each).
pub fn rope_table_seqs(rows: usize, per: usize) -> Vec<f32> {
    let pairs = HEAD_DIM / 2;
    let mut t = Vec::with_capacity(rows * HEAD_DIM);
    for pos in (0..rows).map(|r| r % per) {
        for j in 0..pairs {
            let inv = (ROPE_THETA as f64).powf(-2.0 * j as f64 / HEAD_DIM as f64);
            let a = pos as f64 * inv;
            t.push(a.cos() as f32);
            t.push(a.sin() as f32);
        }
    }
    t
}
