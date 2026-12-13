//! The flow-matching DiT (`AceStepDiTModel`): velocity over 25 Hz latents.
//!
//! Per forward (batch 1, `L` latent frames):
//! - input rows `[context (128) | noisy (64)]`, zero-padded to an even count,
//!   patchified by two (`Conv1d(192, 2048, k=2, s=2)`, a linear over each
//!   pair of rows interleaved per channel) to `P = L / 2` tokens;
//! - the timestep `t` and `t - r` through two sinusoidal MLPs (`time_embed`,
//!   `time_embed_r`), summed: `temb` and the six-row `timestep_proj`;
//! - its layers ([`Layer`]: turbo 24 of 2048, XL 32 of 2560; AdaLN from
//!   `scale_shift_table + timestep_proj`, cross-attention to the embedded
//!   condition, which `condition_embedder` maps from the encoders' 2048);
//! - RMSNorm modulated by `scale_shift_table + temb`, then
//!   `ConvTranspose1d(2048, 64, k=2, s=2)` back to `L` frames.

use thinfer_core::backend::{Backend, WgpuBackend};
use thinfer_core::ops::SiluF32;
use thinfer_core::residency::{WeightHandle, WeightResidency};
use thinfer_core::weight::{WeightId, WeightSource};
use thinfer_core::workspace::{BatchScope, Workspace, WsBuf};
use zeroize::Zeroizing;

use super::layer::{
    Cross, Kind, Layer, Lin, LinBufs, Mods, acquire, copy_out, lin_bufs, lin_handles, linear, norm,
    read, rmsnorm, rope_table, upload,
};
use super::{AceError, DIT_IN, Dims, HEAD_DIM, HIDDEN, KV_HEADS, LATENT_DIM, PATCH, err};
use crate::common::block::{ActBuf, BlockPipelines, alloc_act, op_rmsnorm};
use crate::common::loader::{register_linear_flatten, register_passthrough, register_raw_param};
use crate::common::seq::{act_readback_to_f32, act_upload_bytes};
use crate::llm::dense::tensor_f32;
use crate::wan::dit_block::op_modulate;

const KVW: u32 = (KV_HEADS * HEAD_DIM) as u32;
/// Sinusoidal timestep features.
const FREQ_DIM: usize = 256;
/// Patchified input / output widths.
const PATCH_IN: u32 = (DIT_IN * PATCH) as u32;
const PATCH_OUT: u32 = (LATENT_DIM * PATCH) as u32;
/// Context channels per frame (`[source latents | chunk mask]`).
pub const CONTEXT: usize = DIT_IN - LATENT_DIM;

/// `TimestepEmbedding`: sinusoid -> linear -> SiLU -> linear (`temb`), then
/// SiLU -> linear to six modulation rows.
struct TimeEmbed {
    l1: Lin,
    l2: Lin,
    proj: Lin,
}

impl TimeEmbed {
    fn new<S: WeightSource>(res: &WeightResidency<S>, stem: &str) -> Result<Self, AceError> {
        let lin = |n: &str| Lin::new(res, &format!("{stem}.{n}"), true).map_err(err);
        Ok(Self {
            l1: lin("linear_1")?,
            l2: lin("linear_2")?,
            proj: lin("time_proj")?,
        })
    }

    fn handles(&self) -> Vec<WeightHandle> {
        let mut v = Vec::new();
        for l in [&self.l1, &self.l2, &self.proj] {
            v.push(l.w);
            v.extend(l.b);
        }
        v
    }
}

/// `cat(cos, sin)` of `t * 1000` at 128 frequencies `10000^(-i / 128)`.
pub fn timestep_features(t: f32) -> Vec<f32> {
    let half = FREQ_DIM / 2;
    let args: Vec<f32> = (0..half)
        .map(|i| {
            let f = (-(10_000f32.ln()) * i as f32 / half as f32).exp();
            t * 1000.0 * f
        })
        .collect();
    args.iter()
        .map(|a| a.cos())
        .chain(args.iter().map(|a| a.sin()))
        .collect()
}

/// The condition, embedded once per song: each layer's cross-attention keys
/// (normed) and values.
pub struct Condition {
    kv: Vec<[WsBuf<WgpuBackend>; 2]>,
    len: u32,
    /// `condition_embedder(packed)` `[len, hidden]`.
    embedded: WsBuf<WgpuBackend>,
    hidden: u32,
}

impl Condition {
    /// The embedded condition (a parity tap).
    pub async fn embedded(
        &self,
        backend: &WgpuBackend,
        bp: &BlockPipelines,
    ) -> Result<Vec<f32>, AceError> {
        read(
            backend,
            bp,
            &self.embedded,
            (self.len * self.hidden) as usize,
        )
        .await
    }
}

/// Intermediates of one forward (parity taps).
#[derive(Default)]
pub struct DitTaps {
    /// `time_embed(t)`: `temb` and `timestep_proj`.
    pub temb_t: Vec<f32>,
    pub proj_t: Vec<f32>,
    /// The patch embedding `[P, hidden]`.
    pub proj_in: Vec<f32>,
    /// Every layer's output `[P, hidden]`.
    pub layers: Vec<Vec<f32>>,
    /// Replace the stream with these rows before layer `.0` (isolates one
    /// layer against the reference's input to it).
    pub inject: Option<(usize, Vec<f32>)>,
}

pub struct Dit {
    /// The DiT's widths (read from its tensors).
    pub d: Dims,
    layers: Vec<Layer>,
    /// Per layer `scale_shift_table` `[6, hidden]`.
    tables: Vec<Vec<f32>>,
    time: TimeEmbed,
    time_r: TimeEmbed,
    proj_in: Lin,
    cond_embed: Lin,
    norm_out: WeightHandle,
    /// The output `scale_shift_table` `[2, hidden]` (shift, scale).
    out_table: Vec<f32>,
    /// `proj_out` as `[hidden, LATENT_DIM * PATCH]` (`(channel, tap)` columns).
    proj_out: WeightHandle,
    proj_out_bias: Vec<f32>,
}

impl Dit {
    pub async fn new<S: WeightSource>(res: &WeightResidency<S>) -> Result<Self, AceError> {
        let src = res.source();
        let (d, n) = Dims::read_dit(src.catalog())?;
        let mut layers = Vec::with_capacity(n);
        let mut tables = Vec::with_capacity(n);
        for i in 0..n {
            layers.push(Layer::new(res, "dit.decoder", i, Kind::Dit, d).map_err(err)?);
            tables.push(
                tensor_f32(src, &format!("dit.decoder.layers.{i}.scale_shift_table"))
                    .await
                    .map_err(err)?,
            );
        }
        let id = |s: &str| WeightId(s.to_string());
        Ok(Self {
            d,
            layers,
            tables,
            time: TimeEmbed::new(res, "dit.decoder.time_embed")?,
            time_r: TimeEmbed::new(res, "dit.decoder.time_embed_r")?,
            proj_in: Lin {
                w: register_linear_flatten(res, &id("dit.decoder.proj_in.1.weight"))
                    .map_err(err)?,
                b: Some(register_passthrough(res, &id("dit.decoder.proj_in.1.bias")).map_err(err)?),
            },
            cond_embed: Lin::new(res, "dit.decoder.condition_embedder", true).map_err(err)?,
            norm_out: norm(res, "dit.decoder.norm_out").map_err(err)?,
            out_table: tensor_f32(src, "dit.decoder.scale_shift_table")
                .await
                .map_err(err)?,
            proj_out: register_raw_param(res, &id("dit.decoder.proj_out.1.weight")).map_err(err)?,
            proj_out_bias: tensor_f32(src, "dit.decoder.proj_out.1.bias")
                .await
                .map_err(err)?,
        })
    }

    /// Pin priority for the denoise loop (`WeightResidency::set_pin_plan`):
    /// every step reads every layer in order, so under a budget smaller than
    /// the DiT (XL's 8.2 GB) the LRU evicts each layer just before its reuse
    /// and all of them re-upload every step; pinned layers stay, only the
    /// rest stream.
    pub fn pin_priority(&self) -> Vec<WeightHandle> {
        let mut v: Vec<WeightHandle> = self.layers.iter().flat_map(|l| l.handles()).collect();
        v.extend(self.time.handles());
        v.extend(self.time_r.handles());
        v.extend(lin_handles(&self.proj_in));
        v.extend([self.norm_out, self.proj_out]);
        v
    }

    /// The forward's own workspace for `frames` latent frames (bytes, a
    /// conservative bound: the residual stream and its norms, q / k / v /
    /// attention, and the MLP's three wide buffers live at once).
    pub fn workspace_estimate(&self, frames: usize, bp: &BlockPipelines) -> u64 {
        let p = frames.div_ceil(PATCH) as u32;
        let d = self.d;
        bp.act_bytes(p * (8 * d.hidden + 3 * d.ffn))
    }

    /// Embed the packed condition (`[len, HIDDEN]`, the encoders' width) and every layer's
    /// cross-attention keys and values.
    pub async fn condition<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        bp: &BlockPipelines,
        packed: &[f32],
    ) -> Result<Condition, AceError> {
        let dim = self.d.hidden;
        let len = (packed.len() / HIDDEN) as u32;
        let enc = upload(backend, ws, bp, packed)?;
        let enc_bytes = bp.act_bytes(len * dim);
        let embedded = ws.alloc(enc_bytes).map_err(err)?;
        {
            let mut pins = Vec::new();
            let w = acquire(res, backend, &lin_handles(&self.cond_embed), &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let x = ActBuf::dense(sc.import_copy(enc.as_buf_ref()));
            let y = linear(&sc, bp, x, lin_bufs(&sc, &w), len, dim, HIDDEN as u32).map_err(err)?;
            copy_out(&sc, y, &embedded, enc_bytes)?;
            sc.submit_void().await.map_err(err)?;
        }
        let kv_bytes = bp.act_bytes(len * KVW);
        let mut kv = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let [lk, lv] = layer.cross_kv().expect("DiT layers cross-attend");
            let kn = layer.cross_k_norm().expect("DiT layers cross-attend");
            let mut h = lin_handles(&lk);
            h.extend(lin_handles(&lv));
            h.push(kn);
            let mut pins = Vec::new();
            let w = acquire(res, backend, &h, &mut pins).await.map_err(err)?;
            let pair = [
                ws.alloc(kv_bytes).map_err(err)?,
                ws.alloc(kv_bytes).map_err(err)?,
            ];
            let sc = ws.batch();
            let x = ActBuf::dense(sc.import_copy(embedded.as_buf_ref()));
            let k = linear(&sc, bp, x, lin_bufs(&sc, &w[..1]), len, KVW, dim).map_err(err)?;
            let kn_out = alloc_act(&sc, bp, len, KVW).map_err(err)?;
            op_rmsnorm(
                &sc,
                bp,
                k,
                sc.import_copy(w[2]),
                kn_out,
                len * KV_HEADS as u32,
                HEAD_DIM as u32,
                super::RMS_EPS,
            )
            .map_err(err)?;
            let v = linear(&sc, bp, x, lin_bufs(&sc, &w[1..2]), len, KVW, dim).map_err(err)?;
            copy_out(&sc, kn_out, &pair[0], kv_bytes)?;
            copy_out(&sc, v, &pair[1], kv_bytes)?;
            sc.submit_void().await.map_err(err)?;
            kv.push(pair);
        }
        Ok(Condition {
            kv,
            len,
            embedded,
            hidden: dim,
        })
    }

    /// `(temb, timestep_proj)` at `t` through `te`: `[HIDDEN]`, `[6, hidden]`.
    async fn time_embed<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        bp: &BlockPipelines,
        te: &TimeEmbed,
        t: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), AceError> {
        let dim = self.d.hidden;
        let f = upload(backend, ws, bp, &timestep_features(t))?;
        let out_bytes = bp.act_bytes(7 * dim);
        let out = ws.alloc(out_bytes).map_err(err)?;
        let mut pins = Vec::new();
        let w = acquire(res, backend, &te.handles(), &mut pins)
            .await
            .map_err(err)?;
        let sc = ws.batch();
        let x = ActBuf::dense(sc.import_copy(f.as_buf_ref()));
        let h =
            linear(&sc, bp, x, lin_bufs(&sc, &w[0..2]), 1, dim, FREQ_DIM as u32).map_err(err)?;
        let hs = silu(&sc, bp, h, dim)?;
        let temb = linear(&sc, bp, hs, lin_bufs(&sc, &w[2..4]), 1, dim, dim).map_err(err)?;
        let ts = silu(&sc, bp, temb, dim)?;
        let proj = linear(&sc, bp, ts, lin_bufs(&sc, &w[4..6]), 1, 6 * dim, dim).map_err(err)?;
        let dst = sc.import_copy(out.as_buf_ref());
        let row = bp.act_bytes(dim);
        sc.copy_buffer_to_buffer(temb.data, 0, dst, 0, row)
            .map_err(err)?;
        sc.copy_buffer_to_buffer(proj.data, 0, dst, row, 6 * row)
            .map_err(err)?;
        sc.submit_void().await.map_err(err)?;
        let bytes = backend
            .read_buffer(out.id(), 0, out_bytes)
            .await
            .map_err(err)?;
        let mut v = act_readback_to_f32(bp.act_dtype, &bytes, 7 * dim as usize);
        let proj = v.split_off(dim as usize);
        Ok((v, proj))
    }

    /// Velocity `[frames, LATENT_DIM]` at flow time `t` (1 noise, 0 data)
    /// for noisy latents `x` (`[frames, LATENT_DIM]`) over `context`
    /// (`[frames, CONTEXT]`). Turbo's `r` equals `t`.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        bp: &BlockPipelines,
        cond: &Condition,
        context: &[f32],
        x: &[f32],
        t: f32,
    ) -> Result<Vec<f32>, AceError> {
        self.forward_taps(backend, res, ws, bp, cond, context, x, t, None)
            .await
    }

    /// [`Self::forward`], recording its intermediates in `taps`.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward_taps<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        bp: &BlockPipelines,
        cond: &Condition,
        context: &[f32],
        x: &[f32],
        t: f32,
        mut taps: Option<&mut DitTaps>,
    ) -> Result<Vec<f32>, AceError> {
        let dim = self.d.hidden;
        let hidden = dim as usize;
        let frames = x.len() / LATENT_DIM;
        assert_eq!(context.len(), frames * CONTEXT, "context rows");
        let (temb_t, proj_t) = self.time_embed(backend, res, ws, bp, &self.time, t).await?;
        if let Some(tp) = taps.as_deref_mut() {
            tp.temb_t = temb_t.clone();
            tp.proj_t = proj_t.clone();
        }
        let (temb_r, proj_r) = self
            .time_embed(backend, res, ws, bp, &self.time_r, 0.0)
            .await?;
        let temb: Vec<f32> = temb_t.iter().zip(&temb_r).map(|(a, b)| a + b).collect();
        let proj: Vec<f32> = proj_t.iter().zip(&proj_r).map(|(a, b)| a + b).collect();

        // Modulation rows of every layer, then the output's.
        let mut mods = Vec::with_capacity((self.layers.len() * 6 + 2) * hidden);
        for table in &self.tables {
            mods.extend(table.iter().zip(&proj).map(|(a, b)| a + b));
        }
        let (shift, scale) = self.out_table.split_at(hidden);
        mods.extend(shift.iter().zip(&temb).map(|(a, b)| a + b));
        mods.extend(scale.iter().zip(&temb).map(|(a, b)| a + b));
        let mods = upload(backend, ws, bp, &mods)?;

        let p = frames.div_ceil(PATCH) as u32;
        let rows = patch_rows(context, x, frames);
        let xin = upload(backend, ws, bp, &rows)?;
        let freqs = upload(backend, ws, bp, &rope_table(p as usize))?;
        let seq_bytes = bp.act_bytes(p * dim);
        let seq = ws.alloc(seq_bytes).map_err(err)?;
        {
            let mut pins = Vec::new();
            let w = acquire(res, backend, &lin_handles(&self.proj_in), &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let xi = ActBuf::dense(sc.import_copy(xin.as_buf_ref()));
            let y = linear(&sc, bp, xi, lin_bufs(&sc, &w), p, dim, PATCH_IN).map_err(err)?;
            copy_out(&sc, y, &seq, seq_bytes)?;
            sc.submit_void().await.map_err(err)?;
        }
        if let Some(tp) = taps.as_deref_mut() {
            tp.proj_in = read(backend, bp, &seq, (p * dim) as usize).await?;
        }
        let layer_mods = bp.act_bytes(6 * dim);
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some((at, rows)) = taps.as_deref().and_then(|t| t.inject.as_ref())
                && *at == i
            {
                let bytes = act_upload_bytes(bp.act_dtype, rows);
                backend.write_buffer(seq.id(), 0, &bytes).map_err(err)?;
            }
            let mut pins = Vec::new();
            let w = acquire(res, backend, &layer.handles(), &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let x0 = ActBuf::dense(sc.import_copy(seq.as_buf_ref()));
            let fr = sc.import_copy(freqs.as_buf_ref());
            let all = sc.import_copy(mods.as_buf_ref());
            let m = Mods::rows(
                &sc,
                bp,
                sc.subview(&all, i as u64 * layer_mods, layer_mods),
                dim,
            );
            let c = Cross {
                k: sc.import_copy(cond.kv[i][0].as_buf_ref()),
                v: sc.import_copy(cond.kv[i][1].as_buf_ref()),
                len: cond.len,
            };
            let y = layer
                .forward(&sc, bp, &w, x0, p, 1, fr, Some(&m), Some(&c))
                .map_err(err)?;
            copy_out(&sc, y, &seq, seq_bytes)?;
            sc.submit_void().await.map_err(err)?;
            if let Some(tp) = taps.as_deref_mut() {
                tp.layers
                    .push(read(backend, bp, &seq, (p * dim) as usize).await?);
            }
        }
        let out_bytes = bp.act_bytes(p * PATCH_OUT);
        let out = ws.alloc(out_bytes).map_err(err)?;
        {
            let mut pins = Vec::new();
            let w = acquire(res, backend, &[self.norm_out, self.proj_out], &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let x0 = ActBuf::dense(sc.import_copy(seq.as_buf_ref()));
            let h = rmsnorm(&sc, bp, x0, sc.import_copy(w[0]), p, dim).map_err(err)?;
            let all = sc.import_copy(mods.as_buf_ref());
            let row = bp.act_bytes(dim);
            let at = self.layers.len() as u64 * layer_mods;
            let (shift, scale) = (sc.subview(&all, at, row), sc.subview(&all, at + row, row));
            let hm = alloc_act(&sc, bp, p, dim).map_err(err)?;
            op_modulate(&sc, bp, h, scale, shift, hm, p, dim).map_err(err)?;
            let lin = LinBufs {
                w: sc.import_copy(w[1]),
                b: None,
            };
            let y = linear(&sc, bp, hm, lin, p, PATCH_OUT, dim).map_err(err)?;
            copy_out(&sc, y, &out, out_bytes)?;
            sc.submit_void().await.map_err(err)?;
        }
        let bytes = backend
            .read_buffer(out.id(), 0, out_bytes)
            .await
            .map_err(err)?;
        let y = act_readback_to_f32(bp.act_dtype, &bytes, (p * PATCH_OUT) as usize);
        Ok(unpatch(&y, &self.proj_out_bias, frames))
    }
}

/// The patchified input: `P = ceil(frames / 2)` rows of
/// `[in[2p][c], in[2p+1][c]]` per channel `c`, `in[f] = [context | x]`
/// (zero past the last frame): the conv weight's own `[out, c * 2 + tap]`
/// order.
pub fn patch_rows(context: &[f32], x: &[f32], frames: usize) -> Zeroizing<Vec<f32>> {
    let p = frames.div_ceil(PATCH);
    let mut rows = Zeroizing::new(vec![0f32; p * DIT_IN * PATCH]);
    for f in 0..frames {
        let (pi, tap) = (f / PATCH, f % PATCH);
        let base = pi * DIT_IN * PATCH;
        for c in 0..DIT_IN {
            let v = if c < CONTEXT {
                context[f * CONTEXT + c]
            } else {
                x[f * LATENT_DIM + c - CONTEXT]
            };
            rows[base + c * PATCH + tap] = v;
        }
    }
    rows
}

/// `ConvTranspose1d` output from the patch rows `y` (`[P, (channel, tap)]`)
/// plus its bias: `[frames, LATENT_DIM]`.
pub fn unpatch(y: &[f32], bias: &[f32], frames: usize) -> Vec<f32> {
    let mut out = vec![0f32; frames * LATENT_DIM];
    for f in 0..frames {
        let (pi, tap) = (f / PATCH, f % PATCH);
        for o in 0..LATENT_DIM {
            out[f * LATENT_DIM + o] = y[pi * LATENT_DIM * PATCH + o * PATCH + tap] + bias[o];
        }
    }
    out
}

fn silu<'w>(
    sc: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: ActBuf<'w>,
    n: u32,
) -> Result<ActBuf<'w>, AceError> {
    let out = alloc_act(sc, bp, 1, n).map_err(err)?;
    sc.dispatch_op::<SiluF32>(&bp.silu, &[x.data], out.data)
        .map_err(err)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_round_trip_the_frame_order() {
        let frames = 5;
        let ctx: Vec<f32> = (0..frames * CONTEXT).map(|i| i as f32).collect();
        let x: Vec<f32> = (0..frames * LATENT_DIM).map(|i| -(i as f32)).collect();
        let rows = patch_rows(&ctx, &x, frames);
        // Frame 3 (patch 1, tap 1), context channel 7 and latent channel 2.
        let base = DIT_IN * PATCH;
        assert_eq!(rows[base + 7 * PATCH + 1], ctx[3 * CONTEXT + 7]);
        assert_eq!(
            rows[base + (CONTEXT + 2) * PATCH + 1],
            x[3 * LATENT_DIM + 2]
        );
        // The padded tap past the last frame is zero.
        assert_eq!(rows[2 * base + PATCH + 1], 0.0);
        let p = frames.div_ceil(PATCH);
        let y: Vec<f32> = (0..p * LATENT_DIM * PATCH).map(|i| i as f32).collect();
        let bias = vec![0.5; LATENT_DIM];
        let v = unpatch(&y, &bias, frames);
        assert_eq!(
            v[3 * LATENT_DIM + 4],
            y[LATENT_DIM * PATCH + 4 * PATCH + 1] + 0.5
        );
        assert_eq!(v.len(), frames * LATENT_DIM);
    }

    #[test]
    fn timestep_features_are_cos_then_sin() {
        let f = timestep_features(0.5);
        assert_eq!(f.len(), FREQ_DIM);
        assert!((f[0] - 500f32.cos()).abs() < 1e-4);
        assert!((f[FREQ_DIM / 2] - 500f32.sin()).abs() < 1e-4);
    }
}
