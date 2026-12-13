//! The condition encoder (`AceStepConditionEncoder`): the caption's hidden
//! states projected to the model width, the lyric encoder over the lyrics'
//! token embeddings, the timbre encoder over a reference's latents (its first
//! row), packed `[lyrics; timbre; caption]` into one sequence the DiT
//! cross-attends to.

use thinfer_core::backend::{Backend, WgpuBackend};
use thinfer_core::residency::{WeightHandle, WeightResidency};
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::Workspace;
use zeroize::Zeroizing;

use super::layer::{Kind, Layer, Lin, LinBufs, acquire, linear, norm, rmsnorm, rope_table};
use super::{AceError, Dims, HIDDEN, LATENT_DIM, LYRIC_LAYERS, TEXT_HIDDEN, TIMBRE_LAYERS, err};
use crate::common::block::{ActBuf, BlockPipelines};
use crate::common::seq::{act_readback_to_f32, act_upload_bytes};

const DIM: u32 = HIDDEN as u32;

/// An encoder stack: an input linear, bidirectional layers, a final norm.
pub struct Stack {
    embed: Lin,
    k_in: u32,
    layers: Vec<Layer>,
    norm: WeightHandle,
}

impl Stack {
    /// The stack at `prefix` (`{prefix}.embed_tokens`, `.layers.N`, `.norm`)
    /// reading `k_in`-wide rows.
    pub fn new<S: WeightSource>(
        res: &WeightResidency<S>,
        prefix: &str,
        k_in: usize,
        layers: usize,
    ) -> Result<Self, AceError> {
        Ok(Self {
            embed: Lin::new(res, &format!("{prefix}.embed_tokens"), true).map_err(err)?,
            k_in: k_in as u32,
            layers: (0..layers)
                .map(|i| Layer::new(res, prefix, i, Kind::Encoder, Dims::ENCODER))
                .collect::<Result<_, _>>()
                .map_err(err)?,
            norm: norm(res, &format!("{prefix}.norm")).map_err(err)?,
        })
    }

    /// `[rows, HIDDEN]` final-normed states of `x` (`[rows, k_in]`).
    pub async fn run<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        bp: &BlockPipelines,
        x: &[f32],
    ) -> Result<Zeroizing<Vec<f32>>, AceError> {
        let rows = (x.len() / self.k_in as usize) as u32;
        let act = bp.act_dtype;
        let upload = |v: &[f32]| -> Result<_, AceError> {
            let bytes = Zeroizing::new(act_upload_bytes(act, v));
            let buf = ws.alloc(bytes.len() as u64).map_err(err)?;
            backend.write_buffer(buf.id(), 0, &bytes).map_err(err)?;
            Ok(buf)
        };
        let xin = upload(x)?;
        let freqs = upload(&rope_table(rows as usize))?;
        let seq_bytes = bp.act_bytes(rows * DIM);
        let seq = ws.alloc(seq_bytes).map_err(err)?;
        {
            let mut pins = Vec::new();
            let mut h = vec![self.embed.w];
            h.extend(self.embed.b);
            let w = acquire(res, backend, &h, &mut pins).await.map_err(err)?;
            let sc = ws.batch();
            let lin = LinBufs {
                w: sc.import_copy(w[0]),
                b: w.get(1).map(|&b| sc.import_copy(b)),
            };
            let xi = ActBuf::dense(sc.import_copy(xin.as_buf_ref()));
            let y = linear(&sc, bp, xi, lin, rows, DIM, self.k_in).map_err(err)?;
            let dst = sc.import_copy(seq.as_buf_ref());
            sc.copy_buffer_to_buffer(y.data, 0, dst, 0, seq_bytes)
                .map_err(err)?;
            sc.submit_void().await.map_err(err)?;
        }
        for layer in &self.layers {
            let mut pins = Vec::new();
            let w = acquire(res, backend, &layer.handles(), &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let x0 = ActBuf::dense(sc.import_copy(seq.as_buf_ref()));
            let fr = sc.import_copy(freqs.as_buf_ref());
            let y = layer
                .forward(&sc, bp, &w, x0, rows, 1, fr, None, None)
                .map_err(err)?;
            let dst = sc.import_copy(seq.as_buf_ref());
            sc.copy_buffer_to_buffer(y.data, 0, dst, 0, seq_bytes)
                .map_err(err)?;
            sc.submit_void().await.map_err(err)?;
        }
        let out = ws.alloc(seq_bytes).map_err(err)?;
        {
            let mut pins = Vec::new();
            let w = acquire(res, backend, &[self.norm], &mut pins)
                .await
                .map_err(err)?;
            let sc = ws.batch();
            let x0 = ActBuf::dense(sc.import_copy(seq.as_buf_ref()));
            let y = rmsnorm(&sc, bp, x0, sc.import_copy(w[0]), rows, DIM).map_err(err)?;
            let dst = sc.import_copy(out.as_buf_ref());
            sc.copy_buffer_to_buffer(y.data, 0, dst, 0, seq_bytes)
                .map_err(err)?;
            sc.submit_void().await.map_err(err)?;
        }
        let bytes = Zeroizing::new(
            backend
                .read_buffer(out.id(), 0, seq_bytes)
                .await
                .map_err(err)?,
        );
        Ok(Zeroizing::new(act_readback_to_f32(
            act,
            &bytes,
            (rows * DIM) as usize,
        )))
    }
}

pub struct ConditionEncoder {
    text_projector: Lin,
    lyric: Stack,
    timbre: Stack,
}

impl ConditionEncoder {
    pub fn new<S: WeightSource>(res: &WeightResidency<S>) -> Result<Self, AceError> {
        Ok(Self {
            text_projector: Lin::new(res, "dit.encoder.text_projector", false).map_err(err)?,
            lyric: Stack::new(res, "dit.encoder.lyric_encoder", TEXT_HIDDEN, LYRIC_LAYERS)?,
            timbre: Stack::new(res, "dit.encoder.timbre_encoder", LATENT_DIM, TIMBRE_LAYERS)?,
        })
    }

    /// The packed condition `[lyrics + 1 + caption, HIDDEN]`: `caption` the
    /// caption's hidden states (`[t, TEXT_HIDDEN]`), `lyrics` the lyrics'
    /// token embeddings (`[n, TEXT_HIDDEN]`), `timbre` a reference's latents
    /// (`[frames, LATENT_DIM]`).
    #[allow(clippy::too_many_arguments)]
    pub async fn encode<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        bp: &BlockPipelines,
        caption: &[f32],
        lyrics: &[f32],
        timbre: &[f32],
    ) -> Result<Zeroizing<Vec<f32>>, AceError> {
        let lyric = self.lyric.run(backend, res, ws, bp, lyrics).await?;
        let timbre = self.timbre.run(backend, res, ws, bp, timbre).await?;
        let text = self.project(backend, res, ws, bp, caption).await?;
        let h = HIDDEN;
        let mut packed = Zeroizing::new(Vec::with_capacity(lyric.len() + h + text.len()));
        packed.extend_from_slice(&lyric);
        packed.extend_from_slice(&timbre[..h]);
        packed.extend_from_slice(&text);
        Ok(packed)
    }

    /// `text_projector(caption)`: `[t, HIDDEN]`.
    async fn project<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        bp: &BlockPipelines,
        caption: &[f32],
    ) -> Result<Zeroizing<Vec<f32>>, AceError> {
        let rows = (caption.len() / TEXT_HIDDEN) as u32;
        let act = bp.act_dtype;
        let bytes = Zeroizing::new(act_upload_bytes(act, caption));
        let xin = ws.alloc(bytes.len() as u64).map_err(err)?;
        backend.write_buffer(xin.id(), 0, &bytes).map_err(err)?;
        let out_bytes = bp.act_bytes(rows * DIM);
        let out = ws.alloc(out_bytes).map_err(err)?;
        let mut pins = Vec::new();
        let w = acquire(res, backend, &[self.text_projector.w], &mut pins)
            .await
            .map_err(err)?;
        let sc = ws.batch();
        let xi = ActBuf::dense(sc.import_copy(xin.as_buf_ref()));
        let lin = LinBufs {
            w: sc.import_copy(w[0]),
            b: None,
        };
        let y = linear(&sc, bp, xi, lin, rows, DIM, TEXT_HIDDEN as u32).map_err(err)?;
        let dst = sc.import_copy(out.as_buf_ref());
        sc.copy_buffer_to_buffer(y.data, 0, dst, 0, out_bytes)
            .map_err(err)?;
        sc.submit_void().await.map_err(err)?;
        let bytes = Zeroizing::new(
            backend
                .read_buffer(out.id(), 0, out_bytes)
                .await
                .map_err(err)?,
        );
        Ok(Zeroizing::new(act_readback_to_f32(
            act,
            &bytes,
            (rows * DIM) as usize,
        )))
    }
}
