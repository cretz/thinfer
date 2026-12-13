//! The caption encoder, Qwen3-Embedding-0.6B (`Qwen3Model`): the caption
//! prompt's `last_hidden_state` (every row, after the final norm; causal
//! attention, no padding at batch 1). The lyrics read only its token
//! embeddings.

use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::residency::WeightResidency;
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::Workspace;
use zeroize::Zeroizing;

use super::TEXT_HIDDEN;
use super::source::{TEXT_EMBED, TEXT_STACK};
use crate::llm::decoder::LlmError;
use crate::llm::dense::{DenseStack, Io, Names, Rows, StackDims, rope_rows, table_row};
use crate::llm::kernels::{LlmPipelines, Mask, act_bytes};

/// `Qwen3-Embedding-0.6B/config.json`.
pub const ENCODER: StackDims = StackDims {
    hidden: TEXT_HIDDEN as u32,
    layers: 28,
    heads: 16,
    kv_heads: 8,
    head_dim: 128,
    ffn: 3072,
    eps: 1e-6,
    rope_theta: 1_000_000.0,
    qk_norm: true,
};

pub struct TextEncoder {
    stack: DenseStack,
}

impl TextEncoder {
    pub async fn load<S: WeightSource>(
        backend: &Arc<WgpuBackend>,
        residency: &WeightResidency<S>,
    ) -> Result<Self, LlmError> {
        Ok(Self {
            stack: DenseStack::load(backend, residency, Names::Hf(TEXT_STACK), ENCODER).await?,
        })
    }

    /// `[ids, TEXT_HIDDEN]` token embeddings (the lyrics' conditioning).
    pub async fn embed<S: WeightSource>(
        &self,
        residency: &WeightResidency<S>,
        ids: &[u32],
    ) -> Result<Zeroizing<Vec<f32>>, LlmError> {
        let h = TEXT_HIDDEN;
        let mut x = Zeroizing::new(vec![0f32; ids.len() * h]);
        for (i, &id) in ids.iter().enumerate() {
            table_row(
                residency.source(),
                TEXT_EMBED,
                id,
                &mut x[i * h..(i + 1) * h],
            )
            .await?;
        }
        Ok(x)
    }

    /// `[ids, TEXT_HIDDEN]` final-normed hidden states of `ids` (the caption).
    pub async fn encode<S: WeightSource>(
        &self,
        backend: &Arc<WgpuBackend>,
        residency: &WeightResidency<S>,
        p: &LlmPipelines,
        ws: &Workspace<WgpuBackend>,
        ids: &[u32],
    ) -> Result<Zeroizing<Vec<f32>>, LlmError> {
        let h = ENCODER.hidden as usize;
        let x = self.embed(residency, ids).await?;
        let t = ids.len() as u32;
        let views = self.stack.views(residency, backend).await?;
        let kv = self.stack.kv(ws, t)?;
        let xb = ws.alloc(act_bytes(t, ENCODER.hidden))?;
        let rb = ws.alloc(act_bytes(t, ENCODER.head_dim))?;
        let ob = ws.alloc(act_bytes(t, ENCODER.hidden))?;
        let io = Io { backend };
        let s = ws.batch();
        s.accel_begin()?;
        io.put(&s, &xb, bytemuck::cast_slice(&x[..]))?;
        io.put(&s, &rb, bytemuck::cast_slice(&rope_rows(&ENCODER, 0, t)))?;
        let (xi, ri, oi) = (
            s.import_copy(xb.as_buf_ref()),
            s.import_copy(rb.as_buf_ref()),
            s.import_copy(ob.as_buf_ref()),
        );
        self.stack.encode(
            &s,
            p,
            &views,
            &kv,
            Some(ri),
            xi,
            t,
            0,
            oi,
            Rows::All,
            Mask::Causal,
        )?;
        Ok(Zeroizing::new(io.submit_read(s, &ob, ids.len() * h).await?))
    }
}
