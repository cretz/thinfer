//! A dense Llama-family decoder stack (Qwen3, Llama-3) on the LLM kernels:
//! matrices read in place (bf16 or GGUF quant), f32 activations, f16 KV
//! caches. Shared by the Qwen3-TTS talker / code predictor (one row per step),
//! the MOSS-SoundEffect text encoder and the Kimodo LLM2Vec encoder (one
//! prefill, every row's final-normed hidden state; LLM2Vec bidirectional).
//!
//! A stack may carry runtime low-rank adapters: when the source serves
//! [`adapter_ids`] for every matrix, each projection becomes
//! `y = W x + B (A x)` (A `[r, K]`, B `[N, r]`, strength folded into B).

use std::ops::Range;
use std::sync::Arc;

use thinfer_core::Backend;
use thinfer_core::backend::WgpuBackend;
use thinfer_core::residency::{GpuView, WeightResidency};
use thinfer_core::tensor::StorageEncoding;
use thinfer_core::weight::{WeightId, WeightReader, WeightSource, decode_into};
use thinfer_core::workspace::WsBuf;

use crate::llm::decoder::{Buf, LlmError, OwnedBuf, Registry, Scope, W, acquire, mat};
use crate::llm::kernels::{Act, LlmPipelines, Mask, act_bytes};

/// Shape of one decoder stack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StackDims {
    pub hidden: u32,
    pub layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub ffn: u32,
    pub eps: f32,
    pub rope_theta: f32,
    /// Per-head RMSNorm of q and k before rope (Qwen3 yes, Llama-3 no).
    pub qk_norm: bool,
}

/// Tensor naming of a checkpoint.
#[derive(Clone, Copy, Debug)]
pub enum Names<'a> {
    /// HF safetensors: `{prefix}.layers.N.self_attn.q_proj.weight`,
    /// `{prefix}.norm.weight`.
    Hf(&'a str),
    /// llama.cpp GGUF: `blk.N.attn_q.weight`, `output_norm.weight`.
    Gguf,
}

/// A per-layer tensor, named per [`Names`].
#[derive(Clone, Copy, Debug)]
enum Site {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
    InNorm,
    PostNorm,
    QNorm,
    KNorm,
}

impl Names<'_> {
    fn layer(&self, i: u32, site: Site) -> String {
        let (hf, gguf) = match site {
            Site::Q => ("self_attn.q_proj", "attn_q"),
            Site::K => ("self_attn.k_proj", "attn_k"),
            Site::V => ("self_attn.v_proj", "attn_v"),
            Site::O => ("self_attn.o_proj", "attn_output"),
            Site::Gate => ("mlp.gate_proj", "ffn_gate"),
            Site::Up => ("mlp.up_proj", "ffn_up"),
            Site::Down => ("mlp.down_proj", "ffn_down"),
            Site::InNorm => ("input_layernorm", "attn_norm"),
            Site::PostNorm => ("post_attention_layernorm", "ffn_norm"),
            Site::QNorm => ("self_attn.q_norm", "attn_q_norm"),
            Site::KNorm => ("self_attn.k_norm", "attn_k_norm"),
        };
        match self {
            Self::Hf(prefix) => format!("{prefix}.layers.{i}.{hf}.weight"),
            Self::Gguf => format!("blk.{i}.{gguf}.weight"),
        }
    }

    fn final_norm(&self) -> String {
        match self {
            Self::Hf(prefix) => format!("{prefix}.norm.weight"),
            Self::Gguf => "output_norm.weight".into(),
        }
    }
}

impl StackDims {
    pub const fn kv_width(&self) -> u32 {
        self.kv_heads * self.head_dim
    }
}

/// The ids of a matrix's runtime adapter `(A, B)`: `{name}.lora_a.weight`
/// and `{name}.lora_b.weight` for `{name}.weight`.
pub fn adapter_ids(weight: &str) -> [String; 2] {
    let stem = weight.strip_suffix(".weight").unwrap_or(weight);
    [
        format!("{stem}.lora_a.weight"),
        format!("{stem}.lora_b.weight"),
    ]
}

/// A matrix's runtime adapter: `A` `[rank, K]`, `B` `[N, rank]`.
#[derive(Clone, Copy, Debug)]
struct Adapter {
    a: W,
    b: W,
    rank: u32,
}

/// One decoder layer's weights (matrices in place, norms widened to f32
/// buffers the stack owns).
struct Layer {
    q: W,
    k: W,
    v: W,
    o: W,
    gate: W,
    up: W,
    down: W,
    in_norm: OwnedBuf,
    post_norm: OwnedBuf,
    /// `(q_norm, k_norm)` when [`StackDims::qk_norm`].
    qk_norm: Option<(OwnedBuf, OwnedBuf)>,
    /// The adapters of `[q, k, v, o, gate, up, down]`, when the stack has
    /// them.
    adapters: Option<[Adapter; MATRICES]>,
}

impl Layer {
    fn matrices(&self) -> [W; MATRICES] {
        [
            self.q, self.k, self.v, self.o, self.gate, self.up, self.down,
        ]
    }
}

/// Base matrices per layer, in [`DenseStack::weights`] order.
const MATRICES: usize = 7;

/// Which rows of the final norm a forward writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// The last row only (`[1, hidden]`): next-token steps.
    Last,
    /// Every row (`[t, hidden]`): an encoder's hidden states.
    All,
}

/// A decoder stack: layers + final norm.
pub struct DenseStack {
    pub dims: StackDims,
    layers: Vec<Layer>,
    norm: OwnedBuf,
    /// Views per layer: the matrices, then each one's `(A, B)` when adapted.
    per_layer: usize,
}

/// The stored bytes of `h` (its source tensor, whole).
pub async fn host_bytes<S: WeightSource>(
    residency: &WeightResidency<S>,
    h: thinfer_core::residency::WeightHandle,
) -> Result<Vec<u8>, LlmError> {
    let mut r = residency
        .source()
        .open(&residency.weight_id(h))
        .await
        .map_err(werr)?;
    let mut b = vec![0u8; r.len() as usize];
    r.read_at(0, &mut b).await.map_err(werr)?;
    Ok(b)
}

/// An f32 device buffer's values.
async fn read_buf_f32(backend: &WgpuBackend, b: &OwnedBuf) -> Result<Vec<f32>, LlmError> {
    let bytes = backend.read_buffer(b.id, 0, b.len).await?;
    Ok(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
}

fn werr(e: impl core::fmt::Debug) -> LlmError {
    LlmError::Weights(format!("{e:?}"))
}

/// Bytes `[off, off + n)` of tensor `name`, decoded to f32 (any encoding; a
/// quant range must start and end on block boundaries).
async fn read_f32<S: WeightSource>(
    src: &S,
    name: &str,
    off: u64,
    n: usize,
    out: &mut [f32],
) -> Result<(), LlmError> {
    let id = WeightId(name.to_string());
    let enc = src
        .catalog()
        .get(&id)
        .and_then(|e| e.encoding)
        .ok_or_else(|| LlmError::Weights(format!("missing tensor {name}")))?;
    let mut r = src.open(&id).await.map_err(werr)?;
    let mut b = vec![0u8; n];
    r.read_at(off, &mut b).await.map_err(werr)?;
    match enc {
        // GGUF tables/norms may be block-quantized: rows are whole blocks.
        StorageEncoding::Quant(kind) => thinfer_core::quant::dequantize_row(kind, &b, out),
        _ => {
            decode_into(enc, &b, bytemuck::cast_slice_mut(out)).map_err(werr)?;
        }
    }
    Ok(())
}

/// A whole tensor (norms, biases) as f32, any encoding.
pub async fn tensor_f32<S: WeightSource>(src: &S, name: &str) -> Result<Vec<f32>, LlmError> {
    let e = src
        .catalog()
        .get(&WeightId(name.to_string()))
        .cloned()
        .ok_or_else(|| LlmError::Weights(format!("missing tensor {name}")))?;
    let mut out = vec![0f32; e.shape.0.iter().product::<usize>()];
    read_f32(src, name, 0, e.size as usize, &mut out).await?;
    Ok(out)
}

/// Row `idx` of a `[n, out.len()]` table (token embeddings) as f32, any
/// encoding (a row of a quant table is whole blocks).
pub async fn table_row<S: WeightSource>(
    src: &S,
    name: &str,
    idx: u32,
    out: &mut [f32],
) -> Result<(), LlmError> {
    let e = src
        .catalog()
        .get(&WeightId(name.to_string()))
        .cloned()
        .ok_or_else(|| LlmError::Weights(format!("missing tensor {name}")))?;
    let row = e.size / e.shape.0[0] as u64;
    read_f32(src, name, idx as u64 * row, row as usize, out).await
}

/// NeoX rope `[rows, half, (cos, sin)]` for positions `pos0..`.
pub fn rope_rows(d: &StackDims, pos0: u32, rows: u32) -> Vec<f32> {
    let half = d.head_dim / 2;
    let mut v = Vec::with_capacity((rows * half * 2) as usize);
    for r in 0..rows {
        let p = (pos0 + r) as f64;
        for i in 0..half {
            let inv = 1.0f64 / (d.rope_theta as f64).powf((2 * i) as f64 / d.head_dim as f64);
            let a = p * inv;
            v.push(a.cos() as f32);
            v.push(a.sin() as f32);
        }
    }
    v
}

/// One layer's K and V caches (`[ctx, kv_width]` f16 each).
/// [`rope_rows`] for `seqs` sequences of `rows` rows each, all at `pos0`
/// (the layout [`DenseStack::encode_seqs`] reads).
pub fn rope_rows_seqs(d: &StackDims, pos0: u32, rows: u32, seqs: u32) -> Vec<f32> {
    rope_rows(d, pos0, rows).repeat(seqs as usize)
}

pub type KvPair = [WsBuf<WgpuBackend>; 2];

impl DenseStack {
    /// Register every layer's matrices (in place, bf16 or quant) and read the
    /// norms. Adapters are used when the source has them for every matrix
    /// (some but not all is an error).
    pub async fn load<S: WeightSource>(
        backend: &Arc<WgpuBackend>,
        residency: &WeightResidency<S>,
        names: Names<'_>,
        dims: StackDims,
    ) -> Result<Self, LlmError> {
        let reg = Registry { residency };
        let src = residency.source();
        let norm = async |name: String| -> Result<OwnedBuf, LlmError> {
            OwnedBuf::f32s(backend, &tensor_f32(src, &name).await?)
        };
        let has = |id: &str| src.catalog().get(&WeightId(id.to_string())).is_some();
        let mut adapted = None;
        let mut layers = Vec::with_capacity(dims.layers as usize);
        for i in 0..dims.layers {
            let d = |site| reg.dense(&names.layer(i, site));
            let mut adapters = Vec::with_capacity(MATRICES);
            for site in [
                Site::Q,
                Site::K,
                Site::V,
                Site::O,
                Site::Gate,
                Site::Up,
                Site::Down,
            ] {
                let name = names.layer(i, site);
                let [a, b] = adapter_ids(&name);
                let here = has(&a) && has(&b);
                if *adapted.get_or_insert(here) != here {
                    return Err(LlmError::Weights(format!(
                        "{name}: adapters on some matrices only"
                    )));
                }
                if here {
                    let rank = src.catalog().entries[&WeightId(a.clone())].shape.0[0] as u32;
                    adapters.push(Adapter {
                        a: reg.dense(&a)?,
                        b: reg.dense(&b)?,
                        rank,
                    });
                }
            }
            let qk_norm = if dims.qk_norm {
                Some((
                    norm(names.layer(i, Site::QNorm)).await?,
                    norm(names.layer(i, Site::KNorm)).await?,
                ))
            } else {
                None
            };
            layers.push(Layer {
                q: d(Site::Q)?,
                k: d(Site::K)?,
                v: d(Site::V)?,
                o: d(Site::O)?,
                gate: d(Site::Gate)?,
                up: d(Site::Up)?,
                down: d(Site::Down)?,
                in_norm: norm(names.layer(i, Site::InNorm)).await?,
                post_norm: norm(names.layer(i, Site::PostNorm)).await?,
                qk_norm,
                adapters: adapters.try_into().ok(),
            });
        }
        Ok(Self {
            dims,
            layers,
            norm: norm(names.final_norm()).await?,
            per_layer: if adapted == Some(true) {
                3 * MATRICES
            } else {
                MATRICES
            },
        })
    }

    /// Every matrix, in the order [`Self::encode`] reads `views`.
    pub fn weights(&self) -> Vec<W> {
        self.weights_of(0..self.layers.len())
    }

    /// The matrices of `layers`, in the order [`Self::encode_layers`] reads
    /// `views`.
    pub fn weights_of(&self, layers: Range<usize>) -> Vec<W> {
        let mut v = Vec::with_capacity(layers.len() * self.per_layer);
        for l in &self.layers[layers] {
            v.extend(l.matrices());
            for a in l.adapters.iter().flatten() {
                v.extend([a.a, a.b]);
            }
        }
        v
    }

    /// Acquire every layer's matrices (resident for the views' lifetime).
    pub async fn views<'r, S: WeightSource>(
        &self,
        residency: &'r WeightResidency<S>,
        backend: &Arc<WgpuBackend>,
    ) -> Result<Vec<GpuView<'r>>, LlmError> {
        self.views_of(residency, backend, 0..self.layers.len())
            .await
    }

    /// Acquire the matrices of `layers` only: a stack larger than the VRAM
    /// budget streams through in chunks, each chunk's pins dropped before the
    /// next is acquired.
    pub async fn views_of<'r, S: WeightSource>(
        &self,
        residency: &'r WeightResidency<S>,
        backend: &Arc<WgpuBackend>,
        layers: Range<usize>,
    ) -> Result<Vec<GpuView<'r>>, LlmError> {
        let mut v = Vec::with_capacity(layers.len() * self.per_layer);
        for w in self.weights_of(layers) {
            v.push(acquire(residency, backend, w).await?);
        }
        Ok(v)
    }

    /// Allocate one KV pair per layer for `ctx` positions.
    pub fn kv(
        &self,
        ws: &thinfer_core::workspace::Workspace<WgpuBackend>,
        ctx: u32,
    ) -> Result<Vec<KvPair>, LlmError> {
        let b = ctx as u64 * self.dims.kv_width() as u64 * 2;
        (0..self.dims.layers)
            .map(|_| Ok([ws.alloc(b)?, ws.alloc(b)?]))
            .collect()
    }

    /// One forward of `t` rows at `pos` from `x` (`[t, hidden]`): the KV of
    /// the rows lands in `kv` at `pos..`, and the final-normed `rows` go to
    /// `out`. `mask` [`Mask::Full`] makes the forward a bidirectional encoder.
    #[allow(clippy::too_many_arguments)]
    pub fn encode<'s>(
        &self,
        s: &Scope<'s>,
        p: &LlmPipelines,
        v: &[GpuView<'_>],
        kv: &[KvPair],
        rope: Option<Buf<'s>>,
        x: Buf<'s>,
        t: u32,
        pos: u32,
        out: Buf<'s>,
        rows: Rows,
        mask: Mask,
    ) -> Result<(), LlmError> {
        self.encode_seqs(s, p, v, &[kv], rope, x, t, &[pos], out, rows, mask)
    }

    /// [`Self::encode`] over `kv.len()` sequences at once: `x` holds `t` rows
    /// of each sequence in turn (`[seqs * t, hidden]`), sequence `q` at
    /// `pos[q]` (prompts of different lengths decode together), each with its
    /// own KV cache. The matrices read once for every row (a
    /// classifier-free-guidance pair costs one weight pass); attention stays
    /// within a sequence. `rope` covers every row (see [`rope_rows_seqs`]);
    /// `None` leaves q and k unrotated (a stack with learned positions).
    /// [`Rows::Last`] writes each sequence's last row (`[seqs, hidden]`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_seqs<'s>(
        &self,
        s: &Scope<'s>,
        p: &LlmPipelines,
        v: &[GpuView<'_>],
        kv: &[&[KvPair]],
        rope: Option<Buf<'s>>,
        x: Buf<'s>,
        t: u32,
        pos: &[u32],
        out: Buf<'s>,
        rows: Rows,
        mask: Mask,
    ) -> Result<(), LlmError> {
        let all = 0..self.layers.len();
        let x = self.encode_layers_seqs(s, p, v, kv, rope, x, t, pos, all, mask)?;
        self.final_norm_seqs(s, p, x, t, kv.len() as u32, out, rows)?;
        s.recycle(x);
        Ok(())
    }

    /// The final norm of `seqs` sequences of `t` rows each in `x`: every row,
    /// or each sequence's last row (`[seqs, hidden]`).
    #[allow(clippy::too_many_arguments)]
    pub fn final_norm_seqs<'s>(
        &self,
        s: &Scope<'s>,
        p: &LlmPipelines,
        x: Buf<'s>,
        t: u32,
        seqs: u32,
        out: Buf<'s>,
        rows: Rows,
    ) -> Result<(), LlmError> {
        let hd = self.dims.hidden;
        match rows {
            Rows::All => self.final_norm(s, p, x, seqs * t, out, Rows::All),
            Rows::Last => {
                for q in 0..seqs {
                    let at = Act::dense(out, hd).at(q * hd);
                    self.norm_rows(s, p, Act::dense(x, hd).at(((q + 1) * t - 1) * hd), at, 1)?;
                }
                Ok(())
            }
        }
    }

    /// Layers in the stack.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Layer `li` on the host for [`super::cpu::CpuStack`]: its matrices'
    /// stored bytes read from the source, its norms read back. `None` when
    /// the layer carries adapters (the CPU path runs base matrices only).
    pub async fn host_layer<S: WeightSource>(
        &self,
        residency: &WeightResidency<S>,
        backend: &WgpuBackend,
        li: usize,
    ) -> Result<Option<super::cpu::CpuLayer>, LlmError> {
        let l = &self.layers[li];
        if l.adapters.is_some() {
            return Ok(None);
        }
        let d = self.dims;
        let (hd, qw, kvw, ff) = (
            d.hidden as usize,
            (d.heads * d.head_dim) as usize,
            d.kv_width() as usize,
            d.ffn as usize,
        );
        let shapes = [
            (qw, hd),
            (kvw, hd),
            (kvw, hd),
            (hd, qw),
            (ff, hd),
            (ff, hd),
            (hd, ff),
        ];
        let mut mats = Vec::with_capacity(MATRICES);
        for (w, (n, k)) in l.matrices().into_iter().zip(shapes) {
            mats.push(super::cpu::CpuMat {
                fmt: w.fmt,
                bytes: host_bytes(residency, w.h).await?,
                n,
                k,
            });
        }
        let qk_norm = match &l.qk_norm {
            Some((q, k)) => Some((
                read_buf_f32(backend, q).await?,
                read_buf_f32(backend, k).await?,
            )),
            None => None,
        };
        Ok(Some(super::cpu::CpuLayer {
            mats: mats.try_into().map_err(|_| werr("matrices"))?,
            in_norm: read_buf_f32(backend, &l.in_norm).await?,
            post_norm: read_buf_f32(backend, &l.post_norm).await?,
            qk_norm,
        }))
    }

    /// The final norm's gains on the host.
    pub async fn host_final_norm(&self, backend: &WgpuBackend) -> Result<Vec<f32>, LlmError> {
        read_buf_f32(backend, &self.norm).await
    }

    /// Weight views per layer (the stride of [`Self::views_of`]'s list).
    pub fn per_layer(&self) -> usize {
        self.per_layer
    }

    /// Layers `layers` of a forward of `t` rows at `pos` from `x`, `v` the
    /// views of exactly those layers ([`Self::views_of`]). Returns the new
    /// hidden state (a scope buffer; `x` itself is left to the caller).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layers<'s>(
        &self,
        s: &Scope<'s>,
        p: &LlmPipelines,
        v: &[GpuView<'_>],
        kv: &[KvPair],
        rope: Option<Buf<'s>>,
        x: Buf<'s>,
        t: u32,
        pos: u32,
        layers: Range<usize>,
        mask: Mask,
    ) -> Result<Buf<'s>, LlmError> {
        self.encode_layers_seqs(s, p, v, &[kv], rope, x, t, &[pos], layers, mask)
    }

    /// [`Self::encode_layers`] over `kv.len()` sequences (see
    /// [`Self::encode_seqs`]).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_layers_seqs<'s>(
        &self,
        s: &Scope<'s>,
        p: &LlmPipelines,
        v: &[GpuView<'_>],
        kv: &[&[KvPair]],
        rope: Option<Buf<'s>>,
        mut x: Buf<'s>,
        t_seq: u32,
        pos: &[u32],
        layers: Range<usize>,
        mask: Mask,
    ) -> Result<Buf<'s>, LlmError> {
        assert_eq!(pos.len(), kv.len(), "one position per sequence");
        let d = self.dims;
        let (hd, nh, nkv, dh, ff) = (d.hidden, d.heads, d.kv_heads, d.head_dim, d.ffn);
        let (qw, kvw) = (nh * dh, d.kv_width());
        let seqs = kv.len() as u32;
        // Every row of every sequence through the matrices and norms.
        let t = seqs * t_seq;
        let imp = |b: &OwnedBuf| s.import_copy(b.buf_ref());
        let first = layers.start;
        for (li, l) in self.layers[layers]
            .iter()
            .enumerate()
            .map(|(i, l)| (first + i, l))
        {
            let lv = &v[(li - first) * self.per_layer..(li - first + 1) * self.per_layer];
            let proj = |i: usize, x: Buf<'s>, res: Option<Buf<'s>>, n: u32, k: u32| {
                self.proj(s, p, l, lv, i, x, res, t, n, k)
            };
            let h = s.alloc(act_bytes(t, hd))?;
            p.rmsnorm(
                s,
                Act::dense(x, hd),
                Some(imp(&l.in_norm)),
                Act::dense(h, hd),
                None,
                t,
                hd,
                d.eps,
            )?;
            let q = proj(0, h, None, qw, hd)?;
            let k = proj(1, h, None, kvw, hd)?;
            let vv = proj(2, h, None, kvw, hd)?;
            // Qwen3 normalizes q/k per head; Llama-3 ropes them as projected.
            let (qn, kn) = match &l.qk_norm {
                Some((qnw, knw)) => {
                    let qn = s.alloc(act_bytes(t * nh, dh))?;
                    p.rmsnorm(
                        s,
                        Act::dense(q, dh),
                        Some(imp(qnw)),
                        Act::dense(qn, dh),
                        None,
                        t * nh,
                        dh,
                        d.eps,
                    )?;
                    let kn = s.alloc(act_bytes(t * nkv, dh))?;
                    p.rmsnorm(
                        s,
                        Act::dense(k, dh),
                        Some(imp(knw)),
                        Act::dense(kn, dh),
                        None,
                        t * nkv,
                        dh,
                        d.eps,
                    )?;
                    s.recycle(q);
                    s.recycle(k);
                    (qn, kn)
                }
                None => (q, k),
            };
            if let Some(rope) = rope {
                p.rope(s, qn, rope, t, nh, qw, dh, dh / 2)?;
                p.rope(s, kn, rope, t, nkv, kvw, dh, dh / 2)?;
            }
            let ao = s.alloc(act_bytes(t, qw))?;
            // Each sequence's rows into its own cache, attending only there.
            // The attention kernel offsets its q input but not its output, so
            // each sequence writes through its own view of `ao`.
            for (q, (cache, &pos)) in kv.iter().zip(pos).enumerate() {
                let r0 = q as u32 * t_seq;
                let out = s.subview(&ao, act_bytes(r0, qw), act_bytes(t_seq, qw));
                let kc = s.import_copy(cache[li][0].as_buf_ref());
                let vc = s.import_copy(cache[li][1].as_buf_ref());
                p.kv_store(s, Act::dense(kn, kvw).at(r0 * kvw), kc, t_seq, kvw, pos, 0)?;
                p.kv_store(s, Act::dense(vv, kvw).at(r0 * kvw), vc, t_seq, kvw, pos, 0)?;
                p.attention(
                    s,
                    Act::dense(qn, qw).at(r0 * qw),
                    dh,
                    kc,
                    vc,
                    None,
                    Act::dense(out, qw),
                    t_seq,
                    nh,
                    nkv,
                    dh,
                    pos,
                    0,
                    0,
                    1.0 / (dh as f32).sqrt(),
                    mask,
                )?;
            }
            let x2 = proj(3, ao, Some(x), hd, qw)?;
            let hn = s.alloc(act_bytes(t, hd))?;
            p.rmsnorm(
                s,
                Act::dense(x2, hd),
                Some(imp(&l.post_norm)),
                Act::dense(hn, hd),
                None,
                t,
                hd,
                d.eps,
            )?;
            let g = proj(4, hn, None, ff, hd)?;
            let u = proj(5, hn, None, ff, hd)?;
            let a = s.alloc(act_bytes(t, ff))?;
            p.glu(s, g, u, a, t * ff, false)?;
            let x3 = proj(6, a, Some(x2), hd, ff)?;
            for b in [h, vv, qn, kn, ao, hn, g, u, a, x2] {
                s.recycle(b);
            }
            if li > first {
                s.recycle(x);
            }
            x = x3;
        }
        Ok(x)
    }

    /// Matrix `i` of layer `l` (views `lv`) on `t` rows of `x` (`[t, k]`):
    /// `W x (+ res)`, then `+ B (A x)` when the layer has adapters. Returns
    /// the new `[t, n]` buffer.
    #[allow(clippy::too_many_arguments)]
    fn proj<'s>(
        &self,
        s: &Scope<'s>,
        p: &LlmPipelines,
        l: &Layer,
        lv: &[GpuView<'_>],
        i: usize,
        x: Buf<'s>,
        res: Option<Buf<'s>>,
        t: u32,
        n: u32,
        k: u32,
    ) -> Result<Buf<'s>, LlmError> {
        let w = l.matrices()[i];
        let y = s.alloc(act_bytes(t, n))?;
        p.gemv(
            s,
            mat(s, &lv[i], w.fmt),
            Act::dense(x, k),
            Act::dense(y, n),
            res,
            t,
            n,
            k,
        )?;
        let Some(ad) = l.adapters.as_ref().map(|a| a[i]) else {
            return Ok(y);
        };
        let (va, vb) = (&lv[MATRICES + 2 * i], &lv[MATRICES + 2 * i + 1]);
        let mid = s.alloc(act_bytes(t, ad.rank))?;
        p.gemv(
            s,
            mat(s, va, ad.a.fmt),
            Act::dense(x, k),
            Act::dense(mid, ad.rank),
            None,
            t,
            ad.rank,
            k,
        )?;
        let out = s.alloc(act_bytes(t, n))?;
        p.gemv(
            s,
            mat(s, vb, ad.b.fmt),
            Act::dense(mid, ad.rank),
            Act::dense(out, n),
            Some(y),
            t,
            n,
            ad.rank,
        )?;
        s.recycle(mid);
        s.recycle(y);
        Ok(out)
    }

    /// The final norm of `rows` of the `[t, hidden]` state `x` into `out`.
    pub fn final_norm<'s>(
        &self,
        s: &Scope<'s>,
        p: &LlmPipelines,
        x: Buf<'s>,
        t: u32,
        out: Buf<'s>,
        rows: Rows,
    ) -> Result<(), LlmError> {
        let hd = self.dims.hidden;
        let (from, n) = match rows {
            Rows::Last => ((t - 1) * hd, 1),
            Rows::All => (0, t),
        };
        self.norm_rows(s, p, Act::dense(x, hd).at(from), Act::dense(out, hd), n)
    }

    /// The final norm of `n` rows from `x` into `out`.
    fn norm_rows<'s>(
        &self,
        s: &Scope<'s>,
        p: &LlmPipelines,
        x: Act<'s>,
        out: Act<'s>,
        n: u32,
    ) -> Result<(), LlmError> {
        p.rmsnorm(
            s,
            x,
            Some(s.import_copy(self.norm.buf_ref())),
            out,
            None,
            n,
            self.dims.hidden,
            self.dims.eps,
        )?;
        Ok(())
    }
}

/// Host <-> device transfers that work on both paths: in stream order on an
/// accelerator scope, else queue writes (land before the scope's submit) and
/// reads after it.
pub struct Io<'b> {
    pub backend: &'b WgpuBackend,
}

impl Io<'_> {
    pub fn put<'s>(
        &self,
        s: &Scope<'s>,
        dst: &WsBuf<WgpuBackend>,
        bytes: &[u8],
    ) -> Result<(), LlmError> {
        if s.is_deferred() {
            let b = s.import_copy(dst.as_buf_ref());
            let (Some(a), Some(acc)) = (s.accel_addr(b), s.accelerator()) else {
                return Err(LlmError::Weights("write: not device-addressable".into()));
            };
            acc.write(a, bytes).map_err(LlmError::Weights)?;
        } else {
            self.backend.write_buffer(dst.id(), 0, bytes)?;
        }
        Ok(())
    }

    /// Copy `len` bytes `src -> dst` in scope order (accelerator stream or
    /// wgpu encoder).
    pub fn copy<'s>(
        &self,
        s: &Scope<'s>,
        dst: Buf<'s>,
        src: Buf<'s>,
        len: u64,
    ) -> Result<(), LlmError> {
        if s.is_deferred() {
            let (Some(d), Some(a), Some(acc)) =
                (s.accel_addr(dst), s.accel_addr(src), s.accelerator())
            else {
                return Err(LlmError::Weights("copy: not device-addressable".into()));
            };
            acc.copy(d, a, len).map_err(LlmError::Weights)?;
        } else {
            s.copy_buffer_to_buffer(src, 0, dst, 0, len)?;
        }
        Ok(())
    }

    pub fn get_deferred<'s>(
        s: &Scope<'s>,
        src: &WsBuf<WgpuBackend>,
        n: usize,
    ) -> Result<Vec<f32>, LlmError> {
        let b = s.import_copy(src.as_buf_ref());
        let (Some(a), Some(acc)) = (s.accel_addr(b), s.accelerator()) else {
            return Err(LlmError::Weights("read: not device-addressable".into()));
        };
        let mut v = vec![0f32; n];
        acc.read(a, bytemuck::cast_slice_mut(&mut v))
            .map_err(LlmError::Weights)?;
        Ok(v)
    }

    /// Read `n` f32 of `src` after `s` (submitting it): in stream order on an
    /// accelerator scope, else a readback after the submit.
    pub async fn submit_read<'s>(
        &self,
        s: Scope<'s>,
        src: &WsBuf<WgpuBackend>,
        n: usize,
    ) -> Result<Vec<f32>, LlmError> {
        if s.is_deferred() {
            let v = Self::get_deferred(&s, src, n)?;
            s.submit_void().await?;
            Ok(v)
        } else {
            s.submit_void().await?;
            let bytes = self.backend.read_buffer(src.id(), 0, n as u64 * 4).await?;
            Ok(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
        }
    }
}
