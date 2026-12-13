//! Kimodo's two-stage denoiser (`TwostageDenoiser`): a root transformer
//! predicts the global root track, which the host turns into the local-root
//! form the body transformer reads alongside the body features.
//!
//! Each stage is a torch `nn.TransformerEncoder` (16 post-LN layers, d 1024,
//! ff 2048, 8 heads, exact GELU, LayerNorm eps 1e-5) over the sequence
//! `[50 text tokens | timestep | first heading | T motion frames]` plus a
//! sinusoidal position encoding, every token attending to every other. The
//! single LLM2Vec vector is the first text token; the other 49 are zero
//! inputs, i.e. the `embed_text` bias, and `use_text_mask: false` keeps them
//! attended. The text / heading / timestep tokens are fixed per generation
//! and computed once ([`Prefix`]); a denoising step runs each stage once
//! over all CFG passes, the passes batched as separate attention sequences.
//!
//! Weights: the f32 checkpoint narrows to the engine-wide bf16 weight
//! storage; activations stay f32.

use thinfer_core::backend::{Backend, BufRef, WgpuBackend, WgpuPipeline};
use thinfer_core::ops::{
    ActDtype, AddF32, BcastAddF32, BcastMulF32, GeluErfF32, LayerNormF32, MatMulF32, Op, SiluF32,
    WeightDtype, WgslConfig,
};
use thinfer_core::residency::{GpuView, WeightHandle, WeightResidency};
use thinfer_core::weight::{WeightId, WeightSource};
use thinfer_core::workspace::{BatchBuf, BatchScope, Workspace};

use super::motion::{BODY, FEATS, LOCAL_ROOT, MotionStats, ROOT, Schedule, cfg_combine};
use super::timeline::Guide;
use crate::common::block::{ActBuf, BlockPipelines, BlockWgslConfigs, op_qkv_split, op_sdpa};
use crate::common::loader::{register_linear, register_passthrough};

pub const LATENT: u32 = 1024;
const FF: u32 = 2048;
const LAYERS: usize = 16;
const HEADS: u32 = 8;
const HEAD_DIM: u32 = LATENT / HEADS;
/// Text tokens (`num_text_tokens_override`).
pub const TEXT_TOKENS: usize = 50;
pub const LLM_DIM: usize = 4096;
/// Text tokens + timestep + first heading.
const PREFIX: usize = TEXT_TOKENS + 2;
const LN_EPS: f32 = 1e-5;
/// Root stage input: noisy features + constraint mask.
const ROOT_IN: usize = 2 * FEATS;
/// Body stage input: local root + body features + constraint mask.
const BODY_IN: usize = LOCAL_ROOT + BODY + FEATS;

/// The pipeline configs the stages run on.
pub fn wgsl_configs() -> BlockWgslConfigs {
    BlockWgslConfigs::uniform(WgslConfig {
        bf16_quant_writes: false,
        act_dtype: ActDtype::F32,
        weight_dtype: WeightDtype::Bf16,
    })
}

#[derive(Debug)]
pub enum DenoiseError {
    Load(String),
    Gpu(String),
    Input(String),
}

impl core::fmt::Display for DenoiseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Load(s) => write!(f, "kimodo load: {s}"),
            Self::Gpu(s) => write!(f, "kimodo gpu: {s}"),
            Self::Input(s) => write!(f, "kimodo input: {s}"),
        }
    }
}

fn gpu(e: impl core::fmt::Debug) -> DenoiseError {
    DenoiseError::Gpu(format!("{e:?}"))
}

/// A linear (or affine LayerNorm): weight + bias handles.
#[derive(Clone, Copy)]
struct Lin {
    w: WeightHandle,
    b: WeightHandle,
}

struct Layer {
    in_proj: Lin,
    out_proj: Lin,
    ff1: Lin,
    ff2: Lin,
    norm1: Lin,
    norm2: Lin,
}

struct Stage {
    embed_text: Lin,
    time0: Lin,
    time2: Lin,
    input: Lin,
    heading: Lin,
    output: Lin,
    layers: Vec<Layer>,
    in_dim: u32,
    out_dim: u32,
}

impl Stage {
    fn register<S: WeightSource>(
        res: &WeightResidency<S>,
        name: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Self, DenoiseError> {
        let load = |e: crate::common::loader::LoadError| DenoiseError::Load(format!("{e:?}"));
        let id = |s: String| WeightId(s);
        let lin = |p: &str| -> Result<Lin, DenoiseError> {
            Ok(Lin {
                w: register_linear(res, &id(format!("{name}.{p}.weight"))).map_err(load)?,
                b: register_passthrough(res, &id(format!("{name}.{p}.bias"))).map_err(load)?,
            })
        };
        let affine = |p: &str| -> Result<Lin, DenoiseError> {
            Ok(Lin {
                w: register_passthrough(res, &id(format!("{name}.{p}.weight"))).map_err(load)?,
                b: register_passthrough(res, &id(format!("{name}.{p}.bias"))).map_err(load)?,
            })
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let p = format!("seqTransEncoder.layers.{i}");
            layers.push(Layer {
                in_proj: Lin {
                    w: register_linear(res, &id(format!("{name}.{p}.self_attn.in_proj_weight")))
                        .map_err(load)?,
                    b: register_passthrough(res, &id(format!("{name}.{p}.self_attn.in_proj_bias")))
                        .map_err(load)?,
                },
                out_proj: lin(&format!("{p}.self_attn.out_proj"))?,
                ff1: lin(&format!("{p}.linear1"))?,
                ff2: lin(&format!("{p}.linear2"))?,
                norm1: affine(&format!("{p}.norm1"))?,
                norm2: affine(&format!("{p}.norm2"))?,
            });
        }
        Ok(Self {
            embed_text: lin("embed_text")?,
            time0: lin("embed_timestep.time_embed.0")?,
            time2: lin("embed_timestep.time_embed.2")?,
            input: lin("input_linear")?,
            heading: lin("linear_first_heading_angle")?,
            output: lin("output_linear")?,
            layers,
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
        })
    }

    fn handles(&self) -> Vec<Lin> {
        let mut v = vec![
            self.embed_text,
            self.time0,
            self.time2,
            self.input,
            self.heading,
            self.output,
        ];
        for l in &self.layers {
            v.extend([l.in_proj, l.out_proj, l.ff1, l.ff2, l.norm1, l.norm2]);
        }
        v
    }
}

/// `(weight, bias)` views of one [`Lin`].
type LinBufs = (BufRef, BufRef);

/// A stage's weights acquired for one call, in [`Stage::handles`] order.
struct StageBufs {
    embed_text: LinBufs,
    time0: LinBufs,
    time2: LinBufs,
    input: LinBufs,
    heading: LinBufs,
    output: LinBufs,
    /// Per layer: in_proj, out_proj, ff1, ff2, norm1, norm2.
    layers: Vec<[LinBufs; 6]>,
}

async fn acquire<'r, S: WeightSource>(
    stage: &Stage,
    res: &'r WeightResidency<S>,
    backend: &WgpuBackend,
    pins: &mut Vec<GpuView<'r>>,
) -> Result<StageBufs, DenoiseError> {
    let mut bufs = Vec::new();
    for l in stage.handles() {
        let w = res.acquire(l.w, backend).await.map_err(gpu)?;
        let b = res.acquire(l.b, backend).await.map_err(gpu)?;
        bufs.push((w.buf(), b.buf()));
        pins.push(w);
        pins.push(b);
    }
    let layers = bufs[6..]
        .chunks_exact(6)
        .map(|c| [c[0], c[1], c[2], c[3], c[4], c[5]])
        .collect();
    Ok(StageBufs {
        embed_text: bufs[0],
        time0: bufs[1],
        time2: bufs[2],
        input: bufs[3],
        heading: bufs[4],
        output: bufs[5],
        layers,
    })
}

/// The per-generation prefix tokens of one stage (before the position
/// encoding): `text` (the first text token from the LLM2Vec vector), `zero`
/// (a text token from a zero input: the other 49, and all 50 when the text
/// is dropped for CFG), `heading`, and `time[i]` per denoising step.
struct Prefix {
    text: Vec<f32>,
    zero: Vec<f32>,
    heading: Vec<f32>,
    time: Vec<Vec<f32>>,
}

impl Prefix {
    /// `[PREFIX, LATENT]` for step `i`, with or without the text.
    fn rows(&self, i: usize, with_text: bool) -> Vec<f32> {
        let mut v = Vec::with_capacity(PREFIX * LATENT as usize);
        v.extend_from_slice(if with_text { &self.text } else { &self.zero });
        for _ in 1..TEXT_TOKENS {
            v.extend_from_slice(&self.zero);
        }
        v.extend_from_slice(&self.time[i]);
        v.extend_from_slice(&self.heading);
        v
    }
}

/// Sinusoidal position encoding row `p` (`PositionalEncoding`, f32 math).
fn pe_row(p: usize) -> Vec<f32> {
    let d = LATENT as usize;
    let mut v = vec![0f32; d];
    for i in (0..d).step_by(2) {
        let div = 10000f32.powf(-(i as f32) / d as f32);
        let a = p as f32 * div;
        v[i] = a.sin();
        v[i + 1] = a.cos();
    }
    v
}

pub struct Denoiser {
    root: Stage,
    body: Stage,
    bp: BlockPipelines,
    gelu_erf: WgpuPipeline,
}

/// One separated-CFG pass of a step: text only, constraints only, or
/// neither. Without constraints the constraint pass equals the uncond one
/// and is skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Text,
    Constraint,
    Uncond,
}

impl Denoiser {
    pub async fn load<S: WeightSource>(
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
    ) -> Result<Self, DenoiseError> {
        let bp = BlockPipelines::compile(backend, &wgsl_configs())
            .await
            .map_err(gpu)?;
        let gelu_erf = backend
            .create_pipeline(
                "gelu_erf",
                GeluErfF32::wgsl(&wgsl_configs().ops),
                "main",
                GeluErfF32::layout(),
            )
            .await
            .map_err(gpu)?;
        Ok(Self {
            root: Stage::register(res, "root_model", ROOT_IN, ROOT)?,
            body: Stage::register(res, "body_model", BODY_IN, BODY)?,
            bp,
            gelu_erf,
        })
    }

    /// Sample normalized motion features `[frames, FEATS]` for one prompt
    /// embedding: `noise` is the initial state (`[frames, FEATS]`, standard
    /// normal), `cfg` = `[w_text, w_constraint]`, `heading` the first
    /// frame's facing, `guide` the constraints (if any). `on_step` sees every
    /// intermediate state (parity taps, progress).
    #[allow(clippy::too_many_arguments)]
    pub async fn sample<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        stats: &MotionStats,
        text: &[f32],
        mut noise: Vec<f32>,
        steps: usize,
        cfg: [f32; 2],
        heading: f32,
        guide: Option<&Guide>,
        mut on_step: impl FnMut(usize, &[f32]),
    ) -> Result<Vec<f32>, DenoiseError> {
        if text.len() != LLM_DIM || noise.is_empty() || !noise.len().is_multiple_of(FEATS) {
            return Err(DenoiseError::Input(format!(
                "text {} (want {LLM_DIM}), noise {} (want frames x {FEATS})",
                text.len(),
                noise.len()
            )));
        }
        if let Some(g) = guide
            && (g.observed.len() != noise.len() || g.mask.len() != noise.len())
        {
            return Err(DenoiseError::Input(format!(
                "guide {}/{} vs noise {}",
                g.observed.len(),
                g.mask.len(),
                noise.len()
            )));
        }
        let frames = noise.len() / FEATS;
        let sched = Schedule::new(steps);
        let root_prefix = self
            .prefix(&self.root, backend, res, ws, text, heading, &sched)
            .await?;
        let body_prefix = self
            .prefix(&self.body, backend, res, ws, text, heading, &sched)
            .await?;
        let passes: &[Pass] = if guide.is_some() {
            &[Pass::Text, Pass::Constraint, Pass::Uncond]
        } else {
            &[Pass::Text, Pass::Uncond]
        };
        let pe = self.pe_tiled(frames, passes.len());
        let zeros = vec![0f32; FEATS];
        let x = &mut noise;
        for i in (0..steps).rev() {
            // Per pass: its input (constraint pass: given cells overwritten)
            // and its mask channels (zero outside the constraint pass).
            let inputs: Vec<(Vec<f32>, Option<&[f32]>)> = passes
                .iter()
                .map(|&p| match (p, guide) {
                    (Pass::Constraint, Some(g)) => (
                        x.iter()
                            .zip(&g.observed)
                            .zip(&g.mask)
                            .map(|((&x, &o), &m)| x * (1.0 - m) + o * m)
                            .collect(),
                        Some(g.mask.as_slice()),
                    ),
                    _ => (x.clone(), None),
                })
                .collect();
            fn mask_row<'a>(zeros: &'a [f32], mask: Option<&'a [f32]>, f: usize) -> &'a [f32] {
                mask.map_or(zeros, |m| &m[f * FEATS..(f + 1) * FEATS])
            }
            let mut root_in = Vec::with_capacity(passes.len() * frames * ROOT_IN);
            for (xin, mask) in &inputs {
                for (f, row) in xin.chunks_exact(FEATS).enumerate() {
                    root_in.extend_from_slice(row);
                    root_in.extend_from_slice(mask_row(&zeros, *mask, f));
                }
            }
            let prefix: Vec<f32> = passes
                .iter()
                .flat_map(|&p| root_prefix.rows(i, p == Pass::Text))
                .collect();
            let root = self
                .stage(
                    &self.root,
                    backend,
                    res,
                    ws,
                    &prefix,
                    &root_in,
                    &pe,
                    passes.len(),
                    frames,
                )
                .await?;
            let mut body_in = Vec::with_capacity(passes.len() * frames * BODY_IN);
            for (p, (xin, mask)) in inputs.iter().enumerate() {
                let local =
                    stats.global_root_to_local_root(&root[p * frames * ROOT..][..frames * ROOT]);
                for (f, (row, l)) in xin
                    .chunks_exact(FEATS)
                    .zip(local.chunks_exact(LOCAL_ROOT))
                    .enumerate()
                {
                    body_in.extend_from_slice(l);
                    body_in.extend_from_slice(&row[ROOT..]);
                    body_in.extend_from_slice(mask_row(&zeros, *mask, f));
                }
            }
            let prefix: Vec<f32> = passes
                .iter()
                .flat_map(|&p| body_prefix.rows(i, p == Pass::Text))
                .collect();
            let body = self
                .stage(
                    &self.body,
                    backend,
                    res,
                    ws,
                    &prefix,
                    &body_in,
                    &pe,
                    passes.len(),
                    frames,
                )
                .await?;
            let out: Vec<Vec<f32>> = (0..passes.len())
                .map(|p| {
                    let mut o = Vec::with_capacity(frames * FEATS);
                    for f in 0..frames {
                        o.extend_from_slice(&root[(p * frames + f) * ROOT..][..ROOT]);
                        o.extend_from_slice(&body[(p * frames + f) * BODY..][..BODY]);
                    }
                    o
                })
                .collect();
            let at = |want: Pass| passes.iter().position(|&p| p == want).map(|i| &out[i][..]);
            let x0 = cfg_combine(
                at(Pass::Text).unwrap(),
                at(Pass::Constraint),
                at(Pass::Uncond).unwrap(),
                cfg[0],
                cfg[1],
            );
            sched.step(i, x, &x0);
            on_step(i, x);
        }
        Ok(noise)
    }

    /// The position encoding of `passes` sequences of `PREFIX + frames`.
    fn pe_tiled(&self, frames: usize, passes: usize) -> Vec<f32> {
        let one: Vec<f32> = (0..PREFIX + frames).flat_map(pe_row).collect();
        one.repeat(passes)
    }

    /// The fixed prefix tokens of `stage` for this generation.
    async fn prefix<S: WeightSource>(
        &self,
        stage: &Stage,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        text: &[f32],
        heading: f32,
        sched: &Schedule,
    ) -> Result<Prefix, DenoiseError> {
        let d = LATENT as usize;
        let steps = sched.steps();
        let mut text_in = text.to_vec();
        text_in.extend(std::iter::repeat_n(0.0, LLM_DIM));
        let heading_in = [heading.cos(), heading.sin()];
        let time_in: Vec<f32> = sched
            .t_map
            .iter()
            .flat_map(|&t| pe_row(t as usize))
            .collect();
        let tb = upload(backend, ws, &text_in)?;
        let hb = upload(backend, ws, &heading_in)?;
        let pb = upload(backend, ws, &time_in)?;
        let out_text = ws.alloc((2 * d * 4) as u64).map_err(gpu)?;
        let out_head = ws.alloc((d * 4) as u64).map_err(gpu)?;
        let out_time = ws.alloc((steps * d * 4) as u64).map_err(gpu)?;
        {
            let mut pins = Vec::new();
            let w = acquire(stage, res, backend, &mut pins).await?;
            let s = ws.batch();
            let bp = &self.bp;
            let e = lin(
                &s,
                bp,
                s.import_copy(tb.as_buf_ref()),
                w.embed_text,
                2,
                LATENT,
                LLM_DIM as u32,
            )?;
            s.copy_buffer_to_buffer(
                e,
                0,
                s.import_copy(out_text.as_buf_ref()),
                0,
                (2 * d * 4) as u64,
            )
            .map_err(gpu)?;
            let h = lin(
                &s,
                bp,
                s.import_copy(hb.as_buf_ref()),
                w.heading,
                1,
                LATENT,
                2,
            )?;
            s.copy_buffer_to_buffer(
                h,
                0,
                s.import_copy(out_head.as_buf_ref()),
                0,
                (d * 4) as u64,
            )
            .map_err(gpu)?;
            let rows = steps as u32;
            let t0 = lin(
                &s,
                bp,
                s.import_copy(pb.as_buf_ref()),
                w.time0,
                rows,
                LATENT,
                LATENT,
            )?;
            let a = s.alloc(bp.act_bytes(rows * LATENT)).map_err(gpu)?;
            s.dispatch_op::<SiluF32>(&bp.silu, &[t0], a).map_err(gpu)?;
            let t2 = lin(&s, bp, a, w.time2, rows, LATENT, LATENT)?;
            s.copy_buffer_to_buffer(
                t2,
                0,
                s.import_copy(out_time.as_buf_ref()),
                0,
                (steps * d * 4) as u64,
            )
            .map_err(gpu)?;
            s.submit_void().await.map_err(gpu)?;
        }
        let read = async |b: &thinfer_core::workspace::WsBuf<WgpuBackend>, n: usize| {
            let bytes = backend
                .read_buffer(b.id(), 0, (n * 4) as u64)
                .await
                .map_err(gpu)?;
            Ok::<_, DenoiseError>(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
        };
        let te = read(&out_text, 2 * d).await?;
        let time = read(&out_time, steps * d).await?;
        Ok(Prefix {
            text: te[..d].to_vec(),
            zero: te[d..].to_vec(),
            heading: read(&out_head, d).await?,
            time: time.chunks_exact(d).map(<[f32]>::to_vec).collect(),
        })
    }

    /// One stage over `passes` sequences: `prefix` `[passes, PREFIX, LATENT]`,
    /// `motion` `[passes, frames, in_dim]` -> `[passes, frames, out_dim]`.
    #[allow(clippy::too_many_arguments)]
    async fn stage<S: WeightSource>(
        &self,
        stage: &Stage,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        prefix: &[f32],
        motion: &[f32],
        pe: &[f32],
        passes: usize,
        frames: usize,
    ) -> Result<Vec<f32>, DenoiseError> {
        let seq = PREFIX + frames;
        let rows = (passes * seq) as u32;
        let row_bytes = (LATENT * 4) as u64;
        let pb = upload(backend, ws, prefix)?;
        let mb = upload(backend, ws, motion)?;
        let peb = upload(backend, ws, pe)?;
        let ob = ws
            .alloc(rows as u64 * stage.out_dim as u64 * 4)
            .map_err(gpu)?;
        let mut pins = Vec::new();
        let w = acquire(stage, res, backend, &mut pins).await?;
        let bp = &self.bp;
        let s = ws.batch();
        let m = lin(
            &s,
            bp,
            s.import_copy(mb.as_buf_ref()),
            w.input,
            (passes * frames) as u32,
            LATENT,
            stage.in_dim,
        )?;
        // [prefix | motion] per pass, then + PE.
        let x = s.alloc(rows as u64 * row_bytes).map_err(gpu)?;
        let pi = s.import_copy(pb.as_buf_ref());
        for p in 0..passes {
            let dst = (p * seq) as u64 * row_bytes;
            s.copy_buffer_to_buffer(
                pi,
                (p * PREFIX) as u64 * row_bytes,
                x,
                dst,
                PREFIX as u64 * row_bytes,
            )
            .map_err(gpu)?;
            s.copy_buffer_to_buffer(
                m,
                (p * frames) as u64 * row_bytes,
                x,
                dst + PREFIX as u64 * row_bytes,
                frames as u64 * row_bytes,
            )
            .map_err(gpu)?;
        }
        s.recycle(m);
        let mut cur = s.alloc(rows as u64 * row_bytes).map_err(gpu)?;
        s.dispatch_op::<AddF32>(&bp.add, &[x, s.import_copy(peb.as_buf_ref())], cur)
            .map_err(gpu)?;
        s.recycle(x);
        for l in &w.layers {
            cur = self.layer(&s, l, cur, passes as u32, seq as u32)?;
        }
        let out = lin(&s, bp, cur, w.output, rows, stage.out_dim, LATENT)?;
        let out_bytes = rows as u64 * stage.out_dim as u64 * 4;
        s.copy_buffer_to_buffer(out, 0, s.import_copy(ob.as_buf_ref()), 0, out_bytes)
            .map_err(gpu)?;
        s.submit_void().await.map_err(gpu)?;
        drop(pins);
        let bytes = backend
            .read_buffer(ob.id(), 0, out_bytes)
            .await
            .map_err(gpu)?;
        let all: &[f32] = bytemuck::cast_slice(&bytes);
        // Keep the motion rows of each pass.
        let od = stage.out_dim as usize;
        Ok((0..passes)
            .flat_map(|p| {
                all[(p * seq + PREFIX) * od..(p * seq + seq) * od]
                    .iter()
                    .copied()
            })
            .collect())
    }

    /// One post-LN encoder layer: `x = LN1(x + SA(x)); x = LN2(x + FF(x))`.
    fn layer<'w>(
        &self,
        s: &BatchScope<'w, WgpuBackend>,
        l: &[LinBufs; 6],
        x: BatchBuf<'w>,
        batch: u32,
        seq: u32,
    ) -> Result<BatchBuf<'w>, DenoiseError> {
        let [in_proj, out_proj, ff1, ff2, norm1, norm2] = *l;
        let bp = &self.bp;
        let rows = batch * seq;
        let n = rows * LATENT;
        let qkv = lin(s, bp, x, in_proj, rows, 3 * LATENT, LATENT)?;
        let alloc = || s.alloc(bp.act_bytes(n)).map_err(gpu);
        let (q, k, v) = (alloc()?, alloc()?, alloc()?);
        op_qkv_split(
            s,
            bp,
            ActBuf::dense(qkv),
            ActBuf::dense(q),
            ActBuf::dense(k),
            ActBuf::dense(v),
            rows,
            LATENT,
        )
        .map_err(gpu)?;
        s.recycle(qkv);
        let sa = alloc()?;
        let mask = s.write_uniform(&0f32.to_le_bytes()).map_err(gpu)?;
        op_sdpa(
            s,
            bp,
            ActBuf::dense(q),
            ActBuf::dense(k),
            ActBuf::dense(v),
            mask,
            ActBuf::dense(sa),
            batch,
            seq,
            seq,
            HEADS,
            HEADS,
            HEAD_DIM,
            1.0 / (HEAD_DIM as f32).sqrt(),
            0,
        )
        .map_err(gpu)?;
        for b in [q, k, v] {
            s.recycle(b);
        }
        let o = lin(s, bp, sa, out_proj, rows, LATENT, LATENT)?;
        s.recycle(sa);
        let r1 = alloc()?;
        s.dispatch_op::<AddF32>(&bp.add, &[x, o], r1).map_err(gpu)?;
        s.recycle(o);
        s.recycle(x);
        let x1 = affine_ln(s, bp, r1, norm1, rows, LATENT)?;
        s.recycle(r1);
        let h = lin(s, bp, x1, ff1, rows, FF, LATENT)?;
        let g = s.alloc(bp.act_bytes(rows * FF)).map_err(gpu)?;
        s.dispatch_op::<GeluErfF32>(&self.gelu_erf, &[h], g)
            .map_err(gpu)?;
        s.recycle(h);
        let f = lin(s, bp, g, ff2, rows, LATENT, FF)?;
        s.recycle(g);
        let r2 = alloc()?;
        s.dispatch_op::<AddF32>(&bp.add, &[x1, f], r2)
            .map_err(gpu)?;
        s.recycle(f);
        s.recycle(x1);
        let out = affine_ln(s, bp, r2, norm2, rows, LATENT)?;
        s.recycle(r2);
        Ok(out)
    }
}

fn upload(
    backend: &WgpuBackend,
    ws: &Workspace<WgpuBackend>,
    v: &[f32],
) -> Result<thinfer_core::workspace::WsBuf<WgpuBackend>, DenoiseError> {
    let b = ws.alloc((v.len() * 4) as u64).map_err(gpu)?;
    backend
        .write_buffer(b.id(), 0, bytemuck::cast_slice(v))
        .map_err(gpu)?;
    Ok(b)
}

/// `x @ W^T + b` on the block's module-site matmul.
#[allow(clippy::too_many_arguments)]
fn lin<'w>(
    s: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: BatchBuf<'w>,
    w: LinBufs,
    rows: u32,
    n: u32,
    k: u32,
) -> Result<BatchBuf<'w>, DenoiseError> {
    let pre = s.alloc(bp.act_bytes(rows * n)).map_err(gpu)?;
    let dims = s.u32x4_uniform(rows, n, k, 0).map_err(gpu)?;
    s.matmul::<MatMulF32>(
        &bp.matmul_module,
        &bp.matmuls.module,
        x,
        s.import_copy(w.0),
        dims,
        pre,
        rows,
        n,
    )
    .map_err(gpu)?;
    let out = s.alloc(bp.act_bytes(rows * n)).map_err(gpu)?;
    let u = s.u32x4_uniform(n, 0, 0, 0).map_err(gpu)?;
    s.bcast_add::<BcastAddF32>(&bp.bcast_add, pre, s.import_copy(w.1), u, out, rows * n)
        .map_err(gpu)?;
    s.recycle(pre);
    Ok(out)
}

/// Affine LayerNorm `LN(x) * w + b`.
fn affine_ln<'w>(
    s: &BatchScope<'w, WgpuBackend>,
    bp: &BlockPipelines,
    x: BatchBuf<'w>,
    w: LinBufs,
    rows: u32,
    dim: u32,
) -> Result<BatchBuf<'w>, DenoiseError> {
    let normed = s.alloc(bp.act_bytes(rows * dim)).map_err(gpu)?;
    let lu = s
        .u32x4_uniform(rows, dim, LN_EPS.to_bits(), 0)
        .map_err(gpu)?;
    s.layernorm::<LayerNormF32>(&bp.layernorm, x, lu, normed, rows)
        .map_err(gpu)?;
    let scaled = s.alloc(bp.act_bytes(rows * dim)).map_err(gpu)?;
    let u = s.u32x4_uniform(dim, 0, 0, 0).map_err(gpu)?;
    s.bcast_add::<BcastMulF32>(
        &bp.bcast_mul,
        normed,
        s.import_copy(w.0),
        u,
        scaled,
        rows * dim,
    )
    .map_err(gpu)?;
    s.recycle(normed);
    let out = s.alloc(bp.act_bytes(rows * dim)).map_err(gpu)?;
    s.bcast_add::<BcastAddF32>(
        &bp.bcast_add,
        scaled,
        s.import_copy(w.1),
        u,
        out,
        rows * dim,
    )
    .map_err(gpu)?;
    s.recycle(scaled);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `pe[:, 0::2] = sin(p * div)`, `pe[:, 1::2] = cos(p * div)`.
    #[test]
    fn pe_row_layout() {
        let r0 = pe_row(0);
        assert_eq!(r0[0], 0.0);
        assert_eq!(r0[1], 1.0);
        let r = pe_row(3);
        assert!((r[0] - 3f32.sin()).abs() < 1e-6);
        assert!((r[1] - 3f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn prefix_rows_place_text_time_heading() {
        let d = LATENT as usize;
        let p = Prefix {
            text: vec![1.0; d],
            zero: vec![0.0; d],
            heading: vec![3.0; d],
            time: vec![vec![2.0; d]],
        };
        let r = p.rows(0, true);
        assert_eq!(r.len(), PREFIX * d);
        assert_eq!(r[0], 1.0);
        assert_eq!(r[d], 0.0);
        assert_eq!(r[TEXT_TOKENS * d], 2.0);
        assert_eq!(r[(TEXT_TOKENS + 1) * d], 3.0);
        assert_eq!(p.rows(0, false)[0], 0.0);
    }

    #[test]
    fn stage_dims_match_checkpoint() {
        assert_eq!(ROOT_IN, 738);
        assert_eq!(BODY_IN, 737);
    }
}
