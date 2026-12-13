//! The autoregressive stage (`MiniMaxMusic3SemanticGenerationStep`): the
//! global language model and the depth decoder, frame by frame.
//!
//! Both run as a classifier-free-guidance pair (the conditional prompt and
//! its masked copy share every length and position), one weight pass per
//! step for both rows ([`DenseStack::encode_seqs`]). Per decode step:
//! - the head scores only its audio rows ([`HEAD_ROWS`]); guidance
//!   `u + 1.5 (c - u)`, restricted to the conditional row's top 50, then a
//!   top-50 draw: the end of audio or a semantic code;
//! - the depth decoder writes the seven acoustic codes from
//!   `[proj(hidden), proj(embed(c0)), proj(embed(c1)), ...]` (learned
//!   positions, no rope), each guided and drawn the same way;
//! - the frame's code embeddings, summed and scaled by `8^-1/2`, are the
//!   language model's next input row.
//!
//! Step 0 only advances past `<|audio_start|>`: its codes feed back but no
//! frame is emitted. Each emitted frame's hidden (the global hidden and the
//! seven depth hiddens, conditional row) conditions the flow-matching stage;
//! a [`FrameSink`] receives them as they are made (the song can stream).

use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use thinfer_core::Backend;
use thinfer_core::backend::WgpuBackend;
use thinfer_core::residency::{GpuView, WeightResidency};
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::{Workspace, WsBuf};
use zeroize::Zeroizing;

use super::source::{
    DEPTH_EMBED, DEPTH_POSITIONS, DEPTH_PROJECTION, DEPTH_STACK, HEAD_ROWS, LM_EMBED,
    LM_HEAD_AUDIO, LM_STACK, depth_head,
};
use super::{
    ACOUSTIC_VOCAB, AR_GUIDANCE, AR_TOP_K, AUDIO_CODE_OFFSET, AUDIO_END, CODEBOOKS, MAX_FRAMES,
};
use crate::llm::cpu::{CpuMat, CpuStack};
use crate::llm::decoder::{LlmError, OwnedBuf, Registry, W, acquire, mat};
use crate::llm::dense::{
    DenseStack, Io, KvPair, Names, Rows, StackDims, host_bytes, rope_rows_seqs, table_row,
    tensor_f32,
};
use crate::llm::kernels::{Act, LlmPipelines, Mask, act_bytes};
use crate::llm::sampler::{Sampler, SamplingParams};

/// `language_model/config.json` (Qwen3-8B).
pub const LM: StackDims = StackDims {
    hidden: 4096,
    layers: 36,
    heads: 32,
    kv_heads: 8,
    head_dim: 128,
    ffn: 12288,
    eps: 1e-6,
    rope_theta: 1_000_000.0,
    qk_norm: true,
};

/// `rvq_depth_decoder/config.json`: no rope (learned positions), no q/k norm.
pub const DEPTH: StackDims = StackDims {
    hidden: 4096,
    layers: 4,
    heads: 16,
    kv_heads: 16,
    head_dim: 256,
    ffn: 6144,
    eps: 1e-6,
    rope_theta: 0.0,
    qk_norm: false,
};

/// Hidden values per emitted frame: the global hidden, then seven depth ones.
pub const FRAME_HIDDEN: usize = CODEBOOKS * LM.hidden as usize;
/// Depth-decoder rows of a frame: the hidden, then codes 0..6.
const DEPTH_ROWS: u32 = CODEBOOKS as u32;
/// Prompt rows per sequence per prefill forward.
const CHUNK: u32 = 256;
/// Language-model layers per submit (their weights pinned only for it).
const LM_GROUP: usize = 4;
/// The CFG pair: conditional, unconditional.
const PAIR: u32 = 2;
/// Streamed language-model layers at most: their copy hides behind the CPU
/// tail; the CPU takes the rest (it reads its layers from RAM faster than
/// the bus streams them).
const STREAM_WINDOW: usize = 2 * LM_GROUP;

/// The layers a generation runs on the CPU, with the final norm and the
/// audio head (so a decode step ends there).
struct Tail {
    /// The first CPU layer and how many.
    first: usize,
    layers: usize,
    /// Streamed layers that may be held at once (see [`Ar::placement`]).
    window: usize,
    work: TailWork,
}

struct TailWork {
    cpu: CpuStack,
    norm: Vec<f32>,
    head: CpuMat,
}

/// VRAM kept free for one submit's scratch beside the resident layers.
const SCRATCH_RESERVE: u64 = 256 << 20;

/// Where a generation's time goes.
#[derive(Clone, Default, Debug)]
pub struct ArTimes {
    /// Language-model layers kept on the device.
    pub resident: usize,
    pub frames: u32,
    /// Waiting on weights no submit overlapped.
    pub acquire: f64,
    /// Language-model submits (with the streamed acquires they overlap).
    pub lm: f64,
    /// Whole resident / streamed groups (encode, acquire and submit).
    pub resident_ms: f64,
    pub streamed: f64,
    /// The depth decoder's seven steps, host work included.
    pub depth: f64,
    /// The CPU tail, final norm and head.
    pub cpu: f64,
    /// Language-model layers on the CPU.
    pub cpu_layers: usize,
}

impl std::fmt::Display for ArTimes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let per = |s: f64| s * 1000.0 / self.frames.max(1) as f64;
        write!(
            f,
            "{} frames, {} resident + {} cpu layers; per frame: acquire {:.1} ms, lm submits {:.1} ms (resident groups {:.1}, streamed {:.1}), cpu {:.1} ms, depth {:.1} ms",
            self.frames,
            self.resident,
            self.cpu_layers,
            per(self.acquire),
            per(self.lm),
            per(self.resident_ms),
            per(self.streamed),
            per(self.cpu),
            per(self.depth)
        )
    }
}

impl ArTimes {
    fn log(&self) {
        let per = |s: f64| s * 1000.0 / self.frames.max(1) as f64;
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            frames = self.frames,
            resident_layers = self.resident,
            acquire_ms = per(self.acquire),
            lm_ms = per(self.lm),
            depth_ms = per(self.depth),
            cpu_layers = self.cpu_layers,
            cpu_ms = per(self.cpu),
            "music ar per frame"
        );
    }
}

/// Every weight of the autoregressive stage.
pub struct ArWeights {
    lm: DenseStack,
    depth: DenseStack,
    head: W,
    projection: W,
    heads: Vec<W>,
    /// The depth decoder's position table `[16, 4096]`.
    positions: Vec<f32>,
}

impl ArWeights {
    pub async fn load<S: WeightSource>(
        backend: &Arc<WgpuBackend>,
        residency: &WeightResidency<S>,
    ) -> Result<Self, LlmError> {
        let reg = Registry { residency };
        Ok(Self {
            lm: DenseStack::load(backend, residency, Names::Hf(LM_STACK), LM).await?,
            depth: DenseStack::load(backend, residency, Names::Hf(DEPTH_STACK), DEPTH).await?,
            head: reg.dense(LM_HEAD_AUDIO)?,
            projection: reg.dense(DEPTH_PROJECTION)?,
            heads: (0..CODEBOOKS - 1)
                .map(|i| reg.dense(&depth_head(i)))
                .collect::<Result<_, _>>()?,
            positions: tensor_f32(residency.source(), DEPTH_POSITIONS).await?,
        })
    }

    fn position(&self, i: u32) -> &[f32] {
        let h = DEPTH.hidden as usize;
        &self.positions[i as usize * h..(i as usize + 1) * h]
    }
}

/// One generation's inputs.
pub struct ArSpec<'a> {
    /// The conditional and unconditional prompt rows (equal lengths).
    pub text_ids: [&'a [u32]; 2],
    /// The most frames to emit (capped at [`MAX_FRAMES`]).
    pub max_frames: usize,
    pub seed: u64,
    /// Teacher forcing (parity): every decode step's codes, step 0 first;
    /// generation stops after the last.
    pub force: Option<&'a [[u32; CODEBOOKS]]>,
    /// Keep the raw head logits of the first this-many decode steps.
    pub tap_head: usize,
    /// Run the depth decoder step by step with host draws even on the
    /// accelerator (A/B against its one-submit frame).
    pub host_depth: bool,
}

/// Receives each emitted frame: its index and hidden (`[FRAME_HIDDEN]`).
/// `false` stops generation (cancelled).
pub trait FrameSink {
    fn frame(&mut self, index: usize, hidden: &[f32]) -> bool;
}

/// What a generation made.
pub struct ArOut {
    /// Emitted frames' codes (job data).
    pub codes: Zeroizing<Vec<[u32; CODEBOOKS]>>,
    /// Parity taps: the prefill's last hidden rows (`[2, 4096]`) and the raw
    /// head logits (`[2, HEAD_ROWS]`) of the first [`ArSpec::tap_head`] steps.
    pub prefill_last: Vec<f32>,
    pub head_taps: Vec<Vec<f32>>,
    /// Where the time went.
    pub times: ArTimes,
}

/// Buffers of one generation.
/// What [`Ar::depth_frame`] keeps on the device across frames.
struct DepthDevice {
    /// The depth embeddings as bf16 `[7 * 1024, 4096]` (a gather table).
    table: OwnedBuf,
    /// The final norm's gain times the guidance weights (`g` for the
    /// conditional row, `1 - g` for the unconditional).
    norm_c: OwnedBuf,
    norm_u: OwnedBuf,
    /// Position rows per step: step 1 `[p0, p1]` per sequence, then `pk`.
    pos: OwnedBuf,
    mix: WsBuf<WgpuBackend>,
    logits: WsBuf<WgpuBackend>,
    uniform: WsBuf<WgpuBackend>,
    /// Drawn codes 1..8 (u32).
    idx: WsBuf<WgpuBackend>,
    /// The conditional hidden of each step.
    hid: WsBuf<WgpuBackend>,
}

struct Bufs {
    lm_kv: [Vec<KvPair>; 2],
    depth_kv: [Vec<KvPair>; 2],
    /// Input rows (both sequences) and their rope table.
    x: WsBuf<WgpuBackend>,
    rope: WsBuf<WgpuBackend>,
    /// The language model's last hidden rows, normed `[2, 4096]`.
    hid: WsBuf<WgpuBackend>,
    logits: WsBuf<WgpuBackend>,
    /// Depth position rows added to the projected inputs.
    pos: WsBuf<WgpuBackend>,
    depth_last: WsBuf<WgpuBackend>,
    depth_logits: WsBuf<WgpuBackend>,
}

pub struct Ar<'w, S: WeightSource> {
    pub w: &'w ArWeights,
    pub residency: &'w WeightResidency<S>,
    pub backend: &'w Arc<WgpuBackend>,
    pub p: &'w LlmPipelines,
    pub ws: &'w Workspace<WgpuBackend>,
}

impl<'w, S: WeightSource> Ar<'w, S> {
    async fn views(&self, ws: &[W]) -> Result<Vec<GpuView<'_>>, LlmError> {
        let mut v = Vec::with_capacity(ws.len());
        for &w in ws {
            v.push(acquire(self.residency, self.backend, w).await?);
        }
        Ok(v)
    }

    fn bufs(&self, ctx: u32) -> Result<Bufs, LlmError> {
        let ws = self.ws;
        let h = LM.hidden;
        let rows = PAIR * CHUNK.max(DEPTH_ROWS);
        Ok(Bufs {
            lm_kv: [self.w.lm.kv(ws, ctx)?, self.w.lm.kv(ws, ctx)?],
            depth_kv: [
                self.w.depth.kv(ws, DEPTH_ROWS)?,
                self.w.depth.kv(ws, DEPTH_ROWS)?,
            ],
            x: ws.alloc(act_bytes(rows, h))?,
            rope: ws.alloc(act_bytes(rows, LM.head_dim))?,
            hid: ws.alloc(act_bytes(PAIR, h))?,
            logits: ws.alloc(act_bytes(PAIR, HEAD_ROWS as u32))?,
            pos: ws.alloc(act_bytes(PAIR * 2, h))?,
            depth_last: ws.alloc(act_bytes(PAIR, h))?,
            depth_logits: ws.alloc(act_bytes(PAIR, ACOUSTIC_VOCAB as u32))?,
        })
    }

    /// The language model over `t` rows per sequence (`x`: both sequences'
    /// input rows) at `pos`, then the head on each sequence's last row;
    /// returns `(hidden [2, 4096], logits [2, HEAD_ROWS])`.
    ///
    /// Layers `0..resident.len()` stay on the device for the whole
    /// generation (one submit); the rest stream through in groups of
    /// [`LM_GROUP`], the next group's weights acquired while this one runs.
    /// A decode step (`t == 1`) with a `tail` runs the tail's layers, the
    /// final norm and the head on the CPU instead, and first starts copying
    /// every streamed group of the next step (into `carry`) so the bus works
    /// while the CPU does. Each submit runs on the accelerator stream when
    /// there is one.
    #[allow(clippy::too_many_arguments)]
    async fn lm_step(
        &self,
        b: &Bufs,
        hv: &GpuView<'w>,
        resident: &[GpuView<'w>],
        tail: Option<&mut Tail>,
        carry: &mut Vec<Vec<GpuView<'w>>>,
        x: &[f32],
        t: u32,
        pos: u32,
        times: &mut ArTimes,
    ) -> Result<(Vec<f32>, Vec<f32>), LlmError> {
        let h = LM.hidden;
        let io = Io {
            backend: self.backend,
        };
        let rope = rope_rows_seqs(&LM, pos, t, PAIR);
        let kv = [&b.lm_kv[0][..], &b.lm_kv[1][..]];
        let layers = self.w.lm.layer_count();
        let tail = tail.filter(|_| t == 1);
        let end = tail.as_ref().map_or(layers, |c| c.first);
        let r = (resident.len() / self.w.lm.per_layer().max(1)).min(end);
        let mut groups: Vec<Range<usize>> = Vec::new();
        if r > 0 {
            groups.push(0..r);
        }
        groups.extend(
            (r..end)
                .step_by(LM_GROUP)
                .map(|f| f..(f + LM_GROUP).min(end)),
        );
        let streamed: Vec<Range<usize>> = groups.iter().filter(|g| g.start >= r).cloned().collect();
        // Streamed groups already copied in (in order), then lookahead.
        let mut queue: std::collections::VecDeque<Vec<GpuView<'w>>> = std::mem::take(carry).into();
        let mut ahead: Option<Vec<GpuView<'w>>> = None;
        let mut out = (Vec::new(), Vec::new());
        let mut rows = x.to_vec();
        for (gi, group) in groups.iter().enumerate() {
            let t_group = Instant::now();
            let owned;
            let lv: &[GpuView<'w>] = if group.start < r {
                resident
            } else {
                owned = match ahead.take().or_else(|| queue.pop_front()) {
                    Some(v) => v,
                    None => {
                        let t0 = Instant::now();
                        let v = self
                            .w
                            .lm
                            .views_of(self.residency, self.backend, group.clone())
                            .await?;
                        times.acquire += t0.elapsed().as_secs_f64();
                        v
                    }
                };
                &owned
            };
            let last = group.end == end;
            let s = self.ws.batch();
            if self.on_accel() {
                s.accel_begin()?;
            }
            if gi == 0 {
                io.put(&s, &b.x, bytemuck::cast_slice(x))?;
                io.put(&s, &b.rope, bytemuck::cast_slice(&rope))?;
            }
            let (xi, rp) = (
                s.import_copy(b.x.as_buf_ref()),
                s.import_copy(b.rope.as_buf_ref()),
            );
            let y = self.w.lm.encode_layers_seqs(
                &s,
                self.p,
                lv,
                &kv,
                Some(rp),
                xi,
                t,
                &[pos, pos],
                group.clone(),
                Mask::Causal,
            )?;
            if last && end == layers {
                let hid = s.import_copy(b.hid.as_buf_ref());
                self.w
                    .lm
                    .final_norm_seqs(&s, self.p, y, t, PAIR, hid, Rows::Last)?;
                let lg = s.import_copy(b.logits.as_buf_ref());
                let n = HEAD_ROWS as u32;
                self.p.gemv(
                    &s,
                    mat(&s, hv, self.w.head.fmt),
                    Act::dense(hid, h),
                    Act::dense(lg, n),
                    None,
                    PAIR,
                    n,
                    h,
                )?;
            } else {
                io.copy(&s, xi, y, act_bytes(PAIR * t, h))?;
            }
            s.recycle(y);
            let next = groups
                .get(gi + 1)
                .filter(|g| g.start >= r && queue.is_empty())
                .cloned();
            let t0 = Instant::now();
            if last && end == layers {
                let mut v = self
                    .submit_read(
                        s,
                        &[
                            (&b.hid, (PAIR * h) as usize),
                            (&b.logits, PAIR as usize * HEAD_ROWS),
                        ],
                    )
                    .await?
                    .into_iter();
                out = (v.next().expect("hidden"), v.next().expect("logits"));
            } else if last {
                rows = self
                    .submit_read(s, &[(&b.x, (PAIR * h) as usize)])
                    .await?
                    .pop()
                    .expect("rows");
            } else {
                let acquire = async {
                    match next {
                        Some(g) => Ok::<_, LlmError>(Some(
                            self.w.lm.views_of(self.residency, self.backend, g).await?,
                        )),
                        None => Ok(None),
                    }
                };
                let (done, views) = futures::join!(s.submit_void(), acquire);
                done?;
                ahead = views?;
            }
            times.lm += t0.elapsed().as_secs_f64();
            let dt = t_group.elapsed().as_secs_f64();
            if group.start >= r {
                times.streamed += dt;
            } else {
                times.resident_ms += dt;
            }
        }
        let Some(tail) = tail else {
            return Ok(out);
        };
        // The next step's streamed layers start over the bus now, as many as
        // the stream window holds (pinned until used); any beyond it stream
        // with the one-group lookahead.
        let t0 = Instant::now();
        let mut held = 0;
        for g in streamed {
            held += g.len();
            if held > tail.window {
                break;
            }
            carry.push(self.w.lm.views_of(self.residency, self.backend, g).await?);
        }
        times.acquire += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut rows = Zeroizing::new(rows);
        let TailWork { cpu, norm, head } = &mut tail.work;
        cpu.step(&mut rows, pos as usize, &rope);
        let mut hid = vec![0f32; rows.len()];
        let mut logits = vec![0f32; PAIR as usize * HEAD_ROWS];
        cpu.head(&rows, norm, head, &mut hid, &mut logits);
        times.cpu += t0.elapsed().as_secs_f64();
        Ok((hid, logits))
    }

    /// The CPU tail for a generation: the last layers that neither stay
    /// resident nor are worth streaming (a decode step streams a layer's
    /// bytes over the bus; the CPU reads them from RAM faster), when the
    /// RAM budget holds them. Native only, base matrices only.
    async fn cpu_tail(
        &self,
        resident: usize,
        streamed: usize,
        ctx: usize,
    ) -> Result<Option<Tail>, LlmError> {
        let layers = self.w.lm.layer_count();
        let rest = layers - resident;
        if cfg!(target_arch = "wasm32") || rest == 0 {
            return Ok(None);
        }
        let layer: u64 = self
            .w
            .lm
            .weights_of(0..1)
            .iter()
            .map(|w| self.residency.storage_bytes(w.h))
            .sum();
        let kv = PAIR as u64 * 2 * ctx as u64 * LM.kv_width() as u64 * 4;
        let room = self.residency.budget().ram_bytes / 2;
        let fit = (room / (layer + kv).max(1)) as usize;
        let count = rest.saturating_sub(streamed).min(fit);
        if count == 0 {
            return Ok(None);
        }
        let first = layers - count;
        let mut host = Vec::with_capacity(count);
        for li in first..layers {
            match self
                .w
                .lm
                .host_layer(self.residency, self.backend, li)
                .await?
            {
                Some(l) => host.push(l),
                None => return Ok(None),
            }
        }
        let work = TailWork {
            cpu: CpuStack::new(
                LM,
                first,
                host,
                PAIR as usize,
                ctx,
                self.backend.mem_account().clone(),
            ),
            norm: self.w.lm.host_final_norm(self.backend).await?,
            head: CpuMat {
                fmt: self.w.head.fmt,
                bytes: host_bytes(self.residency, self.w.head.h).await?,
                n: HEAD_ROWS,
                k: LM.hidden as usize,
            },
        };
        Ok(Some(Tail {
            first,
            layers: count,
            window: streamed,
            work,
        }))
    }

    /// Copy the device caches of the tail's layers (rows `0..len`, a prefill
    /// that ran on the device) into the CPU caches.
    async fn tail_kv(&self, b: &Bufs, tail: &mut Tail, len: u32) -> Result<(), LlmError> {
        let bytes = len as u64 * LM.kv_width() as u64 * 2;
        for li in tail.first..tail.first + tail.layers {
            for (seq, cache) in b.lm_kv.iter().enumerate() {
                let k = Zeroizing::new(
                    self.backend
                        .read_buffer(cache[li][0].id(), 0, bytes)
                        .await?,
                );
                let v = Zeroizing::new(
                    self.backend
                        .read_buffer(cache[li][1].id(), 0, bytes)
                        .await?,
                );
                tail.work.cpu.load_kv(seq, li, 0, &k, &v);
            }
        }
        Ok(())
    }

    /// Submit `s` and read each `(buffer, f32 count)` after it: in stream
    /// order on an accelerator scope, else read back after the submit.
    async fn submit_read(
        &self,
        s: thinfer_core::workspace::BatchScope<'_, WgpuBackend>,
        reads: &[(&WsBuf<WgpuBackend>, usize)],
    ) -> Result<Vec<Vec<f32>>, LlmError> {
        if s.is_deferred() {
            let v = reads
                .iter()
                .map(|&(b, n)| Io::get_deferred(&s, b, n))
                .collect::<Result<Vec<_>, _>>()?;
            s.submit_void().await?;
            Ok(v)
        } else {
            s.submit_void().await?;
            let mut v = Vec::with_capacity(reads.len());
            for &(b, n) in reads {
                let bytes = self.backend.read_buffer(b.id(), 0, (n * 4) as u64).await?;
                v.push(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec());
            }
            Ok(v)
        }
    }

    /// One depth-decoder forward of `t` rows per sequence at `pos` from the
    /// unprojected rows `x`, then head `head` on the last rows; returns
    /// `(hidden [2, 4096], logits [2, 1024])`.
    #[allow(clippy::too_many_arguments)]
    async fn depth_step(
        &self,
        b: &Bufs,
        dv: &[GpuView<'_>],
        pv: &GpuView<'_>,
        hv: &GpuView<'_>,
        head: usize,
        x: &[f32],
        t: u32,
        pos: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), LlmError> {
        let h = DEPTH.hidden;
        let io = Io {
            backend: self.backend,
        };
        let rows: Vec<f32> = (0..PAIR)
            .flat_map(|_| (pos..pos + t).flat_map(|p| self.w.position(p).iter().copied()))
            .collect();
        let s = self.ws.batch();
        if self.on_accel() {
            s.accel_begin()?;
        }
        io.put(&s, &b.x, bytemuck::cast_slice(x))?;
        io.put(&s, &b.pos, bytemuck::cast_slice(&rows))?;
        let (xi, ps) = (
            s.import_copy(b.x.as_buf_ref()),
            s.import_copy(b.pos.as_buf_ref()),
        );
        // proj(row) + position, every row of both sequences.
        let y = s.alloc(act_bytes(PAIR * t, h))?;
        self.p.gemv(
            &s,
            mat(&s, pv, self.w.projection.fmt),
            Act::dense(xi, h),
            Act::dense(y, h),
            Some(ps),
            PAIR * t,
            h,
            h,
        )?;
        let last = s.import_copy(b.depth_last.as_buf_ref());
        let kv = [&b.depth_kv[0][..], &b.depth_kv[1][..]];
        self.w.depth.encode_seqs(
            &s,
            self.p,
            dv,
            &kv,
            None,
            y,
            t,
            &[pos, pos],
            last,
            Rows::Last,
            Mask::Causal,
        )?;
        let lg = s.import_copy(b.depth_logits.as_buf_ref());
        let n = ACOUSTIC_VOCAB as u32;
        self.p.gemv(
            &s,
            mat(&s, hv, self.w.heads[head].fmt),
            Act::dense(last, h),
            Act::dense(lg, n),
            None,
            PAIR,
            n,
            h,
        )?;
        s.recycle(y);
        let mut v = self
            .submit_read(
                s,
                &[
                    (&b.depth_last, (PAIR * h) as usize),
                    (&b.depth_logits, PAIR as usize * ACOUSTIC_VOCAB),
                ],
            )
            .await?
            .into_iter();
        Ok((v.next().expect("hidden"), v.next().expect("logits")))
    }

    /// The tables [`Self::depth_frame`] reads on the device.
    async fn depth_device(&self) -> Result<DepthDevice, LlmError> {
        let h = DEPTH.hidden as usize;
        let src = self.residency.source();
        let rows = (CODEBOOKS - 1) * ACOUSTIC_VOCAB;
        let mut table = Vec::with_capacity(rows * h * 2);
        let mut row = vec![0f32; h];
        for r in 0..rows {
            table_row(src, DEPTH_EMBED, r as u32, &mut row).await?;
            table.extend(
                row.iter()
                    .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()),
            );
        }
        let w = self.w.depth.host_final_norm(self.backend).await?;
        let scaled = |g: f32| w.iter().map(|v| v * g).collect::<Vec<f32>>();
        // Step 1 reads rows at positions 0, 1 per sequence; step k one row
        // at position k.
        let mut pos: Vec<f32> = Vec::with_capacity((4 + 2 * (CODEBOOKS - 2)) * h);
        for _ in 0..PAIR {
            pos.extend_from_slice(self.w.position(0));
            pos.extend_from_slice(self.w.position(1));
        }
        for k in 2..CODEBOOKS as u32 {
            for _ in 0..PAIR {
                pos.extend_from_slice(self.w.position(k));
            }
        }
        let ws = self.ws;
        Ok(DepthDevice {
            table: OwnedBuf::bytes(self.backend, &table)?,
            norm_c: OwnedBuf::f32s(self.backend, &scaled(AR_GUIDANCE))?,
            norm_u: OwnedBuf::f32s(self.backend, &scaled(1.0 - AR_GUIDANCE))?,
            pos: OwnedBuf::f32s(self.backend, &pos)?,
            mix: ws.alloc(act_bytes(1, DEPTH.hidden))?,
            logits: ws.alloc(act_bytes(1, ACOUSTIC_VOCAB as u32))?,
            uniform: ws.alloc(act_bytes(1, CODEBOOKS as u32))?,
            idx: ws.alloc(act_bytes(1, CODEBOOKS as u32))?,
            hid: ws.alloc(act_bytes(CODEBOOKS as u32, DEPTH.hidden))?,
        })
    }

    /// Codes 1..8 of a frame and their hiddens in one submit on the
    /// accelerator: each step's guided row (`u + g (c - u)` over the logits
    /// is the head over `g norm(c) + (1 - g) norm(u)`, the gains folded into
    /// the norm weights), the top-k draw with the host sampler's `uniforms`
    /// and arithmetic, and the next step's input embedding gathered by the
    /// drawn code. `x`: step 1's rows (`[hidden, embed(c0)]` per sequence).
    /// Returns `(codes 1..8, cond hiddens [7, 4096])`.
    #[allow(clippy::too_many_arguments)]
    async fn depth_frame(
        &self,
        b: &Bufs,
        dd: &DepthDevice,
        dv: &[GpuView<'_>],
        pv: &GpuView<'_>,
        hv: &[GpuView<'_>],
        x: &[f32],
        uniforms: &[f32],
    ) -> Result<(Vec<u32>, Vec<f32>), LlmError> {
        let h = DEPTH.hidden;
        let n = ACOUSTIC_VOCAB as u32;
        let io = Io {
            backend: self.backend,
        };
        let s = self.ws.batch();
        s.accel_begin()?;
        io.put(&s, &b.x, bytemuck::cast_slice(x))?;
        io.put(&s, &dd.uniform, bytemuck::cast_slice(uniforms))?;
        let xi = s.import_copy(b.x.as_buf_ref());
        let ps = s.import_copy(dd.pos.buf_ref());
        let table = s.import_copy(dd.table.buf_ref());
        let (nc, nu) = (
            s.import_copy(dd.norm_c.buf_ref()),
            s.import_copy(dd.norm_u.buf_ref()),
        );
        let mix = s.import_copy(dd.mix.as_buf_ref());
        let lg = s.import_copy(dd.logits.as_buf_ref());
        let un = s.import_copy(dd.uniform.as_buf_ref());
        let idx = s.import_copy(dd.idx.as_buf_ref());
        let hid = s.import_copy(dd.hid.as_buf_ref());
        let last = s.import_copy(b.depth_last.as_buf_ref());
        let kv = [&b.depth_kv[0][..], &b.depth_kv[1][..]];
        let row = act_bytes(1, h);
        let word = 4u64;
        let mut pos_row = 0u32;
        for k in 1..CODEBOOKS as u32 {
            let (t, pos) = if k == 1 { (2, 0) } else { (1, k) };
            let y = s.alloc(act_bytes(PAIR * t, h))?;
            let pr = s.subview(&ps, pos_row as u64 * row, (PAIR * t) as u64 * row);
            pos_row += PAIR * t;
            self.p.gemv(
                &s,
                mat(&s, pv, self.w.projection.fmt),
                Act::dense(xi, h),
                Act::dense(y, h),
                Some(pr),
                PAIR * t,
                h,
                h,
            )?;
            let xl = self.w.depth.encode_layers_seqs(
                &s,
                self.p,
                dv,
                &kv,
                None,
                y,
                t,
                &[pos, pos],
                0..self.w.depth.layer_count(),
                Mask::Causal,
            )?;
            // The frame hidden: the conditional row, final-normed.
            self.w
                .depth
                .final_norm_seqs(&s, self.p, xl, t, PAIR, last, Rows::Last)?;
            io.copy(&s, s.subview(&hid, (k - 1) as u64 * row, row), last, row)?;
            // The guided row.
            let eps = DEPTH.eps;
            let (c_last, u_last) = (t - 1, 2 * t - 1);
            self.p.rmsnorm(
                &s,
                Act::dense(xl, h).at(u_last * h),
                Some(nu),
                Act::dense(mix, h),
                None,
                1,
                h,
                eps,
            )?;
            self.p.rmsnorm(
                &s,
                Act::dense(xl, h).at(c_last * h),
                Some(nc),
                Act::dense(mix, h),
                Some(mix),
                1,
                h,
                eps,
            )?;
            let hk = (k - 1) as usize;
            self.p.gemv(
                &s,
                mat(&s, &hv[hk], self.w.heads[hk].fmt),
                Act::dense(mix, h),
                Act::dense(lg, n),
                None,
                1,
                n,
                h,
            )?;
            let id = s.subview(&idx, (k - 1) as u64 * word, word);
            self.p.sample_topk(
                &s,
                lg,
                n,
                AR_TOP_K as u32,
                1.0,
                s.subview(&un, (k - 1) as u64 * word, word),
                id,
            )?;
            if k < CODEBOOKS as u32 - 1 {
                // The next step's input, both sequences: this codebook's
                // embedding of the drawn code.
                let band = (k - 1) as u64 * ACOUSTIC_VOCAB as u64 * h as u64 * 2;
                let rows = s.subview(&table, band, ACOUSTIC_VOCAB as u64 * h as u64 * 2);
                for q in 0..PAIR as u64 {
                    self.p
                        .gather_row_bf16(&s, rows, id, h, s.subview(&xi, q * row, row))?;
                }
            }
            s.recycle(xl);
            s.recycle(y);
        }
        let codes = Io::get_deferred(&s, &dd.idx, CODEBOOKS - 1)?;
        let hidden = Io::get_deferred(&s, &dd.hid, (CODEBOOKS - 1) * h as usize)?;
        s.submit_void().await?;
        Ok((codes.iter().map(|c| c.to_bits()).collect(), hidden))
    }

    /// Whether every step runs on the accelerator's stream (its LLM kernels
    /// compiled): then streamed weights may come from the host tier.
    fn on_accel(&self) -> bool {
        self.backend.accelerator().is_some_and(|a| a.accepts_llm())
    }

    /// `(resident, streamed)` language-model layers: those kept on the
    /// device for the whole generation (as many as the VRAM budget holds
    /// after what is already live, the largest acquire's staging and a
    /// margin for per-submit scratch) and, unless every layer fits, a window
    /// of up to [`STREAM_WINDOW`] streamed each decode step, all of them
    /// copied in while the CPU tail of the step before runs.
    fn placement(&self) -> (usize, usize) {
        let layers = self.w.lm.layer_count();
        let layer: u64 = self
            .w
            .lm
            .weights_of(0..1)
            .iter()
            .map(|w| self.residency.storage_bytes(w.h))
            .sum();
        let used = self.backend.mem_account().vram_total_current();
        let free = self
            .residency
            .budget()
            .vram_bytes
            .saturating_sub(used + self.residency.staging_reserve_bytes() + SCRATCH_RESERVE);
        if free >= layers as u64 * layer {
            return (layers, 0);
        }
        let window = ((free / layer.max(1)) as usize).min(STREAM_WINDOW);
        let resident = (free.saturating_sub(window as u64 * layer) / layer.max(1)) as usize;
        (resident, window)
    }

    pub async fn generate(
        &self,
        spec: &ArSpec<'_>,
        sink: &mut dyn FrameSink,
    ) -> Result<ArOut, LlmError> {
        let [cond, uncond] = spec.text_ids;
        let len = cond.len() as u32;
        if len == 0 || uncond.len() != cond.len() {
            return Err(LlmError::Weights(
                "prompt rows must be non-empty and equal".into(),
            ));
        }
        let max_frames = spec.max_frames.min(MAX_FRAMES);
        let h = LM.hidden as usize;
        let src = self.residency.source();
        let b = self.bufs(len + max_frames as u32 + 1)?;
        let dv = self.views(&self.w.depth.weights()).await?;
        let mv = self.views(&[self.w.head, self.w.projection]).await?;
        let hv = self.views(&self.w.heads).await?;
        let placement = self.placement();
        let resident = self
            .w
            .lm
            .views_of(self.residency, self.backend, 0..placement.0)
            .await?;
        let ctx = (len + max_frames as u32 + 1) as usize;
        let resident_count = resident.len() / self.w.lm.per_layer().max(1);
        let mut tail = self.cpu_tail(resident_count, placement.1, ctx).await?;
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            resident = resident_count,
            stream_window = placement.1,
            cpu_layers = tail.as_ref().map_or(0, |t| t.layers),
            ctx,
            vram_used_mib = self.backend.mem_account().vram_total_current() >> 20,
            vram_budget_mib = self.residency.budget().vram_bytes >> 20,
            "music ar placement"
        );
        let mut carry = Vec::new();
        let mut times = ArTimes {
            resident: resident_count,
            cpu_layers: tail.as_ref().map_or(0, |t| t.layers),
            ..ArTimes::default()
        };
        let embed =
            async |table: &str, idx: u32, out: &mut [f32]| table_row(src, table, idx, out).await;

        // Prefill, CHUNK rows per sequence at a time.
        let mut row = vec![0f32; h];
        let (mut hid, mut logits) = (Vec::new(), Vec::new());
        let mut pos = 0u32;
        while pos < len {
            let t = CHUNK.min(len - pos);
            let mut x = Zeroizing::new(Vec::with_capacity((PAIR * t) as usize * h));
            for ids in [cond, uncond] {
                for &id in &ids[pos as usize..(pos + t) as usize] {
                    embed(LM_EMBED, id, &mut row).await?;
                    x.extend_from_slice(&row);
                }
            }
            (hid, logits) = self
                .lm_step(
                    &b, &mv[0], &resident, None, &mut carry, &x, t, pos, &mut times,
                )
                .await?;
            pos += t;
        }
        let prefill_last = hid.clone();
        // The prefill ran every layer on the device; the tail continues from
        // its caches.
        if let Some(tail) = tail.as_mut() {
            self.tail_kv(&b, tail, len).await?;
        }
        // Streamed layers come from page-locked host memory after their
        // first read (the resident ones never re-upload; the tail's, read
        // by the prefill only, take no copy).
        if self.on_accel() {
            self.residency
                .enable_host_tier(self.w.lm.weights().iter().map(|w| w.h));
        }

        let mut sampler = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_k: AR_TOP_K as u32,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: spec.seed,
        });
        // The depth decoder runs a frame per submit on the accelerator.
        let depth_dev = match self.on_accel() && !spec.host_depth {
            true => Some(self.depth_device().await?),
            false => None,
        };
        let mut codes: Zeroizing<Vec<[u32; CODEBOOKS]>> = Zeroizing::new(Vec::new());
        let mut head_taps = Vec::new();
        let mut frame_hidden = Zeroizing::new(vec![0f32; FRAME_HIDDEN]);
        for step in 0..=max_frames {
            if head_taps.len() < spec.tap_head {
                head_taps.push(logits.clone());
            }
            let forced = spec.force.map(|f| f.get(step));
            if let Some(None) = forced {
                break;
            }
            let c0 = match forced.flatten() {
                Some(f) => f[0],
                None => {
                    let j = sample_semantic(&mut logits, &mut sampler);
                    if j == 0 {
                        break;
                    }
                    j - (AUDIO_CODE_OFFSET - AUDIO_END)
                }
            };
            let mut frame = [0u32; CODEBOOKS];
            frame[0] = c0;
            frame_hidden[..h].copy_from_slice(&hid[..h]);

            // Depth decoder: [hidden, embed(c0)] at positions 0, 1, then one
            // code embedding per step.
            let mut e0 = vec![0f32; h];
            embed(LM_EMBED, c0 + AUDIO_CODE_OFFSET, &mut e0).await?;
            let mut x = Zeroizing::new(Vec::with_capacity(4 * h));
            for q in 0..PAIR as usize {
                x.extend_from_slice(&hid[q * h..(q + 1) * h]);
                x.extend_from_slice(&e0);
            }
            let t_depth = Instant::now();
            if let (Some(dd), None) = (depth_dev.as_ref(), forced.flatten()) {
                // The same draws the host path would take, in its order.
                let uniforms: Vec<f32> = (1..CODEBOOKS).map(|_| sampler.uniform()).collect();
                let (dc, dh) = self
                    .depth_frame(&b, dd, &dv, &mv[1], &hv, &x, &uniforms)
                    .await?;
                frame[1..].copy_from_slice(&dc);
                frame_hidden[h..].copy_from_slice(&dh);
            }
            for k in (1..CODEBOOKS).filter(|_| depth_dev.is_none() || forced.flatten().is_some()) {
                let (t, pos) = if k == 1 { (2, 0) } else { (1, k as u32) };
                let (dh, mut dl) = self
                    .depth_step(&b, &dv, &mv[1], &hv[k - 1], k - 1, &x, t, pos)
                    .await?;
                frame_hidden[k * h..(k + 1) * h].copy_from_slice(&dh[..h]);
                frame[k] = match forced.flatten() {
                    Some(f) => f[k],
                    None => sample_guided(&mut dl, ACOUSTIC_VOCAB, &mut sampler),
                };
                if k < CODEBOOKS - 1 {
                    let mut e = vec![0f32; h];
                    embed(
                        DEPTH_EMBED,
                        frame[k] + (k as u32 - 1) * ACOUSTIC_VOCAB as u32,
                        &mut e,
                    )
                    .await?;
                    x.clear();
                    x.extend_from_slice(&e);
                    x.extend_from_slice(&e);
                }
            }
            times.depth += t_depth.elapsed().as_secs_f64();
            if step > 0 {
                codes.push(frame);
                if !sink.frame(codes.len() - 1, &frame_hidden) {
                    return Err(LlmError::Weights("cancelled".into()));
                }
                if codes.len() >= max_frames {
                    break;
                }
            }

            // Feedback: the frame's embeddings, summed and scaled.
            let mut fb = Zeroizing::new(vec![0f32; h]);
            embed(LM_EMBED, frame[0] + AUDIO_CODE_OFFSET, &mut fb).await?;
            let mut e = vec![0f32; h];
            for (k, &c) in frame.iter().enumerate().skip(1) {
                embed(
                    DEPTH_EMBED,
                    c + (k as u32 - 1) * ACOUSTIC_VOCAB as u32,
                    &mut e,
                )
                .await?;
                fb.iter_mut().zip(&e).for_each(|(o, v)| *o += v);
            }
            let scale = (CODEBOOKS as f32).powf(-0.5);
            fb.iter_mut().for_each(|v| *v *= scale);
            let x = Zeroizing::new([&fb[..], &fb[..]].concat());
            (hid, logits) = self
                .lm_step(
                    &b,
                    &mv[0],
                    &resident,
                    tail.as_mut(),
                    &mut carry,
                    &x,
                    1,
                    pos,
                    &mut times,
                )
                .await?;
            pos += 1;
            times.frames += 1;
            if times.frames.is_multiple_of(50) {
                times.log();
            }
        }
        times.log();
        Ok(ArOut {
            codes,
            prefill_last,
            head_taps,
            times,
        })
    }
}

/// Guidance over a `[cond | uncond]` pair of `n` logits each, then a draw
/// from the top [`AR_TOP_K`]; returns the index.
fn sample_guided(pair: &mut [f32], n: usize, sampler: &mut Sampler) -> u32 {
    let (c, u) = pair.split_at_mut(n);
    for (ci, ui) in c.iter_mut().zip(u.iter()) {
        *ci = ui + (*ci - ui) * AR_GUIDANCE;
    }
    sampler.sample(c)
}

/// The semantic draw over the head's audio rows (`[cond | uncond]`): rows 1..5
/// (other special tokens) are masked, guidance is restricted to the
/// conditional row's top [`AR_TOP_K`], then a top-k draw. Returns the row (0 =
/// end of audio).
fn sample_semantic(pair: &mut [f32], sampler: &mut Sampler) -> u32 {
    let n = HEAD_ROWS;
    let specials = 1..(AUDIO_CODE_OFFSET - AUDIO_END) as usize;
    let (c, u) = pair.split_at_mut(n);
    for i in specials {
        c[i] = f32::NEG_INFINITY;
        u[i] = f32::NEG_INFINITY;
    }
    // The conditional row's k-th largest logit.
    let mut sorted: Vec<f32> = c.to_vec();
    let k = AR_TOP_K.min(n);
    sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let threshold = sorted[k - 1];
    for (ci, ui) in c.iter_mut().zip(u.iter()) {
        *ci = if *ci < threshold || ci.is_infinite() {
            f32::NEG_INFINITY
        } else {
            ui + (*ci - ui) * AR_GUIDANCE
        };
    }
    sampler.sample(c)
}
