//! A DAC-style waveform decoder (descript-audio-codec `Decoder`): an optional
//! k=1 input projection, a k=7 conv to `dim` channels, up blocks (Snake, a
//! transposed conv `k = 2s` by each rate, three residual units dilated
//! 1/3/9), Snake, a k=7 conv to the output channels, optionally tanh. Shared
//! by the MOSS-SoundEffect DAC VAE, the MiniMax Music 3 Flow-VAE decoder and
//! the ACE-Step Oobleck VAE decoder, which differ in widths, rates, Snake
//! form and tensor names ([`DacLayout`]).
//!
//! Runs f32 (weights too: compile the BigVGAN pipelines with
//! `WeightDtype::F32`) on the BigVGAN kernels, one submit per residual unit so
//! no submit grows with the clip. Convs must arrive weight-norm folded (each
//! `weight_g` / `weight_v` pair as one `weight`).

use thinfer_core::backend::{Backend, BufRef, WgpuBackend, WgpuError};
use thinfer_core::ops::ActDtype;
use thinfer_core::residency::{GpuView, ResidencyError, WeightHandle, WeightResidency};
use thinfer_core::weight::{WeightId, WeightReader, WeightSource, decode_into};
use thinfer_core::workspace::{Workspace, WsBuf};

use crate::common::bigvgan::{
    BigVganPipelines, Cl, accel_covers, add, conv_transpose1d, conv1d, persist_cl, snake_beta,
    snake1d,
};
use crate::common::loader::{LoadError, register_keep_f32};
use crate::common::seq::act_upload_bytes;

const DILATIONS: [u32; 3] = [1, 3, 9];

/// A part of the decoder, for [`DacLayout::names`] (`block` / `unit` count
/// from 0).
#[derive(Clone, Copy, Debug)]
pub enum DacPart {
    InProj,
    ConvIn,
    BlockSnake(usize),
    BlockUp(usize),
    UnitSnake1(usize, usize),
    UnitConv1(usize, usize),
    UnitSnake2(usize, usize),
    UnitConv2(usize, usize),
    SnakeOut,
    ConvOut,
}

/// How a decoder's Snakes read their parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnakeForm {
    /// DAC's `Snake1d`: `x + sin(a x)^2 / (a + eps)`, `alpha` raw (some
    /// are negative).
    Raw,
    /// Oobleck's: `x + sin(e^a x)^2 / (e^b + eps)`, log-scale `alpha` and
    /// `beta`.
    LogBeta,
}

/// One decoder's shape and tensor names.
pub struct DacLayout {
    /// Channels of the latent the decoder reads.
    pub latent: usize,
    /// The k=1 input projection's output channels, when there is one.
    pub in_proj: Option<usize>,
    /// Channels after the k=7 input conv.
    pub dim: usize,
    /// Upsampling strides; their product is the hop.
    pub rates: &'static [usize],
    /// Channels out of each up block (one per rate).
    pub widths: &'static [usize],
    /// Waveform channels out of the last conv.
    pub out_channels: usize,
    /// Whether the last conv has a bias.
    pub out_bias: bool,
    pub snake: SnakeForm,
    /// Whether the waveform goes through tanh.
    pub tanh: bool,
    /// The tensor stem of a part: convs add `.weight` / `.bias`, Snakes
    /// `.alpha` (and `.beta`).
    pub names: fn(DacPart) -> String,
}

#[derive(Debug)]
pub enum DacError<SE: core::fmt::Debug> {
    Wgpu(WgpuError),
    Load(LoadError),
    Residency(ResidencyError<SE, WgpuError>),
    Weight(String),
}

impl<SE: core::fmt::Debug> From<WgpuError> for DacError<SE> {
    fn from(e: WgpuError) -> Self {
        Self::Wgpu(e)
    }
}
impl<SE: core::fmt::Debug> From<LoadError> for DacError<SE> {
    fn from(e: LoadError) -> Self {
        Self::Load(e)
    }
}
impl<SE: core::fmt::Debug> From<ResidencyError<SE, WgpuError>> for DacError<SE> {
    fn from(e: ResidencyError<SE, WgpuError>) -> Self {
        Self::Residency(e)
    }
}

/// One conv layer: weights plus geometry. `transposed` convs carry their
/// `output_padding`.
struct Conv {
    weight: WeightHandle,
    /// `None`: no bias (zeros).
    bias: Option<WeightHandle>,
    cout: u32,
    k: u32,
    stride: u32,
    dilation: u32,
    pad: u32,
    transposed: Option<u32>,
}

impl Conv {
    fn plain<S: WeightSource>(
        res: &WeightResidency<S>,
        stem: &str,
        cout: usize,
        k: usize,
        dilation: u32,
    ) -> Result<Self, LoadError> {
        let mut c = Self::plain_no_bias(res, stem, cout, k, dilation)?;
        c.bias = Some(register_keep_f32(res, &WeightId(format!("{stem}.bias")))?);
        Ok(c)
    }

    fn plain_no_bias<S: WeightSource>(
        res: &WeightResidency<S>,
        stem: &str,
        cout: usize,
        k: usize,
        dilation: u32,
    ) -> Result<Self, LoadError> {
        Ok(Self {
            weight: register_keep_f32(res, &WeightId(format!("{stem}.weight")))?,
            bias: None,
            cout: cout as u32,
            k: k as u32,
            stride: 1,
            dilation,
            pad: dilation * (k as u32 - 1) / 2,
            transposed: None,
        })
    }

    /// `ConvTranspose1d(k = 2s, stride s, padding ceil(s/2), output_padding
    /// s % 2)`: exactly `s` samples out per sample in.
    fn up<S: WeightSource>(
        res: &WeightResidency<S>,
        stem: &str,
        cout: usize,
        s: usize,
    ) -> Result<Self, LoadError> {
        Ok(Self {
            weight: register_keep_f32(res, &WeightId(format!("{stem}.weight")))?,
            bias: Some(register_keep_f32(res, &WeightId(format!("{stem}.bias")))?),
            cout: cout as u32,
            k: 2 * s as u32,
            stride: s as u32,
            dilation: 1,
            pad: s.div_ceil(2) as u32,
            transposed: Some((s % 2) as u32),
        })
    }

    /// `Conv1d(k = 2s, stride s, padding ceil(s/2))`: one sample out per
    /// `s` in (an encoder's downsampling).
    fn down<S: WeightSource>(
        res: &WeightResidency<S>,
        stem: &str,
        cout: usize,
        s: usize,
    ) -> Result<Self, LoadError> {
        Ok(Self {
            weight: register_keep_f32(res, &WeightId(format!("{stem}.weight")))?,
            bias: Some(register_keep_f32(res, &WeightId(format!("{stem}.bias")))?),
            cout: cout as u32,
            k: 2 * s as u32,
            stride: s as u32,
            dilation: 1,
            pad: s.div_ceil(2) as u32,
            transposed: None,
        })
    }

    /// The weight and bias views; a bias-less conv reads `zeros` (at least
    /// `cout` f32 zeros).
    async fn acquire<'r, S: WeightSource>(
        &self,
        res: &'r WeightResidency<S>,
        backend: &WgpuBackend,
        pins: &mut Vec<GpuView<'r>>,
        zeros: BufRef,
    ) -> Result<(BufRef, BufRef), ResidencyError<S::Error, WgpuError>> {
        let w = res.acquire(self.weight, backend).await?;
        let wb = w.buf();
        pins.push(w);
        let bb = match self.bias {
            Some(h) => {
                let b = res.acquire(h, backend).await?;
                let r = b.buf();
                pins.push(b);
                r
            }
            None => zeros,
        };
        Ok((wb, bb))
    }

    fn run<'w>(
        &self,
        scope: &thinfer_core::workspace::BatchScope<'w, WgpuBackend>,
        pl: &BigVganPipelines,
        x: Cl<'w>,
        w: BufRef,
        b: BufRef,
    ) -> Result<Cl<'w>, WgpuError> {
        match self.transposed {
            Some(op) => conv_transpose1d(
                scope,
                pl,
                x,
                w,
                b,
                self.cout,
                self.k,
                self.stride,
                self.pad,
                op,
                1,
            ),
            None => conv1d(
                scope,
                pl,
                x,
                w,
                b,
                self.cout,
                self.k,
                self.stride,
                self.dilation,
                self.pad,
                1,
            ),
        }
    }
}

/// One Snake's per-channel parameters, as its [`SnakeForm`] reads them.
struct Snake {
    alpha: Vec<f32>,
    /// [`SnakeForm::LogBeta`] only.
    beta: Option<Vec<f32>>,
}

struct Unit {
    snake1: Snake,
    conv1: Conv,
    snake2: Snake,
    conv2: Conv,
}

struct Block {
    snake: Snake,
    up: Conv,
    units: Vec<Unit>,
}

pub struct DacDecoder {
    latent: usize,
    in_proj: Option<Conv>,
    conv_in: Conv,
    blocks: Vec<Block>,
    snake_out: Snake,
    conv_out: Conv,
    tanh: bool,
}

impl DacDecoder {
    pub async fn new<S: WeightSource>(
        residency: &WeightResidency<S>,
        layout: &DacLayout,
    ) -> Result<Self, DacError<S::Error>> {
        assert_eq!(
            layout.rates.len(),
            layout.widths.len(),
            "one width per rate"
        );
        let src = residency.source();
        let name = layout.names;
        let snake = async |part: DacPart| read_snake(src, &name(part), layout.snake).await;
        let in_proj = layout
            .in_proj
            .map(|c| Conv::plain(residency, &name(DacPart::InProj), c, 1, 1))
            .transpose()?;
        let conv_in = Conv::plain(residency, &name(DacPart::ConvIn), layout.dim, 7, 1)?;
        let mut blocks = Vec::with_capacity(layout.rates.len());
        for (i, (&s, &out)) in layout.rates.iter().zip(layout.widths).enumerate() {
            let mut units = Vec::with_capacity(DILATIONS.len());
            for (u, &dil) in DILATIONS.iter().enumerate() {
                units.push(Unit {
                    snake1: snake(DacPart::UnitSnake1(i, u)).await?,
                    conv1: Conv::plain(residency, &name(DacPart::UnitConv1(i, u)), out, 7, dil)?,
                    snake2: snake(DacPart::UnitSnake2(i, u)).await?,
                    conv2: Conv::plain(residency, &name(DacPart::UnitConv2(i, u)), out, 1, 1)?,
                });
            }
            blocks.push(Block {
                snake: snake(DacPart::BlockSnake(i)).await?,
                up: Conv::up(residency, &name(DacPart::BlockUp(i)), out, s)?,
                units,
            });
        }
        let out = &name(DacPart::ConvOut);
        let conv_out = if layout.out_bias {
            Conv::plain(residency, out, layout.out_channels, 7, 1)?
        } else {
            Conv::plain_no_bias(residency, out, layout.out_channels, 7, 1)?
        };
        Ok(Self {
            latent: layout.latent,
            in_proj,
            conv_in,
            blocks,
            snake_out: snake(DacPart::SnakeOut).await?,
            conv_out,
            tanh: layout.tanh,
        })
    }

    /// `[latent, frames]` latents to `[out_channels, frames * hop]` samples
    /// (channel-major).
    pub async fn decode<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        residency: &WeightResidency<S>,
        workspace: &Workspace<WgpuBackend>,
        pl: &BigVganPipelines,
        latent: &[f32],
    ) -> Result<Vec<f32>, DacError<S::Error>> {
        let frames = latent.len() / self.latent;
        let mut pins: Vec<GpuView> = Vec::new();
        let mut held: Vec<WsBuf<WgpuBackend>> = Vec::new();
        let mut upload = |v: &[f32]| -> Result<BufRef, WgpuError> {
            let buf = workspace.alloc((v.len() * 4) as u64)?;
            backend.write_buffer(buf.id(), 0, &act_upload_bytes(ActDtype::F32, v))?;
            let r = buf.as_buf_ref();
            held.push(buf);
            Ok(r)
        };
        let input = upload(latent)?;
        let zeros = upload(&vec![0.0; self.conv_out.cout as usize])?;
        let mut snake_bufs = |s: &Snake| -> Result<SnakeBufs, WgpuError> {
            Ok(SnakeBufs {
                alpha: upload(&s.alpha)?,
                beta: s.beta.as_deref().map(&mut upload).transpose()?,
            })
        };
        // With an accelerator covering the tower, every scope below runs on
        // it (its uploads land at each scope's `accel_begin` drain).
        let accel = accel_covers(&workspace.batch());
        let begin = |scope: &thinfer_core::workspace::BatchScope<'_, WgpuBackend>| {
            if accel {
                scope.accel_begin()?;
            }
            Ok::<(), WgpuError>(())
        };
        let proj = match &self.in_proj {
            Some(c) => Some((c, c.acquire(residency, backend, &mut pins, zeros).await?)),
            None => None,
        };
        let (w, b) = self
            .conv_in
            .acquire(residency, backend, &mut pins, zeros)
            .await?;
        let mut cur = {
            let scope = workspace.batch();
            begin(&scope)?;
            let mut y = Cl {
                buf: scope.import_copy(input),
                c: self.latent as u32,
                l: frames as u32,
            };
            if let Some((c, (pw, pb))) = proj {
                y = c.run(&scope, pl, y, pw, pb)?;
            }
            let y = self.conv_in.run(&scope, pl, y, w, b)?;
            let p = persist_cl(&scope, workspace, y)?;
            scope.submit_void().await?;
            p
        };
        for block in &self.blocks {
            let a = snake_bufs(&block.snake)?;
            let (w, b) = block
                .up
                .acquire(residency, backend, &mut pins, zeros)
                .await?;
            cur = {
                let scope = workspace.batch();
                begin(&scope)?;
                let x = cur.import(&scope);
                let y = a.run(&scope, pl, x)?;
                let y = block.up.run(&scope, pl, y, w, b)?;
                let p = persist_cl(&scope, workspace, y)?;
                scope.submit_void().await?;
                p
            };
            for unit in &block.units {
                let a1 = snake_bufs(&unit.snake1)?;
                let a2 = snake_bufs(&unit.snake2)?;
                let (w1, b1) = unit
                    .conv1
                    .acquire(residency, backend, &mut pins, zeros)
                    .await?;
                let (w2, b2) = unit
                    .conv2
                    .acquire(residency, backend, &mut pins, zeros)
                    .await?;
                cur = {
                    let scope = workspace.batch();
                    begin(&scope)?;
                    let x = cur.import(&scope);
                    let y = a1.run(&scope, pl, x)?;
                    let y = unit.conv1.run(&scope, pl, y, w1, b1)?;
                    let y = a2.run(&scope, pl, y)?;
                    let y = unit.conv2.run(&scope, pl, y, w2, b2)?;
                    let y = add(&scope, pl, y, x)?;
                    let p = persist_cl(&scope, workspace, y)?;
                    scope.submit_void().await?;
                    p
                };
            }
        }
        let a = snake_bufs(&self.snake_out)?;
        let (w, b) = self
            .conv_out
            .acquire(residency, backend, &mut pins, zeros)
            .await?;
        let mut out = {
            let scope = workspace.batch();
            begin(&scope)?;
            let x = cur.import(&scope);
            let y = a.run(&scope, pl, x)?;
            let y = self.conv_out.run(&scope, pl, y, w, b)?;
            let p = persist_cl(&scope, workspace, y)?;
            scope.submit_void().await?;
            p.read(backend).await?
        };
        if self.tanh {
            out.iter_mut().for_each(|v| *v = v.tanh());
        }
        drop(cur);
        workspace.drain_pool();
        drop(held);
        drop(pins);
        Ok(out)
    }
}

/// A part of an encoder, for [`DacEncoderLayout::names`] (`block` / `unit`
/// count from 0).
#[derive(Clone, Copy, Debug)]
pub enum DacEncPart {
    ConvIn,
    UnitSnake1(usize, usize),
    UnitConv1(usize, usize),
    UnitSnake2(usize, usize),
    UnitConv2(usize, usize),
    BlockSnake(usize),
    BlockDown(usize),
    SnakeOut,
    ConvOut,
}

/// One encoder's shape and tensor names: a k=7 conv from the waveform to
/// `dim` channels, down blocks (three residual units dilated 1/3/9, Snake, a
/// strided conv `k = 2s` to the block's width), Snake, a k=3 conv to `out`.
pub struct DacEncoderLayout {
    /// Waveform channels.
    pub channels: usize,
    pub dim: usize,
    /// Downsampling strides; their product is the hop.
    pub rates: &'static [usize],
    /// Channels out of each down block (one per rate).
    pub widths: &'static [usize],
    /// Channels out of the last conv.
    pub out: usize,
    pub snake: SnakeForm,
    pub names: fn(DacEncPart) -> String,
}

struct DownBlock {
    units: Vec<Unit>,
    snake: Snake,
    down: Conv,
}

/// The encoder (`OobleckEncoder`, DAC's `Encoder`).
pub struct DacEncoder {
    channels: usize,
    conv_in: Conv,
    blocks: Vec<DownBlock>,
    snake_out: Snake,
    conv_out: Conv,
}

impl DacEncoder {
    pub async fn new<S: WeightSource>(
        residency: &WeightResidency<S>,
        layout: &DacEncoderLayout,
    ) -> Result<Self, DacError<S::Error>> {
        assert_eq!(
            layout.rates.len(),
            layout.widths.len(),
            "one width per rate"
        );
        let src = residency.source();
        let name = layout.names;
        let snake = async |part: DacEncPart| read_snake(src, &name(part), layout.snake).await;
        let conv_in = Conv::plain(residency, &name(DacEncPart::ConvIn), layout.dim, 7, 1)?;
        let mut blocks = Vec::with_capacity(layout.rates.len());
        let mut width = layout.dim;
        for (i, (&s, &out)) in layout.rates.iter().zip(layout.widths).enumerate() {
            let mut units = Vec::with_capacity(DILATIONS.len());
            for (u, &dil) in DILATIONS.iter().enumerate() {
                units.push(Unit {
                    snake1: snake(DacEncPart::UnitSnake1(i, u)).await?,
                    conv1: Conv::plain(
                        residency,
                        &name(DacEncPart::UnitConv1(i, u)),
                        width,
                        7,
                        dil,
                    )?,
                    snake2: snake(DacEncPart::UnitSnake2(i, u)).await?,
                    conv2: Conv::plain(residency, &name(DacEncPart::UnitConv2(i, u)), width, 1, 1)?,
                });
            }
            blocks.push(DownBlock {
                units,
                snake: snake(DacEncPart::BlockSnake(i)).await?,
                down: Conv::down(residency, &name(DacEncPart::BlockDown(i)), out, s)?,
            });
            width = out;
        }
        Ok(Self {
            channels: layout.channels,
            conv_in,
            blocks,
            snake_out: snake(DacEncPart::SnakeOut).await?,
            conv_out: Conv::plain(residency, &name(DacEncPart::ConvOut), layout.out, 3, 1)?,
        })
    }

    /// `[channels, samples]` waveform (channel-major) to `[out, samples /
    /// hop]`.
    pub async fn encode<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        residency: &WeightResidency<S>,
        workspace: &Workspace<WgpuBackend>,
        pl: &BigVganPipelines,
        audio: &[f32],
    ) -> Result<Vec<f32>, DacError<S::Error>> {
        let samples = audio.len() / self.channels;
        let mut pins: Vec<GpuView> = Vec::new();
        let mut held: Vec<WsBuf<WgpuBackend>> = Vec::new();
        let mut upload = |v: &[f32]| -> Result<BufRef, WgpuError> {
            let buf = workspace.alloc((v.len() * 4) as u64)?;
            backend.write_buffer(buf.id(), 0, &act_upload_bytes(ActDtype::F32, v))?;
            let r = buf.as_buf_ref();
            held.push(buf);
            Ok(r)
        };
        let input = upload(audio)?;
        // Every conv here has a bias; the fallback is never read.
        let zeros = input;
        let mut snake_bufs = |s: &Snake| -> Result<SnakeBufs, WgpuError> {
            Ok(SnakeBufs {
                alpha: upload(&s.alpha)?,
                beta: s.beta.as_deref().map(&mut upload).transpose()?,
            })
        };
        let accel = accel_covers(&workspace.batch());
        let begin = |scope: &thinfer_core::workspace::BatchScope<'_, WgpuBackend>| {
            if accel {
                scope.accel_begin()?;
            }
            Ok::<(), WgpuError>(())
        };
        let (w, b) = self
            .conv_in
            .acquire(residency, backend, &mut pins, zeros)
            .await?;
        let mut cur = {
            let scope = workspace.batch();
            begin(&scope)?;
            let x = Cl {
                buf: scope.import_copy(input),
                c: self.channels as u32,
                l: samples as u32,
            };
            let y = self.conv_in.run(&scope, pl, x, w, b)?;
            let p = persist_cl(&scope, workspace, y)?;
            scope.submit_void().await?;
            p
        };
        for block in &self.blocks {
            for unit in &block.units {
                let a1 = snake_bufs(&unit.snake1)?;
                let a2 = snake_bufs(&unit.snake2)?;
                let (w1, b1) = unit
                    .conv1
                    .acquire(residency, backend, &mut pins, zeros)
                    .await?;
                let (w2, b2) = unit
                    .conv2
                    .acquire(residency, backend, &mut pins, zeros)
                    .await?;
                cur = {
                    let scope = workspace.batch();
                    begin(&scope)?;
                    let x = cur.import(&scope);
                    let y = a1.run(&scope, pl, x)?;
                    let y = unit.conv1.run(&scope, pl, y, w1, b1)?;
                    let y = a2.run(&scope, pl, y)?;
                    let y = unit.conv2.run(&scope, pl, y, w2, b2)?;
                    let y = add(&scope, pl, y, x)?;
                    let p = persist_cl(&scope, workspace, y)?;
                    scope.submit_void().await?;
                    p
                };
            }
            let a = snake_bufs(&block.snake)?;
            let (w, b) = block
                .down
                .acquire(residency, backend, &mut pins, zeros)
                .await?;
            cur = {
                let scope = workspace.batch();
                begin(&scope)?;
                let x = cur.import(&scope);
                let y = a.run(&scope, pl, x)?;
                let y = block.down.run(&scope, pl, y, w, b)?;
                let p = persist_cl(&scope, workspace, y)?;
                scope.submit_void().await?;
                p
            };
        }
        let a = snake_bufs(&self.snake_out)?;
        let (w, b) = self
            .conv_out
            .acquire(residency, backend, &mut pins, zeros)
            .await?;
        let out = {
            let scope = workspace.batch();
            begin(&scope)?;
            let x = cur.import(&scope);
            let y = a.run(&scope, pl, x)?;
            let y = self.conv_out.run(&scope, pl, y, w, b)?;
            let p = persist_cl(&scope, workspace, y)?;
            scope.submit_void().await?;
            p.read(backend).await?
        };
        workspace.drain_pool();
        Ok(out)
    }
}

/// A Snake's parameters of `form` at `stem`.
async fn read_snake<S: WeightSource>(
    src: &S,
    stem: &str,
    form: SnakeForm,
) -> Result<Snake, DacError<S::Error>> {
    let beta = match form {
        SnakeForm::Raw => None,
        SnakeForm::LogBeta => Some(read_host(src, &format!("{stem}.beta")).await?),
    };
    Ok(Snake {
        alpha: read_host(src, &format!("{stem}.alpha")).await?,
        beta,
    })
}

/// One Snake's uploaded parameters.
struct SnakeBufs {
    alpha: BufRef,
    beta: Option<BufRef>,
}

impl SnakeBufs {
    fn run<'w>(
        &self,
        scope: &thinfer_core::workspace::BatchScope<'w, WgpuBackend>,
        pl: &BigVganPipelines,
        x: Cl<'w>,
    ) -> Result<Cl<'w>, WgpuError> {
        match self.beta {
            Some(beta) => snake_beta(scope, pl, x, self.alpha, beta),
            None => snake1d(scope, pl, x, self.alpha),
        }
    }
}

/// A whole weight, decoded to host f32.
async fn read_host<S: WeightSource>(src: &S, name: &str) -> Result<Vec<f32>, DacError<S::Error>> {
    let err = |m: String| DacError::Weight(format!("{name}: {m}"));
    let id = WeightId(name.into());
    let enc = src
        .catalog()
        .get(&id)
        .and_then(|e| e.encoding)
        .ok_or_else(|| err("missing or undecodable".into()))?;
    let mut r = src.open(&id).await.map_err(|e| err(format!("{e:?}")))?;
    let mut bytes = vec![0u8; r.len() as usize];
    r.read_at(0, &mut bytes)
        .await
        .map_err(|e| err(format!("{e:?}")))?;
    let mut out = vec![0u8; bytes.len() * 2];
    let n = decode_into(enc, &bytes, &mut out).map_err(|e| err(format!("{e:?}")))?;
    Ok(out[..n]
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

#[cfg(test)]
mod tests {
    /// `k = 2s`, `pad = ceil(s/2)`, `output_padding = s % 2`: `L * s` out.
    #[test]
    fn up_convs_multiply_exactly() {
        for s in [8usize, 5, 4, 3, 2] {
            let (k, pad, op) = (2 * s, s.div_ceil(2), s % 2);
            for l in [1usize, 7, 1500] {
                assert_eq!((l - 1) * s + k - 2 * pad + op, l * s, "stride {s}");
            }
        }
    }
}
