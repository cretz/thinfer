//! The Oobleck VAE decoder (`AutoencoderOobleck.decoder`) as a [`DacLayout`]:
//! a k=7 conv from the 64 latent channels to 2048, up blocks by 10/6/4/4/2
//! (the last keeps 128 channels), Snake with log-scale `alpha` / `beta`, a
//! bias-free k=7 conv to stereo. No tanh. Decoded in overlapping windows
//! whose overlap is discarded (the reference's `tiled_decode`), so memory
//! stays flat with the song's length.

use thinfer_core::backend::WgpuBackend;
use thinfer_core::residency::WeightResidency;
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::Workspace;

use super::{AceError, LATENT_DIM, LATENT_HOP, SAMPLE_RATE, err};
use crate::common::bigvgan::BigVganPipelines;
use crate::common::dac::{
    DacDecoder, DacEncPart, DacEncoder, DacEncoderLayout, DacLayout, DacPart, SnakeForm,
};
use crate::wan::pipeline::gaussian_noise;

const RATES: [usize; 5] = [10, 6, 4, 4, 2];
const WIDTHS: [usize; 5] = [1024, 512, 256, 128, 128];

pub static LAYOUT: DacLayout = DacLayout {
    latent: LATENT_DIM,
    in_proj: None,
    dim: 2048,
    rates: &RATES,
    widths: &WIDTHS,
    out_channels: 2,
    out_bias: false,
    snake: SnakeForm::LogBeta,
    tanh: false,
    names,
};

fn names(part: DacPart) -> String {
    let b = |i: usize| format!("vae.decoder.block.{i}");
    let u = |i: usize, j: usize| format!("{}.res_unit{}", b(i), j + 1);
    match part {
        DacPart::InProj => unreachable!("Oobleck has no input projection"),
        DacPart::ConvIn => "vae.decoder.conv1".into(),
        DacPart::BlockSnake(i) => format!("{}.snake1", b(i)),
        DacPart::BlockUp(i) => format!("{}.conv_t1", b(i)),
        DacPart::UnitSnake1(i, j) => format!("{}.snake1", u(i, j)),
        DacPart::UnitConv1(i, j) => format!("{}.conv1", u(i, j)),
        DacPart::UnitSnake2(i, j) => format!("{}.snake2", u(i, j)),
        DacPart::UnitConv2(i, j) => format!("{}.conv2", u(i, j)),
        DacPart::SnakeOut => "vae.decoder.snake1".into(),
        DacPart::ConvOut => "vae.decoder.conv2".into(),
    }
}

/// The encoder (`AutoencoderOobleck.encoder`): a k=7 conv from stereo to
/// 128 channels, down blocks by 2/4/4/6/10 to 2048, a k=3 conv to the
/// posterior's 64 means and 64 scales.
pub static ENCODER: DacEncoderLayout = DacEncoderLayout {
    channels: 2,
    dim: 128,
    rates: &ENC_RATES,
    widths: &ENC_WIDTHS,
    out: 2 * LATENT_DIM,
    snake: SnakeForm::LogBeta,
    names: enc_names,
};

const ENC_RATES: [usize; 5] = [2, 4, 4, 6, 10];
const ENC_WIDTHS: [usize; 5] = [128, 256, 512, 1024, 2048];

fn enc_names(part: DacEncPart) -> String {
    let b = |i: usize| format!("vae.encoder.block.{i}");
    let u = |i: usize, j: usize| format!("{}.res_unit{}", b(i), j + 1);
    match part {
        DacEncPart::ConvIn => "vae.encoder.conv1".into(),
        DacEncPart::UnitSnake1(i, j) => format!("{}.snake1", u(i, j)),
        DacEncPart::UnitConv1(i, j) => format!("{}.conv1", u(i, j)),
        DacEncPart::UnitSnake2(i, j) => format!("{}.snake2", u(i, j)),
        DacEncPart::UnitConv2(i, j) => format!("{}.conv2", u(i, j)),
        DacEncPart::BlockSnake(i) => format!("{}.snake1", b(i)),
        DacEncPart::BlockDown(i) => format!("{}.conv1", b(i)),
        DacEncPart::SnakeOut => "vae.encoder.snake1".into(),
        DacEncPart::ConvOut => "vae.encoder.conv2".into(),
    }
}

/// Encode windows (the reference's on an 8 GB card): 15 s, 2 s of context
/// on each side dropped.
const ENC_CHUNK: usize = 15 * SAMPLE_RATE as usize;
const ENC_OVERLAP: usize = 2 * SAMPLE_RATE as usize;

/// Decode windows: `core` frames kept from each, `overlap` frames of
/// context decoded on each side and dropped.
#[derive(Clone, Copy, Debug)]
pub struct Tiling {
    pub core: usize,
    pub overlap: usize,
}

impl Tiling {
    /// The reference's windows on an 8 GB card (128-frame chunks, the
    /// overlap halved to 32 to leave a core).
    pub const REFERENCE: Self = Self {
        core: 64,
        overlap: 32,
    };
    pub const DEFAULT: Self = Self {
        core: 256,
        overlap: 64,
    };
}

pub struct Vae {
    decoder: DacDecoder,
    encoder: DacEncoder,
}

impl Vae {
    pub async fn new<S: WeightSource>(res: &WeightResidency<S>) -> Result<Self, AceError> {
        Ok(Self {
            decoder: DacDecoder::new(res, &LAYOUT).await.map_err(err)?,
            encoder: DacEncoder::new(res, &ENCODER).await.map_err(err)?,
        })
    }

    /// `[left | right]` planar 48 kHz audio (`samples` a multiple of the
    /// hop) to latents `[samples / hop, LATENT_DIM]`, sampled from the
    /// posterior (`mean + (softplus(scale) + 1e-4) * noise`, the noise from
    /// `seed` per frame).
    pub async fn encode<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        pl: &BigVganPipelines,
        planar: &[f32],
        seed: u64,
    ) -> Result<zeroize::Zeroizing<Vec<f32>>, AceError> {
        let samples = planar.len() / 2;
        let frames = samples / LATENT_HOP;
        let windows = if samples <= ENC_CHUNK {
            vec![(0..samples, 0..samples)]
        } else {
            let stride = ENC_CHUNK - 2 * ENC_OVERLAP;
            (0..samples.div_ceil(stride))
                .map(|i| {
                    let core = i * stride..((i + 1) * stride).min(samples);
                    let win = core.start.saturating_sub(ENC_OVERLAP)
                        ..(core.end + ENC_OVERLAP).min(samples);
                    (core, win)
                })
                .collect()
        };
        let out_ch = 2 * LATENT_DIM;
        let mut post = zeroize::Zeroizing::new(vec![0f32; frames * out_ch]);
        for (core, win) in windows {
            let n = win.len();
            let mut x = zeroize::Zeroizing::new(Vec::with_capacity(2 * n));
            x.extend_from_slice(&planar[win.clone()]);
            x.extend_from_slice(&planar[samples + win.start..samples + win.end]);
            let y = zeroize::Zeroizing::new(
                self.encoder
                    .encode(backend, res, ws, pl, &x)
                    .await
                    .map_err(err)?,
            );
            let len = n / LATENT_HOP;
            let skip = (core.start - win.start) / LATENT_HOP;
            let f0 = core.start / LATENT_HOP;
            let keep = (core.end / LATENT_HOP).min(frames) - f0;
            for f in 0..keep {
                for c in 0..out_ch {
                    post[(f0 + f) * out_ch + c] = y[c * len + skip + f];
                }
            }
        }
        let noise = gaussian_noise(frames * LATENT_DIM, seed ^ 0xACE5_7E9F_0000_0002);
        let mut lat = zeroize::Zeroizing::new(vec![0f32; frames * LATENT_DIM]);
        for f in 0..frames {
            for c in 0..LATENT_DIM {
                let mean = post[f * out_ch + c];
                let scale = post[f * out_ch + LATENT_DIM + c];
                let softplus = if scale > 20.0 {
                    scale
                } else {
                    scale.exp().ln_1p()
                };
                lat[f * LATENT_DIM + c] = mean + (softplus + 1e-4) * noise[f * LATENT_DIM + c];
            }
        }
        Ok(lat)
    }

    /// `[frames, LATENT_DIM]` latents to `[left, right]` samples at 48 kHz,
    /// window by window (`window(done, of)` after each; `false` stops).
    #[allow(clippy::too_many_arguments)]
    pub async fn decode<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        pl: &BigVganPipelines,
        latents: &[f32],
        tiling: Tiling,
        window: &mut dyn FnMut(usize, usize) -> bool,
    ) -> Result<[Vec<f32>; 2], AceError> {
        let frames = latents.len() / LATENT_DIM;
        let windows = frames.div_ceil(tiling.core);
        let mut out = [
            Vec::with_capacity(frames * LATENT_HOP),
            Vec::with_capacity(frames * LATENT_HOP),
        ];
        for i in 0..windows {
            let core = i * tiling.core..((i + 1) * tiling.core).min(frames);
            let win =
                core.start.saturating_sub(tiling.overlap)..(core.end + tiling.overlap).min(frames);
            let n = win.len();
            // Channel-major window.
            let mut x = zeroize::Zeroizing::new(vec![0f32; n * LATENT_DIM]);
            for (r, f) in win.clone().enumerate() {
                for c in 0..LATENT_DIM {
                    x[c * n + r] = latents[f * LATENT_DIM + c];
                }
            }
            let wav = zeroize::Zeroizing::new(
                self.decoder
                    .decode(backend, res, ws, pl, &x)
                    .await
                    .map_err(err)?,
            );
            let len = n * LATENT_HOP;
            let keep = (core.start - win.start) * LATENT_HOP..(core.end - win.start) * LATENT_HOP;
            for (ch, o) in out.iter_mut().enumerate() {
                o.extend_from_slice(&wav[ch * len..(ch + 1) * len][keep.clone()]);
            }
            if !window(i + 1, windows) {
                return Err(AceError::Cancelled);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_make_the_hop_and_names_match() {
        assert_eq!(RATES.iter().product::<usize>(), LATENT_HOP);
        assert_eq!(
            names(DacPart::UnitConv2(4, 2)),
            "vae.decoder.block.4.res_unit3.conv2"
        );
        assert_eq!(names(DacPart::ConvOut), "vae.decoder.conv2");
    }
}
