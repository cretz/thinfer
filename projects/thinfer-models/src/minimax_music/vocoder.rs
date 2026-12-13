//! The Flow-VAE decoder (`MiniMaxMusic3Vocoder`), a DAC decoder over 64
//! latent channels: the 128-channel latent is the two stereo channels'
//! streams side by side (`reshape(batch * 2, 64, length)`), each decoded on
//! its own. 512 samples per latent frame at 44.1 kHz.

use thinfer_core::backend::WgpuBackend;
use thinfer_core::residency::WeightResidency;
use thinfer_core::weight::WeightSource;
use thinfer_core::workspace::Workspace;

use super::dit::LATENT;
use crate::common::bigvgan::BigVganPipelines;
pub use crate::common::dac::DacError;
use crate::common::dac::{DacDecoder, DacLayout, DacPart, SnakeForm};

/// Latent channels per stereo channel.
const STREAM: usize = LATENT as usize / 2;
const RATES: [usize; 4] = [8, 8, 4, 2];
/// Each up block halves the channels.
const WIDTHS: [usize; 4] = [768, 384, 192, 96];

pub static LAYOUT: DacLayout = DacLayout {
    latent: STREAM,
    in_proj: Some(1024),
    dim: 1536,
    rates: &RATES,
    widths: &WIDTHS,
    out_channels: 1,
    out_bias: true,
    snake: SnakeForm::Raw,
    tanh: true,
    names,
};

fn names(part: DacPart) -> String {
    let b = |i: usize| format!("vae.blocks.{i}");
    let u = |i: usize, j: usize| format!("{}.res_unit{}", b(i), j + 1);
    match part {
        DacPart::InProj => "vae.dec_in_proj".into(),
        DacPart::ConvIn => "vae.conv_in".into(),
        DacPart::BlockSnake(i) => format!("{}.snake1", b(i)),
        DacPart::BlockUp(i) => format!("{}.conv_t1", b(i)),
        DacPart::UnitSnake1(i, j) => format!("{}.snake1", u(i, j)),
        DacPart::UnitConv1(i, j) => format!("{}.conv1", u(i, j)),
        DacPart::UnitSnake2(i, j) => format!("{}.snake2", u(i, j)),
        DacPart::UnitConv2(i, j) => format!("{}.conv2", u(i, j)),
        DacPart::SnakeOut => "vae.snake_out".into(),
        DacPart::ConvOut => "vae.conv_out".into(),
    }
}

pub struct Vocoder(DacDecoder);

impl Vocoder {
    pub async fn new<S: WeightSource>(
        res: &WeightResidency<S>,
    ) -> Result<Self, DacError<S::Error>> {
        Ok(Self(DacDecoder::new(res, &LAYOUT).await?))
    }

    /// `[128, frames]` latents (channel-major) to `[left, right]` samples.
    pub async fn decode<S: WeightSource>(
        &self,
        backend: &WgpuBackend,
        res: &WeightResidency<S>,
        ws: &Workspace<WgpuBackend>,
        pl: &BigVganPipelines,
        latent: &[f32],
    ) -> Result<[Vec<f32>; 2], DacError<S::Error>> {
        let half = latent.len() / 2;
        let left = self.0.decode(backend, res, ws, pl, &latent[..half]).await?;
        let right = self.0.decode(backend, res, ws, pl, &latent[half..]).await?;
        Ok([left, right])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::minimax_music::LATENT_HOP;

    #[test]
    fn rates_make_the_hop_and_names_match() {
        assert_eq!(RATES.iter().product::<usize>(), LATENT_HOP);
        assert_eq!(
            names(DacPart::UnitConv2(3, 2)),
            "vae.blocks.3.res_unit3.conv2"
        );
        assert_eq!(names(DacPart::BlockUp(0)), "vae.blocks.0.conv_t1");
    }
}
