//! The DAC VAE decoder (`vae_128d_48k.pth`, `DAC(continuous=True)`) as a
//! [`DacLayout`]: `post_quant_conv` (k=1), a k=7 conv to 2048 channels, five
//! up blocks by the rates 8/5/4/3/2. The checkpoint's convs are weight-normed:
//! serve it through
//! [`WeightNormSource`](crate::common::weight_norm::WeightNormSource), which
//! folds each `weight_g` / `weight_v` pair into `weight`.

pub use crate::common::dac::{DacDecoder, DacError};
use crate::common::dac::{DacLayout, DacPart, SnakeForm};

use super::LATENT_CH;

/// Where the checkpoint's tensors sit: `torch.save({"state_dict": ..,
/// "metadata": ..})`, flattened with dots.
pub const PREFIX: &str = "state_dict.";
/// Upsampling strides (`decoder_rates`); their product is the hop.
pub const RATES: [usize; 5] = [8, 5, 4, 3, 2];
/// Each up block halves the channels.
const WIDTHS: [usize; 5] = [1024, 512, 256, 128, 64];

pub static LAYOUT: DacLayout = DacLayout {
    latent: LATENT_CH,
    in_proj: Some(LATENT_CH),
    dim: 2048,
    rates: &RATES,
    widths: &WIDTHS,
    out_channels: 1,
    out_bias: true,
    snake: SnakeForm::Raw,
    tanh: true,
    names,
};

/// `decoder.model.{1..=5}.block` are the up blocks (`.0` Snake, `.1` the
/// transposed conv, `.{2,3,4}.block` the residual units: Snake, conv, Snake,
/// conv), then the out Snake and conv.
fn names(part: DacPart) -> String {
    let m = |i: usize| format!("{PREFIX}decoder.model.{i}");
    let unit = |b: usize, u: usize, j: usize| format!("{}.block.{}.block.{j}", m(b + 1), u + 2);
    let last = RATES.len() + 1;
    match part {
        DacPart::InProj => format!("{PREFIX}post_quant_conv"),
        DacPart::ConvIn => m(0),
        DacPart::BlockSnake(b) => format!("{}.block.0", m(b + 1)),
        DacPart::BlockUp(b) => format!("{}.block.1", m(b + 1)),
        DacPart::UnitSnake1(b, u) => unit(b, u, 0),
        DacPart::UnitConv1(b, u) => unit(b, u, 1),
        DacPart::UnitSnake2(b, u) => unit(b, u, 2),
        DacPart::UnitConv2(b, u) => unit(b, u, 3),
        DacPart::SnakeOut => m(last),
        DacPart::ConvOut => m(last + 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moss_sfx::HOP;

    #[test]
    fn rates_make_the_hop() {
        assert_eq!(RATES.iter().product::<usize>(), HOP);
    }

    /// The names the old hand-written loader used.
    #[test]
    fn names_match_the_checkpoint() {
        assert_eq!(names(DacPart::InProj), "state_dict.post_quant_conv");
        assert_eq!(names(DacPart::ConvIn), "state_dict.decoder.model.0");
        assert_eq!(
            names(DacPart::BlockUp(2)),
            "state_dict.decoder.model.3.block.1"
        );
        assert_eq!(
            names(DacPart::UnitConv2(0, 1)),
            "state_dict.decoder.model.1.block.3.block.3"
        );
        assert_eq!(names(DacPart::SnakeOut), "state_dict.decoder.model.6");
        assert_eq!(names(DacPart::ConvOut), "state_dict.decoder.model.7");
    }
}
