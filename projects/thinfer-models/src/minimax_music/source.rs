//! How the five GGUF files become one weight source: each file's tensors
//! under its component's prefix (the files share bare names like
//! `norm.weight`), the depth decoder's names in the dense stack's HF
//! layout, and the language-model head's audio rows as a tensor of their
//! own (only those rows are ever read).

use std::collections::HashMap;

use thinfer_core::format::rows::{RowSlice, RowsError, RowsSource};
use thinfer_core::format::union::{MultiSource, RenamedSource};
use thinfer_core::weight::{WeightId, WeightSource};

use super::{AUDIO_CODE_OFFSET, AUDIO_END, SEMANTIC_VOCAB};

/// One of the checkpoint's files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    /// The global language model (`language_model`): HF names already.
    Lm,
    /// The RVQ depth decoder (`rvq_depth_decoder`).
    Depth,
    /// The condition encoder (`condition_encoder`).
    Cond,
    /// The flow-matching DiT (`transformer`).
    Dit,
    /// The Flow-VAE decoder (`vocoder`).
    Vae,
}

impl Component {
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Lm => "lm.",
            Self::Depth => "depth.",
            Self::Cond => "cond.",
            Self::Dit => "dit.",
            Self::Vae => "vae.",
        }
    }
}

/// The language model's layers (`DenseStack` HF prefix).
pub const LM_STACK: &str = "lm.model";
pub const LM_EMBED: &str = "lm.model.embed_tokens.weight";
/// The head rows from the end-of-audio token through the last semantic code.
pub const LM_HEAD_AUDIO: &str = "lm.head_audio.weight";
const LM_HEAD: &str = "lm.lm_head.weight";
/// Rows of [`LM_HEAD_AUDIO`]: row `r` scores token `AUDIO_END + r`.
pub const HEAD_ROWS: usize = (AUDIO_CODE_OFFSET - AUDIO_END) as usize + SEMANTIC_VOCAB;

/// The depth decoder's layers (`DenseStack` HF prefix) and its other tensors.
pub const DEPTH_STACK: &str = "depth";
pub const DEPTH_PROJECTION: &str = "depth.projection.weight";
pub const DEPTH_POSITIONS: &str = "depth.pos_embedding.weight";
pub const DEPTH_EMBED: &str = "depth.audio_embeddings.weight";

/// Head `i` (codebook `i + 1`) of the depth decoder.
pub fn depth_head(i: usize) -> String {
    format!("depth.audio_heads.{i}.weight")
}

/// `original -> renamed` for every tensor of `component`'s file.
pub fn renames<'a>(
    component: Component,
    names: impl IntoIterator<Item = &'a WeightId>,
) -> HashMap<WeightId, WeightId> {
    names
        .into_iter()
        .map(|id| {
            let name = match component {
                Component::Depth if id.0.starts_with("layers.") => depth_layer_name(&id.0),
                _ => id.0.clone(),
            };
            (
                id.clone(),
                WeightId(format!("{}{name}", component.prefix())),
            )
        })
        .collect()
}

/// A depth-decoder layer tensor in the dense stack's HF names
/// (`layers.N.attn.to_q.weight` -> `layers.N.self_attn.q_proj.weight`).
fn depth_layer_name(name: &str) -> String {
    const MAP: [(&str, &str); 7] = [
        (".attn.to_q.", ".self_attn.q_proj."),
        (".attn.to_k.", ".self_attn.k_proj."),
        (".attn.to_v.", ".self_attn.v_proj."),
        (".attn.to_out.", ".self_attn.o_proj."),
        (".gate_proj.", ".mlp.gate_proj."),
        (".up_proj.", ".mlp.up_proj."),
        (".down_proj.", ".mlp.down_proj."),
    ];
    for (from, to) in MAP {
        if name.contains(from) {
            return name.replacen(from, to, 1);
        }
    }
    name.to_string()
}

/// The composed source: every file under its prefix, one catalog, the
/// head's audio rows published as [`LM_HEAD_AUDIO`].
pub type Composed<S> = RowsSource<MultiSource<RenamedSource<S>>>;

/// Compose the five files (`files` in [`Component`] order: language model,
/// depth decoder, condition encoder, DiT, Flow-VAE decoder).
pub fn compose<S: WeightSource>(files: [S; 5]) -> Result<Composed<S>, RowsError> {
    const ORDER: [Component; 5] = [
        Component::Lm,
        Component::Depth,
        Component::Cond,
        Component::Dit,
        Component::Vae,
    ];
    let shards = files
        .into_iter()
        .zip(ORDER)
        .map(|(src, c)| {
            let map = renames(c, src.catalog().entries.keys());
            RenamedSource::new(src, map)
        })
        .collect();
    let mut slices = vec![head_slice()];
    slices.extend(ff_in_slices());
    RowsSource::new(MultiSource::new(shards), &slices)
}

/// DiT blocks.
pub const DIT_LAYERS: usize = 36;
/// The DiT's feed-forward width (each half of `ff_in`).
pub const DIT_FF: usize = 8192;

/// DiT block `i`'s tensor `name` (`dit.transformer_blocks.{i}.{name}`).
pub fn dit_block(i: usize, name: &str) -> String {
    format!("dit.transformer_blocks.{i}.{name}")
}

/// Which half of a DiT block's `ff_in` (`[value | gate]` rows, the reference's
/// `chunk(2)` order: `value * silu(gate)`).
#[derive(Clone, Copy, Debug)]
pub enum FfHalf {
    Value,
    Gate,
}

/// The id of one half of block `i`'s `ff_in` `part` (`weight` or `bias`).
pub fn ff_in_half(i: usize, half: FfHalf, part: &str) -> String {
    let h = match half {
        FfHalf::Value => "value",
        FfHalf::Gate => "gate",
    };
    dit_block(i, &format!("ff_in.{h}.{part}"))
}

/// Every DiT block's `ff_in` weight and bias split into its two halves (two
/// plain linears and the shared SiLU-gate kernel, no fused-layout variant).
fn ff_in_slices() -> Vec<RowSlice> {
    let mut v = Vec::with_capacity(DIT_LAYERS * 4);
    for i in 0..DIT_LAYERS {
        for part in ["weight", "bias"] {
            let base = WeightId(dit_block(i, &format!("ff_in.{part}")));
            for (half, rows) in [
                (FfHalf::Value, 0..DIT_FF),
                (FfHalf::Gate, DIT_FF..2 * DIT_FF),
            ] {
                v.push(RowSlice {
                    id: WeightId(ff_in_half(i, half, part)),
                    base: base.clone(),
                    rows,
                });
            }
        }
    }
    v
}

/// The head's audio rows as [`LM_HEAD_AUDIO`].
pub fn head_slice() -> RowSlice {
    let start = AUDIO_END as usize;
    RowSlice {
        id: WeightId(LM_HEAD_AUDIO.into()),
        base: WeightId(LM_HEAD.into()),
        rows: start..start + HEAD_ROWS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_land_where_the_stacks_look() {
        let ids: Vec<WeightId> = [
            "layers.2.attn.to_out.weight",
            "layers.0.gate_proj.weight",
            "layers.3.input_layernorm.weight",
            "norm.weight",
            "audio_heads.6.weight",
        ]
        .map(|s| WeightId(s.into()))
        .into();
        let r = renames(Component::Depth, &ids);
        let got = |s: &str| r[&WeightId(s.into())].0.clone();
        assert_eq!(
            got("layers.2.attn.to_out.weight"),
            "depth.layers.2.self_attn.o_proj.weight"
        );
        assert_eq!(
            got("layers.0.gate_proj.weight"),
            "depth.layers.0.mlp.gate_proj.weight"
        );
        assert_eq!(
            got("layers.3.input_layernorm.weight"),
            "depth.layers.3.input_layernorm.weight"
        );
        assert_eq!(got("norm.weight"), "depth.norm.weight");
        assert_eq!(got("audio_heads.6.weight"), depth_head(6));
        let lm = renames(Component::Lm, &[WeightId("model.norm.weight".into())]);
        assert_eq!(lm.values().next().unwrap().0, "lm.model.norm.weight");
        // End-of-audio, four other specials, then the 16384 semantic codes.
        assert_eq!(HEAD_ROWS, 5 + 16_384);
    }
}
