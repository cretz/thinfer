//! How the checkpoint's files become one weight source: each file's tensors
//! under its component's prefix (the files share bare names like
//! `norm.weight` and `decoder.*`), the VAE's weight-normed convs folded.

use std::collections::HashMap;

use thinfer_core::format::union::{MultiSource, RenamedSource, UnionSource};
use thinfer_core::weight::{WeightId, WeightSource};

use crate::common::weight_norm::WeightNormSource;

/// One of the checkpoint's files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    /// The DiT with its condition encoders (`acestep-v15-turbo`, or XL's).
    Dit,
    /// The caption encoder (Qwen3-Embedding-0.6B).
    Text,
    /// The 5 Hz planning LM.
    Lm,
    /// The Oobleck VAE.
    Vae,
}

impl Component {
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Dit => "dit.",
            Self::Text => "text.",
            Self::Lm => "lm.",
            Self::Vae => "vae.",
        }
    }
}

/// The caption encoder's layers (`DenseStack` HF prefix) and embeddings.
pub const TEXT_STACK: &str = "text";
pub const TEXT_EMBED: &str = "text.embed_tokens.weight";

/// `original -> prefixed` for every tensor of `component`'s file.
pub fn renames<'a>(
    component: Component,
    names: impl IntoIterator<Item = &'a WeightId>,
) -> HashMap<WeightId, WeightId> {
    names
        .into_iter()
        .map(|id| {
            (
                id.clone(),
                WeightId(format!("{}{}", component.prefix(), id.0)),
            )
        })
        .collect()
}

fn renamed<S: WeightSource>(src: S, c: Component) -> RenamedSource<S> {
    let map = renames(c, src.catalog().entries.keys());
    RenamedSource::new(src, map)
}

/// The composed source: the safetensors files under their prefixes, the VAE
/// (an f32 network over a bf16 file) with its weight-norm pairs folded and
/// every other tensor widened to f32.
pub type Composed<S> =
    UnionSource<MultiSource<RenamedSource<S>>, WeightNormSource<RenamedSource<S>>>;

/// Compose the DiT's file(s), caption encoder
/// and VAE files, and the planning LM's when a song uses it.
pub fn compose<S: WeightSource>(dit: Vec<S>, text: S, vae: S, lm: Option<S>) -> Composed<S> {
    let mut shards: Vec<_> = dit
        .into_iter()
        .map(|d| renamed(d, Component::Dit))
        .collect();
    shards.push(renamed(text, Component::Text));
    if let Some(lm) = lm {
        shards.push(renamed(lm, Component::Lm));
    }
    UnionSource::new(
        MultiSource::new(shards),
        WeightNormSource::widened(renamed(vae, Component::Vae)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_land_under_their_component() {
        let ids = [WeightId("layers.3.self_attn.q_proj.weight".into())];
        let r = renames(Component::Text, &ids);
        assert_eq!(
            r[&ids[0]].0,
            format!("{TEXT_STACK}.layers.3.self_attn.q_proj.weight")
        );
        let e = [WeightId("embed_tokens.weight".into())];
        assert_eq!(renames(Component::Text, &e)[&e[0]].0, TEXT_EMBED);
        let d = [WeightId("decoder.proj_in.1.weight".into())];
        assert_eq!(
            renames(Component::Dit, &d)[&d[0]].0,
            "dit.decoder.proj_in.1.weight"
        );
    }
}
