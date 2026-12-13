//! The LLM2Vec text encoder's weights: the Meta-Llama-3-8B-Instruct GGUF with
//! llama.cpp's q/k row permutation undone, plus the two LLM2Vec LoRAs (MNTP,
//! then supervised) served as runtime adapters beside it.
//!
//! llama.cpp's converter permutes every Llama `attn_q` / `attn_k` so GGML's
//! interleaved rope applies: per head, HF row `j * half + i` lands at GGUF row
//! `2 * i + j` (`j` in {0, 1}, `i < half`). Our rope is NeoX (half-split) and
//! the LoRAs are in HF layout, so the rows are put back here, exactly as
//! transformers' GGUF loader does. A row of a quant matrix is whole blocks
//! along K, so the reorder is a byte shuffle with no requantization.
//!
//! The adapters are not folded into the base: merging MNTP then applying the
//! supervised LoRA is `W x + s B1 A1 x + s B2 A2 x`, so both stack into one
//! low-rank pair per site ([`StackedAdapters`]) that the stack applies after
//! the base matrix ([`crate::llm::dense::adapter_ids`]). The base keeps its
//! GGUF quant and no CPU work happens at load. Both adapters are r 16 /
//! alpha 32, i.e. strength `alpha / r = 2`.

use std::collections::HashMap;

use thinfer_core::format::union::UnionSource;
use thinfer_core::tensor::{Shape, StorageEncoding};
use thinfer_core::weight::{
    WeightCatalog, WeightEntry, WeightId, WeightReader, WeightSource, decode_into,
};

use crate::common::lora::VecReader;
use crate::llm::dense::adapter_ids;

/// Strength of both LLM2Vec adapters: `lora_alpha / r` = 32 / 16.
pub const LORA_STRENGTH: f32 = 2.0;

/// PEFT module name -> GGUF site.
const SITES: [(&str, &str); 7] = [
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
];

/// Serves `attn_q` / `attn_k` with llama.cpp's rope permutation undone; every
/// other tensor passes through.
pub struct UnpermuteQk<S: WeightSource> {
    base: S,
    /// Permuted tensor -> its head count.
    heads: HashMap<WeightId, usize>,
}

impl<S: WeightSource> UnpermuteQk<S> {
    pub fn new(base: S, layers: u32, heads: u32, kv_heads: u32) -> Self {
        let mut map = HashMap::new();
        for i in 0..layers {
            map.insert(WeightId(format!("blk.{i}.attn_q.weight")), heads as usize);
            map.insert(
                WeightId(format!("blk.{i}.attn_k.weight")),
                kv_heads as usize,
            );
        }
        Self { base, heads: map }
    }
}

/// HF row order from GGUF row order for `[heads * head_dim, ..]` rows of
/// `row_bytes` each.
pub fn unpermute_rows(src: &[u8], heads: usize, row_bytes: usize) -> Vec<u8> {
    let rows = src.len() / row_bytes;
    let head_dim = rows / heads;
    let half = head_dim / 2;
    let mut out = vec![0u8; src.len()];
    for h in 0..heads {
        for j in 0..2 {
            for i in 0..half {
                let hf = h * head_dim + j * half + i;
                let gg = h * head_dim + 2 * i + j;
                out[hf * row_bytes..(hf + 1) * row_bytes]
                    .copy_from_slice(&src[gg * row_bytes..(gg + 1) * row_bytes]);
            }
        }
    }
    out
}

#[derive(Debug)]
pub enum UnpermuteError<E: core::fmt::Debug> {
    Base(E),
    Read(String),
}

pub enum UnpermuteReader<S: WeightSource> {
    Base(S::Reader),
    Rows(VecReader),
}

impl<S: WeightSource> WeightReader for UnpermuteReader<S> {
    type Error = UnpermuteError<<S::Reader as WeightReader>::Error>;

    fn len(&self) -> u64 {
        match self {
            Self::Base(r) => r.len(),
            Self::Rows(r) => r.len(),
        }
    }

    async fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), Self::Error> {
        match self {
            Self::Base(r) => r.read_at(offset, dst).await.map_err(UnpermuteError::Base),
            Self::Rows(r) => {
                let Ok(()) = r.read_at(offset, dst).await;
                Ok(())
            }
        }
    }

    fn will_read(&mut self, offset: u64, len: u64) {
        if let Self::Base(r) = self {
            r.will_read(offset, len);
        }
    }
}

impl<S: WeightSource> WeightSource for UnpermuteQk<S> {
    type Reader = UnpermuteReader<S>;
    type Error = UnpermuteError<S::Error>;

    fn catalog(&self) -> &WeightCatalog {
        self.base.catalog()
    }

    async fn open(&self, id: &WeightId) -> Result<Self::Reader, Self::Error> {
        let base = self.base.open(id).await.map_err(UnpermuteError::Base)?;
        let Some(&heads) = self.heads.get(id) else {
            return Ok(UnpermuteReader::Base(base));
        };
        let mut base = base;
        let mut bytes = vec![0u8; base.len() as usize];
        base.read_at(0, &mut bytes)
            .await
            .map_err(|e| UnpermuteError::Read(format!("{id:?}: {e:?}")))?;
        let rows = self.base.catalog().entries[id].shape.0[0];
        let rows_out = unpermute_rows(&bytes, heads, bytes.len() / rows);
        Ok(UnpermuteReader::Rows(VecReader::from_vec(rows_out)))
    }
}

#[derive(Debug)]
pub enum AdapterError<E: core::fmt::Debug> {
    Lora(E),
    Read(String),
    Shape(String),
}

/// What a served adapter tensor is made of.
#[derive(Clone, Debug)]
struct Part {
    /// The PEFT module prefix (`base_model.model.layers.N.self_attn.q_proj`).
    peft: String,
    /// `true` for the stacked A (`[r1 + r2, K]`), else the stacked B
    /// (`[N, r1 + r2]`, strength applied).
    a: bool,
    ranks: [usize; 2],
    /// K for A, N for B.
    dim: usize,
}

/// Both LLM2Vec adapters stacked per GGUF site: `{site}.lora_a.weight` is
/// `[A_mntp; A_sup]` and `{site}.lora_b.weight` is
/// `LORA_STRENGTH * [B_mntp | B_sup]`, both f32, built on open (they are a
/// few MB per site).
pub struct StackedAdapters<L: WeightSource> {
    loras: [L; 2],
    catalog: WeightCatalog,
    parts: HashMap<WeightId, Part>,
}

fn shape_of<L: WeightSource>(l: &L, id: &str) -> Result<[usize; 2], String> {
    let e = l
        .catalog()
        .get(&WeightId(id.to_string()))
        .ok_or_else(|| format!("llm2vec lora: missing {id}"))?;
    match e.shape.0[..] {
        [a, b] => Ok([a, b]),
        _ => Err(format!("llm2vec lora: {id} is not 2-D")),
    }
}

impl<L: WeightSource> StackedAdapters<L> {
    pub fn new(mntp: L, supervised: L, layers: u32) -> Result<Self, String> {
        let loras = [mntp, supervised];
        let mut catalog = WeightCatalog::new();
        let mut parts = HashMap::new();
        for i in 0..layers {
            for (peft, gguf) in SITES {
                let peft = format!("base_model.model.layers.{i}.{peft}");
                let mut ranks = [0; 2];
                let (mut k, mut n) = (0, 0);
                for (j, l) in loras.iter().enumerate() {
                    let [r, kk] = shape_of(l, &format!("{peft}.lora_A.weight"))?;
                    let [nn, rb] = shape_of(l, &format!("{peft}.lora_B.weight"))?;
                    if rb != r || (j == 1 && (kk, nn) != (k, n)) {
                        return Err(format!("llm2vec lora: {peft} shapes disagree"));
                    }
                    (ranks[j], k, n) = (r, kk, nn);
                }
                let rank = ranks[0] + ranks[1];
                let [ia, ib] = adapter_ids(&format!("blk.{i}.{gguf}.weight"));
                for (id, a, shape, dim) in
                    [(ia, true, vec![rank, k], k), (ib, false, vec![n, rank], n)]
                {
                    let elems: usize = shape.iter().product();
                    let id = WeightId(id);
                    catalog.entries.insert(
                        id.clone(),
                        WeightEntry {
                            offset: 0,
                            size: elems as u64 * 4,
                            encoding: Some(StorageEncoding::F32),
                            encoding_label: "F32".into(),
                            shape: Shape(shape),
                        },
                    );
                    parts.insert(
                        id,
                        Part {
                            peft: peft.clone(),
                            a,
                            ranks,
                            dim,
                        },
                    );
                }
            }
        }
        Ok(Self {
            loras,
            catalog,
            parts,
        })
    }

    async fn read(
        &self,
        j: usize,
        id: &str,
        elems: usize,
    ) -> Result<Vec<f32>, AdapterError<L::Error>> {
        let l = &self.loras[j];
        let id = WeightId(id.to_string());
        let mut r = l.open(&id).await.map_err(AdapterError::Lora)?;
        let mut bytes = vec![0u8; r.len() as usize];
        r.read_at(0, &mut bytes)
            .await
            .map_err(|e| AdapterError::Read(format!("{id:?}: {e:?}")))?;
        let enc = l
            .catalog()
            .get(&id)
            .and_then(|e| e.encoding)
            .ok_or_else(|| AdapterError::Shape(format!("{id:?} has no encoding")))?;
        let mut out = vec![0f32; elems];
        let n = decode_into(enc, &bytes, bytemuck::cast_slice_mut(&mut out))
            .map_err(|e| AdapterError::Read(format!("{id:?}: {e:?}")))?;
        if n != elems * 4 {
            return Err(AdapterError::Shape(format!(
                "{id:?}: {n} bytes, expected {}",
                elems * 4
            )));
        }
        Ok(out)
    }
}

impl<L: WeightSource> WeightSource for StackedAdapters<L> {
    type Reader = VecReader;
    type Error = AdapterError<L::Error>;

    fn catalog(&self) -> &WeightCatalog {
        &self.catalog
    }

    async fn open(&self, id: &WeightId) -> Result<Self::Reader, Self::Error> {
        let p = self
            .parts
            .get(id)
            .ok_or_else(|| AdapterError::Shape(format!("unknown adapter {id:?}")))?;
        let rank = p.ranks[0] + p.ranks[1];
        let mut out = Vec::with_capacity(rank * p.dim);
        if p.a {
            // Rows: the MNTP A rows, then the supervised ones.
            for j in 0..2 {
                out.extend(
                    self.read(j, &format!("{}.lora_A.weight", p.peft), p.ranks[j] * p.dim)
                        .await?,
                );
            }
        } else {
            let bs = [
                self.read(0, &format!("{}.lora_B.weight", p.peft), p.dim * p.ranks[0])
                    .await?,
                self.read(1, &format!("{}.lora_B.weight", p.peft), p.dim * p.ranks[1])
                    .await?,
            ];
            for row in 0..p.dim {
                for (j, b) in bs.iter().enumerate() {
                    let r = p.ranks[j];
                    out.extend(b[row * r..(row + 1) * r].iter().map(|v| v * LORA_STRENGTH));
                }
            }
        }
        Ok(VecReader::from_vec(bytemuck::cast_slice(&out).to_vec()))
    }
}

/// The encoder source: the unpermuted GGUF plus both adapters stacked.
pub type Llm2VecSource<G, L> = UnionSource<UnpermuteQk<G>, StackedAdapters<L>>;

pub fn llm2vec_source<G: WeightSource, L: WeightSource>(
    gguf: G,
    mntp: L,
    supervised: L,
    layers: u32,
    heads: u32,
    kv_heads: u32,
) -> Result<Llm2VecSource<G, L>, String> {
    Ok(UnionSource::new(
        UnpermuteQk::new(gguf, layers, heads, kv_heads),
        StackedAdapters::new(mntp, supervised, layers)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Applying llama.cpp's permute (`reshape(h, 2, half).swapaxes(1, 2)`)
    /// then [`unpermute_rows`] is the identity.
    #[test]
    fn unpermute_inverts_llama_cpp_permute() {
        let (heads, head_dim, row_bytes) = (3, 8, 2);
        let half = head_dim / 2;
        let rows = heads * head_dim;
        let hf: Vec<u8> = (0..rows * row_bytes).map(|i| i as u8).collect();
        let mut gguf = vec![0u8; hf.len()];
        for h in 0..heads {
            for j in 0..2 {
                for i in 0..half {
                    let src = h * head_dim + j * half + i;
                    let dst = h * head_dim + i * 2 + j;
                    gguf[dst * row_bytes..(dst + 1) * row_bytes]
                        .copy_from_slice(&hf[src * row_bytes..(src + 1) * row_bytes]);
                }
            }
        }
        assert_eq!(unpermute_rows(&gguf, heads, row_bytes), hf);
    }

    /// A whole in-memory f32 source for the adapter tests.
    struct Mem(WeightCatalog, HashMap<WeightId, Vec<f32>>);

    impl Mem {
        fn new(tensors: Vec<(String, Vec<usize>, Vec<f32>)>) -> Self {
            let mut c = WeightCatalog::new();
            let mut d = HashMap::new();
            for (name, shape, v) in tensors {
                let id = WeightId(name);
                c.entries.insert(
                    id.clone(),
                    WeightEntry {
                        offset: 0,
                        size: v.len() as u64 * 4,
                        encoding: Some(StorageEncoding::F32),
                        encoding_label: "F32".into(),
                        shape: Shape(shape),
                    },
                );
                d.insert(id, v);
            }
            Self(c, d)
        }
    }

    impl WeightSource for Mem {
        type Reader = VecReader;
        type Error = String;
        fn catalog(&self) -> &WeightCatalog {
            &self.0
        }
        async fn open(&self, id: &WeightId) -> Result<VecReader, String> {
            let v = self.1.get(id).ok_or_else(|| format!("{id:?}"))?;
            Ok(VecReader::from_vec(bytemuck::cast_slice(v).to_vec()))
        }
    }

    /// One layer of adapters with ranks `ranks`, `[n, k]` sites; values
    /// derived from `salt` so the two adapters differ.
    fn adapter(ranks: usize, k: usize, n: usize, salt: f32) -> Mem {
        let mut t = Vec::new();
        for (peft, _) in SITES {
            let p = format!("base_model.model.layers.0.{peft}");
            let a = (0..ranks * k)
                .map(|i| (i as f32 * 0.37 + salt).sin())
                .collect();
            let b = (0..n * ranks)
                .map(|i| (i as f32 * 0.71 - salt).cos())
                .collect();
            t.push((format!("{p}.lora_A.weight"), vec![ranks, k], a));
            t.push((format!("{p}.lora_B.weight"), vec![n, ranks], b));
        }
        Mem::new(t)
    }

    async fn whole<S: WeightSource>(s: &S, id: &str) -> Vec<f32> {
        let mut r = s.open(&WeightId(id.into())).await.unwrap();
        let mut b = vec![0u8; r.len() as usize];
        let Ok(()) = r.read_at(0, &mut b).await else {
            panic!("read {id}");
        };
        bytemuck::cast_slice(&b).to_vec()
    }

    /// `B_stacked @ A_stacked == s (B1 A1 + B2 A2)`: applying the stacked
    /// pair at runtime equals merging MNTP then adding the supervised delta.
    #[test]
    fn stacked_pair_is_the_sum_of_both_deltas() {
        use futures::FutureExt;
        async {
            let (k, n) = (5, 3);
            let (r1, r2) = (2, 3);
            let (m1, m2) = (adapter(r1, k, n, 0.1), adapter(r2, k, n, 0.9));
            let p = "base_model.model.layers.0.mlp.up_proj";
            let delta = |a: &[f32], b: &[f32], r: usize| -> Vec<f32> {
                (0..n * k)
                    .map(|e| {
                        (0..r)
                            .map(|j| b[(e / k) * r + j] * a[j * k + e % k])
                            .sum::<f32>()
                    })
                    .collect()
            };
            let want: Vec<f32> = {
                let d1 = delta(
                    &whole(&m1, &format!("{p}.lora_A.weight")).await,
                    &whole(&m1, &format!("{p}.lora_B.weight")).await,
                    r1,
                );
                let d2 = delta(
                    &whole(&m2, &format!("{p}.lora_A.weight")).await,
                    &whole(&m2, &format!("{p}.lora_B.weight")).await,
                    r2,
                );
                d1.iter()
                    .zip(&d2)
                    .map(|(x, y)| LORA_STRENGTH * (x + y))
                    .collect()
            };
            let s = StackedAdapters::new(m1, m2, 1).unwrap();
            let [ia, ib] = adapter_ids("blk.0.ffn_up.weight");
            assert_eq!(
                s.catalog().get(&WeightId(ia.clone())).unwrap().shape.0,
                vec![r1 + r2, k]
            );
            assert_eq!(
                s.catalog().get(&WeightId(ib.clone())).unwrap().shape.0,
                vec![n, r1 + r2]
            );
            let got = delta(&whole(&s, &ia).await, &whole(&s, &ib).await, r1 + r2);
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-5, "{g} vs {w}");
            }
        }
        .now_or_never()
        .expect("in-memory reads are ready");
    }
}
