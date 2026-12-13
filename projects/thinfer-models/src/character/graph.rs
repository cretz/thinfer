//! Building the character pipeline's networks as graphs for the ONNX
//! executor, straight from their checkpoints: a [`Builder`] emits nodes over
//! weights read through [`Tensors`] (a PyTorch state dict or a safetensors
//! file), each weight becoming an f32 initializer.

use thinfer_core::format::pytorch::PtValue;
use thinfer_core::format::safetensors;
use thinfer_core::onnx::proto::{Attr, AttrValue, Graph, Node, OnnxTensor, TensorData, ValueInfo};
use thinfer_core::onnx::{OnnxError, kernels};
use thinfer_core::tensor::StorageEncoding;
use thinfer_core::weight::{WeightCatalog, WeightId};

/// Largest attention score tile [`Builder::sdpa`] builds (bytes).
pub const ATTENTION_TILE: i64 = 64 << 20;

pub fn err(e: impl std::fmt::Display) -> OnnxError {
    OnnxError::Io(format!("graph: {e}"))
}

/// A checkpoint's tensors by name.
pub trait Tensors {
    fn has(&self, key: &str) -> bool;
    fn shape(&self, key: &str) -> Result<Vec<usize>, OnnxError>;
    fn f32s(&self, key: &str) -> Result<Vec<f32>, OnnxError>;
}

impl Tensors for PtValue {
    fn has(&self, key: &str) -> bool {
        self.get(key).and_then(PtValue::tensor).is_some()
    }

    fn shape(&self, key: &str) -> Result<Vec<usize>, OnnxError> {
        Ok(self
            .get(key)
            .and_then(PtValue::tensor)
            .ok_or_else(|| err(format!("missing {key}")))?
            .shape
            .clone())
    }

    fn f32s(&self, key: &str) -> Result<Vec<f32>, OnnxError> {
        Ok(self
            .get(key)
            .and_then(PtValue::tensor)
            .ok_or_else(|| err(format!("missing {key}")))?
            .to_f64()
            .into_iter()
            .map(|x| x as f32)
            .collect())
    }
}

/// A whole `.safetensors` file in memory.
pub struct Safetensors<'a> {
    bytes: &'a [u8],
    catalog: WeightCatalog,
}

impl<'a> Safetensors<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self, OnnxError> {
        let catalog = safetensors::parse(bytes).map_err(|e| err(format!("{e:?}")))?;
        Ok(Self { bytes, catalog })
    }
}

impl Tensors for Safetensors<'_> {
    fn has(&self, key: &str) -> bool {
        self.catalog.get(&WeightId(key.into())).is_some()
    }

    fn shape(&self, key: &str) -> Result<Vec<usize>, OnnxError> {
        let e = self
            .catalog
            .get(&WeightId(key.into()))
            .ok_or_else(|| err(format!("missing {key}")))?;
        Ok(e.shape.0.clone())
    }

    fn f32s(&self, key: &str) -> Result<Vec<f32>, OnnxError> {
        let e = self
            .catalog
            .get(&WeightId(key.into()))
            .ok_or_else(|| err(format!("missing {key}")))?;
        let raw = self
            .bytes
            .get(e.offset as usize..(e.offset + e.size) as usize)
            .ok_or_else(|| err(format!("{key} past the end of the file")))?;
        let pairs = raw
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]));
        Ok(match e.encoding {
            Some(StorageEncoding::F32) => raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            Some(StorageEncoding::F16) => pairs.map(|h| half::f16::from_bits(h).to_f32()).collect(),
            Some(StorageEncoding::Bf16) => {
                pairs.map(|h| half::bf16::from_bits(h).to_f32()).collect()
            }
            _ => return Err(err(format!("{key}: dtype {}", e.encoding_label))),
        })
    }
}

pub fn ints(name: &str, v: Vec<i64>) -> Attr {
    Attr {
        name: name.into(),
        value: AttrValue::Ints(v),
    }
}

pub fn float(name: &str, v: f32) -> Attr {
    Attr {
        name: name.into(),
        value: AttrValue::F(v),
    }
}

pub fn int(name: &str, v: i64) -> Attr {
    Attr {
        name: name.into(),
        value: AttrValue::I(v),
    }
}

/// A graph under construction over one checkpoint.
pub struct Builder<'a, T: Tensors + ?Sized> {
    pub w: &'a T,
    pub g: Graph,
    n: usize,
}

impl<'a, T: Tensors + ?Sized> Builder<'a, T> {
    /// A graph over `w` with these f32 inputs (`name`, fixed dims).
    pub fn new(w: &'a T, inputs: &[(&str, &[i64])]) -> Self {
        Self {
            w,
            g: Graph {
                nodes: Vec::new(),
                initializers: Vec::new(),
                inputs: inputs
                    .iter()
                    .map(|(name, dims)| ValueInfo {
                        name: (*name).into(),
                        dims: dims.iter().map(|&d| Some(d)).collect(),
                    })
                    .collect(),
                outputs: Vec::new(),
            },
            n: 0,
        }
    }

    /// Finish: the value `x` becomes the output `name` (`dims`).
    pub fn output(mut self, x: &str, name: &str, dims: &[i64]) -> Graph {
        self.n += 1;
        self.g.nodes.push(Node {
            op_type: "Identity".into(),
            name: format!("n{}", self.n),
            inputs: vec![x.into()],
            outputs: vec![name.into()],
            attrs: Vec::new(),
        });
        self.g.outputs.push(ValueInfo {
            name: name.into(),
            dims: dims.iter().map(|&d| Some(d)).collect(),
        });
        self.g
    }

    fn fresh(&mut self, tag: &str) -> String {
        self.n += 1;
        format!("{tag}{}", self.n)
    }

    pub fn init(&mut self, dims: Vec<i64>, data: TensorData) -> String {
        let name = self.fresh("c");
        self.g.initializers.push(OnnxTensor {
            name: name.clone(),
            dims,
            data,
        });
        name
    }

    /// A checkpoint tensor as an initializer, reshaped to `dims` (its own
    /// shape when `None`).
    pub fn weight(&mut self, key: &str, dims: Option<Vec<i64>>) -> Result<String, OnnxError> {
        let dims = match dims {
            Some(d) => d,
            None => self.w.shape(key)?.iter().map(|&d| d as i64).collect(),
        };
        let data = self.w.f32s(key)?;
        Ok(self.init(dims, TensorData::F32(data)))
    }

    pub fn scalar(&mut self, v: f32) -> String {
        self.init(vec![1], TensorData::F32(vec![v]))
    }

    pub fn shape(&mut self, dims: &[i64]) -> String {
        self.init(vec![dims.len() as i64], TensorData::I64(dims.to_vec()))
    }

    pub fn node(&mut self, op: &str, inputs: Vec<String>, attrs: Vec<Attr>) -> String {
        let out = self.fresh("v");
        self.g.nodes.push(Node {
            op_type: op.into(),
            name: format!("n{}", self.n),
            inputs,
            outputs: vec![out.clone()],
            attrs,
        });
        out
    }

    pub fn bin(&mut self, op: &str, a: &str, b: &str) -> String {
        self.node(op, vec![a.into(), b.into()], Vec::new())
    }

    pub fn reshape(&mut self, x: &str, dims: &[i64]) -> String {
        let s = self.shape(dims);
        self.node("Reshape", vec![x.into(), s], Vec::new())
    }

    pub fn transpose(&mut self, x: &str, perm: Vec<i64>) -> String {
        self.node("Transpose", vec![x.into()], vec![ints("perm", perm)])
    }

    pub fn slice(&mut self, x: &str, axis: i64, start: i64, end: i64) -> String {
        let (s, e, a) = (
            self.shape(&[start]),
            self.shape(&[end]),
            self.shape(&[axis]),
        );
        self.node("Slice", vec![x.into(), s, e, a], Vec::new())
    }

    pub fn concat(&mut self, xs: Vec<String>, axis: i64) -> String {
        self.node("Concat", xs, vec![int("axis", axis)])
    }

    /// Reduce over the last axis (kept).
    pub fn reduce(&mut self, op: &str, x: &str) -> String {
        self.node(op, vec![x.into()], vec![ints("axes", vec![-1])])
    }

    /// `x @ W^T + b` for a torch `[out, in...]` weight (`bias`: its key, if any).
    pub fn linear(
        &mut self,
        x: &str,
        weight: &str,
        bias: Option<&str>,
    ) -> Result<String, OnnxError> {
        let o = self.w.shape(weight)?[0];
        let y = self.linear_rows(x, weight, 0..o)?;
        Ok(match bias {
            Some(b) => {
                let bn = self.weight(b, Some(vec![o as i64]))?;
                self.bin("Add", &y, &bn)
            }
            None => y,
        })
    }

    /// `x @ W[rows]^T`: the outputs of a torch `[out, in...]` weight's
    /// `rows` alone (a fused projection's q, k or v without slicing its
    /// output; each output is the same dot product as in the whole).
    pub fn linear_rows(
        &mut self,
        x: &str,
        weight: &str,
        rows: std::ops::Range<usize>,
    ) -> Result<String, OnnxError> {
        let shape = self.w.shape(weight)?;
        let i = shape[1..].iter().product::<usize>();
        let w = self.w.f32s(weight)?;
        let o = rows.len();
        let mut wt = vec![0.0f32; o * i];
        for (r, src) in rows.enumerate() {
            for c in 0..i {
                wt[c * o + r] = w[src * i + c];
            }
        }
        let wn = self.init(vec![i as i64, o as i64], TensorData::F32(wt));
        Ok(self.bin("MatMul", x, &wn))
    }

    /// `linear` with the `{pre}.weight` / `{pre}.bias` pair.
    pub fn dense(&mut self, x: &str, pre: &str) -> Result<String, OnnxError> {
        self.linear(x, &format!("{pre}.weight"), Some(&format!("{pre}.bias")))
    }

    /// Normalize over the last axis (no affine).
    pub fn normalize(&mut self, x: &str, eps: f32) -> String {
        self.node(
            "LayerNormalization",
            vec![x.to_string()],
            vec![float("epsilon", eps)],
        )
    }

    /// `x / sqrt(mean(x^2) + eps)` over the last axis.
    pub fn rms_norm(&mut self, x: &str, eps: f32) -> String {
        self.node(
            "RMSNormalization",
            vec![x.to_string()],
            vec![float("epsilon", eps)],
        )
    }

    /// Affine LayerNorm over the last axis.
    pub fn layer_norm(&mut self, x: &str, pre: &str, eps: f32) -> Result<String, OnnxError> {
        let len = self.w.shape(&format!("{pre}.weight"))?[0] as i64;
        let wn = self.weight(&format!("{pre}.weight"), Some(vec![len]))?;
        let bn = self.weight(&format!("{pre}.bias"), Some(vec![len]))?;
        Ok(self.node(
            "LayerNormalization",
            vec![x.to_string(), wn, bn],
            vec![float("epsilon", eps)],
        ))
    }

    /// Affine GroupNorm of an `[n, c, h, w]` map (`dims`).
    pub fn group_norm(
        &mut self,
        x: &str,
        pre: &str,
        dims: [i64; 4],
        groups: i64,
        eps: f32,
    ) -> Result<String, OnnxError> {
        let [n, c, h, w] = dims;
        let g = self.reshape(x, &[n, groups, (c / groups) * h * w]);
        let g = self.normalize(&g, eps);
        let y = self.reshape(&g, &[n, c, h, w]);
        let wn = self.weight(&format!("{pre}.weight"), Some(vec![c, 1, 1]))?;
        let bn = self.weight(&format!("{pre}.bias"), Some(vec![c, 1, 1]))?;
        let y = self.bin("Mul", &y, &wn);
        Ok(self.bin("Add", &y, &bn))
    }

    /// 2D convolution with `{pre}.weight` (and `{pre}.bias` when the checkpoint
    /// has one): square kernel from the weight, `pads` = [top, left, bottom, right].
    pub fn conv(
        &mut self,
        x: &str,
        pre: &str,
        stride: i64,
        pads: [i64; 4],
        bias: bool,
    ) -> Result<String, OnnxError> {
        let shape = self.w.shape(&format!("{pre}.weight"))?;
        let k = shape[2] as i64;
        let w = self.weight(&format!("{pre}.weight"), None)?;
        let mut inputs = vec![x.into(), w];
        if bias {
            inputs.push(self.weight(&format!("{pre}.bias"), Some(vec![shape[0] as i64]))?);
        }
        Ok(self.node(
            "Conv",
            inputs,
            vec![
                ints("kernel_shape", vec![k, k]),
                ints("pads", pads.to_vec()),
                ints("strides", vec![stride, stride]),
            ],
        ))
    }

    /// A same-size (odd kernel, stride 1) biased convolution.
    pub fn conv_same(&mut self, x: &str, pre: &str) -> Result<String, OnnxError> {
        let k = self.w.shape(&format!("{pre}.weight"))?[2] as i64;
        let p = k / 2;
        self.conv(x, pre, 1, [p, p, p, p], true)
    }

    pub fn silu(&mut self, x: &str) -> String {
        let s = self.node("Sigmoid", vec![x.into()], Vec::new());
        self.bin("Mul", x, &s)
    }

    /// Exact (erf) GELU.
    pub fn gelu(&mut self, x: &str) -> String {
        let r2 = self.scalar(std::f32::consts::SQRT_2);
        let a = self.bin("Div", x, &r2);
        let e = self.node("Erf", vec![a], Vec::new());
        let one = self.scalar(1.0);
        let p = self.bin("Add", &e, &one);
        let y = self.bin("Mul", x, &p);
        let half = self.scalar(0.5);
        self.bin("Mul", &y, &half)
    }

    /// CLIP's `x * sigmoid(1.702 x)`.
    pub fn quick_gelu(&mut self, x: &str) -> String {
        let k = self.scalar(1.702);
        let a = self.bin("Mul", x, &k);
        let s = self.node("Sigmoid", vec![a], Vec::new());
        self.bin("Mul", x, &s)
    }

    /// Softmax over the last axis.
    pub fn softmax(&mut self, x: &str) -> String {
        self.node("Softmax", vec![x.to_string()], vec![int("axis", -1)])
    }

    /// Scaled dot-product attention of `[b, tq, heads * d]` queries over
    /// `[b, tk, heads * d]` keys / values, to `[b, tq, heads * d]`: the
    /// executor's fused `Attention` up to [`kernels::ATTENTION_MAX_D`], past
    /// it [`Builder::sdpa_tiled`].
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa(
        &mut self,
        q: &str,
        k: &str,
        v: &str,
        b: i64,
        tq: i64,
        tk: i64,
        heads: i64,
        d: i64,
    ) -> String {
        if d > kernels::ATTENTION_MAX_D as i64 {
            return self.sdpa_tiled(q, k, v, b, tq, tk, heads, d);
        }
        self.node(
            "Attention",
            vec![q.to_string(), k.to_string(), v.to_string()],
            vec![int("q_num_heads", heads), int("kv_num_heads", heads)],
        )
    }

    /// [`Builder::sdpa`] spelled out (MatMul, Softmax, MatMul), any head dim.
    /// The score maps are tiled (batch items, heads, then query rows: softmax
    /// is per row, so tiles are exact) to at most [`ATTENTION_TILE`] bytes
    /// each; equal tiles reuse the executor's pooled buffers, so attention's
    /// memory is a few tiles whatever the sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_tiled(
        &mut self,
        q: &str,
        k: &str,
        v: &str,
        b: i64,
        tq: i64,
        tk: i64,
        heads: i64,
        d: i64,
    ) -> String {
        let split = |g: &mut Self, x: &str, t: i64| {
            let x = g.reshape(x, &[b, t, heads, d]);
            g.transpose(&x, vec![0, 2, 1, 3])
        };
        let (q, k, v) = (split(self, q, tq), split(self, k, tk), split(self, v, tk));
        let scale = self.scalar(1.0 / (d as f32).sqrt());
        let map = 4 * tq * tk;
        let (bc, hc, rc) = if b * heads * map <= ATTENTION_TILE {
            (b, heads, tq)
        } else if heads * map <= ATTENTION_TILE {
            ((ATTENTION_TILE / (heads * map)).max(1), heads, tq)
        } else if map <= ATTENTION_TILE {
            (1, (ATTENTION_TILE / map).clamp(1, heads), tq)
        } else {
            (1, 1, (ATTENTION_TILE / (4 * tk)).clamp(1, tq))
        };
        let part = |g: &mut Self, x: &str, axis: i64, lo: i64, hi: i64, n: i64| {
            if lo == 0 && hi == n {
                x.to_string()
            } else {
                g.slice(x, axis, lo, hi)
            }
        };
        let join = |g: &mut Self, mut xs: Vec<String>, axis: i64| {
            if xs.len() == 1 {
                xs.remove(0)
            } else {
                g.concat(xs, axis)
            }
        };
        let mut batches = Vec::new();
        for b0 in (0..b).step_by(bc as usize) {
            let b1 = (b0 + bc).min(b);
            let (qb, kb, vb) = (
                part(self, &q, 0, b0, b1, b),
                part(self, &k, 0, b0, b1, b),
                part(self, &v, 0, b0, b1, b),
            );
            let mut hs = Vec::new();
            for h0 in (0..heads).step_by(hc as usize) {
                let h1 = (h0 + hc).min(heads);
                let (qh, kh, vh) = (
                    part(self, &qb, 1, h0, h1, heads),
                    part(self, &kb, 1, h0, h1, heads),
                    part(self, &vb, 1, h0, h1, heads),
                );
                let kt = self.transpose(&kh, vec![0, 1, 3, 2]);
                let mut rows = Vec::new();
                for r0 in (0..tq).step_by(rc as usize) {
                    let r1 = (r0 + rc).min(tq);
                    let qr = part(self, &qh, 2, r0, r1, tq);
                    let qr = self.bin("Mul", &qr, &scale);
                    let s = self.bin("MatMul", &qr, &kt);
                    let a = self.softmax(&s);
                    rows.push(self.bin("MatMul", &a, &vh));
                }
                hs.push(join(self, rows, 2));
            }
            batches.push(join(self, hs, 1));
        }
        let o = join(self, batches, 0);
        let o = self.transpose(&o, vec![0, 2, 1, 3]);
        self.reshape(&o, &[b, tq, heads * d])
    }
}
