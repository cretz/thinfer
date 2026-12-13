//! MICA (Zielon et al., "Towards Metrical Reconstruction of Human Faces"):
//! a face's neutral 3D shape from its identity. An ArcFace iResNet-100
//! (MICA's fine-tuned weights) embeds the aligned 112 crop; a small mapping
//! network turns the embedding into 300 FLAME shape coefficients; FLAME's
//! linear shape model gives the metric neutral head. One forward pass per
//! photo, no fitting loop. The convolutional trunk runs on the device (built
//! as a graph for the ONNX executor from the checkpoint's weights); the
//! fully connected head, mapping and FLAME run on the host.

use std::collections::HashMap;
use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::format::pytorch::{PtValue, load_tree};
use thinfer_core::onnx::proto::{Attr, AttrValue, Graph, Node, OnnxTensor, TensorData, ValueInfo};
use thinfer_core::onnx::{LoadOptions, OnnxError, OnnxModel};

use crate::anny::geom::V3;
use crate::faceswap::image::Image;
use crate::faceswap::{TEMPLATE_ARCFACE_112_V2, to_nchw, warp_to_template};

const CROP: usize = 112;
/// iResNet-100: blocks per stage, and their widths.
const STAGES: [(usize, usize); 4] = [(3, 64), (13, 128), (30, 256), (3, 512)];
const BN_EPS: f32 = 1e-5;
pub const SHAPE_COEFFS: usize = 300;
/// FLAME expression directions kept (of 100), for fitting photos' expressions.
pub const EXPR_COEFFS: usize = 50;
const TRUNK_OUT: &str = "trunk";

pub struct Mica {
    trunk: OnnxModel,
    /// `fc`: 512 x (512 * 7 * 7), row-major, and its bias.
    fc_w: Vec<f32>,
    fc_b: Vec<f32>,
    /// The `features` batch norm as a per-channel affine.
    feat: (Vec<f32>, Vec<f32>),
    /// Mapping network layers (weight `out x in`, bias); leaky ReLU after
    /// every layer but the last.
    mapping: Vec<(Vec<f32>, Vec<f32>, usize)>,
    /// FLAME template (metres), its 300 shape directions and first
    /// [`EXPR_COEFFS`] expression directions (`[vertex][axis][coeff]`).
    pub(crate) template: Vec<V3>,
    pub(crate) shapedirs: Vec<f32>,
    pub(crate) exprdirs: Vec<f32>,
    pub faces: Vec<[u32; 3]>,
}

fn err(e: impl std::fmt::Display) -> OnnxError {
    OnnxError::Io(format!("mica: {e}"))
}

fn tensor<'a>(
    dict: &'a PtValue,
    key: &str,
) -> Result<&'a thinfer_core::format::pytorch::PtTensor, OnnxError> {
    dict.get(key)
        .and_then(PtValue::tensor)
        .ok_or_else(|| err(format!("missing {key}")))
}

fn f32s(dict: &PtValue, key: &str) -> Result<Vec<f32>, OnnxError> {
    Ok(tensor(dict, key)?
        .to_f64()
        .into_iter()
        .map(|x| x as f32)
        .collect())
}

/// Graph-building helper: initializers from the checkpoint by name.
struct Builder<'a> {
    sd: &'a PtValue,
    g: Graph,
    n: usize,
}

impl Builder<'_> {
    fn init(&mut self, key: &str) -> Result<String, OnnxError> {
        let t = tensor(self.sd, key)?;
        self.g.initializers.push(OnnxTensor {
            name: key.to_string(),
            dims: t.shape.iter().map(|&d| d as i64).collect(),
            data: TensorData::F32(t.to_f64().into_iter().map(|x| x as f32).collect()),
        });
        Ok(key.to_string())
    }

    fn node(&mut self, op: &str, inputs: Vec<String>, attrs: Vec<Attr>) -> String {
        self.n += 1;
        let out = format!("v{}", self.n);
        self.g.nodes.push(Node {
            op_type: op.into(),
            name: format!("n{}", self.n),
            inputs,
            outputs: vec![out.clone()],
            attrs,
        });
        out
    }

    fn conv(&mut self, x: &str, w: &str, k: i64, stride: i64) -> Result<String, OnnxError> {
        let w = self.init(w)?;
        let p = k / 2;
        let ints = |name: &str, v: Vec<i64>| Attr {
            name: name.into(),
            value: AttrValue::Ints(v),
        };
        Ok(self.node(
            "Conv",
            vec![x.into(), w],
            vec![
                ints("kernel_shape", vec![k, k]),
                ints("pads", vec![p, p, p, p]),
                ints("strides", vec![stride, stride]),
            ],
        ))
    }

    fn bn(&mut self, x: &str, pre: &str) -> Result<String, OnnxError> {
        let ins = ["weight", "bias", "running_mean", "running_var"]
            .iter()
            .map(|s| self.init(&format!("{pre}.{s}")))
            .collect::<Result<Vec<_>, _>>()?;
        let mut inputs = vec![x.to_string()];
        inputs.extend(ins);
        Ok(self.node(
            "BatchNormalization",
            inputs,
            vec![Attr {
                name: "epsilon".into(),
                value: AttrValue::F(BN_EPS),
            }],
        ))
    }

    fn prelu(&mut self, x: &str, key: &str) -> Result<String, OnnxError> {
        let s = self.init(key)?;
        Ok(self.node("PRelu", vec![x.into(), s], Vec::new()))
    }
}

/// The iResNet-100 trunk (conv stem through the last batch norm), `[1, 512, 7, 7]`.
fn trunk_graph(sd: &PtValue) -> Result<Graph, OnnxError> {
    let mut b = Builder {
        sd,
        g: Graph {
            nodes: Vec::new(),
            initializers: Vec::new(),
            inputs: vec![ValueInfo {
                name: "input".into(),
                dims: vec![Some(1), Some(3), Some(CROP as i64), Some(CROP as i64)],
            }],
            outputs: Vec::new(),
        },
        n: 0,
    };
    let mut x = b.conv("input", "conv1.weight", 3, 1)?;
    x = b.bn(&x, "bn1")?;
    x = b.prelu(&x, "prelu.weight")?;
    for (s, &(blocks, _)) in STAGES.iter().enumerate() {
        for j in 0..blocks {
            let pre = format!("layer{}.{j}", s + 1);
            let stride = if j == 0 { 2 } else { 1 };
            let mut y = b.bn(&x, &format!("{pre}.bn1"))?;
            y = b.conv(&y, &format!("{pre}.conv1.weight"), 3, 1)?;
            y = b.bn(&y, &format!("{pre}.bn2"))?;
            y = b.prelu(&y, &format!("{pre}.prelu.weight"))?;
            y = b.conv(&y, &format!("{pre}.conv2.weight"), 3, stride)?;
            y = b.bn(&y, &format!("{pre}.bn3"))?;
            let id = if j == 0 {
                let d = b.conv(&x, &format!("{pre}.downsample.0.weight"), 1, 2)?;
                b.bn(&d, &format!("{pre}.downsample.1"))?
            } else {
                x.clone()
            };
            x = b.node("Add", vec![y, id], Vec::new());
        }
    }
    b.bn(&x, "bn2")?;
    if let Some(last) = b.g.nodes.last_mut() {
        last.outputs = vec![TRUNK_OUT.into()];
    }
    b.g.outputs.push(ValueInfo {
        name: TRUNK_OUT.into(),
        dims: vec![Some(1), Some(512), Some(7), Some(7)],
    });
    Ok(b.g)
}

impl Mica {
    /// From MICA's checkpoint (`mica.tar`: the fine-tuned ArcFace, the
    /// mapping network and its FLAME buffers).
    pub async fn load(backend: Arc<WgpuBackend>, checkpoint: &[u8]) -> Result<Self, OnnxError> {
        let tree = load_tree(checkpoint).map_err(err)?;
        let arc = tree.get("arcface").ok_or_else(|| err("no arcface"))?;
        let flame = tree.get("flameModel").ok_or_else(|| err("no flameModel"))?;
        let graph = trunk_graph(arc)?;
        let shapes = HashMap::from([("input".to_string(), vec![1, 3, CROP as i64, CROP as i64])]);
        let trunk = OnnxModel::load_graph(backend, graph, &shapes, LoadOptions::default()).await?;
        let affine = |pre: &str| -> Result<(Vec<f32>, Vec<f32>), OnnxError> {
            let (w, b) = (
                f32s(arc, &format!("{pre}.weight"))?,
                f32s(arc, &format!("{pre}.bias"))?,
            );
            let (m, v) = (
                f32s(arc, &format!("{pre}.running_mean"))?,
                f32s(arc, &format!("{pre}.running_var"))?,
            );
            let a: Vec<f32> = w
                .iter()
                .zip(&v)
                .map(|(w, v)| w / (v + BN_EPS).sqrt())
                .collect();
            let c = b
                .iter()
                .zip(&m)
                .zip(&a)
                .map(|((b, m), a)| b - m * a)
                .collect();
            Ok((a, c))
        };
        let mut mapping = Vec::new();
        for k in 0.. {
            let pre = format!("regressor.network.{k}");
            if flame.get(&format!("{pre}.weight")).is_none() {
                break;
            }
            let w = tensor(flame, &format!("{pre}.weight"))?;
            mapping.push((
                f32s(flame, &format!("{pre}.weight"))?,
                f32s(flame, &format!("{pre}.bias"))?,
                w.shape[1],
            ));
        }
        let w = tensor(flame, "regressor.output.weight")?;
        mapping.push((
            f32s(flame, "regressor.output.weight")?,
            f32s(flame, "regressor.output.bias")?,
            w.shape[1],
        ));
        let vt = tensor(flame, "generator.v_template")?.to_f64();
        let sd = tensor(flame, "generator.shapedirs")?;
        let ncoef = sd.shape[2];
        let sdv = sd.to_f64();
        let nv = vt.len() / 3;
        if ncoef < SHAPE_COEFFS + EXPR_COEFFS {
            return Err(err(format!("{ncoef} FLAME directions")));
        }
        let mut shapedirs = Vec::with_capacity(nv * 3 * SHAPE_COEFFS);
        let mut exprdirs = Vec::with_capacity(nv * 3 * EXPR_COEFFS);
        for row in sdv.chunks_exact(ncoef) {
            shapedirs.extend(row[..SHAPE_COEFFS].iter().map(|&x| x as f32));
            exprdirs.extend(
                row[SHAPE_COEFFS..SHAPE_COEFFS + EXPR_COEFFS]
                    .iter()
                    .map(|&x| x as f32),
            );
        }
        let faces = tensor(flame, "generator.faces_tensor")?
            .to_i64()
            .chunks_exact(3)
            .map(|f| [f[0] as u32, f[1] as u32, f[2] as u32])
            .collect();
        Ok(Self {
            trunk,
            fc_w: f32s(arc, "fc.weight")?,
            fc_b: f32s(arc, "fc.bias")?,
            feat: affine("features")?,
            mapping,
            template: vt.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect(),
            shapedirs,
            exprdirs,
            faces,
        })
    }

    /// FLAME shape coefficients of the face whose 5 keypoints (eyes, nose
    /// tip, mouth corners; image pixels) are `kps`.
    pub async fn shape(&self, img: &Image, kps: &[[f32; 2]; 5]) -> Result<Vec<f32>, OnnxError> {
        let crop = warp_to_template(img, kps, &TEMPLATE_ARCFACE_112_V2, CROP).0;
        let input = to_nchw(&crop, false, 1.0 / 127.5, -1.0);
        let out = self
            .trunk
            .run(&HashMap::from([("input".to_string(), input)]))
            .await?;
        let (_, x) = out.get(TRUNK_OUT).ok_or_else(|| err("no trunk output"))?;
        let n_in = x.len();
        let mut e: Vec<f32> = self
            .fc_b
            .iter()
            .enumerate()
            .map(|(o, b)| b + dot(&self.fc_w[o * n_in..(o + 1) * n_in], x))
            .collect();
        for (v, (a, c)) in e.iter_mut().zip(self.feat.0.iter().zip(&self.feat.1)) {
            *v = *v * a + c;
        }
        let norm = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        e.iter_mut().for_each(|v| *v /= norm);
        let last = self.mapping.len() - 1;
        for (l, (w, b, n)) in self.mapping.iter().enumerate() {
            e = b
                .iter()
                .enumerate()
                .map(|(o, b)| {
                    let y = b + dot(&w[o * n..(o + 1) * n], &e);
                    if l < last && y < 0.0 { 0.2 * y } else { y }
                })
                .collect();
        }
        Ok(e)
    }

    /// FLAME's neutral head (metres, FLAME's frame: +Y up, +Z out of the face).
    pub fn vertices(&self, shape: &[f32]) -> Vec<V3> {
        self.template
            .iter()
            .enumerate()
            .map(|(v, t)| {
                std::array::from_fn(|a| {
                    let o = (v * 3 + a) * SHAPE_COEFFS;
                    t[a] + dot(&self.shapedirs[o..o + SHAPE_COEFFS], shape) as f64
                })
            })
            .collect()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
