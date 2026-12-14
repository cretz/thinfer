//! Face likeness from photos. Per photo: SCRFD finds the face, 2DFAN4 places
//! 68 landmarks, BiSeNet parses skin / brows / eyes / lips / hair. Then
//! [`fit`] solves Anny's face local changes (shared) and ARKit facial actions
//! (per photo) against the landmarks, and [`project`] paints the photos into
//! the skin texture through the fitted meshes. Mirrors FaceFusion's
//! `detect_with_2dfan4` and `create_region_mask` preprocessing.

pub mod dense;
pub mod eyeball;
pub mod fit;
mod flame_corr;
pub mod flame_fit;
mod flame_uv;
pub mod lids;
pub mod lips;
pub mod lm68;
pub mod mica;
pub mod pixel3dmm;
pub mod project;

use std::collections::HashMap;
use std::sync::Arc;

use thinfer_core::backend::WgpuBackend;
use thinfer_core::onnx::{LoadOptions, OnnxError, OnnxModel};

use crate::faceswap::detect;
use crate::faceswap::image::{Affine, Image, estimate_similarity_transform, warp_affine};

/// 2DFAN4 input and heatmap sizes.
const FAN_SIZE: usize = 256;
const HEATMAP: usize = 64;
/// FaceFusion's crop: the box's longer side maps to 195 of 256 pixels.
const FAN_FILL: f32 = 195.0;
/// Heatmap peak neighbourhood for the sub-pixel centroid (heatmap pixels).
const PEAK_RADIUS: f32 = 6.4;
const PARSE_SIZE: usize = 512;
/// FFHQ 512 alignment template (eye centers, nose tip, mouth corners), unit square.
const FFHQ_512: [[f32; 2]; 5] = [
    [0.376_916_76, 0.468_646_64],
    [0.622_857, 0.469_128_13],
    [0.501_238_6, 0.613_319_04],
    [0.393_088_22, 0.725_411],
    [0.611_502_05, 0.724_904_65],
];
/// BiSeNet face-parse classes.
pub mod class {
    pub const SKIN: u8 = 1;
    pub const L_BROW: u8 = 2;
    pub const R_BROW: u8 = 3;
    pub const L_EYE: u8 = 4;
    pub const R_EYE: u8 = 5;
    pub const L_EAR: u8 = 7;
    pub const R_EAR: u8 = 8;
    pub const NOSE: u8 = 10;
    pub const U_LIP: u8 = 12;
    pub const L_LIP: u8 = 13;
    pub const NECK: u8 = 14;
    pub const HAIR: u8 = 17;
    /// Outside the parsed crop.
    pub const NONE: u8 = 255;
}

/// The three face networks.
pub struct FaceModels {
    scrfd: OnnxModel,
    fan: OnnxModel,
    parser: OnnxModel,
}

/// One analyzed photo.
pub struct Photo {
    pub img: Image,
    /// 68 landmarks (iBUG order), image pixels.
    pub lm: [[f64; 2]; 68],
    /// The detector's 5 keypoints (eyes, nose tip, mouth corners), pixels.
    pub kps: [[f32; 2]; 5],
    /// The detector's face box (x0, y0, x1, y1), pixels.
    pub bbox: [f32; 4],
    /// Mean heatmap peak (landmark confidence).
    pub score: f32,
    /// Per-pixel [`class`] (`w * h`).
    pub classes: Vec<u8>,
    /// One pixel of the parse, in image pixels (`classes` is the parse
    /// sampled at each image pixel: its edges are this uncertain).
    pub parse_px: f64,
    /// The same from a zoomed-out parse (the hair, past the face crop's
    /// edges): coarser, for reading the hair only.
    pub wide: Vec<u8>,
}

/// The wide parse's face size against the aligned crop's.
const WIDE_ZOOM: f32 = 0.6;

impl FaceModels {
    pub async fn load(
        backend: Arc<WgpuBackend>,
        scrfd: &[u8],
        fan: &[u8],
        parser: &[u8],
    ) -> Result<Self, OnnxError> {
        let scrfd = detect::load(Arc::clone(&backend), scrfd).await?;
        let fan = load_pruned(Arc::clone(&backend), fan, "heatmaps", FAN_SIZE).await?;
        let parser = load_pruned(backend, parser, "output", PARSE_SIZE).await?;
        Ok(Self { scrfd, fan, parser })
    }

    /// Landmarks and parse of the largest face, or `None` without a face.
    pub async fn analyze(&self, img: Image) -> Result<Option<Photo>, OnnxError> {
        let Some((bbox, kps)) = self.largest_face(&img).await? else {
            return Ok(None);
        };
        let (lm, score) = self.landmarks(&img, bbox).await?;
        let (classes, parse_px) = self.parse(&img, &lm, 1.0).await?;
        let (wide, _) = self.parse(&img, &lm, WIDE_ZOOM).await?;
        Ok(Some(Photo {
            img,
            lm,
            kps,
            bbox,
            score,
            classes,
            parse_px,
            wide,
        }))
    }

    /// The largest face's box and keypoints. A close-up (the face fills the frame) defeats
    /// SCRFD, so retry on a border-replicated canvas.
    async fn largest_face(
        &self,
        img: &Image,
    ) -> Result<Option<([f32; 4], [[f32; 2]; 5])>, OnnxError> {
        for pad in [0.0f32, 0.35, 0.8] {
            let p = (pad * img.w.max(img.h) as f32) as usize;
            let canvas = if p == 0 {
                img.clone()
            } else {
                replicate_pad(img, p)
            };
            let faces = detect::detect(&self.scrfd, &canvas).await?;
            let area = |b: &[f32; 4]| (b[2] - b[0]) * (b[3] - b[1]);
            if let Some(f) = faces
                .iter()
                .max_by(|a, b| area(&a.bbox).total_cmp(&area(&b.bbox)))
            {
                let o = p as f32;
                return Ok(Some((
                    f.bbox.map(|c| c - o),
                    f.landmark5.map(|p| p.map(|c| c - o)),
                )));
            }
        }
        Ok(None)
    }

    async fn landmarks(
        &self,
        img: &Image,
        b: [f32; 4],
    ) -> Result<([[f64; 2]; 68], f32), OnnxError> {
        let scale = FAN_FILL / (b[2] - b[0]).max(b[3] - b[1]).max(1.0);
        let tx = (FAN_SIZE as f32 - (b[2] + b[0]) * scale) * 0.5;
        let ty = (FAN_SIZE as f32 - (b[3] + b[1]) * scale) * 0.5;
        let m: Affine = [scale, 0.0, tx, 0.0, scale, ty];
        let crop = warp_affine(img, &m, FAN_SIZE, FAN_SIZE);
        // BGR, [0, 1], CHW.
        let hw = FAN_SIZE * FAN_SIZE;
        let mut input = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            for c in 0..3 {
                input[c * hw + i] = crop.data[i * 3 + (2 - c)] / 255.0;
            }
        }
        let hm = self.run_one(&self.fan, input).await?;
        let mut lm = [[0.0f64; 2]; 68];
        let mut score = 0.0f32;
        for (k, out) in lm.iter_mut().enumerate() {
            let map = &hm[k * HEATMAP * HEATMAP..(k + 1) * HEATMAP * HEATMAP];
            let (peak, &max) = map
                .iter()
                .enumerate()
                .fold(
                    (0, &f32::NEG_INFINITY),
                    |a, (i, v)| if *v > *a.1 { (i, v) } else { a },
                );
            score += max;
            let (px, py) = ((peak % HEATMAP) as f32, (peak / HEATMAP) as f32);
            let (mut m00, mut mx, mut my) = (0.0f32, 0.0f32, 0.0f32);
            for (i, &v) in map.iter().enumerate() {
                let (x, y) = ((i % HEATMAP) as f32, (i / HEATMAP) as f32);
                if ((x - px).powi(2) + (y - py).powi(2)).sqrt() > PEAK_RADIUS || v <= 0.0 {
                    continue;
                }
                m00 += v;
                mx += v * (x + 0.5);
                my += v * (y + 0.5);
            }
            let m00 = m00.max(f32::EPSILON);
            let (cx, cy) = (
                mx / m00 * (FAN_SIZE / HEATMAP) as f32,
                my / m00 * (FAN_SIZE / HEATMAP) as f32,
            );
            *out = [((cx - tx) / scale) as f64, ((cy - ty) / scale) as f64];
        }
        Ok((lm, score / 68.0))
    }

    /// Per-pixel classes of the face aligned to the FFHQ crop, the face
    /// scaled by `zoom` about the crop's center (below 1: more around it),
    /// and the size of a parse pixel in image pixels.
    async fn parse(
        &self,
        img: &Image,
        lm: &[[f64; 2]; 68],
        zoom: f32,
    ) -> Result<(Vec<u8>, f64), OnnxError> {
        let five = five_points(lm);
        let dst = FFHQ_512.map(|p| [0, 1].map(|k| (0.5 + (p[k] - 0.5) * zoom) * PARSE_SIZE as f32));
        let m = estimate_similarity_transform(&five, &dst);
        let crop = warp_affine(img, &m, PARSE_SIZE, PARSE_SIZE);
        let hw = PARSE_SIZE * PARSE_SIZE;
        let (mean, std) = ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]);
        let mut input = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            for c in 0..3 {
                input[c * hw + i] = (crop.data[i * 3 + c] / 255.0 - mean[c]) / std[c];
            }
        }
        let logits = self.run_one(&self.parser, input).await?;
        let nc = logits.len() / hw;
        let cls: Vec<u8> = (0..hw)
            .map(|i| {
                (0..nc)
                    .max_by(|&a, &b| logits[a * hw + i].total_cmp(&logits[b * hw + i]))
                    .unwrap_or(0) as u8
            })
            .collect();
        let mut out = vec![class::NONE; img.w * img.h];
        for y in 0..img.h {
            for x in 0..img.w {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let cx = m[0] * fx + m[1] * fy + m[2];
                let cy = m[3] * fx + m[4] * fy + m[5];
                if (0.0..PARSE_SIZE as f32).contains(&cx) && (0.0..PARSE_SIZE as f32).contains(&cy)
                {
                    out[y * img.w + x] = cls[cy as usize * PARSE_SIZE + cx as usize];
                }
            }
        }
        Ok((out, 1.0 / (m[0] as f64).hypot(m[3] as f64)))
    }

    async fn run_one(&self, model: &OnnxModel, input: Vec<f32>) -> Result<Vec<f32>, OnnxError> {
        let mut feeds = HashMap::new();
        feeds.insert(model.input_names[0].clone(), input);
        let out = model.run(&feeds).await?;
        out.into_values()
            .next()
            .map(|(_, d)| d)
            .ok_or_else(|| OnnxError::Unsupported("model produced no output".into()))
    }
}

/// Eye centers, nose tip and mouth corners from the 68 landmarks.
fn five_points(lm: &[[f64; 2]; 68]) -> [[f32; 2]; 5] {
    let mean = |r: std::ops::Range<usize>| {
        let n = r.len() as f64;
        let s = r.fold([0.0, 0.0], |a, i| [a[0] + lm[i][0], a[1] + lm[i][1]]);
        [(s[0] / n) as f32, (s[1] / n) as f32]
    };
    let p = |i: usize| [lm[i][0] as f32, lm[i][1] as f32];
    [mean(36..42), mean(42..48), p(30), p(48), p(54)]
}

/// Load a model cut down to one output (a host-side tail is dropped), on a
/// fixed square input.
async fn load_pruned(
    backend: Arc<WgpuBackend>,
    onnx: &[u8],
    output: &str,
    size: usize,
) -> Result<OnnxModel, OnnxError> {
    let mut graph =
        thinfer_core::onnx::proto::parse_model(onnx).map_err(|e| OnnxError::Io(e.to_string()))?;
    graph
        .prune_to(&[output])
        .map_err(|e| OnnxError::Io(e.to_string()))?;
    let name = graph
        .inputs
        .iter()
        .find(|vi| !graph.initializers.iter().any(|t| t.name == vi.name))
        .map(|vi| vi.name.clone())
        .ok_or_else(|| OnnxError::Unsupported("model has no input".into()))?;
    let shapes = HashMap::from([(name, vec![1, 3, size as i64, size as i64])]);
    OnnxModel::load_graph(backend, graph, &shapes, LoadOptions::default()).await
}

fn replicate_pad(img: &Image, p: usize) -> Image {
    let (w, h) = (img.w + 2 * p, img.h + 2 * p);
    let mut out = Image::new(w, h);
    for y in 0..h {
        let sy = y.saturating_sub(p).min(img.h - 1);
        for x in 0..w {
            let sx = x.saturating_sub(p).min(img.w - 1);
            let s = (sy * img.w + sx) * 3;
            out.data[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&img.data[s..s + 3]);
        }
    }
    out
}
