//! Likeness from reference photos (body part): fit Anny's face to each
//! photo's landmarks and paint the photos into the skin. The result lives in
//! the character document (the fitted local changes, the colors and the
//! face texture), so later parts re-bake it without the photos.

use std::sync::Arc;

use image::{GrayImage, RgbImage};
use serde::{Deserialize, Serialize};
use thinfer_core::backend::WgpuBackend;
use thinfer_models::anny::AnnyData;
use thinfer_models::anny::geom::{V3, add, dot, norm, scale, sub};
use thinfer_models::anny::model::{coefficients, rest};
use thinfer_models::character::atlas::SkinAtlas;
use thinfer_models::character::face::dense::Trust;
use thinfer_models::character::face::fit::{
    Dense, FACE_PREFIXES, LAMBDA_ID, LAMBDA_ID_SHAPED, fit,
};
use thinfer_models::character::face::mica::Mica;
use thinfer_models::character::face::pixel3dmm::Pixel3dmm;
use thinfer_models::character::face::project::{FaceColors, FaceLayer, Silhouette, project};
use thinfer_models::character::face::{FaceModels, Photo};
use thinfer_models::character::face::{dense, flame_fit};
use thinfer_models::character::surface::skin_texels;
use thinfer_models::character::views;
use thinfer_models::faceswap::image::Image;

use super::{Doc, b64};
use crate::download::resolve_file;
use crate::progress::ProgressSink;
use crate::request::ImageBytes;

/// Photos are analyzed at most this large (longer side, px).
const MAX_SIDE: u32 = 1600;

/// The face texture: a crop of the head sheet (`x, y, w, h` in its
/// pixels), color as JPEG and coverage as PNG, base64.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FaceImage {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub color: String,
    pub alpha: String,
    /// Facial hair density (PNG, same crop), and the beard's color (sRGB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beard: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beard_color: Option<[u8; 3]>,
    /// The eyeballs as the front photo shows them (PNG, RGBA, the eyeball
    /// texture's layout: [`super::look::EYE_TEXTURE`] square per eye).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eyes: Option<String>,
    /// How glossy the skin showed (PNG, same crop; see
    /// [`thinfer_models::character::face::project::FaceLayer::gloss`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gloss: Option<String>,
}

impl FaceImage {
    fn encode(
        layer: &FaceLayer,
        beard_color: Option<[u8; 3]>,
        eyes: Option<image::RgbaImage>,
    ) -> Result<Option<Self>, String> {
        let s = layer.w;
        let covered = |i: usize| layer.rgba[i][3] > 0;
        let (mut x0, mut y0, mut x1, mut y1) = (layer.w, layer.h, 0, 0);
        for i in (0..layer.rgba.len()).filter(|&i| covered(i)) {
            let (x, y) = (i as u32 % s, i as u32 / s);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
        if x1 < x0 {
            return Ok(None);
        }
        let (w, h) = (x1 - x0 + 1, y1 - y0 + 1);
        let at = |x: u32, y: u32| layer.rgba[((y0 + y) * s + x0 + x) as usize];
        let color = RgbImage::from_fn(w, h, |x, y| {
            let p = at(x, y);
            image::Rgb([p[0], p[1], p[2]])
        });
        let png = |g: GrayImage| -> Result<String, String> {
            let mut out = Vec::new();
            g.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
                .map_err(|e| format!("face texture: {e}"))?;
            Ok(b64::encode(&out))
        };
        let alpha = GrayImage::from_fn(w, h, |x, y| image::Luma([at(x, y)[3]]));
        let beard = layer
            .beard
            .as_ref()
            .map(|b| {
                png(GrayImage::from_fn(w, h, |x, y| {
                    image::Luma([b[((y0 + y) * s + x0 + x) as usize]])
                }))
            })
            .transpose()?;
        let crop = |m: &[u8]| {
            png(GrayImage::from_fn(w, h, |x, y| {
                image::Luma([m[((y0 + y) * s + x0 + x) as usize]])
            }))
        };
        Ok(Some(Self {
            gloss: Some(crop(&layer.gloss)?),
            x: x0,
            y: y0,
            w,
            h,
            color: b64::encode(&super::look::jpeg(&color)?),
            alpha: png(alpha)?,
            beard_color: beard.as_ref().and(beard_color),
            beard,
            eyes: eyes
                .map(|e| {
                    let mut out = Vec::new();
                    e.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
                        .map_err(|e| format!("eye texture: {e}"))?;
                    Ok::<_, String>(b64::encode(&out))
                })
                .transpose()?,
        }))
    }

    /// The photo's eyeballs, when it showed them.
    pub fn eye_map(&self) -> Result<Option<image::RgbaImage>, String> {
        self.eyes
            .as_ref()
            .map(|e| {
                image::load_from_memory(&b64::decode(e)?)
                    .map(|i| i.to_rgba8())
                    .map_err(|e| format!("eye texture: {e}"))
            })
            .transpose()
    }

    /// How glossy the skin showed (`w x h`), when measured.
    pub fn gloss_map(&self) -> Result<Option<GrayImage>, String> {
        self.gray(self.gloss.as_ref(), "gloss map")
    }

    /// A grey map in the face's crop (`w x h`).
    fn gray(&self, b: Option<&String>, what: &str) -> Result<Option<GrayImage>, String> {
        let Some(b) = b else {
            return Ok(None);
        };
        let g = image::load_from_memory(&b64::decode(b)?)
            .map_err(|e| format!("{what}: {e}"))?
            .to_luma8();
        if g.dimensions() != (self.w, self.h) {
            return Err(format!("{what}: inconsistent size"));
        }
        Ok(Some(g))
    }

    /// Facial hair density (`w x h`), when the photos showed a beard.
    pub fn beard_map(&self) -> Result<Option<GrayImage>, String> {
        let Some(b) = &self.beard else {
            return Ok(None);
        };
        let g = image::load_from_memory(&b64::decode(b)?)
            .map_err(|e| format!("beard map: {e}"))?
            .to_luma8();
        if g.dimensions() != (self.w, self.h) {
            return Err("beard map: inconsistent size".into());
        }
        Ok(Some(g))
    }

    /// Color and coverage, `w x h`.
    pub fn decode(&self) -> Result<(RgbImage, GrayImage), String> {
        let load = |s: &str| -> Result<image::DynamicImage, String> {
            image::load_from_memory(&b64::decode(s)?).map_err(|e| format!("face texture: {e}"))
        };
        let (c, a) = (load(&self.color)?.to_rgb8(), load(&self.alpha)?.to_luma8());
        if c.dimensions() != (self.w, self.h) || a.dimensions() != (self.w, self.h) {
            return Err("face texture: inconsistent size".into());
        }
        Ok((c, a))
    }
}

pub struct Likeness {
    /// Fitted face local changes (replace the document's face ones).
    pub identity: Vec<(String, f64)>,
    pub face: Option<FaceImage>,
    pub colors: FaceColors,
    /// The photos' front hairline ([`thinfer_models::character::hair::Style::hairline`]).
    pub hairline: Option<f64>,
    /// A fringe's length (m) when the photos' front edge is a fringe's.
    pub fringe: Option<f64>,
    /// The photos' hairline across the forehead
    /// ([`thinfer_models::character::hair::Style::hairline_curve`]).
    pub hairline_curve: Vec<[f64; 2]>,
    /// The face's 3D shape ([`encode_offsets`]), when reconstructed.
    pub shape: Option<String>,
    /// The first photo (strand hair models read it).
    pub front: Option<super::strand_hair::Front>,
    /// Soft tissue (m) over the neck past the body model's own neck
    /// ([`neck_fit`]).
    pub neck_fat: f64,
}

/// Offsets are stored in units of 10 micrometres (i16: +-0.33 m).
const OFFSET_UNIT: f64 = 1e-5;

/// Per-vertex offsets as base64 records (vertex u32, three i16), the moved
/// vertices only; None when nothing moved.
pub fn encode_offsets(offsets: &[V3]) -> Option<String> {
    let mut out = Vec::new();
    for (v, d) in offsets.iter().enumerate() {
        let q = d.map(|x| {
            (x / OFFSET_UNIT)
                .round()
                .clamp(i16::MIN as f64, i16::MAX as f64) as i16
        });
        if q == [0; 3] {
            continue;
        }
        out.extend_from_slice(&(v as u32).to_le_bytes());
        for c in q {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    (!out.is_empty()).then(|| b64::encode(&out))
}

pub fn decode_offsets(s: &str) -> Result<Vec<(u32, V3)>, String> {
    let b = b64::decode(s)?;
    if b.len() % 10 != 0 {
        return Err("face shape: truncated offsets".into());
    }
    Ok(b.chunks_exact(10)
        .map(|r| {
            let v = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
            let c =
                |k: usize| i16::from_le_bytes([r[4 + 2 * k], r[5 + 2 * k]]) as f64 * OFFSET_UNIT;
            (v, [c(0), c(1), c(2)])
        })
        .collect())
}

pub(super) fn read_file(f: &thinfer_core::manifest::FileRef) -> Result<Vec<u8>, String> {
    let p = resolve_file(f)?;
    std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
}

pub fn is_face_change(label: &str) -> bool {
    FACE_PREFIXES.iter().any(|p| label.starts_with(p))
}

/// Landmarks and parse of every photo (the face networks live only here);
/// with `head_views` (a seed), then of the views the multi-view head model
/// draws from the first photo: the profiles and three-quarter views (its
/// front is the photo again, its back shows no face to place it by).
async fn analyze(
    backend: &Arc<WgpuBackend>,
    refs: &[ImageBytes],
    head_views: Option<u64>,
    sink: &dyn ProgressSink,
) -> Result<Analyzed, String> {
    let models = FaceModels::load(
        Arc::clone(backend),
        &read_file(&crate::model::SCRFD)?,
        &read_file(&crate::model::FAN68)?,
        &read_file(&crate::model::FACE_MESH)?,
        &read_file(&crate::model::FACE_PARSER)?,
    )
    .await
    .map_err(|e| format!("face models: {e}"))?;
    let mut photos = Vec::new();
    for (i, r) in refs.iter().enumerate() {
        sink.check_cancel()?;
        let what = format!("reference photo {}", i + 1);
        let img = crate::minimax_ref::decode_oriented(&r.0, &what)?;
        let img = if img.width().max(img.height()) > MAX_SIDE {
            img.resize(MAX_SIDE, MAX_SIDE, image::imageops::FilterType::Lanczos3)
        } else {
            img
        };
        let rgb = img.to_rgb8();
        let im = Image::from_rgb8(rgb.width() as usize, rgb.height() as usize, rgb.as_raw());
        match models
            .analyze(im)
            .await
            .map_err(|e| format!("{what}: {e}"))?
        {
            Some(p) => photos.push(p),
            None => return Err(format!("no face found in {what}")),
        }
    }
    // Real photos stand alone; the drawn views share one ring.
    let mut out = Analyzed {
        ring: vec![None; photos.len()],
        drawn: Vec::new(),
        photos: Vec::new(),
    };
    if let (Some(seed), Some(front)) = (head_views, photos.first()) {
        let t = std::time::Instant::now();
        let [unet, vae, encoder] = &crate::model::HEAD_VIEWS;
        let read = |part: views::Part| {
            let file = match part {
                views::Part::Unet => unet,
                views::Part::Vae => vae,
                views::Part::ImageEncoder => encoder,
            };
            read_file(file).map_err(thinfer_core::onnx::OnnxError::Io)
        };
        let drawn = views::generate(
            backend,
            &read,
            &views::frame(front),
            views::Noise::Seed(seed),
            None,
            &|| sink.cancelled(),
        )
        .await
        .map_err(|e| format!("head views: {e}"))?;
        let mut used = 0;
        for (yaw, img) in views::VIEWS.iter().zip(drawn) {
            sink.check_cancel()?;
            // Enlarged by the factor SOAP's own upscaler applies.
            let big = views::enlarge(&img, HEAD_VIEW_ENLARGE);
            out.drawn.push((*yaw, big.clone()));
            if *yaw == 0.0 || yaw.abs() >= 180.0 {
                continue;
            }
            match models
                .analyze(big)
                .await
                .map_err(|e| format!("head view {yaw}: {e}"))?
            {
                Some(p) => {
                    photos.push(p);
                    out.ring.push(Some(*yaw));
                    used += 1;
                }
                None => {
                    tracing::info!(target: thinfer_core::trace::DIAG, yaw, "head view without a face")
                }
            }
        }
        sink.note(&format!(
            "head views: {used} drawn from the first photo in {:.1} s",
            t.elapsed().as_secs_f64()
        ));
    }
    out.photos = photos;
    Ok(out)
}

/// The photos to fit, and the views drawn from the first.
struct Analyzed {
    photos: Vec<Photo>,
    /// Per photo, its yaw in the drawn ring (`None`: a real photo).
    ring: Vec<Option<f64>>,
    /// Every drawn view (yaw, enlarged image), faceless ones included.
    drawn: Vec<(f64, Image)>,
}

/// Every view's outline for the hair's envelope: the real photos' from
/// their parse, the drawn views' (the back too) from their plain background
/// at the ring's cameras.
fn silhouettes(
    f: &thinfer_models::character::face::fit::Fit,
    photos: &[Photo],
    ring: &[Option<f64>],
    drawn: &[(f64, Image)],
) -> Vec<Silhouette> {
    let mut out: Vec<Silhouette> = photos
        .iter()
        .zip(&f.cameras)
        .zip(ring)
        .filter(|(_, r)| r.is_none())
        .map(|((p, c), _)| Silhouette::from_parse(c.clone(), p))
        .collect();
    if let Some(r) = &f.ring {
        out.extend(
            drawn
                .iter()
                .map(|(yaw, img)| Silhouette::from_plain(r.camera(*yaw), img)),
        );
    }
    out
}

/// SOAP upscales its 256-pixel views four times before use.
const HEAD_VIEW_ENLARGE: usize = 4;

/// The face's 3D shape: MICA's, averaged over the photos, refined against
/// Pixel3DMM's dense correspondences in every photo. Per-vertex offsets of
/// `base`, and the FLAME head they follow (vertices, triangles).
async fn face_shape(
    backend: &Arc<WgpuBackend>,
    data: &AnnyData,
    base: &[V3],
    photos: &[Photo],
    sink: &dyn ProgressSink,
) -> Result<FaceShape, String> {
    let mica = Mica::load(Arc::clone(backend), &read_file(&crate::model::MICA)?)
        .await
        .map_err(|e| format!("face shape model: {e}"))?;
    let mut mean: Vec<f32> = Vec::new();
    for p in photos {
        sink.check_cancel()?;
        let s = mica
            .shape(&p.img, &p.kps)
            .await
            .map_err(|e| format!("face shape: {e}"))?;
        mean.resize(s.len(), 0.0);
        for (m, x) in mean.iter_mut().zip(s) {
            *m += x / photos.len() as f32;
        }
    }
    // The UV network (and its VRAM) lives only for the predictions.
    let (corr, side, anny) = {
        let uv = Pixel3dmm::load(
            Arc::clone(backend),
            &read_file(&crate::model::PIXEL3DMM_UV)?,
        )
        .await
        .map_err(|e| format!("face correspondence model: {e}"))?;
        let (mut corr, mut side, mut anny) = (Vec::new(), Vec::new(), Vec::new());
        for p in photos {
            sink.check_cancel()?;
            let map = uv
                .predict_uv(&p.img, p.bbox)
                .await
                .map_err(|e| format!("face correspondences: {e}"))?;
            corr.push(flame_fit::correspond(&map, p));
            anny.push(flame_fit::anny_correspond(&map, p, &mica.faces));
            side.push(map.side);
        }
        (corr, side, anny)
    };
    let r = flame_fit::refine(
        &mica,
        &mean,
        &corr,
        &side,
        flame_fit::LAMBDA_SHAPE,
        flame_fit::REFINED,
        f64::INFINITY,
    );
    // Its own target, like the held-out one (`thinfer::persp=info`).
    if tracing::enabled!(target: thinfer_core::trace::DIAG, tracing::Level::INFO) {
        perspective_diag(&mica, &mean, &corr, &side);
    }
    // Its own target (not under thinfer::diag): ~3 s a photo, asked for by name
    // (`RUST_LOG=...,thinfer::heldout=info`).
    if photos.len() > 1
        && tracing::enabled!(target: thinfer_core::trace::DIAG, tracing::Level::INFO)
    {
        held_out_diag(&mica, &mean, &corr, &side);
    }
    let found: Vec<usize> = corr.iter().map(|c| c.iter().flatten().count()).collect();
    sink.note(&format!(
        "dense face fit: correspondences {found:?}, kept {:?}, residual {:?} px",
        r.inliers,
        r.rms_px
            .iter()
            .map(|v| (v * 10.0).round() / 10.0)
            .collect::<Vec<_>>()
    ));
    let flame = mica.vertices(&r.shape);
    let template = mica.vertices(&vec![0.0; r.shape.len()]);
    let flame_mirror = dense::mirror_map(&template);
    let offsets = dense::deform(data, base, &flame, &mica.faces, &flame_mirror);
    // Diagnosis of the transferred face sitting aside (nose left, mouth
    // right, every subject): the same transfer of FLAME's symmetric mean
    // head, of MICA's head before the photo refinement, and of the refined.
    if tracing::enabled!(target: thinfer_core::trace::DIAG, tracing::Level::INFO) {
        let moved =
            |o: &[V3]| -> Vec<V3> { base.iter().zip(o).map(|(b, d)| add(*b, *d)).collect() };
        let mica_head = mica.vertices(&mean);
        log_miss(
            "transferred FLAME mean",
            &moved(&dense::deform(
                data,
                base,
                &template,
                &mica.faces,
                &flame_mirror,
            )),
            &None,
        );
        log_miss(
            "transferred MICA",
            &moved(&dense::deform(
                data,
                base,
                &mica_head,
                &mica.faces,
                &flame_mirror,
            )),
            &None,
        );
        log_miss("transferred refined", &moved(&offsets), &None);
    }
    Ok(FaceShape {
        offsets,
        flame,
        faces: mica.faces,
        dense: anny,
    })
}

/// The reconstructed face: offsets of the base head, the FLAME head they
/// follow (vertices, triangles), and per photo the dense correspondences of
/// Anny's face vertices.
struct FaceShape {
    offsets: Vec<V3>,
    flame: Vec<V3>,
    faces: Vec<[u32; 3]>,
    dense: Vec<Dense>,
}

/// Diagnosis: what a stage of the fit keeps of the FLAME head, per region.
fn log_miss(stage: &str, verts: &[V3], flame: &Option<(Vec<V3>, Vec<[u32; 3]>)>) {
    // Sideways, the nose tip and the mouth against the jaw's ends (mm; the
    // renders' noses sat 2-3 mm to one side of the outline, every subject).
    let mid = (landmark(verts, 0)[0] + landmark(verts, 16)[0]) / 2.0;
    let nose = (landmark(verts, 30)[0] - mid) * 1e3;
    let mouth = ((landmark(verts, 51)[0] + landmark(verts, 57)[0]) / 2.0 - mid) * 1e3;
    tracing::info!(target: "thinfer::diag", stage, nose_mm = format!("{nose:+.2}"), mouth_mm = format!("{mouth:+.2}"), "face sideways");
    if let Some((f, faces)) = flame {
        let m = dense::miss_by_region(verts, f, faces);
        let regions: Vec<String> = dense::REGIONS
            .iter()
            .zip(m)
            .map(|((n, _), v)| format!("{n} {v:.2}"))
            .collect();
        tracing::info!(target: "thinfer::diag", stage, miss_mm = %regions.join(" "), "face vs FLAME");
    }
}

/// Diagnosis: how well the shape predicts a photo it never saw. Per real
/// photo (they come first), refine on all the others (shape coefficients
/// solved x ridge), then fit only that photo's camera and expression: its
/// correspondence residual (crop pixels) measures the 3D shape, not the
/// fit's freedom.
fn held_out_diag(mica: &Mica, mean: &[f32], corr: &[Vec<Option<[f64; 2]>>], side: &[f32]) {
    const RIDGES: [f64; 1] = [flame_fit::LAMBDA_SHAPE];
    const COUNTS: [usize; 1] = [flame_fit::REFINED];
    for k in 0..corr.len().min(3) {
        let others: Vec<usize> = (0..corr.len()).filter(|&i| i != k).collect();
        let oc: Vec<_> = others.iter().map(|&i| corr[i].clone()).collect();
        let os: Vec<_> = others.iter().map(|&i| side[i]).collect();
        let rms: Vec<String> = COUNTS
            .iter()
            .flat_map(|&count| RIDGES.iter().map(move |&lam| (count, lam)))
            .map(|(count, lam)| {
                let shape =
                    flame_fit::refine(mica, mean, &oc, &os, lam, count, f64::INFINITY).shape;
                let held = flame_fit::refine(
                    mica,
                    &shape,
                    std::slice::from_ref(&corr[k]),
                    &side[k..=k],
                    flame_fit::FROZEN,
                    count,
                    f64::INFINITY,
                );
                format!("{count}/{lam:e}={:.3}", held.rms_px[0])
            })
            .collect();
        tracing::info!(target: thinfer_core::trace::DIAG, photo = k, rms = %rms.join(" "), "dense held-out px");
    }
}

/// Diagnosis: the photos' camera distance. The dense refine under a camera
/// at each distance (shape and all): per photo, the correspondence residual
/// (crop pixels), and the shape's face width and depth (mm).
fn perspective_diag(mica: &Mica, mean: &[f32], corr: &[Vec<Option<[f64; 2]>>], side: &[f32]) {
    for dist in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, f64::INFINITY] {
        let r = flame_fit::refine(
            mica,
            mean,
            corr,
            side,
            flame_fit::LAMBDA_SHAPE,
            flame_fit::REFINED,
            dist,
        );
        let v = mica.vertices(&r.shape);
        let ext = |a: usize| {
            let (lo, hi) = v
                .iter()
                .fold((f64::MAX, f64::MIN), |(l, h), p| (l.min(p[a]), h.max(p[a])));
            (hi - lo) * 1000.0
        };
        let rms: Vec<String> = r.rms_px.iter().map(|x| format!("{x:.3}")).collect();
        tracing::info!(target: thinfer_core::trace::DIAG, dist, rms = %rms.join(" "), width_mm = ext(0), depth_mm = ext(2), "dense perspective");
    }
}

/// [`dense::refine`]'s smoothing: the bending stiffness of the face's
/// per-vertex refinement against the correspondences.
const REFINE_STIFF: f64 = 0.3;

/// Stiffnesses a held-out check tries (a decade in two steps; the child's
/// jaw picked the stiffest of a grid ending at 3, its error still falling).
const STIFF_CANDIDATES: [f64; 9] = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0];

/// A bound on an outline fit's rounds (they stop when the outline comes no
/// closer; this only bounds the work: at 8 the child's jaw was still closing).
const OUTLINE_ROUNDS_MAX: usize = 32;

/// The face refined per vertex against the real photos' dense
/// correspondences (`face_refine`, opt-in): [`dense::refine`] on `posed`
/// (the face at rest in each photo's expression). Logs each photo's
/// residual before and after; under `thinfer::heldout`, the residual on each
/// real photo held out of the refinement at several stiffnesses.
#[allow(clippy::too_many_arguments)]
fn refine_vertices(
    data: &AnnyData,
    rest: &[V3],
    posed: &[Vec<V3>],
    cameras: &[thinfer_models::character::face::fit::Camera],
    dense: &[Dense],
    ring: &[Option<f64>],
    sink: &dyn ProgressSink,
) -> Vec<V3> {
    let real: Vec<usize> = (0..posed.len()).filter(|&i| ring[i].is_none()).collect();
    let pick = |idx: &[usize]| {
        (
            idx.iter().map(|&i| posed[i].clone()).collect::<Vec<_>>(),
            idx.iter().map(|&i| cameras[i].clone()).collect::<Vec<_>>(),
            idx.iter().map(|&i| dense[i].clone()).collect::<Vec<_>>(),
        )
    };
    let (p, c, d) = pick(&real);
    let t = std::time::Instant::now();
    let out = dense::refine(data, rest, &p, &c, &d, REFINE_STIFF, Trust::Inliers);
    let zero = vec![[0.0; 3]; rest.len()];
    let round = |v: Vec<f64>| {
        v.iter()
            .map(|x| (x * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    };
    let moved: Vec<f64> = out.iter().map(|d| norm(*d)).filter(|&x| x > 0.0).collect();
    sink.note(&format!(
        "face refined per vertex in {:.1} s: residual {:?} -> {:?} px, {:.2} mm mean move",
        t.elapsed().as_secs_f64(),
        round(dense::residual_px(&p, &c, &d, &zero, Trust::Inliers)),
        round(dense::residual_px(&p, &c, &d, &out, Trust::Inliers)),
        moved.iter().sum::<f64>() / moved.len().max(1) as f64 * 1000.0
    ));
    if real.len() > 1 && tracing::enabled!(target: thinfer_core::trace::DIAG, tracing::Level::INFO)
    {
        for &k in &real {
            let others: Vec<usize> = real.iter().copied().filter(|&i| i != k).collect();
            let (op, oc, od) = pick(&others);
            let (kp, kc, kd) = pick(&[k]);
            let res: Vec<String> = STIFF_CANDIDATES
                .iter()
                .map(|&stiff| {
                    let off = dense::refine(data, rest, &op, &oc, &od, stiff, Trust::Inliers);
                    format!(
                        "{stiff}={:.3}",
                        dense::residual_px(&kp, &kc, &kd, &off, Trust::Inliers)[0]
                    )
                })
                .collect();
            tracing::info!(
                target: thinfer_core::trace::DIAG,
                photo = k,
                none = format!("{:.3}", dense::residual_px(&kp, &kc, &kd, &zero, Trust::Inliers)[0]),
                refined = %res.join(" "),
                "per-vertex held-out px"
            );
        }
    }
    out
}

/// Fit the face to an outline the front photo shows, per vertex, every
/// outline point kept: `outline` pairs it with the model's vertices as
/// posed in the photo (`pose`, seen by `cam`). Round after round while the
/// outline comes closer: its model side slides over the surface as it
/// moves, so its vertices pair anew each round. The stiffness is the
/// outline's own, by held-out fit over `blocks` blocks of it.
#[allow(clippy::too_many_arguments)]
fn fit_outline(
    data: &AnnyData,
    body: &mut thinfer_models::anny::model::Body,
    total: &mut [V3],
    pose: &dyn Fn(&[V3]) -> Vec<V3>,
    cam: &thinfer_models::character::face::fit::Camera,
    what: &str,
    blocks: usize,
    outline: &dyn Fn(&[V3]) -> Dense,
) {
    let nv = body.vertices.len();
    let mut last = f64::INFINITY;
    let mut stiff = None;
    for round in 0..OUTLINE_ROUNDS_MAX {
        let posed = pose(&body.vertices);
        let corr = outline(&posed);
        if corr.is_empty() {
            if round == 0 {
                tracing::warn!(target: thinfer_core::trace::DIAG, what, "outline fit: no outline to fit");
            }
            break;
        }
        let (p, c, d) = (vec![posed], vec![cam.clone()], vec![corr]);
        let zero = vec![[0.0; 3]; nv];
        let before = dense::residual_px(&p, &c, &d, &zero, Trust::All)[0];
        if before >= last {
            break;
        }
        last = before;
        let stiff = *stiff.get_or_insert_with(|| {
            outline_stiffness(data, &body.vertices, &p, &c, &d[0], what, blocks)
        });
        let off = dense::refine(data, &body.vertices, &p, &c, &d, stiff, Trust::All);
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            what,
            round,
            points = d[0].len(),
            stiff,
            before_px = format!("{before:.2}"),
            after_px = format!("{:.2}", dense::residual_px(&p, &c, &d, &off, Trust::All)[0]),
            "outline fit"
        );
        let moved: Vec<(u32, V3)> = off
            .iter()
            .enumerate()
            .filter(|(_, d)| **d != [0.0; 3])
            .map(|(v, d)| (v as u32, *d))
            .collect();
        dense::apply(data, body, &moved);
        for (t, d) in total.iter_mut().zip(&off) {
            *t = add(*t, *d);
        }
    }
}

/// The lids' outline in photo `ph` as correspondences for
/// [`dense::refine`]: Face Mesh's upper and lower lid contours, corner to
/// corner, a sample every pixel, each paired with the nearest projected
/// vertex of the same lid's rim on the model (`posed` as in the photo,
/// seen by `cam`). The rim is [`eye_tissue::rims`]'s, traced on the face at
/// rest (`rest`): the body is one closed skin, the lids folding into the
/// socket, so the opening has no boundary edges to find it by.
///
/// [`eye_tissue::rims`]: thinfer_models::character::eye_tissue::rims
fn lid_outline(
    data: &AnnyData,
    rest: &[V3],
    posed: &[V3],
    eyes: &[thinfer_models::character::surface::Eye],
    cam: &thinfer_models::character::face::fit::Camera,
    ph: &Photo,
) -> Dense {
    use thinfer_models::character::face::lids::MESH_EYES;
    if ph.mesh.len() < thinfer_models::character::face::MESH_POINTS {
        return Vec::new();
    }
    let rims = thinfer_models::character::eye_tissue::rims(data, rest, eyes);
    let mut out = Vec::new();
    for (eye, rim) in eyes.iter().zip(&rims) {
        let Some(rim) = rim else {
            tracing::warn!(target: thinfer_core::trace::DIAG, "lid outline: no rim traced for an eye");
            continue;
        };
        // The photo eye whose iris is nearest this eye's center.
        let c = cam.project(eye.center);
        let Some((upper, lower, _)) = MESH_EYES.iter().min_by(|a, b| {
            let d = |e: &([usize; 9], [usize; 9], [usize; 5])| {
                let i = ph.mesh[e.2[0]];
                (i[0] - c[0]).hypot(i[1] - c[1])
            };
            d(a).total_cmp(&d(b))
        }) else {
            continue;
        };
        for (contour, lid) in [(upper, &rim.upper), (lower, &rim.lower)] {
            let proj: Vec<[f64; 2]> = lid
                .iter()
                .map(|&v| cam.project(posed[v as usize]))
                .collect();
            let pts: Vec<[f64; 2]> = contour.iter().map(|&i| ph.mesh[i]).collect();
            for s in pts.windows(2) {
                let (a, b) = (s[0], s[1]);
                let n = (b[0] - a[0]).hypot(b[1] - a[1]).ceil().max(1.0) as usize;
                for k in 0..n {
                    let t = k as f64 / n as f64;
                    let e = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                    let d = |p: [f64; 2]| (p[0] - e[0]).hypot(p[1] - e[1]);
                    if let Some(i) =
                        (0..proj.len()).min_by(|&i, &j| d(proj[i]).total_cmp(&d(proj[j])))
                    {
                        out.push((lid[i], e));
                    }
                }
            }
        }
    }
    out
}

/// An outline's bending stiffness, chosen by held-out fit: the outline
/// (`corr`, in order along it) in `blocks` blocks (one per segment of the
/// landmark contour it follows),
/// refined on every other block and scored on the rest, then the other way
/// round; the candidate (those of the face's held-out check) that predicts
/// the held-out blocks best. The face's stiffness, set for its features,
/// smoothed the jaw's corners away and left the chin narrow.
fn outline_stiffness(
    data: &AnnyData,
    rest: &[V3],
    posed: &[Vec<V3>],
    cams: &[thinfer_models::character::face::fit::Camera],
    corr: &Dense,
    what: &str,
    blocks: usize,
) -> f64 {
    let half = |odd: usize| -> Dense {
        corr.iter()
            .enumerate()
            .filter(|(i, _)| (i * blocks / corr.len()) % 2 == odd)
            .map(|(_, c)| *c)
            .collect()
    };
    let halves = [half(0), half(1)];
    let scored: Vec<(f64, f64)> = STIFF_CANDIDATES
        .iter()
        .map(|&stiff| {
            let miss: f64 = (0..2)
                .map(|k| {
                    let off = dense::refine(
                        data,
                        rest,
                        posed,
                        cams,
                        &[halves[k].clone()],
                        stiff,
                        Trust::All,
                    );
                    let held = [halves[1 - k].clone()];
                    dense::residual_px(posed, cams, &held, &off, Trust::All)[0].powi(2)
                        * held[0].len() as f64
                })
                .sum();
            (stiff, (miss / corr.len().max(1) as f64).sqrt())
        })
        .collect();
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        what,
        held_out_px = %scored.iter().map(|(s, m)| format!("{s}={m:.2}")).collect::<Vec<_>>().join(" "),
        "outline stiffness"
    );
    scored
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(REFINE_STIFF, |s| s.0)
}

/// Face Mesh's iris centers (the subject's right, left).
const IRIS_CENTERS: [usize; 2] = [468, 473];

/// Face Mesh's face oval from one ear around the chin to the other.
const JAW_OVAL: [usize; 21] = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361,
    323, 454,
];

/// The jaw's outline in photo `ph` as correspondences for
/// [`dense::refine`]: Face Mesh's oval below the mouth's corners (the
/// parse's face|neck edge called the shadow under the chin neck: the chin
/// rose 35 px and narrowed); each outline pixel pairs with the nearest
/// projected vertex of the head's occluding contour (`verts` posed as in the photo, seen by `cam`: a front-facing
/// skin vertex next to a back-facing one). The jaw's
/// landmarks are 17 points on a fitted shape space: they kept the outline
/// a smooth curve, rounder than the photos' angled jaws (sP: 15% wide
/// near the chin).
fn jaw_outline(
    data: &AnnyData,
    verts: &[V3],
    cam: &thinfer_models::character::face::fit::Camera,
    ph: &Photo,
) -> Dense {
    if ph.mesh.len() < thinfer_models::character::face::MESH_POINTS {
        return Vec::new();
    }
    // Face Mesh's oval from ear to ear under the chin, below the mouth's
    // corners, a sample every pixel along it (straight between its points:
    // a corner stays a corner).
    let top = ph.lm[48][1].max(ph.lm[54][1]);
    let oval: Vec<[f64; 2]> = JAW_OVAL.iter().map(|&i| ph.mesh[i]).collect();
    let mut edges = Vec::new();
    for s in oval.windows(2) {
        let (a, b) = (s[0], s[1]);
        let n = (b[0] - a[0]).hypot(b[1] - a[1]).ceil().max(1.0) as usize;
        for k in 0..n {
            let t = k as f64 / n as f64;
            let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
            if p[1] >= top {
                edges.push(p);
            }
        }
    }
    // The model's occluding contour.
    let skin: Vec<[u32; 3]> = data
        .tris
        .iter()
        .zip(&data.tri_group)
        .filter(|(_, g)| **g == 0)
        .map(|(t, _)| *t)
        .collect();
    let normals = thinfer_models::character::vertex_normals(verts, &skin);
    let f = cam.forward();
    let facing = |v: u32| dot(normals[v as usize], f) < 0.0;
    let mut rim = vec![false; verts.len()];
    for t in &skin {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            if facing(a) != facing(b) {
                rim[if facing(a) { a } else { b } as usize] = true;
            }
        }
    }
    // The head's contour only: none below the chin's landmark (the neck's
    // edge, right under a small chin in the image, took the chin's outline:
    // the child's chin stayed narrow) and none on the photo's ears.
    use thinfer_models::character::face::class;
    let chin_z = landmark(verts, 8)[2];
    let (w, h) = (ph.img.w as i64, ph.img.h as i64);
    let rim: Vec<(u32, [f64; 2])> = rim
        .iter()
        .enumerate()
        .filter(|(v, r)| **r && verts[*v][2] >= chin_z)
        .map(|(v, _)| (v as u32, cam.project(verts[v])))
        .filter(|(_, q)| {
            let (x, y) = (q[0].floor() as i64, q[1].floor() as i64);
            !((0..w).contains(&x)
                && (0..h).contains(&y)
                && matches!(
                    ph.classes[(y * w + x) as usize],
                    class::L_EAR | class::R_EAR
                ))
        })
        .collect();
    edges
        .iter()
        .filter_map(|e| {
            rim.iter()
                .min_by(|a, b| {
                    let d = |p: [f64; 2]| (p[0] - e[0]).hypot(p[1] - e[1]);
                    d(a.1).total_cmp(&d(b.1))
                })
                .map(|&(v, _)| (v, *e))
        })
        .collect()
}

/// Fit the face of `doc`'s body to the photos `refs`; `reconstruct` shapes
/// it with MICA first (else the landmarks alone shape it).
/// Where the neck is measured below the chin, as a share of brows to chin.
const NECK_BELOW_CHIN: f64 = 0.35;
/// The neck's half width at most (m): wider is the shoulders or ears.
const NECK_HALF_MAX: f64 = 0.09;
/// Where the cranium is measured above the brows, as a share of brows to
/// chin: the temples' height, above the ears (sE's skull was 11% narrow
/// there, over the eye spacing, with the face's landmarks matched).
const CRANIUM_ABOVE_BROWS: f64 = 0.3;
/// The cranium's half width at most (m).
const CRANIUM_HALF_MAX: f64 = 0.12;

/// The most frontal real photo (not a drawn head view).
fn front_photo(
    cams: &[thinfer_models::character::face::fit::Camera],
    ring: &[Option<f64>],
) -> Option<usize> {
    (0..cams.len())
        .filter(|&i| ring.get(i).is_some_and(|r| r.is_none()))
        .max_by(|&a, &b| cams[a].forward()[1].total_cmp(&cams[b].forward()[1]))
}

/// The half width (px) of the run of `part` pixels through column `cx` on
/// photo row `row`. Only an edge against the background is the part's own:
/// one against hair may be hair across it (long hair falls in front of a
/// neck: sD's measured 0.74x the model's), one at the parse's crop is cut
/// short (sE's skull read 0.6x its width). One unseen side is the other's;
/// both, none.
fn photo_half(ph: &Photo, row: i64, cx: i64, part: u8, what: &str) -> Result<f64, String> {
    use thinfer_models::character::face::class;
    let (w, h) = (ph.img.w as i64, ph.img.h as i64);
    if !(0..h).contains(&row) || !(0..w).contains(&cx) {
        return Err("the row is outside the photo".into());
    }
    let at = |x: i64| ph.classes[(row * w + x) as usize];
    if at(cx) != part {
        return Err(format!("no {what} on the row (class {})", at(cx)));
    }
    // Each side's half width and the class past its edge.
    let edge = |step: i64| -> (f64, u8) {
        let mut x = cx;
        while (0..w).contains(&(x + step)) && at(x + step) == part {
            x += step;
        }
        let past = x + step;
        let beyond = if (0..w).contains(&past) {
            at(past)
        } else {
            class::NONE
        };
        ((x - cx).abs() as f64 + 0.5, beyond)
    };
    let ((l, lc), (r, rc)) = (edge(-1), edge(1));
    tracing::info!(target: thinfer_core::trace::DIAG, what, left_px = l, left_past = lc, right_px = r, right_past = rc, "width edges");
    // The neck meets clothing or the chest's skin below too; the head and
    // neck meet the background.
    let own = |c: u8| {
        c == class::BACKGROUND || (part == class::NECK && c != class::HAIR && c != class::NONE)
    };
    let (lh, rh) = (!own(lc), !own(rc));
    match (lh, rh) {
        (true, true) => Err("both sides unseen (hair or the parse's edge)".into()),
        (true, false) => Ok(r),
        (false, true) => Ok(l),
        (false, false) => Ok((l + r) / 2.0),
    }
}

/// The body of shape `s` with the face reconstruction's per-vertex
/// `offsets` (empty: none), as it is built: FLAME's head, skull included,
/// over the shaped body. (Measured without them, sE's skull read wider than
/// it renders, and the fit narrowed an already narrow skull.)
fn shaped(
    data: &AnnyData,
    s: &thinfer_models::anny::model::Shape,
    offsets: &[V3],
) -> Result<Vec<V3>, String> {
    let mut v = rest(data, &coefficients(data, s).map_err(|e| e.to_string())?).vertices;
    for (p, d) in v.iter_mut().zip(offsets) {
        *p = add(*p, *d);
    }
    Ok(v)
}

/// [`shaped`], standing at ease (arms down), as every view shows the body:
/// lowering the arms raises the shoulders toward the jaw, so a neck fitted
/// on the rest pose (arms out) rendered short and thin.
fn at_ease(
    data: &AnnyData,
    s: &thinfer_models::anny::model::Shape,
    offsets: &[V3],
) -> Result<Vec<V3>, String> {
    let mut body = rest(data, &coefficients(data, s).map_err(|e| e.to_string())?);
    for (p, d) in body.vertices.iter_mut().zip(offsets) {
        *p = add(*p, *d);
    }
    Ok(thinfer_models::anny::model::arms_down(data, &body))
}

/// A photo row a body part's width is measured on.
struct WidthRow<'a> {
    cam: &'a thinfer_models::character::face::fit::Camera,
    /// The face reconstruction's offsets ([`shaped`]).
    offsets: &'a [V3],
    row: f64,
    /// The part's half width at most (m): wider is another part.
    half_max: f64,
    what: &'static str,
}

/// Local changes and their values.
type Changes = Vec<(String, f64)>;

/// The model's width on the row: where its skin triangles' edges (both
/// ends within `half_max` of the middle) cross it; half the extent, in
/// pixels and in metres. (Vertices near the row sampled it too sparsely: a
/// few or none fell within a band, and the width jumped as the shape
/// changed.)
fn model_half(
    data: &AnnyData,
    s: &thinfer_models::anny::model::Shape,
    at: &WidthRow,
) -> Result<Option<(f64, f64)>, String> {
    let body = shaped(data, s, at.offsets)?;
    Ok(half_on(data, &body, at.cam, at.row, at.half_max))
}

/// [`model_half`] on an already shaped body.
fn half_on(
    data: &AnnyData,
    body: &[V3],
    cam: &thinfer_models::character::face::fit::Camera,
    row: f64,
    half_max: f64,
) -> Option<(f64, f64)> {
    let mut ext = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for (t, g) in data.tris.iter().zip(&data.tri_group) {
        if *g != 0 {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (body[t[k] as usize], body[t[(k + 1) % 3] as usize]);
            if a[0].abs() >= half_max || b[0].abs() >= half_max {
                continue;
            }
            let (pa, pb) = (cam.project(a), cam.project(b));
            if (pa[1] - row) * (pb[1] - row) > 0.0 || pa[1] == pb[1] {
                continue;
            }
            let f = (row - pa[1]) / (pb[1] - pa[1]);
            let (px, x) = (pa[0] + f * (pb[0] - pa[0]), a[0] + f * (b[0] - a[0]));
            ext = (ext.0.min(px), ext.1.max(px), ext.2.min(x), ext.3.max(x));
        }
    }
    let (lo, hi, xlo, xhi) = ext;
    (hi > lo).then_some(((hi - lo) / 2.0, (xhi - xlo) / 2.0))
}

/// The local changes `labels` solved in turn (each linear in it) until
/// the model's `measure` (px) reaches `target`; each change's value.
fn solve_changes(
    shape: &thinfer_models::anny::model::Shape,
    target: f64,
    labels: &[String],
    what: &str,
    measure: impl Fn(&thinfer_models::anny::model::Shape) -> Result<Option<f64>, String>,
) -> Result<Changes, String> {
    let mut shape = shape.clone();
    let mut out = Vec::new();
    for label in labels {
        let v0 = shape
            .local_changes
            .iter()
            .find(|(k, _)| k == label)
            .map_or(0.0, |(_, v)| *v);
        let with = |v: f64| {
            let mut s = shape.clone();
            s.local_changes.retain(|(k, _)| k != label);
            s.local_changes.push((label.clone(), v));
            s
        };
        let step = if v0 > 0.5 { -0.5 } else { 0.5 };
        let (Some(m0), Some(m1)) = (measure(&with(v0))?, measure(&with(v0 + step))?) else {
            tracing::info!(target: thinfer_core::trace::DIAG, what, "photo fit: the model has none");
            break;
        };
        if (m1 - m0).abs() < 1e-6 {
            tracing::info!(target: thinfer_core::trace::DIAG, what, label, "photo fit: the change does not move it");
            continue;
        }
        let want = v0 + step * (target - m0) / (m1 - m0);
        let v = want.clamp(-1.0, 1.0);
        tracing::info!(target: thinfer_core::trace::DIAG, what, label, photo_px = format!("{target:.1}"), model_px = format!("{m0:.1}"), from = format!("{v0:.2}"), to = format!("{v:.2}"), "photo fit");
        shape = with(v);
        out.push((label.clone(), v));
        if v == want {
            break;
        }
    }
    Ok(out)
}

/// [`solve_changes`] on a width row; also the model's own half width
/// (px, m) before the changes.
fn solve_width(
    data: &AnnyData,
    shape: &thinfer_models::anny::model::Shape,
    at: &WidthRow,
    half: f64,
    labels: &[String],
) -> Result<(Changes, Option<(f64, f64)>), String> {
    let own = model_half(data, shape, at)?;
    let out = solve_changes(shape, half, labels, at.what, |s| {
        Ok(model_half(data, s, at)?.map(|(px, _)| px))
    })?;
    Ok((out, own))
}

/// The labels of the local changes whose label contains `part` and one of
/// `names`, in `names`' order.
fn change_labels(data: &AnnyData, part: &str, names: &[&str]) -> Vec<String> {
    names
        .iter()
        .filter_map(|n| {
            data.local_change_labels
                .iter()
                .find(|l| l.contains(part) && l.contains(n))
                .cloned()
        })
        .collect()
}

/// The neck as wide as the most frontal real photo shows it, at its
/// narrowest between the chin and the shoulders: the parse's neck there
/// against the body's projected by the fitted camera (its own narrowest
/// between its chin and shoulders); the changes of [`NECK_WIDTH`] solved in
/// turn until one reaches it. (One row at a fixed depth under the chin
/// landed on the model's trapezius, whose shoulders sit high: it read
/// wider than the photo's neck and the fit thinned the neck to its limit.)
/// Also how much wider (half width, m) the photo's neck is than the
/// model's own: soft tissue over the neck the skin's generic relief
/// (sculpted on the model's neck) lies under.
fn neck_fit(
    data: &AnnyData,
    shape: &thinfer_models::anny::model::Shape,
    photos: &[Photo],
    cams: &[thinfer_models::character::face::fit::Camera],
    ring: &[Option<f64>],
    offsets: &[V3],
) -> Result<(Changes, f64), String> {
    use thinfer_models::character::face::class;
    let none = Ok((Vec::new(), 0.0));
    let labels = change_labels(data, "neck", &NECK_WIDTH);
    let Some(front) = front_photo(cams, ring).filter(|_| !labels.is_empty()) else {
        return none;
    };
    let (ph, cam) = (&photos[front], &cams[front]);
    let skip = |why: &str| {
        tracing::info!(target: thinfer_core::trace::DIAG, why, "neck width fit skipped");
        Ok((Vec::new(), 0.0))
    };
    let n = match neck_row(ph) {
        Ok(n) => n,
        Err(e) => return skip(&e),
    };
    let out_px = SHOULDER_OUT * n.half;
    let Some(shoulder) = photo_shoulder_row(ph, n.cx, out_px, n.row) else {
        return skip("no shoulder against the background in the wide parse");
    };
    let chin = ph.lm[8][1];
    let photo_min = ((chin.ceil() as i64 + 1)..(shoulder as i64))
        .filter_map(|y| photo_half(ph, y, n.cx, class::NECK, "neck").ok())
        .fold(f64::MAX, f64::min);
    if photo_min == f64::MAX {
        return skip("no row between the chin and the shoulders shows the neck");
    }
    let cx = n.cx as f64;
    // The model's narrowest neck (px, m) between its chin and shoulders.
    let model_min = |s: &thinfer_models::anny::model::Shape| -> Result<Option<(f64, f64)>, String> {
        let body = at_ease(data, s, offsets)?;
        let chin = cam.project(landmark(&body, 8))[1];
        let Some(end) = model_shoulder_row(data, &body, cam, cx, out_px, chin) else {
            return Ok(None);
        };
        Ok(((chin.ceil() as i64 + 1)..(end as i64))
            .filter_map(|y| half_on(data, &body, cam, y as f64, NECK_HALF_MAX))
            .min_by(|a, b| a.0.total_cmp(&b.0)))
    };
    let own = model_min(shape)?;
    tracing::info!(target: thinfer_core::trace::DIAG, photo_px = format!("{photo_min:.1}"), model_px = ?own.map(|o| (o.0 * 10.0).round() / 10.0), "neck narrowest half width");
    let out = solve_changes(shape, photo_min, &labels, "neck", |s| {
        Ok(model_min(s)?.map(|(px, _)| px))
    })?;
    let tissue = match own {
        Some((px, m)) if px > 0.0 => (photo_min - px).max(0.0) * m / px,
        _ => 0.0,
    };
    tracing::info!(target: thinfer_core::trace::DIAG, mm = format!("{:.1}", tissue * 1e3), "neck soft tissue past the model");
    Ok((out, tissue))
}

/// A photo's neck, measured on one row below the chin.
struct NeckRow {
    /// The row, and the chin's column.
    row: i64,
    cx: i64,
    /// The neck's half width on the row (px).
    half: f64,
}

/// The neck row of photo `ph` ([`NECK_BELOW_CHIN`]); why not, when the
/// photo does not show it.
fn neck_row(ph: &Photo) -> Result<NeckRow, String> {
    use thinfer_models::character::face::class;
    let h = ph.img.h as i64;
    let brow = (ph.lm[19][1] + ph.lm[24][1]) / 2.0;
    let chin = ph.lm[8];
    let cx = chin[0].round() as i64;
    if !(0..ph.img.w as i64).contains(&cx) {
        return Err("chin outside the photo".into());
    }
    // The parse covers a crop about the face: measure within what it reaches
    // under the chin (most of the way down), at most the usual depth.
    let parsed = |y: i64| {
        (0..h).contains(&y) && ph.classes[y as usize * ph.img.w + cx as usize] != class::NONE
    };
    let mut reach = chin[1].round() as i64;
    while parsed(reach + 1) {
        reach += 1;
    }
    let row = (chin[1] + NECK_BELOW_CHIN * (chin[1] - brow))
        .min(chin[1] + 0.8 * (reach as f64 - chin[1]))
        .round() as i64;
    if !parsed(row) || (row as f64 - chin[1]) < 0.08 * (chin[1] - brow) {
        return Err("the parse ends at the chin".into());
    }
    let half = photo_half(ph, row, cx, class::NECK, "neck")?;
    Ok(NeckRow { row, cx, half })
}

/// Where the shoulders are measured: as far out from the chin's column as
/// this many of the photo neck's half widths, on the trapezius' slope (the
/// same width in photo and model, in the photo's pixels).
const SHOULDER_OUT: f64 = 1.6;

/// The neck length change: it carries the head along the neck.
const NECK_LENGTH: [&str; 1] = ["height"];

/// The neck as long as the most frontal real photo shows it: how far below
/// the chin the shoulders' slope reaches [`SHOULDER_OUT`] neck half widths
/// out, photo against model, solved with [`NECK_LENGTH`] (the model's
/// shoulders sat high on a short neck: its neck row measured trapezius, and
/// the width fit saturated narrowing it). Also the head's move (m), which
/// the fitted cameras must follow.
fn neck_length_fit(
    data: &AnnyData,
    shape: &thinfer_models::anny::model::Shape,
    photos: &[Photo],
    cams: &[thinfer_models::character::face::fit::Camera],
    ring: &[Option<f64>],
    offsets: &[V3],
) -> Result<(Changes, V3), String> {
    let none = Ok((Vec::new(), [0.0; 3]));
    let labels = change_labels(data, "neck", &NECK_LENGTH);
    let Some(front) = front_photo(cams, ring).filter(|_| !labels.is_empty()) else {
        return none;
    };
    let (ph, cam) = (&photos[front], &cams[front]);
    let skip = |why: &str| {
        tracing::info!(target: thinfer_core::trace::DIAG, why, "neck length fit skipped");
        Ok((Vec::new(), [0.0; 3]))
    };
    let n = match neck_row(ph) {
        Ok(n) => n,
        Err(e) => return skip(&e),
    };
    let out = SHOULDER_OUT * n.half;
    let Some(photo_row) = photo_shoulder_row(ph, n.cx, out, n.row) else {
        return skip("no shoulder against the background in the wide parse");
    };
    let cx = n.cx as f64;
    let measure = |s: &thinfer_models::anny::model::Shape| -> Result<Option<f64>, String> {
        let body = at_ease(data, s, offsets)?;
        let chin = cam.project(landmark(&body, 8));
        Ok(model_shoulder_row(data, &body, cam, cx, out, chin[1]).map(|r| r - chin[1]))
    };
    let target = photo_row - ph.lm[8][1];
    let changes = solve_changes(shape, target, &labels, "neck length", measure)?;
    let mut after = shape.clone();
    for (label, v) in &changes {
        after.local_changes.retain(|(k, _)| k != label);
        after.local_changes.push((label.clone(), *v));
    }
    let (b0, b1) = (
        shaped(data, shape, offsets)?,
        shaped(data, &after, offsets)?,
    );
    let mut moved = [0.0; 3];
    for k in 0..68 {
        moved = add(moved, sub(landmark(&b1, k), landmark(&b0, k)));
    }
    let moved = moved.map(|c| c / 68.0);
    tracing::info!(target: thinfer_core::trace::DIAG, photo_px = format!("{target:.1}"), head_moved_mm = ?moved.map(|c| (c * 1e4).round() / 10.0), "neck length");
    Ok((changes, moved))
}

/// A face landmark (iBUG 68) on the body `verts`.
fn landmark(verts: &[V3], i: usize) -> V3 {
    let (t, b) = thinfer_models::character::face::lm68::LM68[i];
    (0..3).fold([0.0; 3], |p, k| add(p, scale(verts[t[k] as usize], b[k])))
}

/// The photo's first row below `from` where the person's outline, against
/// the background, reaches `out` px from column `cx` (either side; both
/// seen: their mean), on the zoomed-out parse (the face crop's ended above
/// the shoulders: sP's fit found none). An outline edge on hair is the
/// hair's, not the shoulder's: that side is unseen there.
fn photo_shoulder_row(ph: &Photo, cx: i64, out: f64, from: i64) -> Option<f64> {
    use thinfer_models::character::face::class;
    let (w, h) = (ph.img.w as i64, ph.img.h as i64);
    if ph.wide.len() != (w * h) as usize {
        return None;
    }
    let side = |step: i64| -> Option<f64> {
        (from..h).find_map(|y| {
            let at = |x: i64| ph.wide[(y * w + x) as usize];
            let mut x = cx;
            while (0..w).contains(&(x + step))
                && at(x + step) != class::BACKGROUND
                && at(x + step) != class::NONE
            {
                x += step;
            }
            let past = x + step;
            let edge = (0..w).contains(&past) && at(past) == class::BACKGROUND;
            ((x - cx).abs() as f64 >= out && edge && at(x) != class::HAIR).then_some(y as f64)
        })
    };
    match (side(-1), side(1)) {
        (Some(l), Some(r)) => Some((l + r) / 2.0),
        (l, r) => l.or(r),
    }
}

/// The model's counterpart of [`photo_shoulder_row`]: the highest point
/// below the chin (row `chin`) where its skin reaches `out` px from column
/// `cx` (either side; both: their mean).
fn model_shoulder_row(
    data: &AnnyData,
    body: &[V3],
    cam: &thinfer_models::character::face::fit::Camera,
    cx: f64,
    out: f64,
    chin: f64,
) -> Option<f64> {
    let proj: Vec<[f64; 2]> = body.iter().map(|p| cam.project(*p)).collect();
    // Per side, the least row past `out` along any skin edge.
    let mut best = [f64::MAX; 2];
    for (t, g) in data.tris.iter().zip(&data.tri_group) {
        if *g != 0 {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (proj[t[k] as usize], proj[t[(k + 1) % 3] as usize]);
            for (s, dir) in [-1.0, 1.0].into_iter().enumerate() {
                let (da, db) = (dir * (a[0] - cx) - out, dir * (b[0] - cx) - out);
                let mut rows = Vec::with_capacity(3);
                if da >= 0.0 {
                    rows.push(a[1]);
                }
                if db >= 0.0 {
                    rows.push(b[1]);
                }
                if da * db < 0.0 {
                    rows.push(a[1] + da / (da - db) * (b[1] - a[1]));
                }
                for r in rows {
                    if r > chin && r < best[s] {
                        best[s] = r;
                    }
                }
            }
        }
    }
    match best.map(|b| (b < f64::MAX).then_some(b)) {
        [Some(l), Some(r)] => Some((l + r) / 2.0),
        [l, r] => l.or(r),
    }
}

/// The cranium as wide as the most frontal real photo shows it, where its
/// skin meets the background (a bald or shaved head; a side against hair is
/// the other's, both: left as it is): the parse's skin across the temples
/// against the model's, the changes of [`CRANIUM_WIDTH`] solved in turn;
/// then its crown as high as the photo's, the same way ([`CRANIUM_HEIGHT`]).
/// The face's landmarks say nothing of the skull above them.
fn cranium_fit(
    data: &AnnyData,
    shape: &thinfer_models::anny::model::Shape,
    photos: &[Photo],
    cams: &[thinfer_models::character::face::fit::Camera],
    ring: &[Option<f64>],
    offsets: &[V3],
) -> Result<Changes, String> {
    use thinfer_models::character::face::class;
    let labels = change_labels_in(data, &CRANIUM_WIDTH);
    let Some(front) = front_photo(cams, ring).filter(|_| !labels.is_empty()) else {
        return Ok(Vec::new());
    };
    let (ph, cam) = (&photos[front], &cams[front]);
    let brow = (ph.lm[19][1] + ph.lm[24][1]) / 2.0;
    let chin = ph.lm[8][1];
    let cx = ((ph.lm[19][0] + ph.lm[24][0]) / 2.0).round() as i64;
    let row = (brow - CRANIUM_ABOVE_BROWS * (chin - brow)).round() as i64;
    let half = match photo_half(ph, row, cx, class::SKIN, "cranium") {
        Ok(h) => h,
        Err(why) => {
            tracing::info!(target: thinfer_core::trace::DIAG, why, "cranium width fit skipped");
            return Ok(Vec::new());
        }
    };
    let at = WidthRow {
        cam,
        offsets,
        row: row as f64,
        half_max: CRANIUM_HALF_MAX,
        what: "cranium",
    };
    // Diagnosis: the eye spacing in the same pixels, photo and model, so the
    // widths read in the units the renders are compared in.
    {
        let mid = |r: std::ops::Range<usize>| {
            let n = r.len() as f64;
            r.fold([0.0, 0.0], |a, i| {
                [a[0] + ph.lm[i][0] / n, a[1] + ph.lm[i][1] / n]
            })
        };
        let (l, r) = (mid(36..42), mid(42..48));
        let photo_iod = ((l[0] - r[0]).powi(2) + (l[1] - r[1]).powi(2)).sqrt();
        let mut body = rest(data, &coefficients(data, shape).map_err(|e| e.to_string())?);
        body.vertices = shaped(data, shape, offsets)?;
        let e: Vec<[f64; 2]> = thinfer_models::character::surface::eyes(data, &body)
            .iter()
            .map(|e| cam.project(e.center))
            .collect();
        let model_iod = if e.len() == 2 {
            ((e[0][0] - e[1][0]).powi(2) + (e[0][1] - e[1][1]).powi(2)).sqrt()
        } else {
            0.0
        };
        tracing::info!(target: thinfer_core::trace::DIAG, photo_iod, model_iod, photo_half = half, row, "cranium row");
    }
    let (mut out, _) = solve_width(data, shape, &at, half, &labels)?;
    // The crown: up the face's middle from the brows through skin to the
    // background (on hair, a hat, or past the parse: the skull unseen). The
    // model's: its highest skin seen by the camera, with the widths fitted.
    let (w, h) = (ph.img.w as i64, ph.img.h as i64);
    let class_at = |y: i64| ph.classes[(y * w + cx) as usize];
    let mut top = brow.round() as i64;
    while top > 0 && class_at(top - 1) == class::SKIN {
        top -= 1;
    }
    let above = if top > 0 {
        class_at(top - 1)
    } else {
        class::NONE
    };
    if !(0..w).contains(&cx) || !(0..h).contains(&top) || above != class::BACKGROUND {
        tracing::info!(target: thinfer_core::trace::DIAG, class = above, "crown fit skipped (not bare skin to the background)");
        return Ok(out);
    }
    let mut fitted = shape.clone();
    for (label, v) in &out {
        fitted.local_changes.retain(|(k, _)| k != label);
        fitted.local_changes.push((label.clone(), *v));
    }
    let skin = skin_vertices(data);
    let crown = solve_changes(
        &fitted,
        top as f64,
        &change_labels_in(data, &CRANIUM_HEIGHT),
        "crown",
        |s| {
            let body = shaped(data, s, offsets)?;
            Ok(skin
                .iter()
                .map(|&v| cam.project(body[v])[1])
                .min_by(f64::total_cmp))
        },
    )?;
    out.extend(crown);
    Ok(out)
}

/// The skin vertices (rendered skin triangles').
fn skin_vertices(data: &AnnyData) -> Vec<usize> {
    let mut on = vec![false; data.vertex_count()];
    for (t, g) in data.tris.iter().zip(&data.tri_group) {
        if *g == 0 {
            t.iter().for_each(|&v| on[v as usize] = true);
        }
    }
    (0..on.len()).filter(|&v| on[v]).collect()
}

/// [`change_labels`] over (region, name) pairs, in order.
fn change_labels_in(data: &AnnyData, names: &[(&str, &str)]) -> Vec<String> {
    names
        .iter()
        .flat_map(|(part, name)| change_labels(data, part, &[name]))
        .collect()
}

/// The crown height changes, in the order the fit uses them: the forehead's
/// height (the skull above the brows: sE's crown stood 5% of the eye
/// spacing too high), then the head's (the face's with it).
const CRANIUM_HEIGHT: [(&str, &str); 2] = [("forehead", "scale-vert"), ("head", "scale-vert")];

/// The cranium width changes, in the order the fit uses them (region,
/// name): the temples (the skull's width above the face), then the head's
/// width (the face's with it) for what the temples do not reach.
const CRANIUM_WIDTH: [(&str, &str); 2] = [("forehead", "temple"), ("head", "scale-horiz")];

/// The neck width changes, in the order the fit uses them: the
/// circumference (round, the usual neck), then its width alone (a neck
/// past the circumference's reach: a heavy neck, sE's 36% over the
/// model's).
const NECK_WIDTH: [&str; 2] = ["circ", "scale-horiz"];

pub async fn fit_photos(
    backend: &Arc<WgpuBackend>,
    data: &AnnyData,
    doc: &Doc,
    refs: &[ImageBytes],
    reconstruct: bool,
    head_views: Option<u64>,
    facial_hair: bool,
    face_refine: bool,
    sink: &dyn ProgressSink,
) -> Result<Likeness, String> {
    let Analyzed {
        photos,
        ring,
        drawn,
    } = analyze(backend, refs, head_views, sink).await?;
    sink.check_cancel()?;
    // The body without any earlier face fit: the fit owns the face changes.
    let mut base_doc = doc.clone();
    base_doc.local_changes.retain(|k, _| !is_face_change(k));
    let base_shape = base_doc.shape()?;
    let mut base = rest(
        data,
        &coefficients(data, &base_shape).map_err(|e| e.to_string())?,
    );
    let mut flame = None;
    let mut dense = Vec::new();
    let offsets = if reconstruct {
        let t = std::time::Instant::now();
        let FaceShape {
            offsets: o,
            flame: f,
            faces,
            dense: d,
        } = face_shape(backend, data, &base.vertices, &photos, sink).await?;
        sink.check_cancel()?;
        flame = Some((f, faces));
        dense = d;
        let moved: Vec<f64> = o.iter().map(|d| norm(*d)).filter(|&d| d > 0.0).collect();
        sink.note(&format!(
            "face shape from {} photo(s): {:.1} mm mean change over {} vertices in {:.1} s",
            photos.len(),
            moved.iter().sum::<f64>() / moved.len().max(1) as f64 * 1000.0,
            moved.len(),
            t.elapsed().as_secs_f64()
        ));
        let sparse: Vec<(u32, V3)> = o
            .iter()
            .enumerate()
            .filter(|(_, d)| **d != [0.0; 3])
            .map(|(v, d)| (v as u32, *d))
            .collect();
        log_miss("base", &base.vertices, &None);
        dense::apply(data, &mut base, &sparse);
        log_miss("transferred", &base.vertices, &flame);
        Some(o)
    } else {
        None
    };
    let lms: Vec<[[f64; 2]; 68]> = photos.iter().map(|p| p.lm).collect();
    let lambda_id = if offsets.is_some() {
        LAMBDA_ID_SHAPED
    } else {
        LAMBDA_ID
    };
    let mut f = fit(data, &base.vertices, &lms, &dense, &ring, lambda_id);
    sink.note(&format!(
        "face fit to {} photo(s): {:.2} mm landmark error, {} shape changes",
        photos.len(),
        f.rms_mm,
        f.identity.len()
    ));
    for (i, e) in f.expressions.iter().enumerate() {
        let mut top: Vec<(f64, &str)> = e
            .iter()
            .zip(thinfer_models::anny::FACIAL_ACTIONS)
            .filter(|(w, _)| **w > 0.05)
            .map(|(w, n)| (*w, n))
            .collect();
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        tracing::info!(target: thinfer_core::trace::DIAG, photo = i, expression = ?&top[..top.len().min(6)], "face fit");
    }
    let mut shape = base_shape;
    shape.local_changes.extend(f.identity.iter().cloned());
    // The fitted changes: the landmarks', then the skull's and neck's widths
    // (each replacing an earlier value of its label). The bake builds the
    // body from these, so every fit's change must be in them.
    let mut identity = f.identity.clone();
    let off = offsets.as_deref().unwrap_or(&[]);
    let mut set = |shape: &mut thinfer_models::anny::model::Shape, label: String, v: f64| {
        shape.local_changes.retain(|(k, _)| *k != label);
        shape.local_changes.push((label.clone(), v));
        identity.retain(|(k, _)| *k != label);
        identity.push((label, v));
    };
    for (label, v) in cranium_fit(data, &shape, &photos, &f.cameras, &ring, off)? {
        set(&mut shape, label, v);
    }
    // The neck's length moves the head: each camera follows it, so the head
    // still projects where it was fitted.
    let (length, moved) = neck_length_fit(data, &shape, &photos, &f.cameras, &ring, off)?;
    for (label, v) in length {
        set(&mut shape, label, v);
    }
    for c in &mut f.cameras {
        let d = c.r.map(|r| c.s * dot(r, moved));
        c.t = [c.t[0] - d[0], c.t[1] - d[1]];
    }
    let (neck, neck_fat) = neck_fit(data, &shape, &photos, &f.cameras, &ring, off)?;
    for (label, v) in neck {
        set(&mut shape, label, v);
    }
    let mut body = rest(
        data,
        &coefficients(data, &shape).map_err(|e| e.to_string())?,
    );
    let fa0 = data.phenotype_blendshapes();
    let nv = data.vertex_count();
    let actions = |e: &[f64; 52]| -> Vec<V3> {
        let mut v = vec![[0.0; 3]; nv];
        for (j, &w) in e.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let o = (fa0 + j) * nv * 3;
            for (p, d) in v
                .iter_mut()
                .zip(data.blendshapes[o..o + nv * 3].chunks_exact(3))
            {
                for (pk, &dk) in p.iter_mut().zip(d) {
                    *pk += w * dk as f64;
                }
            }
        }
        v
    };
    // Each action of a kind alone (an eye's blink, squint), at full weight.
    let each = |prefix: &str| -> Vec<(usize, Vec<V3>)> {
        thinfer_models::anny::FACIAL_ACTIONS
            .iter()
            .enumerate()
            .filter(|(_, n)| n.starts_with(prefix))
            .map(|(j, _)| {
                let mut one = [0.0; 52];
                one[j] = 1.0;
                (j, actions(&one))
            })
            .collect()
    };
    // What every photo shares is the face at rest, not an expression (hooded
    // lids, a mouth's set): each action's least weight over the photos joins
    // the shape; each photo keeps only its own change from it. (Identity
    // score of renders over three test faces: +0.003 mean against no bake,
    // better than baking the lid actions alone.)
    // The lids' and lips' rest is measured on the most frontal photo (see
    // `Fit::rest`): only the front sees how far the upper lid covers the
    // iris, and one photo is enough for that.
    let measured = |j: usize| {
        let n = thinfer_models::anny::FACIAL_ACTIONS[j];
        n.starts_with("eyeBlink")
            || n.starts_with("eyeSquint")
            || n.starts_with("eyeWide")
            || n == "mouthClose"
    };
    // The shared rest of every action not measured: its least weight over
    // the photos.
    let shared: [f64; 52] = std::array::from_fn(|j| {
        if measured(j) || f.expressions.len() < 2 {
            0.0
        } else {
            f.expressions
                .iter()
                .map(|e| e[j])
                .fold(f64::INFINITY, f64::min)
        }
    });
    // The lids: the eyeball the front photo shows between them (see
    // `lids::rest`), on the face at rest as it is drawn: its reconstructed
    // shape and the shared rest (a cheek's squint raises the lower lid: fitted
    // without it, the lower lid closed twice over).
    let mut measured_rest = f.rest;
    // The most frontal real photo.
    let front = (0..f.cameras.len())
        .filter(|&i| ring[i].is_none())
        .max_by(|&a, &b| f.cameras[a].forward()[1].total_cmp(&f.cameras[b].forward()[1]));
    // The eyeballs where the front photo shows the irises: the photo's eyes
    // look at the camera, so each eyeball's center lies straight behind its
    // iris. Carried by the skin around them, they lagged toward the nose as
    // the lids widened (pupils 0.02-0.07 of the eye's width nearer the inner
    // corner than the photo's, every subject: cross-eyed). Each moves in the
    // image plane only, before the lids are measured against it.
    let mut offsets = offsets;
    if let Some(front) = front {
        let mesh = &photos[front].mesh;
        if mesh.len() >= thinfer_models::character::face::MESH_POINTS {
            let cam = &f.cameras[front];
            let o = offsets.get_or_insert_with(|| vec![[0.0; 3]; nv]);
            let irises = [mesh[IRIS_CENTERS[0]], mesh[IRIS_CENTERS[1]]];
            for eye in dense::eye_vertices(data) {
                let center = scale(
                    eye.iter()
                        .fold([0.0; 3], |a, &v| add(a, add(body.vertices[v], o[v]))),
                    1.0 / eye.len() as f64,
                );
                let q = cam.project(center);
                let miss = |i: &[f64; 2]| (i[0] - q[0]).hypot(i[1] - q[1]);
                let iris = irises
                    .iter()
                    .min_by(|a, b| miss(a).total_cmp(&miss(b)))
                    .copied()
                    .unwrap_or([q[0], q[1]]);
                let shift = add(
                    scale(cam.r[0], (iris[0] - q[0]) / cam.s),
                    scale(cam.r[1], (iris[1] - q[1]) / cam.s),
                );
                tracing::info!(
                    target: thinfer_core::trace::DIAG,
                    miss_px = format!("{:.2}", miss(&iris)),
                    shift_mm = ?shift.map(|v| (v * 1e4).round() / 10.0),
                    "eyeball behind the photo's iris"
                );
                for &v in &eye {
                    o[v] = add(o[v], shift);
                }
            }
        }
    }
    let offsets = offsets;
    if let Some(front) = front {
        let zero = vec![[0.0; 3]; nv];
        let verts: Vec<V3> = body
            .vertices
            .iter()
            .zip(offsets.as_deref().unwrap_or(&zero[..]))
            .zip(actions(&shared))
            .map(|((v, o), d)| add(add(*v, *o), d))
            .collect();
        let at_rest = thinfer_models::anny::model::Body {
            vertices: verts,
            heads: body.heads.clone(),
            rest: body.rest.clone(),
        };
        let eyes = thinfer_models::character::surface::eyes(data, &at_rest);
        let skin: Vec<[u32; 3]> = data
            .tris
            .iter()
            .zip(&data.tri_group)
            .filter(|(_, g)| **g == 0)
            .map(|(t, _)| *t)
            .collect();
        let (blinks, squints) = (each("eyeBlink"), each("eyeSquint"));
        let ph = &photos[front];
        let lids = thinfer_models::character::face::lids::rest(
            &at_rest.vertices,
            &skin,
            &eyes,
            &blinks,
            &squints,
            &f.cameras[front],
            &thinfer_models::character::face::lids::PhotoEye::from_mesh(&ph.mesh),
        );
        tracing::info!(target: thinfer_core::trace::DIAG, ?lids, "face lid rest");
        for l in &lids {
            measured_rest[l.action] = l.weight;
        }
    }
    let resting: [f64; 52] = std::array::from_fn(|j| {
        if measured(j) {
            measured_rest[j]
        } else {
            shared[j]
        }
    });
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        resting = ?thinfer_models::anny::FACIAL_ACTIONS.iter().zip(&resting).filter(|(_, w)| w.abs() > 0.01).map(|(n, w)| format!("{n} {w:.2}")).collect::<Vec<_>>(),
        "face resting actions"
    );
    let rest_delta = actions(&resting);
    let mut total = offsets.unwrap_or_else(|| vec![[0.0; 3]; nv]);
    for (t, d) in total.iter_mut().zip(&rest_delta) {
        *t = add(*t, *d);
    }
    let sparse: Vec<(u32, V3)> = total
        .iter()
        .enumerate()
        .filter(|(_, d)| **d != [0.0; 3])
        .map(|(v, d)| (v as u32, *d))
        .collect();
    dense::apply(data, &mut body, &sparse);
    log_miss("fitted", &body.vertices, &flame);
    // Each photo's own expression (its change from the rest), per vertex.
    // The measured actions' rest is what the front photo shows: that photo
    // has none of them of its own, the others their change from it (against
    // the fitted weights, the front photo's mouth was opened by its measured
    // close: the photo's upper lip projected onto the inside of a raised lip
    // that rolled under once closed, a thin red line under skin-colored lip).
    let own: Vec<Vec<V3>> = f
        .expressions
        .iter()
        .map(|e| {
            actions(&std::array::from_fn(|j| match front {
                Some(fr) if measured(j) => e[j] - f.expressions[fr][j],
                _ => e[j] - resting[j],
            }))
        })
        .collect();
    let pose = |verts: &[V3]| -> Vec<Vec<V3>> {
        own.iter()
            .map(|d| verts.iter().zip(d).map(|(p, d)| add(*p, *d)).collect())
            .collect()
    };
    if face_refine && !dense.is_empty() {
        let d = refine_vertices(
            data,
            &body.vertices,
            &pose(&body.vertices),
            &f.cameras,
            &dense,
            &ring,
            sink,
        );
        let moved: Vec<(u32, V3)> = d
            .iter()
            .enumerate()
            .filter(|(_, d)| **d != [0.0; 3])
            .map(|(v, d)| (v as u32, *d))
            .collect();
        dense::apply(data, &mut body, &moved);
        for (t, d) in total.iter_mut().zip(&d) {
            *t = add(*t, *d);
        }
        log_miss("refined", &body.vertices, &flame);
    }
    // The jaw's outline as the front photo shows it (its angles), then the
    // lids' (the eye openings' length and corners: fitted only in height,
    // they ran long to the outer corners, the white past the iris read as
    // crossed eyes), per vertex.
    if let Some(fr) = front {
        let cam = f.cameras[fr].clone();
        let ph = &photos[fr];
        fit_outline(
            data,
            &mut body,
            &mut total,
            &|v| pose(v).swap_remove(fr),
            &cam,
            "jaw",
            JAW_OVAL.len() - 1,
            &|posed| jaw_outline(data, posed, &cam, ph),
        );
        let eyes = thinfer_models::character::surface::eyes(data, &body);
        let rest = body.vertices.clone();
        fit_outline(
            data,
            &mut body,
            &mut total,
            &|v| pose(v).swap_remove(fr),
            &cam,
            "lids",
            4 * 8,
            &|posed| lid_outline(data, &rest, posed, &eyes, &cam, ph),
        );
    }
    // The closed mouth sealed at its corners (the rest fit closes it where
    // the landmarks measure it; the corners can still part).
    if f.rest
        .iter()
        .zip(thinfer_models::anny::FACIAL_ACTIONS)
        .any(|(w, n)| *w > 0.0 && n == "mouthClose")
    {
        let seal = thinfer_models::character::face::lips::seal_corners(data, &body.vertices);
        dense::apply(data, &mut body, &seal);
        for (v, d) in &seal {
            total[*v as usize] = add(total[*v as usize], *d);
        }
    }
    // The lids' contour across each eye (the rest fit matched the opening
    // on its center column only), on the front photo, along the lids' own
    // actions.
    if let Some(front) = front {
        let eyes = thinfer_models::character::surface::eyes(data, &body);
        let skin: Vec<[u32; 3]> = data
            .tris
            .iter()
            .zip(&data.tri_group)
            .filter(|(_, g)| **g == 0)
            .map(|(t, _)| *t)
            .collect();
        let ph = &photos[front];
        let shape = thinfer_models::character::face::lids::contour(
            &body.vertices,
            &skin,
            &eyes,
            &each("eyeBlink"),
            &each("eyeSquint"),
            &resting,
            &f.cameras[front],
            &thinfer_models::character::face::lids::PhotoEye::from_mesh(&ph.mesh),
        );
        let max_mm = shape
            .iter()
            .map(|(_, d)| thinfer_models::anny::geom::norm(*d) * 1000.0)
            .fold(0.0, f64::max);
        tracing::info!(target: thinfer_core::trace::DIAG, moved = shape.len(), max_mm, "face lid contour");
        dense::apply(data, &mut body, &shape);
        for (v, d) in &shape {
            total[*v as usize] = add(total[*v as usize], *d);
        }
    }
    let atlas = SkinAtlas::new(data);
    let texels = skin_texels(data, &body, &atlas);
    let meshes = pose(&body.vertices);
    let (layer, colors) = project(
        data,
        &atlas,
        &texels,
        &meshes,
        &f.cameras,
        &photos,
        &f.photo_weights,
        &ring.iter().map(Option::is_some).collect::<Vec<_>>(),
        &silhouettes(&f, &photos, &ring, &drawn),
        facial_hair,
    );
    let eye_map = front.and_then(|i| {
        let eyes = thinfer_models::character::surface::eyes(data, &body);
        let n = super::look::EYE_TEXTURE;
        // The skin shades the eyes (the eyeballs themselves are not skin).
        let skin: Vec<[u32; 3]> = data
            .tris
            .iter()
            .zip(&data.tri_group)
            .filter(|(_, g)| **g == 0)
            .map(|(t, _)| *t)
            .collect();
        let occluder = thinfer_models::anny::geom::TriBvh::new(&body.vertices, &skin);
        let px = thinfer_models::character::face::eyeball::photo_texture(
            &eyes,
            &f.cameras[i],
            &photos[i],
            &texels,
            &layer,
            &occluder,
            n as usize,
        )?;
        image::RgbaImage::from_raw(n * eyes.len() as u32, n, px.concat())
    });
    use thinfer_models::character::hair::{FrontEdge, front_edge, hairline_samples};
    let edge = colors.hairline_z.and_then(|z| front_edge(data, &body, z));
    let (hairline, fringe) = match edge {
        Some(FrontEdge::Hairline(f)) => (Some(f), None),
        Some(FrontEdge::Fringe(l)) => (None, Some(l)),
        None => (None, None),
    };
    let hairline_curve = hairline_samples(data, &body, &colors.hairline_points);
    tracing::info!(target: thinfer_core::trace::DIAG, hairline_z = ?colors.hairline_z, hairline = ?hairline, fringe = ?fringe, curve = ?hairline_curve, "face fit");
    Ok(Likeness {
        identity,
        face: FaceImage::encode(&layer, colors.beard, eye_map)?,
        colors,
        hairline,
        fringe,
        hairline_curve,
        shape: encode_offsets(&total),
        front: photos.first().map(|p| super::strand_hair::Front {
            img: p.img.clone(),
            parse: p.wide.clone(),
            lm: p.lm,
        }),
        neck_fat,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_round_trip() {
        let offsets: Vec<V3> = vec![
            [0.0; 3],
            [0.0012, -0.0034, 0.00001],
            [0.0; 3],
            [-0.25, 0.3, -0.000004],
        ];
        let s = encode_offsets(&offsets).expect("moved vertices");
        let back = decode_offsets(&s).expect("decodes");
        // Unmoved vertices are dropped (sub-unit offsets round to zero).
        assert_eq!(back.iter().map(|(v, _)| *v).collect::<Vec<_>>(), [1, 3]);
        for (v, d) in back {
            for (a, b) in d.iter().zip(offsets[v as usize]) {
                assert!((a - b).abs() <= OFFSET_UNIT / 2.0 + 1e-12);
            }
        }
        assert!(encode_offsets(&[[0.0; 3]; 4]).is_none());
        assert!(decode_offsets(&b64::encode(&[1, 2, 3])).is_err());
    }
}
