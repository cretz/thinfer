//! Likeness from reference photos (body part): fit Anny's face to each
//! photo's landmarks and paint the photos into the skin. The result lives in
//! the character document (the fitted local changes, the colors and the
//! face texture), so later parts re-bake it without the photos.

use std::sync::Arc;

use image::{GrayImage, RgbImage};
use serde::{Deserialize, Serialize};
use thinfer_core::backend::WgpuBackend;
use thinfer_models::anny::AnnyData;
use thinfer_models::anny::geom::{V3, add, norm};
use thinfer_models::anny::model::{coefficients, rest};
use thinfer_models::character::atlas::SkinAtlas;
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
        let gloss = png(GrayImage::from_fn(w, h, |x, y| {
            image::Luma([layer.gloss[((y0 + y) * s + x0 + x) as usize]])
        }))?;
        Ok(Some(Self {
            gloss: Some(gloss),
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
        let Some(b) = &self.gloss else {
            return Ok(None);
        };
        let g = image::load_from_memory(&b64::decode(b)?)
            .map_err(|e| format!("gloss map: {e}"))?
            .to_luma8();
        if g.dimensions() != (self.w, self.h) {
            return Err("gloss map: inconsistent size".into());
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
        &read_file(&crate::model::FACE_PARSER)?,
    )
    .await
    .map_err(|e| format!("face models: {e}"))?;
    let mut photos = Vec::new();
    for (i, r) in refs.iter().enumerate() {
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
        )
        .await
        .map_err(|e| format!("head views: {e}"))?;
        let mut used = 0;
        for (yaw, img) in views::VIEWS.iter().zip(drawn) {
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
    let offsets = dense::deform(data, base, &flame, &mica.faces);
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
    let out = dense::refine(data, rest, &p, &c, &d, REFINE_STIFF);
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
        round(dense::residual_px(&p, &c, &d, &zero)),
        round(dense::residual_px(&p, &c, &d, &out)),
        moved.iter().sum::<f64>() / moved.len().max(1) as f64 * 1000.0
    ));
    if real.len() > 1 && tracing::enabled!(target: thinfer_core::trace::DIAG, tracing::Level::INFO)
    {
        for &k in &real {
            let others: Vec<usize> = real.iter().copied().filter(|&i| i != k).collect();
            let (op, oc, od) = pick(&others);
            let (kp, kc, kd) = pick(&[k]);
            let res: Vec<String> = [0.03, 0.1, 0.3, 1.0, 3.0]
                .iter()
                .map(|&stiff| {
                    let off = dense::refine(data, rest, &op, &oc, &od, stiff);
                    format!("{stiff}={:.3}", dense::residual_px(&kp, &kc, &kd, &off)[0])
                })
                .collect();
            tracing::info!(
                target: thinfer_core::trace::DIAG,
                photo = k,
                none = format!("{:.3}", dense::residual_px(&kp, &kc, &kd, &zero)[0]),
                refined = %res.join(" "),
                "per-vertex held-out px"
            );
        }
    }
    out
}

/// Fit the face of `doc`'s body to the photos `refs`; `reconstruct` shapes
/// it with MICA first (else the landmarks alone shape it).
/// Where the neck is measured below the chin, as a share of brows to chin.
const NECK_BELOW_CHIN: f64 = 0.35;
/// The neck's half width at most (m): wider is the shoulders or ears.
const NECK_HALF_MAX: f64 = 0.09;

/// The neck as wide as the most frontal real photo shows it: its parse's
/// neck across one row below the chin against the body's neck projected
/// there by the fitted camera; the neck circumference change solved
/// (linear in it). A side hidden by hair is taken from the other (the neck
/// is symmetric); hidden both sides, the neck is left as it is.
fn neck_fit(
    data: &AnnyData,
    shape: &thinfer_models::anny::model::Shape,
    photos: &[Photo],
    cams: &[thinfer_models::character::face::fit::Camera],
    ring: &[Option<f64>],
) -> Result<Option<(String, f64)>, String> {
    use thinfer_models::character::face::class;
    let Some(label) = data
        .local_change_labels
        .iter()
        .find(|l| l.contains("neck") && l.contains("circ"))
        .cloned()
    else {
        return Ok(None);
    };
    let Some(front) = (0..cams.len())
        .filter(|&i| ring.get(i).is_some_and(|r| r.is_none()))
        .max_by(|&a, &b| cams[a].forward()[1].total_cmp(&cams[b].forward()[1]))
    else {
        return Ok(None);
    };
    let (ph, cam) = (&photos[front], &cams[front]);
    let (w, h) = (ph.img.w, ph.img.h);
    let brow = (ph.lm[19][1] + ph.lm[24][1]) / 2.0;
    let chin = ph.lm[8];
    let skip = |why: &str| {
        tracing::info!(target: thinfer_core::trace::DIAG, why, "neck width fit skipped");
        Ok(None)
    };
    let cx = chin[0].round() as i64;
    if !(0..w as i64).contains(&cx) {
        return skip("chin outside the photo");
    }
    // The parse covers a crop about the face: measure within what it reaches
    // under the chin (most of the way down), at most the usual depth.
    let parsed = |y: i64| {
        (0..h as i64).contains(&y) && ph.classes[y as usize * w + cx as usize] != class::NONE
    };
    let mut reach = chin[1].round() as i64;
    while parsed(reach + 1) {
        reach += 1;
    }
    let row = (chin[1] + NECK_BELOW_CHIN * (chin[1] - brow))
        .min(chin[1] + 0.8 * (reach as f64 - chin[1]))
        .round() as i64;
    if !parsed(row) || (row as f64 - chin[1]) < 0.08 * (chin[1] - brow) {
        return skip("the parse ends at the chin");
    }
    let at = |x: i64| ph.classes[row as usize * w + x as usize];
    if at(cx) != class::NECK {
        return skip(&format!("no neck under the chin (class {})", at(cx)));
    }
    // Out from the middle to each edge. Hair beside a neck in a portrait
    // hangs beside or behind it (its edge against the hair is the neck's
    // own); only hair across the front would hide some of it, which a
    // portrait rarely shows.
    let edge = |step: i64| -> (f64, bool) {
        let mut x = cx;
        while (0..w as i64).contains(&(x + step)) && at(x + step) == class::NECK {
            x += step;
        }
        let past = x + step;
        let by_hair = (0..w as i64).contains(&past) && at(past) == class::HAIR;
        ((x - cx).abs() as f64 + 0.5, by_hair)
    };
    let ((l, lh), (r, rh)) = (edge(-1), edge(1));
    let half = (l + r) / 2.0;
    tracing::info!(target: thinfer_core::trace::DIAG, left_by_hair = lh, right_by_hair = rh, "neck edges");
    // The model's neck on that row: skin vertices projecting within a pixel
    // or two of it, near the middle; half its extent.
    let mut skin = vec![false; data.vertex_count()];
    for (t, g) in data.tris.iter().zip(&data.tri_group) {
        if *g == 0 {
            t.iter().for_each(|&v| skin[v as usize] = true);
        }
    }
    let model_half = |s: &thinfer_models::anny::model::Shape| -> Result<Option<f64>, String> {
        let body = rest(data, &coefficients(data, s).map_err(|e| e.to_string())?);
        let (lo, hi) = body
            .vertices
            .iter()
            .zip(&skin)
            .filter(|(v, on)| **on && v[0].abs() < NECK_HALF_MAX)
            .map(|(v, _)| cam.project(*v))
            .filter(|p| (p[1] - row as f64).abs() < 2.0)
            .fold((f64::MAX, f64::MIN), |(lo, hi), p| {
                (lo.min(p[0]), hi.max(p[0]))
            });
        Ok((hi > lo).then_some((hi - lo) / 2.0))
    };
    let v0 = shape
        .local_changes
        .iter()
        .find(|(k, _)| *k == label)
        .map_or(0.0, |(_, v)| *v);
    let with = |v: f64| {
        let mut s = shape.clone();
        s.local_changes.retain(|(k, _)| *k != label);
        s.local_changes.push((label.clone(), v));
        s
    };
    let step = if v0 > 0.5 { -0.5 } else { 0.5 };
    let (Some(m0), Some(m1)) = (model_half(&with(v0))?, model_half(&with(v0 + step))?) else {
        return skip("no model neck on the row");
    };
    if (m1 - m0).abs() < 1e-6 {
        return skip("the change does not move the neck");
    }
    let v = (v0 + step * (half - m0) / (m1 - m0)).clamp(-1.0, 1.0);
    tracing::info!(target: thinfer_core::trace::DIAG, photo_px = format!("{:.1}", 2.0 * half), model_px = format!("{:.1}", 2.0 * m0), from = format!("{v0:.2}"), to = format!("{v:.2}"), "neck width fit");
    Ok(Some((label, v)))
}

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
    let f = fit(data, &base.vertices, &lms, &dense, &ring, lambda_id);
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
    if let Some((label, v)) = neck_fit(data, &shape, &photos, &f.cameras, &ring)? {
        shape.local_changes.retain(|(k, _)| *k != label);
        shape.local_changes.push((label, v));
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
    // The lids: the eyeball the front photo shows between them (see
    // `lids::rest`), on the face at rest with its reconstructed shape.
    let mut measured_rest = f.rest;
    // The most frontal real photo.
    let front = (0..f.cameras.len())
        .filter(|&i| ring[i].is_none())
        .max_by(|&a, &b| f.cameras[a].forward()[1].total_cmp(&f.cameras[b].forward()[1]));
    if let Some(front) = front {
        let verts: Vec<V3> = match &offsets {
            Some(o) => body
                .vertices
                .iter()
                .zip(o)
                .map(|(v, d)| add(*v, *d))
                .collect(),
            None => body.vertices.clone(),
        };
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
        let (blinks, squints) = (each("eyeBlink"), each("eyeSquint"));
        let ph = &photos[front];
        let lids = thinfer_models::character::face::lids::rest(
            &at_rest.vertices,
            &skin,
            &eyes,
            &blinks,
            &squints,
            &f.cameras[front],
            &ph.classes,
            ph.img.w,
            ph.img.h,
        );
        tracing::info!(target: thinfer_core::trace::DIAG, ?lids, "face lid rest");
        for l in &lids {
            measured_rest[l.action] = l.weight;
        }
    }
    let resting: [f64; 52] = std::array::from_fn(|j| {
        if measured(j) {
            measured_rest[j]
        } else if f.expressions.len() >= 2 {
            f.expressions
                .iter()
                .map(|e| e[j])
                .fold(f64::INFINITY, f64::min)
        } else {
            0.0
        }
    });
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
        identity: f.identity,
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
