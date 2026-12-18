//! Strand hair from the photo: a strand model grows the person's hair on its
//! own template head; the result is a groom
//! ([`thinfer_models::character::groom::Groom`]) the hair is cut from.

use std::sync::Arc;

use thinfer_client::progress::Stage;
use thinfer_core::backend::WgpuBackend;
use thinfer_core::format::pytorch::load_tree;
use thinfer_models::anny::AnnyData;
use thinfer_models::anny::geom::V3;
use thinfer_models::character::face::lm68::LM68;
use thinfer_models::character::graph::Safetensors;
use thinfer_models::character::groom::{Groom, GroomPhoto, Similarity};
use thinfer_models::character::hair;
use thinfer_models::character::safehair::{self, Template};
use thinfer_models::character::safehair_refine;
use thinfer_models::character::strand_curl::Bank;

use crate::progress::ProgressSink;
use thinfer_models::faceswap::image::Image;

use super::Doc;

/// The first photo, as the strand models read it: the image, its face-parse
/// classes per pixel (the wide parse, which reaches the whole hair), its 68
/// landmarks.
pub struct Front {
    pub img: Image,
    pub parse: Vec<u8>,
    pub lm: [[f64; 2]; 68],
}

/// Which model makes the hair.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HairModel {
    /// Cards grown from what the photos measure (length, volume, outline).
    Procedural,
    /// SAFE-Hair: strands from the front photo (the default: closest to the
    /// person's hair, and its weights download like any model's).
    #[default]
    SafeHair,
    /// DiffLocks: strands from the front photo.
    DiffLocks,
}

impl std::str::FromStr for HairModel {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "procedural" => Ok(Self::Procedural),
            "safe-hair" => Ok(Self::SafeHair),
            "difflocks" => Ok(Self::DiffLocks),
            _ => Err(format!(
                "hair model {s}: procedural, safe-hair or difflocks"
            )),
        }
    }
}

/// SAFE-Hair's canonical frame (mm, y up, z front) to Anny's (m, z up, -y
/// front), and back.
fn to_anny(p: V3) -> V3 {
    [p[0] / 1000.0, -p[2] / 1000.0, p[1] / 1000.0]
}

fn from_anny(a: V3) -> V3 {
    [a[0] * 1000.0, a[2] * 1000.0, -a[1] * 1000.0]
}

/// [`from_anny`] as a matrix.
const FROM_ANNY: [[f64; 3]; 3] = [[1000.0, 0.0, 0.0], [0.0, 0.0, 1000.0], [0.0, -1000.0, 0.0]];

/// SAFE-Hair's groom for the person in `front` (the photo and its 68
/// landmarks): its template head fitted to this body's head, the body's own
/// landmarks carried into the template's frame for the photo's camera.
pub async fn safe_hair(
    backend: &Arc<WgpuBackend>,
    data: &AnnyData,
    doc: &Doc,
    front: &Front,
    seed: u64,
    sink: &dyn crate::progress::ProgressSink,
) -> Result<Option<Groom>, String> {
    let t0 = std::time::Instant::now();
    let [ckpt, bank] = &crate::model::SAFE_HAIR;
    let read = |f| super::likeness::read_file(f);
    let on = OnTemplate::new(data, doc)?;
    let bank = Bank::from_npz(&read(bank)?)?;
    let tree = load_tree(&read(ckpt)?).map_err(|e| format!("safe-hair: {e:?}"))?;
    tracing::info!(target: thinfer_core::trace::DIAG, secs = format!("{:.1}", t0.elapsed().as_secs_f64()), "safe-hair loaded (template, curls, weights)");
    let sd = tree.get("model").ok_or("safe-hair: no model state")?;
    sink.check_cancel()?;
    let strands = safehair::from_photo(
        backend,
        sd,
        &on.tpl,
        &bank,
        &front.img,
        &front.parse,
        &front.lm,
        &on.lm3d,
        seed,
        // Hair said or measured straight gets no curls (the network still
        // adds a little wave to straight photos).
        if doc.hair.as_ref().is_some_and(|h| h.curl == 0.0) {
            0.0
        } else {
            1.0
        },
        // Hair said or measured curly gets at least that much: the style's
        // curl (0 straight .. 1 tight curls, calibrated on real photos) as
        // a place among the bank's real strands. (The network drew a
        // short head of tight curls slicked straight, the measured curl
        // unused.)
        doc.hair.as_ref().map_or(0.0, |h| bank.curl_at(h.curl)),
    )
    .await
    .map_err(|e| format!("safe-hair: {e}"))?;
    sink.check_cancel()?;
    tracing::info!(target: thinfer_core::trace::DIAG, strands = strands.strands.len(), iou = format!("{:.3}", strands.iou), secs = format!("{:.1}", t0.elapsed().as_secs_f64()), "safe-hair groom");
    Ok(fits(&strands).then(|| on.groom(&strands)))
}

/// SAFE-Hair's template head fitted to this body's head, and the body's own
/// landmarks carried into the template's frame (where the photo's camera is
/// fitted and the photo refinement runs).
struct OnTemplate {
    tpl: Template,
    /// Template frame (as Anny's) to the body.
    sim: Similarity,
    lm3d: [V3; 68],
    head_pts: Vec<V3>,
    eye_z: f64,
}

impl OnTemplate {
    fn new(data: &AnnyData, doc: &Doc) -> Result<Self, String> {
        let [head, roots] = &crate::model::HAIR_TEMPLATE;
        let text = |f| String::from_utf8(super::likeness::read_file(f)?).map_err(|e| e.to_string());
        let tpl = Template::build(&text(head)?, &text(roots)?).map_err(|e| e.to_string())?;
        let body = doc.body(data)?;
        let (head_pts, eye_z) = hair::head_points(data, &body).ok_or("hair: no head")?;
        let sim = Self::head(&tpl).fit(&head_pts, eye_z);
        let lm3d: [V3; 68] = LM68.map(|(t, b)| {
            let mut p = [0.0; 3];
            for k in 0..3 {
                for (a, v) in p.iter_mut().zip(body.vertices[t[k] as usize]) {
                    *a += b[k] * v;
                }
            }
            from_anny(sim.invert(p))
        });
        Ok(Self {
            tpl,
            sim,
            lm3d,
            head_pts,
            eye_z,
        })
    }

    /// The template's head as a groom's (Anny's frame).
    fn head(tpl: &Template) -> Groom {
        Groom {
            head: tpl.head.iter().map(|&p| to_anny(p)).collect(),
            head_tris: tpl.head_tris.clone(),
            ..Default::default()
        }
    }

    /// The refinement's strands (template frame) as a groom on its head,
    /// with the photo they were fitted to.
    fn groom(&self, r: &safehair_refine::Refined) -> Groom {
        Groom {
            strands: r
                .strands
                .iter()
                .map(|s| s.iter().map(|&p| to_anny(p)).collect())
                .collect(),
            photo: r.photo.as_ref().map(|p| GroomPhoto {
                cam: p.cam.on_frame(FROM_ANNY),
                eye: to_anny(p.eye),
                ..p.clone()
            }),
            ..Self::head(&self.tpl)
        }
    }

    /// Another model's groom carried into the template's frame (its head
    /// fitted to this body's).
    fn carry(&self, g: &Groom) -> Vec<Vec<V3>> {
        let to_body = g.fit(&self.head_pts, self.eye_z);
        g.strands
            .iter()
            .map(|s| {
                s.iter()
                    .map(|&p| from_anny(self.sim.invert(to_body.apply(p))))
                    .collect()
            })
            .collect()
    }
}

/// MediaPipe's forehead point (10) sits this share of the chin-to-brows
/// distance above the brows (median of the 18 test photos; sd 0.019).
const FOREHEAD_OVER_BROWS: f64 = 0.219;
/// DiffLocks' crop: the face's larger side times this, centred between
/// forehead and chin at this share toward the chin, at this many pixels.
const CROP_FACE: f64 = 2.8;
const CROP_TOWARD_CHIN: f64 = 0.6;
const CROP_SIDE: usize = 770;
/// Strands decoded: twice the cards cut from them.
const DIFFLOCKS_STRANDS: usize = 16000;

/// DiffLocks' crop (`crop_face`) from the 68 landmarks: the face box from
/// the cheeks (0, 16), the brows (19, 24) carried up to MediaPipe's forehead
/// point, and the chin (8); black outside the photo.
fn difflocks_crop(img: &Image, lm: &[[f64; 2]; 68]) -> Image {
    let brow = (lm[19][1] + lm[24][1]) / 2.0;
    let chin = lm[8][1];
    let forehead = brow - FOREHEAD_OVER_BROWS * (chin - brow);
    let w = lm[16][0] - lm[0][0];
    let size = (w.max(chin - forehead) * CROP_FACE).round();
    let cx = (lm[0][0] + lm[16][0]) / 2.0;
    let cy = forehead * (1.0 - CROP_TOWARD_CHIN) + chin * CROP_TOWARD_CHIN;
    let (x0, y0) = (cx - size / 2.0, cy - size / 2.0);
    let s = size / CROP_SIDE as f64;
    let mut data = vec![0.0f32; CROP_SIDE * CROP_SIDE * 3];
    for y in 0..CROP_SIDE {
        for x in 0..CROP_SIDE {
            // Area average over the source pixels this one covers.
            let (sx0, sy0) = (x0 + x as f64 * s, y0 + y as f64 * s);
            let mut acc = [0.0f64; 3];
            let mut n = 0.0;
            let k = s.ceil().max(1.0) as i64;
            for dy in 0..k {
                for dx in 0..k {
                    let (px, py) = (
                        (sx0 + dx as f64 + 0.5).floor() as i64,
                        (sy0 + dy as f64 + 0.5).floor() as i64,
                    );
                    n += 1.0;
                    if px >= 0 && py >= 0 && (px as usize) < img.w && (py as usize) < img.h {
                        let at = (py as usize * img.w + px as usize) * 3;
                        for (a, v) in acc.iter_mut().zip(&img.data[at..at + 3]) {
                            *a += *v as f64;
                        }
                    }
                }
            }
            for c in 0..3 {
                data[(y * CROP_SIDE + x) * 3 + c] = (acc[c] / n) as f32;
            }
        }
    }
    Image {
        w: CROP_SIDE,
        h: CROP_SIDE,
        data,
    }
}

/// DiffLocks' groom for the person in `front`: the crop's DINOv2-L
/// features, the scalp texture diffused from seeded noise, strands decoded
/// at roots drawn by its density, on DiffLocks' SMPL-X head.
pub async fn diff_locks(
    backend: &Arc<WgpuBackend>,
    data: &AnnyData,
    doc: &Doc,
    front: &Front,
    seed: u64,
    sink: &dyn ProgressSink,
) -> Result<Option<Groom>, String> {
    use thinfer_models::character::{difflocks, dinov2};
    let t0 = std::time::Instant::now();
    let [diffusion, codec, dino, scalp_ply, body_ply] = &crate::model::DIFFLOCKS;
    let read = |f| super::likeness::read_file(f);
    let e = |e: thinfer_core::onnx::OnnxError| format!("difflocks: {e}");
    let crop = difflocks_crop(&front.img, &front.lm);
    let feats = {
        let tree = load_tree(&read(dino)?).map_err(|e| format!("dinov2: {e:?}"))?;
        let cfg = dinov2::Config {
            prefix: String::new(),
            dim: difflocks::FEAT,
            depth: 24,
            heads: 16,
            size: CROP_SIDE,
            pos: dinov2::PosResize::Antialiased,
        };
        dinov2::run(backend, &tree, &cfg, &crop).await.map_err(e)?
    };
    let texture = {
        let bytes = read(diffusion)?;
        let w = Safetensors::new(&bytes).map_err(e)?;
        let noise = thinfer_models::ltx::sampler::gaussian_noise(
            difflocks::CH * difflocks::SIZE * difflocks::SIZE,
            seed,
        );
        difflocks::sample(backend, &w, &feats.patches, &feats.cls, &noise, |i| {
            sink.stage(Stage::Step {
                i: i as u32 + 1,
                n: difflocks::STEPS as u32,
            });
        })
        .await
        .map_err(e)?
    };
    let scalp = difflocks::Scalp::build(&difflocks::Ply::parse(&read(scalp_ply)?)?)?;
    let roots = difflocks::roots(&texture, DIFFLOCKS_STRANDS, seed);
    let tree = load_tree(&read(codec)?).map_err(|e| format!("strand codec: {e:?}"))?;
    let strands = difflocks::decode(backend, &tree, &scalp, &roots)
        .await
        .map_err(e)?;
    // The head the strands grew on: the SMPL-X body's top 25 cm.
    let body = difflocks::Ply::parse(&read(body_ply)?)?;
    let verts = body.positions().ok_or("difflocks: body has no positions")?;
    let top = verts.iter().map(|v| v[1]).fold(f64::MIN, f64::max);
    let keep: Vec<bool> = verts.iter().map(|v| v[1] > top - SMPLX_HEAD).collect();
    let mut idx = vec![u32::MAX; verts.len()];
    let mut head = Vec::new();
    for (i, v) in verts.iter().enumerate() {
        if keep[i] {
            idx[i] = head.len() as u32;
            head.push(smplx_to_anny(*v));
        }
    }
    let head_tris = body
        .faces
        .iter()
        .filter(|f| f.iter().all(|&i| keep[i as usize]))
        .map(|f| f.map(|i| idx[i as usize]))
        .collect();
    let grown = Groom {
        strands: strands
            .iter()
            .map(|s| s.iter().map(|&p| smplx_to_anny(p)).collect())
            .collect(),
        colors: Vec::new(),
        head,
        head_tris,
        photo: None,
    };
    tracing::info!(target: thinfer_core::trace::DIAG, strands = strands.len(), secs = format!("{:.1}", t0.elapsed().as_secs_f64()), "difflocks groom");
    // DiffLocks reads the hair's length only as far as its crop reaches:
    // SAFE-Hair's refinement fits it to the photo's hair.
    // On the template's head: DiffLocks' is the SMPL-X body's top, open at
    // the neck, which has no inside to keep strands out of.
    let on = OnTemplate::new(data, doc)?;
    let fitted = safehair::fit_to_photo(
        &on.carry(&grown),
        &on.tpl.head,
        &on.tpl.head_tris,
        &front.img,
        &front.parse,
        &front.lm,
        &on.lm3d,
        seed,
    );
    tracing::info!(target: thinfer_core::trace::DIAG, secs = format!("{:.1}", t0.elapsed().as_secs_f64()), "difflocks fitted to the photo");
    Ok(fits(&fitted).then(|| on.groom(&fitted)))
}

/// A strand model's groom stands for the photo's hair only as far as its
/// silhouette covers the photo's (intersection over union, after the
/// photo refinement): fitted hair reaches ~0.9 (sD 0.90, sB 0.88); hair the
/// model cannot draw (natural hair pulled back: 0.07) or a bald head's few
/// stray strands (0.02) fall far short, and the style's own hair (or none)
/// stands instead.
const MIN_GROOM_IOU: f64 = 0.5;

fn fits(r: &safehair_refine::Refined) -> bool {
    let ok = r.iou >= MIN_GROOM_IOU;
    if !ok {
        tracing::info!(target: thinfer_core::trace::DIAG, iou = format!("{:.3}", r.iou), "strand groom does not fit the photo's hair: not used");
    }
    ok
}

/// The SMPL-X head's height below its top (m): the shoulders start ~30 cm down.
const SMPLX_HEAD: f64 = 0.25;

/// DiffLocks' body frame (m, y up, z front) to Anny's (z up, -y front).
fn smplx_to_anny(p: [f64; 3]) -> V3 {
    [p[0], -p[2], p[1]]
}
