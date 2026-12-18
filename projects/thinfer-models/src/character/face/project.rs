//! Paint photos into the head's skin sheet. Each photo is seen through its
//! own fitted mesh (its expression) and camera; a texel takes the photo's
//! color where the photo sees that surface point. Photos blend by how
//! squarely they face the surface (sharply: the squarest view dominates);
//! coverage only needs the point visible, not grazing, and on skin in the
//! parse (a single frontal photo covers the cheeks, jaw and ears). The blend alpha is smoothed on the mesh (so it
//! stays continuous across UV seams) and fades out before the sheet's edge
//! (the neck seam); the photo's skin tone colors the rest of the body.
//!
//! Delighting: each photo's lighting is fitted as second-order spherical
//! harmonics over its clear skin (luminance against the fitted mesh's
//! normals, robust to beards and shadows) and divided out, so the sheet holds
//! albedo the renderer can light. Each photo's exposure and white balance
//! are then matched to the photo seeing the most clear skin, on the skin both
//! see.

use super::fit::Camera;
use super::{Photo, class};
use crate::anny::AnnyData;
use crate::anny::geom::{V3, dot};
use crate::character::atlas::{Sheet, SkinAtlas};
use crate::character::surface::Texel;
use crate::character::vertex_normals;
use crate::faceswap::image::Image;

/// The head: everything within this of the crown (m).
const HEAD_DEPTH: f64 = 0.32;
/// The photo fades out over this much above the bottom of the head (m).
const NECK_FADE: f64 = 0.08;
/// Parse class weights in the photo's skin mask.
const SKIN_CLASSES: [(u8, f32); 11] = [
    (class::SKIN, 1.0),
    (class::L_BROW, 1.0),
    (class::R_BROW, 1.0),
    (class::L_EYE, 1.0),
    (class::R_EYE, 1.0),
    (class::NOSE, 1.0),
    (class::U_LIP, 1.0),
    (class::L_LIP, 1.0),
    (class::L_EAR, 0.8),
    (class::R_EAR, 0.8),
    (class::NECK, 0.7),
];

/// Parse classes around the person: background, clothes, a hat, outside
/// the parsed crop.
const NOT_PERSON: [u8; 4] = [0, 16, 18, class::NONE];

/// How much of the estimated occlusion comes out of the photos (an
/// estimate's share of the real contact shading).
pub const AO_REMOVE: f64 = 0.7;

/// Occlusion (0 enclosed .. 1 open) at each head texel on `verts`, sampled
/// every fourth texel like the baked map (the nearest sample stands in).
fn head_occlusion(data: &AnnyData, texels: &[Texel], head: &[usize], verts: &[V3]) -> Vec<f64> {
    let normals = vertex_normals(verts, &data.tris);
    let bvh = crate::anny::geom::TriBvh::new(verts, &data.tris);
    let on = |ti: usize| -> Texel {
        let t = &texels[ti];
        let tri = data.tris[t.tri as usize];
        let (mut p, mut n) = ([0.0; 3], [0.0; 3]);
        for (&v, &w) in tri.iter().zip(&t.w) {
            for a in 0..3 {
                p[a] += w * verts[v as usize][a];
                n[a] += w * normals[v as usize][a];
            }
        }
        Texel {
            sheet: t.sheet,
            x: t.x,
            y: t.y,
            p,
            n,
            tri: t.tri,
            w: t.w,
        }
    };
    let picks: Vec<usize> = head
        .iter()
        .copied()
        .filter(|&i| texels[i].x.is_multiple_of(4) && texels[i].y.is_multiple_of(4))
        .collect();
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 8);
    let chunk = picks.len().div_ceil(threads).max(1);
    let values: Vec<f32> = std::thread::scope(|sc| {
        let jobs: Vec<_> = picks
            .chunks(chunk)
            .map(|part| {
                let (on, bvh) = (&on, &bvh);
                sc.spawn(move || {
                    part.iter()
                        .map(|&i| crate::character::surface::texel_ao(&on(i), bvh))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        jobs.into_iter()
            .flat_map(|j| j.join().unwrap_or_default())
            .collect()
    });
    let at: std::collections::HashMap<(u32, u32), f32> = picks
        .iter()
        .zip(values)
        .map(|(&i, v)| ((texels[i].x / 4, texels[i].y / 4), v))
        .collect();
    head.iter()
        .map(|&i| {
            let t = &texels[i];
            at.get(&(t.x / 4, t.y / 4)).copied().unwrap_or(1.0).max(0.3) as f64
        })
        .collect()
}

/// Photos blend by facing to this power: the squarest view dominates each
/// texel (several views of one face never align exactly, and an even blend
/// ghosts).
const VIEW_SHARPNESS: i32 = 8;
/// The broad band (light, color) blends views softly, by facing to this
/// power, so they hand over without a seam.
const BROAD_SHARPNESS: i32 = 2;
/// Smoothing passes splitting a view into broad color and detail.
const BAND_BLUR: usize = 8;
/// Weight of features (brows, eyes, lips) in a view's broad color, against
/// clear skin's 1.
const FEATURE_IN_BROAD: f64 = 0.02;
/// At most this fraction of a sample's blue is taken as shine.
const SHINE_MAX: f64 = 0.85;
/// Shine is read off the photo's color only short of clipping: a bright
/// channel near the camera's limit (pale skin in good light) loses its share
/// of the color, and the rest would read as shine. Trusted fully up to
/// `SHINE_CLIP.0` (linear, the brightest channel), not at all from `.1`.
const SHINE_CLIP: (f64, f64) = (0.45, 0.8);
/// Smoothing passes carrying the trusted shine into the clipped texels.
const SHINE_BLUR: usize = 12;
/// How much of the detail's own color it keeps (0: brightness only, the
/// color from the broad blend; 1: all).
const DETAIL_CHROMA: f64 = 0.4;
/// Detail brighter than this multiple of the broad color is a highlight.
const DETAIL_MAX: f64 = 3.0;
/// Bounds of the delighting gain (1 / shading, linear light).
const DELIGHT_GAIN: (f64, f64) = (0.55, 1.8);
/// Bounds of a view's color match to the reference view (linear, per
/// channel).
const MATCH_GAIN: (f64, f64) = (0.5, 2.0);

/// Linear gain from a portrait photo's skin to albedo, the same for every
/// photo: portraits are exposed alike (bright), and scaling only bright
/// skin down (to a 0.36 albedo cap) left dark skin a third brighter than
/// fair skin against their photos (renders 1.50x sJ's photo, 0.96x sD's).
/// At this gain fair skin lands near 0.36 and dark skin near 0.14, both
/// in the range real skin reflects.
const PHOTO_EXPOSURE: f64 = 0.77;
/// Smoothing passes feathering the photo's coverage edge: below, and at
/// the hairline (within [`HAIRLINE_DEPTH`] of the crown).
const ALPHA_FEATHER: (usize, usize) = (4, 16);
const HAIRLINE_DEPTH: f64 = 0.11;
/// Highlights: brightness (linear) over this multiple of the surrounding
/// skin is kept at this fraction.
const HIGHLIGHT_KNEE: f64 = 1.28;
const HIGHLIGHT_KEEP: f64 = 0.25;
/// Highlights are compressed fully where their surroundings reach the
/// second share of the skin tone's luminance, not at all under the first
/// (a dark beard).
const HIGHLIGHT_SKIN: (f64, f64) = (0.35, 0.6);
/// Smoothing passes for the seam blend (the photo's broad color, and how far
/// in from its edge a texel is).
const SEAM_BLUR: usize = 40;

/// Coverage reaches full strength once the surface turns this far toward
/// the camera (cosine), from nothing at [`GRAZE_LO`].
const GRAZE_LO: f64 = 0.12;
const GRAZE_HI: f64 = 0.4;
/// Mesh rings over which the photo fades out before the head sheet's edge.
const EDGE_RINGS: f64 = 5.0;

/// The face on the head sheet: RGBA, `w` x `h`, row 0 at the top.
pub struct FaceLayer {
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<[u8; 4]>,
    /// Facial hair density (0..255) per texel, when the photos show a beard.
    pub beard: Option<Vec<u8>>,
    /// How glossy the skin showed (0..255 per texel, [`GLOSS_FULL`]'s shine
    /// share at 255): dewy makeup, an oily T-zone.
    pub gloss: Vec<u8>,
}

/// Smoothing passes over the brow share (see [`brow_depth`]).
const BROW_BLUR: usize = 3;

/// The shine share read as fully glossy skin, and the smoothing passes over
/// the shine estimates.
pub const GLOSS_FULL: f64 = 0.25;
/// The skin albedo the shine share is read at: the geometric mean of sD,
/// sB, sE and sJ's (0.34, 0.45, 0.25, 0.15), so the gloss scale held on
/// average when it became tone independent.
const GLOSS_ALBEDO: f64 = 0.27;
const GLOSS_BLUR: usize = 10;

/// How far the hair falls in a photo.
#[derive(Clone, Copy, Debug)]
pub struct HairDrop {
    /// Below the crown (m), to the ends of the longest locks.
    pub m: f64,
    /// The ends are in the photo. False when the hair runs out of its bottom
    /// edge: it falls at least `m`, how much further the photo cannot say
    /// (taken as a cut, every long hair ended at the crop).
    pub ends_seen: bool,
}

/// Colors read from the photos (sRGB).
#[derive(Clone, Debug)]
pub struct FaceColors {
    pub skin: [u8; 3],
    pub iris: Option<[u8; 3]>,
    pub hair: Option<[u8; 3]>,
    /// The hair's strand colors, dark to light (empty without hair).
    pub hair_palette: Vec<[u8; 3]>,
    /// The hair's locks' brightness against the hair around them, dark to
    /// light, [`HAIR_LOCKS`] of them (empty without hair).
    pub hair_locks: Vec<f32>,
    /// The eyebrows' hairs (often far from the head hair's color).
    pub brows: Option<[u8; 3]>,
    /// The upper lash line (lashes, often darker than the brows).
    pub lashes: Option<[u8; 3]>,
    /// Hair reaching below the chin.
    pub long_hair: Option<bool>,
    /// How aligned the hair's strands are (structure-tensor coherence, 0..1:
    /// low for curls, high for straight hair).
    pub hair_coherence: Option<f64>,
    /// Height (Anny z on the neutral body) of the front hairline: where
    /// the photos stop seeing forehead skin on the face's midline.
    pub hairline_z: Option<f64>,
    /// The hairline across the forehead to the temples, as points on the
    /// fitted head (its shape: a parting, a widow's peak, receding temples).
    pub hairline_points: Vec<V3>,
    /// How far (m) the hair stands above the skull's crown in the most
    /// frontal photo (at least: the parsed crop may cut it).
    pub hair_volume: Option<f64>,
    /// How far the hair falls below the crown there.
    pub hair_drop: Option<HairDrop>,
    /// How far (m) the hair's outline stands out past the head's own (ears
    /// included) at eye level there, both sides' mean; negative where it
    /// hugs the face inside the ears. `None` without hair beside the face.
    pub hair_side: Option<f64>,
    /// The head-and-hair volume every photo's silhouette allows.
    pub hair_envelope: Option<crate::character::hair::Envelope>,
    /// Both ears show in the most frontal photo (hair, when long, falls
    /// behind them).
    pub ears_shown: Option<bool>,
    /// Which way the front hair is swept (-1..1 along Anny's x; 0 straight
    /// back or up), from the strands above the forehead in the most frontal
    /// photo.
    pub hair_sweep: Option<f64>,
    /// The beard's color, when the photos show one (its cards take the
    /// face texture's color where each roots).
    pub beard: Option<[u8; 3]>,
}

/// Project `photos` (with their fitted `meshes` and `cameras`) into the
/// head-sheet skin `texels` of the neutral body. `facial_hair: false` (the
/// person is known to be clean-shaven) skips measuring a beard.
pub fn project(
    data: &AnnyData,
    atlas: &SkinAtlas,
    texels: &[Texel],
    meshes: &[Vec<V3>],
    cameras: &[Camera],
    photos: &[Photo],
    photo_weights: &[f64],
    drawn: &[bool],
    silhouettes: &[Silhouette],
    facial_hair: bool,
) -> (FaceLayer, FaceColors) {
    let (sw, sh) = atlas.size(Sheet::Head);
    let skin_tris: Vec<[u32; 3]> = data
        .tris
        .iter()
        .zip(&data.tri_group)
        .filter(|(_, g)| **g == 0)
        .map(|(t, _)| *t)
        .collect();
    let crown = texels
        .iter()
        .map(|t| t.p[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let head: Vec<usize> = (0..texels.len())
        .filter(|&i| texels[i].sheet == Sheet::Head && texels[i].p[2] > crown - HEAD_DEPTH)
        .collect();
    // The face's midline (Anny is symmetric in x).
    let mid = head.iter().map(|&i| texels[i].p[0]).sum::<f64>() / head.len().max(1) as f64;
    let mut acc = vec![[0.0f64; 3]; head.len()];
    let mut wsum = vec![0.0f64; head.len()];
    let mut conf = vec![0.0f64; head.len()];
    // The photos' own contact shading (eye sockets, the nose's sides, under
    // the hairline): a photo is albedo x light x occlusion, and the renderer
    // adds the occlusion back, so it comes out of the albedo here.
    let ao = match meshes.first() {
        Some(m) => head_occlusion(data, texels, &head, m),
        None => vec![1.0; head.len()],
    };
    let smooth = Smoother::new(data, texels, &head);
    // Each photo's view of the head texels.
    let mut views: Vec<Vec<Sample>> = Vec::new();
    for (((verts, cam), ph), &trust) in meshes.iter().zip(cameras).zip(photos).zip(photo_weights) {
        let normals = vertex_normals(verts, &data.tris);
        let fwd = cam.forward();
        let depth: Vec<f64> = verts.iter().map(|v| -dot(*v, fwd)).collect();
        let near_tris: Vec<[u32; 3]> = skin_tris
            .iter()
            .filter(|t| {
                t.iter()
                    .all(|&v| verts[v as usize][2] > crown - HEAD_DEPTH - 0.05)
            })
            .copied()
            .collect();
        let (w, h) = (ph.img.w, ph.img.h);
        let screen: Vec<[f64; 2]> = verts.iter().map(|v| cam.project(*v)).collect();
        let zbuf = zbuffer(&screen, &depth, &near_tris, w, h);
        let scale = dist(ph.lm[8], ph.lm[27]);
        let classes = brow_hair(ph, scale);
        let mask = class_mask(&classes, w, h, scale, &SKIN_CLASSES);
        let mut by_eye = near_eye(&classes, w, h, ph.parse_px.max(1.0));
        lash_lines(&mut by_eye, ph, w, h);
        let side = near_side(fwd);
        let mut samples: Vec<Sample> = Vec::new();
        for (k, &ti) in head.iter().enumerate() {
            let tx = &texels[ti];
            let tri = data.tris[tx.tri as usize];
            let mut p = [0.0; 3];
            let mut n = [0.0; 3];
            for (&v, &wc) in tri.iter().zip(&tx.w) {
                let v = v as usize;
                for a in 0..3 {
                    p[a] += wc * verts[v][a];
                    n[a] += wc * normals[v][a];
                }
            }
            let facing = -dot(n, fwd) / dot(n, n).sqrt().max(1e-12);
            if facing <= 0.0 {
                continue;
            }
            let q = cam.project(p);
            if !(q[0] >= 0.0 && q[1] >= 0.0 && q[0] < w as f64 && q[1] < h as f64) {
                continue;
            }
            let (xi, yi) = (q[0] as usize, q[1] as usize);
            // Two pixels of depth, more where the surface slopes away.
            if -dot(p, fwd) < zbuf[yi * w + xi] - 2.0 / (cam.s * facing.max(0.2)) {
                continue; // hidden
            }
            let past = ((tx.p[0] - mid) * side.0 + FAR_REACH) / FAR_REACH;
            let far = past.clamp(0.0, 1.0);
            let m =
                mask[yi * w + xi] as f64 * (1.0 - side.1 * (1.0 - far * far * (3.0 - 2.0 * far)));
            if m <= 0.0 {
                continue;
            }
            let class = classes[yi * w + xi];
            // The eyeballs cover the lids' opening; a fit off by a few
            // millimetres (a far-side brow in a turned view) would paint the
            // sclera's white onto the skin around it. The parse's edge is as
            // uncertain as one of its pixels: skin that near the eye still
            // showed the iris and lash line on the lids' rim.
            if by_eye[yi * w + xi] {
                continue;
            }
            let c = ph.img.sample(q[0] as f32 - 0.5, q[1] as f32 - 0.5);
            let len = dot(n, n).sqrt().max(1e-12);
            samples.push(Sample {
                k,
                c: c.map(|v| to_linear(v as f64 / 255.0)),
                bare: [0.0; 3],
                shine: 0.0,
                // A photo the fit trusts less (its landmarks noisier) blends
                // in less: misregistered, its pixels smear.
                wt: facing.powi(VIEW_SHARPNESS) * m * trust,
                soft: facing.powi(BROAD_SHARPNESS) * m * trust,
                conf: {
                    let t = ((facing - GRAZE_LO) / (GRAZE_HI - GRAZE_LO)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t) * m
                },
                n: n.map(|v| v / len),
                clear: m > 0.5 && (class == class::SKIN || class == class::NOSE),
                feature: NO_BEARD.contains(&class),
                brow: class == class::L_BROW || class == class::R_BROW,
                lip: class == class::U_LIP || class == class::L_LIP,
            });
        }
        remove_shine(&mut samples, &smooth, head.len());
        for s in &mut samples {
            s.bare = s.c;
        }
        for s in &mut samples {
            let a = ao[s.k].powf(AO_REMOVE);
            s.c = s.c.map(|v| v / a);
        }
        // Delit in place.
        let light = Lighting::fit(&samples);
        tracing::info!(
            target: "thinfer::diag",
            view = views.len(),
            fwd = ?fwd,
            sh = ?light.coef.map(|c| (c * 1000.0).round() / 1000.0),
            "photo lighting"
        );
        for s in &mut samples {
            // The fit is trusted as far as the view sees the surface: toward
            // grazing it extrapolates to normals it barely saw.
            let raw = light.raw_gain(s.n);
            let g =
                1.0 + (raw.clamp(DELIGHT_GAIN.0, DELIGHT_GAIN.1) - 1.0) * s.conf.clamp(0.0, 1.0);
            s.c = s.c.map(|c| c * g);
            // A shadow deeper than the gain can take off (under the jaw, lit
            // from above) stays in the color: trusted that much less, the
            // body's tone fills in (it rendered as a dark band along the jaw).
            if raw > DELIGHT_GAIN.1 {
                let t = (DELIGHT_GAIN.1 / raw).powi(2);
                s.wt *= t;
                s.soft *= t;
                s.conf *= t;
            }
        }
        views.push(samples);
    }
    // Views the head model drew (`drawn`) stand in only where no real photo
    // sees the surface: they are its guesses from the first photo, their
    // shading its own, and blended over what a photo shows they flattened
    // the front's (identity of renders, sO + sD: see worklog).
    let mut real = vec![0.0f64; head.len()];
    for (v, _) in views.iter().zip(drawn).filter(|(_, d)| !**d) {
        for s in v {
            real[s.k] = real[s.k].max(s.conf);
        }
    }
    for (v, _) in views.iter_mut().zip(drawn).filter(|(_, d)| **d) {
        for s in v.iter_mut() {
            let gap = 1.0 - real[s.k];
            s.wt *= gap;
            s.soft *= gap;
        }
    }
    // Every view's exposure and white balance matched to the one that sees
    // the most clear skin, on the skin both see. One gain per view: a local
    // match would copy the reference's own shading (its nose highlight) into
    // the other views; what differs by region is left to the broad band.
    let clear_weight = |v: &[Sample]| v.iter().filter(|s| s.clear).map(|s| s.wt).sum::<f64>();
    let reference = (0..views.len())
        .max_by(|&a, &b| clear_weight(&views[a]).total_cmp(&clear_weight(&views[b])));
    if let Some(r) = reference {
        let mut ref_color: Vec<Option<[f64; 3]>> = vec![None; head.len()];
        for s in views[r].iter().filter(|s| s.clear && s.conf > 0.5) {
            ref_color[s.k] = Some(s.c);
        }
        for v in &mut views {
            let (mut mine, mut theirs) = ([0.0f64; 3], [0.0f64; 3]);
            for s in v.iter().filter(|s| s.clear && s.conf > 0.5) {
                if let Some(rc) = ref_color[s.k] {
                    for c in 0..3 {
                        mine[c] += s.conf * s.c[c];
                        theirs[c] += s.conf * rc[c];
                    }
                }
            }
            if mine.iter().all(|&m| m > 1e-6) {
                let gain =
                    [0, 1, 2].map(|c| (theirs[c] / mine[c]).clamp(MATCH_GAIN.0, MATCH_GAIN.1));
                for s in v.iter_mut() {
                    s.c = [0, 1, 2].map(|c| s.c[c] * gain[c]);
                }
            }
        }
    }
    // Two bands: the broad light and color a soft blend of every view (no
    // seam where views hand over), the detail (a ratio to each view's own
    // broad color) from the squarest view (sharp, no ghosting).
    let bands: Vec<Vec<Band>> = views
        .iter()
        .map(|v| bands(v, &smooth, head.len()))
        .collect();
    let mut feature = vec![0.0f64; head.len()];
    // How much of each texel is clear skin (not brow, lip or beard).
    let mut skin = vec![0.0f64; head.len()];
    let mut broad_acc = vec![[0.0f64; 3]; head.len()];
    let mut broad_w = vec![0.0f64; head.len()];
    let mut shine = vec![0.0f64; head.len()];
    let mut brow = vec![0.0f64; head.len()];
    for (v, b) in views.iter().zip(&bands) {
        for (s, band) in v.iter().zip(b) {
            shine[s.k] += s.wt * s.shine;
            if s.brow {
                brow[s.k] += s.wt;
            }
            // The detail band averaged by facing (sharply: the squarest
            // view dominates). From the squarest view alone it kept more of
            // its detail (the blend costs 12-34% of the mid-scale), but cut
            // brows and lips at the handover; feathered, it mottled sJ's
            // mouth (identity 0.491 -> 0.471).
            for c in 0..3 {
                acc[s.k][c] += s.wt * band.detail[c];
                broad_acc[s.k][c] += s.soft * band.base[c];
            }
            broad_w[s.k] += s.soft;
            if s.feature {
                feature[s.k] += s.wt;
            }
            if s.clear {
                skin[s.k] += s.wt;
            }
            wsum[s.k] += s.wt;
            conf[s.k] = conf[s.k].max(s.conf);
        }
    }
    let photo: Vec<[f64; 3]> = (0..head.len())
        .map(|k| {
            [0, 1, 2]
                .map(|c| broad_acc[k][c] / broad_w[k].max(1e-9) * acc[k][c] / wsum[k].max(1e-9))
        })
        .collect();
    // Where the photos barely see the surface (under the jaw, behind an
    // occluder), continue their colors smoothly so the alpha can fade
    // without exposing undefined texels.
    let fill: Vec<[f64; 3]> = {
        let den = smooth.run(&conf, 30);
        let ch: Vec<Vec<f64>> = (0..3)
            .map(|a| {
                smooth.run(
                    &photo
                        .iter()
                        .zip(&conf)
                        .map(|(p, c)| p[a] * c)
                        .collect::<Vec<_>>(),
                    30,
                )
            })
            .collect();
        (0..head.len())
            .map(|k| [0, 1, 2].map(|a| ch[a][k] / den[k].max(1e-6)))
            .collect()
    };
    let photo: Vec<[f64; 3]> = photo
        .iter()
        .zip(&fill)
        .zip(&conf)
        .map(|((p, f), c)| [0, 1, 2].map(|a| p[a] * c + f[a] * (1.0 - c)))
        .collect();
    // The skin's chroma back to what the photo shows: shine removal,
    // delighting and the view blend each shift it, by an amount that
    // varies with the person and the light. Again at the end: the cast
    // repair, the seam's pull to the tone and the highlight compression
    // shift it again (the finished face came out ~10% redder than the photo,
    // green against red).
    // Measured texel for texel: the reference photo's own colors (shine
    // off: it greys the skin, and the render adds its own; matched with it
    // on, sE's skin came out 0.26 against its photo's 0.29) against the
    // face's on the clear skin both show. (Matched by the median of a
    // brightness band instead, the photo's band was its shaded skin, more
    // saturated than the delit face's: sP's skin came out 1.46x its photo's,
    // the margins of its features keeping theirs as pale halos.)
    let mut photo_skin: Vec<Option<[f64; 3]>> = vec![None; head.len()];
    if let Some(r) = reference {
        for s in views[r].iter().filter(|s| s.clear && s.conf > 0.5) {
            photo_skin[s.k] = Some(s.bare);
        }
    }
    let match_skin = |photo: Vec<[f64; 3]>, stage: &str| -> Vec<[f64; 3]> {
        let both: Vec<usize> = (0..head.len())
            .filter(|&k| conf[k] > 0.9 && skin[k] > 0.9 * wsum[k] && photo_skin[k].is_some())
            .collect();
        let Some(target) = green_red(both.iter().filter_map(|&k| photo_skin[k])) else {
            return photo;
        };
        let seen: Vec<[f64; 3]> = both.iter().map(|&k| photo[k]).collect();
        let s = match_chroma(&seen, target);
        tracing::info!(target: "thinfer::diag", saturation = s, stage, "face skin chroma match");
        // On the skin only: brows and lips keep the photo's colors (a
        // dark brow saturated with the skin turned red-brown).
        photo
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let l = lum(c);
                let share = (skin[k] / wsum[k].max(1e-9)).clamp(0.0, 1.0);
                let sk = 1.0 + (s - 1.0) * share;
                c.map(|v| (l + (v - l) * sk).max(0.0))
            })
            .collect()
    };
    let photo = match_skin(photo, "projected");
    let photo = neutral_casts(&photo, &skin, &wsum, &conf, &smooth);
    let photo = symmetric_light(&photo, &conf, &smooth, &mirrors(texels, &head, mid));
    // Alpha: pull in from unreliable edges, then feather on the surface.
    let a0 = smooth.run(&conf, 6);
    let a1: Vec<f64> = a0
        .iter()
        .map(|a| ((a - 0.25) / 0.6).clamp(0.0, 1.0))
        .collect();
    // The feather: narrow below (a wide one spreads the blurred fill, a beard
    // under the jaw, over the skin as a smear), wide at the hairline (a
    // narrow one cuts the forehead off the hair like a cap's edge).
    let (narrow, wide) = (
        smooth.run(&a1, ALPHA_FEATHER.0),
        smooth.run(&a1, ALPHA_FEATHER.1),
    );
    let a2: Vec<f64> = head
        .iter()
        .enumerate()
        .map(|(k, &ti)| {
            let top = ((HAIRLINE_DEPTH - (crown - texels[ti].p[2])) / 0.04).clamp(0.0, 1.0);
            narrow[k] + (wide[k] - narrow[k]) * top
        })
        .collect();
    // Fade out before the head sheet's edge (the neck seam) and toward the
    // bottom of the head region.
    let edge = edge_fade(data, atlas, texels, &head);
    let alpha: Vec<f64> = a2
        .iter()
        .zip(&head)
        .zip(&edge)
        .map(|((a, &ti), e)| {
            let low = ((texels[ti].p[2] - (crown - HEAD_DEPTH)) / NECK_FADE).clamp(0.0, 1.0);
            let a = a * low * e;
            a * a * (3.0 - 2.0 * a)
        })
        .collect();
    // Skin tone (it colors the rest of the body): a trimmed mean of the
    // confidently seen skin, a little above the middle (stubble and shadow
    // are darker than skin, highlights brighter).
    let mut sure: Vec<&[f64; 3]> = (0..head.len())
        .filter(|&k| conf[k] > 0.9)
        .map(|k| &photo[k])
        .collect();
    sure.sort_by(|a, b| lum(a).total_cmp(&lum(b)));
    let tone = if sure.len() > 50 {
        let band = &sure[sure.len() * 35 / 100..sure.len() * 75 / 100];
        let s = band
            .iter()
            .fold([0.0; 3], |a, c| [a[0] + c[0], a[1] + c[1], a[2] + c[2]]);
        s.map(|v| v / band.len() as f64)
    } else {
        [0.8, 0.63, 0.52].map(to_linear)
    };
    // Photos are exposed bright; as albedo under physical light that skin
    // washes out: the face and the tone scale down together.
    let expose = PHOTO_EXPOSURE;
    tracing::info!(
        target: "thinfer::diag",
        tone_lum = lum(&tone),
        albedo = lum(&tone) * expose,
        "face skin exposure"
    );
    let tone = tone.map(|v| v * expose);
    let photo: Vec<[f64; 3]> = photo.iter().map(|c| c.map(|v| v * expose)).collect();
    // Seam: toward its fading edge the photo's broad color is pulled to the
    // tone (the body's), untouched in the middle of the face, so the face
    // meets the body without a visible ring (jaw shadow, stubble).
    // Broad skin color only: stubble and shadow near the edge would read as
    // a dark tone and be lifted into an orange halo.
    let broad: Vec<[f64; 3]> = {
        let w: Vec<f64> = (0..head.len())
            .map(|k| {
                let r = (lum(&photo[k]).max(1e-4) / lum(&tone).max(1e-4)).ln() / 0.55;
                alpha[k] * (-r * r).exp()
            })
            .collect();
        let den = smooth.run(&w, SEAM_BLUR);
        let ch: Vec<Vec<f64>> = (0..3)
            .map(|a| {
                let v: Vec<f64> = (0..head.len()).map(|k| photo[k][a] * w[k]).collect();
                smooth.run(&v, SEAM_BLUR)
            })
            .collect();
        (0..head.len())
            .map(|k| [0, 1, 2].map(|a| ch[a][k] / den[k].max(1e-6)))
            .collect()
    };
    let inner = smooth.run(&alpha, SEAM_BLUR);
    let photo: Vec<[f64; 3]> = (0..head.len())
        .map(|k| {
            let edge = (1.0 - inner[k]).clamp(0.0, 1.0);
            [0, 1, 2].map(|a| {
                let gain = (tone[a] / broad[k][a].max(1e-4)).clamp(0.55, 1.9);
                photo[k][a] * gain.powf(edge)
            })
        })
        .collect();
    // Specular highlights baked into the photos (a shiny nose) would read as
    // white paint: texels much brighter than the skin around them are
    // compressed toward it. On skin only: within a dark beard the bright
    // texels are its grey or white hairs (rA's chin went uniformly brown),
    // so the compression fades out where the surroundings are much darker
    // than the skin tone.
    let photo: Vec<[f64; 3]> = {
        let around: Vec<f64> = smooth.run(&photo.iter().map(lum).collect::<Vec<_>>(), 12);
        let lt = lum(&tone).max(1e-4);
        (0..head.len())
            .map(|k| {
                let (l, a) = (lum(&photo[k]), around[k].max(1e-4));
                let knee = HIGHLIGHT_KNEE * a;
                if l <= knee {
                    return photo[k];
                }
                let on_skin = ((a / lt - HIGHLIGHT_SKIN.0) / (HIGHLIGHT_SKIN.1 - HIGHLIGHT_SKIN.0))
                    .clamp(0.0, 1.0);
                let soft = l + (knee + (l - knee) * HIGHLIGHT_KEEP - l) * on_skin;
                photo[k].map(|v| v * soft / l)
            })
            .collect()
    };
    let photo = match_skin(photo, "finished");
    // The brow share smoothed on the surface: taken per texel it is as
    // coarse as the views' sampling, and darkening by it drew stepped edges.
    let brow_share: Vec<f64> = smooth.run(
        &(0..head.len())
            .map(|k| brow[k] / wsum[k].max(1e-9))
            .collect::<Vec<_>>(),
        BROW_BLUR,
    );
    let photo = brow_depth(photo, &brow_share, photos);
    let feature: Vec<f64> = feature
        .iter()
        .zip(&wsum)
        .map(|(f, w)| f / w.max(1e-9))
        .collect();
    let beard = facial_hair
        .then(|| Beard::measure(texels, &head, &photo, &conf, &feature, &tone, &smooth))
        .flatten();
    let mut rgba = vec![[0u8; 4]; (sw * sh) as usize];
    let mut beard_map = vec![0u8; (sw * sh) as usize];
    // How glossy the skin showed: its shine against the light on it (the
    // shine's share of the skin's brightness times the skin's albedo),
    // smoothed (a highlight falls where the light was; the skin's gloss is
    // broader than that). The share alone read dark skin as glossy: skin
    // reflects about the same whatever its tone, a larger share of less
    // diffuse light (sJ, albedo 0.15, rendered a hot plastic forehead).
    let albedo = lum(&tone) / GLOSS_ALBEDO;
    let gloss: Vec<f64> = smooth.run(
        &(0..head.len())
            .map(|k| shine[k] / wsum[k].max(1e-9) * albedo)
            .collect::<Vec<_>>(),
        GLOSS_BLUR,
    );
    let mut gloss_map = vec![0u8; (sw * sh) as usize];
    for (k, &ti) in head.iter().enumerate() {
        // Beard the photos do not see (under the jaw) is painted with the
        // beard's color, the skin showing through it.
        let (d, bc) = match &beard {
            Some(b) => (b.density[k], b.color),
            None => (0.0, tone),
        };
        let fill = d * (1.0 - alpha[k]);
        let a = alpha[k] + fill;
        if a <= 0.0 {
            continue;
        }
        let under = [0, 1, 2].map(|c| tone[c] + (bc[c] - tone[c]) * BEARD_FILL);
        let c = [0, 1, 2].map(|c| {
            let v = (photo[k][c] * alpha[k] + under[c] * fill) / a;
            (to_gamma(v) * 255.0).round() as u8
        });
        let t = &texels[ti];
        let o = (t.y * sw + t.x) as usize;
        rgba[o] = [c[0], c[1], c[2], (a.min(1.0) * 255.0).round() as u8];
        beard_map[o] = (d * 255.0).round() as u8;
        gloss_map[o] = ((gloss[k] / GLOSS_FULL).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    let strands = hair_strands(photos);
    let colors = FaceColors {
        skin: tone.map(|v| (to_gamma(v) * 255.0).round() as u8),
        iris: iris(photos),
        hair: hair(photos),
        hair_palette: strands.0,
        hair_locks: strands.1,
        brows: brows(photos),
        lashes: lashes(photos),
        long_hair: long_hair(photos),
        hair_coherence: hair_coherence(photos),
        hairline_z: front_hairline(texels, &head, &conf),
        hairline_points: parsed_hairline(data, meshes, cameras, photos),
        hair_volume: hair_volume(data, meshes, cameras, photos),
        hair_drop: hair_drop(data, meshes, cameras, photos),
        hair_side: hair_side(data, meshes, cameras, photos),
        hair_envelope: hair_envelope(data, meshes, silhouettes),
        ears_shown: ears_shown(cameras, photos),
        hair_sweep: hair_sweep(data, meshes, cameras, photos),
        beard: beard
            .as_ref()
            .map(|b| b.color.map(|v| (to_gamma(v) * 255.0).round() as u8)),
    };
    let beard = beard.is_some().then_some(beard_map);
    (
        FaceLayer {
            w: sw,
            h: sh,
            rgba,
            beard,
            gloss: gloss_map,
        },
        colors,
    )
}

const NO_BEARD: [u8; 9] = [
    class::NOSE,
    class::U_LIP,
    class::L_LIP,
    class::L_EYE,
    class::R_EYE,
    class::L_BROW,
    class::R_BROW,
    class::L_EAR,
    class::R_EAR,
];
/// Beard is skin darker than the tone by more than `e^0` of this, fully at
/// `e^(0 + 1)` (linear luminance ratio, log).
const BEARD_DARK: (f64, f64) = (0.8, 1.0);
/// Under the jaw the beard continues this far below the chin (m), and
/// fades over the second value.
const BEARD_NECK: (f64, f64) = (0.03, 0.015);
/// Smoothing passes carrying the seen beard under the jaw.
const BEARD_REACH: usize = 24;
/// Less than this fraction of the lower face bearded: no beard (shadows,
/// stubble stay painted).
const BEARD_MIN_AREA: f64 = 0.04;
/// How much of the beard's color the unseen beard paints (skin between).
const BEARD_FILL: f64 = 0.8;

/// Facial hair measured from the photos.
struct Beard {
    /// Density 0..1 per head texel.
    density: Vec<f64>,
    /// Linear color.
    color: [f64; 3],
}

impl Beard {
    /// Lower-face skin much darker than the tone is beard; carried under the
    /// jaw (the photos barely see it) down to a neck line.
    fn measure(
        texels: &[Texel],
        head: &[usize],
        photo: &[[f64; 3]],
        conf: &[f64],
        feature: &[f64],
        tone: &[f64; 3],
        smooth: &Smoother,
    ) -> Option<Self> {
        let lt = lum(tone).max(1e-4);
        let p = |k: usize| texels[head[k]].p;
        // Nose tip: the most forward seen texel (Anny's front is -Y).
        let tip = (0..head.len())
            .filter(|&k| conf[k] > 0.5)
            .min_by(|&a, &b| p(a)[1].total_cmp(&p(b)[1]))?;
        let [nose_x, nose_y, nose_z] = p(tip);
        // Chin: the lowest confidently seen texel on the midline.
        let chin_z = (0..head.len())
            .filter(|&k| conf[k] > 0.6 && (p(k)[0] - nose_x).abs() < MIDLINE)
            .map(|k| p(k)[2])
            .fold(f64::INFINITY, f64::min);
        if !chin_z.is_finite() {
            return None;
        }
        let lower = |k: usize| ((nose_z + 0.008 - p(k)[2]) / 0.012).clamp(0.0, 1.0);
        let seen: Vec<f64> = (0..head.len())
            .map(|k| {
                let dark = (((lt / lum(&photo[k]).max(1e-4)).ln() - BEARD_DARK.0) / BEARD_DARK.1)
                    .clamp(0.0, 1.0);
                dark * lower(k) * (1.0 - feature[k]).max(0.0)
            })
            .collect();
        // Enough of the lower face is beard?
        let (mut area, mut bearded) = (0.0, 0.0);
        for k in (0..head.len()).filter(|&k| conf[k] > 0.8 && lower(k) > 0.5) {
            area += 1.0;
            bearded += (seen[k] > 0.5) as u8 as f64;
        }
        if area == 0.0 || bearded / area < BEARD_MIN_AREA {
            return None;
        }
        let num = smooth.run(
            &seen
                .iter()
                .zip(conf)
                .map(|(s, c)| s * c)
                .collect::<Vec<_>>(),
            BEARD_REACH,
        );
        let den = smooth.run(conf, BEARD_REACH);
        let carried: Vec<f64> = (0..head.len())
            .map(|k| {
                let c = conf[k].clamp(0.0, 1.0);
                let ext = if den[k] > 0.02 { num[k] / den[k] } else { 0.0 };
                let q = p(k);
                let neck = ((q[2] - (chin_z - BEARD_NECK.0)) / BEARD_NECK.1).clamp(0.0, 1.0);
                // Not behind the jaw's angle (the nape, under long hair).
                let front = ((nose_y + 0.1 - q[1]) / 0.02).clamp(0.0, 1.0);
                c * seen[k] + (1.0 - c) * ext * neck * front * lower(k)
            })
            .collect();
        let density = smooth.run(&carried, 2);
        let mut dense: Vec<[f32; 3]> = (0..head.len())
            .filter(|&k| seen[k] > 0.7 && conf[k] > 0.8)
            .map(|k| photo[k].map(|v| v as f32))
            .collect();
        let n = dense.len();
        if n == 0 {
            return None;
        }
        let mut color = [0.0; 3];
        for (c, o) in color.iter_mut().enumerate() {
            dense.sort_by(|a, b| a[c].total_cmp(&b[c]));
            *o = dense[n / 2][c] as f64;
        }
        Some(Self { density, color })
    }
}

/// The front hairline's height: the top of the confidently seen skin on the
/// forehead's midline (forward-facing texels near the head's middle).
/// The most frontal photo (Anny's front is -Y: its camera looks along +Y),
/// its camera, and the fitted skull's crown in its pixels.
fn frontal<'a>(
    data: &AnnyData,
    meshes: &[Vec<V3>],
    cameras: &'a [Camera],
    photos: &'a [Photo],
) -> Option<(&'a Camera, &'a Photo, [f64; 2])> {
    let i = (0..cameras.len())
        .max_by(|&a, &b| cameras[a].forward()[1].total_cmp(&cameras[b].forward()[1]))?;
    let (cam, ph, verts) = (&cameras[i], &photos[i], &meshes[i]);
    if cam.forward()[1] < 0.9 {
        return None;
    }
    let crown = crate::character::skin_vertices(data)
        .iter()
        .map(|&v| verts[v as usize])
        .max_by(|a, b| a[2].total_cmp(&b[2]))?;
    Some((cam, ph, cam.project(crown)))
}

/// How far (m) the hair falls below the crown in the most frontal photo.
fn hair_drop(
    data: &AnnyData,
    meshes: &[Vec<V3>],
    cameras: &[Camera],
    photos: &[Photo],
) -> Option<HairDrop> {
    let (cam, ph, c) = frontal(data, meshes, cameras, photos)?;
    let (w, h) = (ph.img.w, ph.wide.len() / ph.img.w);
    let mut ys: Vec<usize> = (0..ph.wide.len())
        .filter(|&i| ph.wide[i] == class::HAIR)
        .map(|i| i / w)
        .collect();
    if ys.len() < 200 {
        return None;
    }
    ys.sort_unstable();
    // The ends of the longest locks, past stray strands.
    let low = ys[ys.len() * 98 / 100];
    // Were the ends seen? Each column whose hair reaches the hair's lowest
    // extent votes by what lies right under its lowest hair pixel: parsed
    // (neck, clothes, background: the end was seen) or not (outside the
    // parse's crop, past the photo's edge: the hair runs on out of sight).
    let mut lowest = vec![None; w];
    for (i, _) in ph
        .wide
        .iter()
        .enumerate()
        .filter(|(_, c)| **c == class::HAIR)
    {
        lowest[i % w] = Some(i / w);
    }
    let (mut seen, mut cut) = (0usize, 0usize);
    for (x, y) in lowest.iter().enumerate() {
        let Some(y) = *y else { continue };
        if y < low {
            continue;
        }
        if y + 1 >= h || ph.wide[(y + 1) * w + x] == class::NONE {
            cut += 1;
        } else {
            seen += 1;
        }
    }
    Some(HairDrop {
        m: ((low as f64 - c[1]) / cam.s).max(0.0),
        ends_seen: seen > cut,
    })
}

/// A view's outline for [`FaceColors::hair_envelope`]: per pixel whether it
/// shows background, the person, or nothing known (outside a parse's crop);
/// rows from `floor` down say nothing (a portrait's crop, a view cut at the
/// neck).
pub struct Silhouette {
    pub cam: Camera,
    pub w: usize,
    pub h: usize,
    /// [`Silhouette::BACKGROUND`], [`Silhouette::PERSON`] or [`Silhouette::UNSEEN`].
    pub mask: Vec<u8>,
    pub floor: usize,
}

impl Silhouette {
    pub const BACKGROUND: u8 = 0;
    pub const PERSON: u8 = 1;
    pub const UNSEEN: u8 = 2;

    fn new(cam: Camera, w: usize, mask: Vec<u8>) -> Self {
        let h = mask.len() / w.max(1);
        // The lowest row showing the person.
        let floor = (0..mask.len())
            .rev()
            .find(|&i| mask[i] == Self::PERSON)
            .map_or(0, |i| i / w);
        Self {
            cam,
            w,
            h,
            mask,
            floor,
        }
    }

    /// A photo's outline from its wide parse.
    pub fn from_parse(cam: Camera, ph: &Photo) -> Self {
        let mask = ph
            .wide
            .iter()
            .map(|&c| match c {
                0 => Self::BACKGROUND,
                class::NONE => Self::UNSEEN,
                _ => Self::PERSON,
            })
            .collect();
        Self::new(cam, ph.img.w, mask)
    }

    /// A drawn view's outline: on a plain light background, the person is
    /// every pixel darker than the background's darkest along the border.
    pub fn from_plain(cam: Camera, img: &Image) -> Self {
        let (w, h) = (img.w, img.h);
        let dark = |i: usize| {
            img.data[i * 3..i * 3 + 3]
                .iter()
                .fold(f32::MAX, |a, &v| a.min(v))
        };
        let border = (0..w)
            .flat_map(|x| [x, (h - 1) * w + x])
            .chain((0..h).flat_map(|y| [y * w, y * w + w - 1]))
            .map(dark)
            .fold(f32::MAX, f32::min);
        let mask = (0..w * h)
            .map(|i| {
                if dark(i) < border {
                    Self::PERSON
                } else {
                    Self::BACKGROUND
                }
            })
            .collect();
        Self::new(cam, w, mask)
    }

    /// Whether the point projects onto background this view saw.
    fn rules_out(&self, p: V3) -> bool {
        let [x, y] = self.cam.project(p);
        if x < 0.0
            || y < 0.0
            || x >= self.w as f64
            || y >= self.h as f64
            || y as usize >= self.floor
        {
            return false;
        }
        self.mask[y as usize * self.w + x as usize] == Self::BACKGROUND
    }
}

/// Grid of [`FaceColors::hair_envelope`]: azimuths around, heights from
/// above the crown down past long hair, radial step (m) and reach.
const ENVELOPE_AZIMUTHS: usize = 72;
const ENVELOPE_HEIGHTS: usize = 96;
const ENVELOPE_ABOVE: f64 = 0.15;
const ENVELOPE_BELOW: f64 = 0.6;
const ENVELOPE_STEP: f64 = 0.002;
const ENVELOPE_REACH: f64 = 0.4;

/// [`FaceColors::hair_envelope`]: the photos' silhouettes intersected (a
/// visual hull: every camera is scaled-orthographic), as the outer radius
/// about the head's vertical axis. A point is out once any photo that parsed
/// its pixel saw background there; a photo says nothing past its parse crop,
/// its edges, or below its lowest foreground row (a portrait's crop, or a
/// generated view cut off at the neck, is not where the hair ends).
fn hair_envelope(
    data: &AnnyData,
    meshes: &[Vec<V3>],
    silhouettes: &[Silhouette],
) -> Option<crate::character::hair::Envelope> {
    if silhouettes.len() < 2 {
        // One silhouette bounds nothing in depth.
        return None;
    }
    let skin = crate::character::skin_vertices(data);
    let verts = meshes.first()?;
    let crown = skin
        .iter()
        .map(|&v| verts[v as usize][2])
        .fold(f64::NEG_INFINITY, f64::max);
    let top: Vec<V3> = skin
        .iter()
        .map(|&v| verts[v as usize])
        .filter(|p| p[2] > crown - 0.2)
        .collect();
    if top.is_empty() {
        return None;
    }
    let n = top.len() as f64;
    let axis = [
        top.iter().map(|p| p[0]).sum::<f64>() / n,
        top.iter().map(|p| p[1]).sum::<f64>() / n,
    ];
    let outside = |p: V3| silhouettes.iter().any(|s| s.rules_out(p));
    let (na, nh) = (ENVELOPE_AZIMUTHS, ENVELOPE_HEIGHTS);
    let z = [crown - ENVELOPE_BELOW, crown + ENVELOPE_ABOVE];
    let mut radius = vec![-1.0f32; na * nh];
    let steps = (ENVELOPE_REACH / ENVELOPE_STEP) as usize;
    for hz in 0..nh {
        let pz = z[0] + (z[1] - z[0]) * hz as f64 / (nh - 1) as f64;
        for a in 0..na {
            let t = std::f64::consts::TAU * a as f64 / na as f64;
            let dir = [t.sin(), -t.cos()];
            let at = |r: f64| [axis[0] + dir[0] * r, axis[1] + dir[1] * r, pz];
            // From the axis out: the first step a photo rules out ends it
            // (none: unknown, past every photo's sight).
            if let Some(k) = (0..=steps).find(|&k| outside(at(k as f64 * ENVELOPE_STEP))) {
                radius[hz * na + a] = (k as f64 * ENVELOPE_STEP) as f32;
            }
        }
    }
    let known = radius.iter().filter(|r| **r >= 0.0).count();
    tracing::info!(
        target: "thinfer::diag",
        known, cells = radius.len(), views = silhouettes.len(),
        "hair envelope"
    );
    let mut envelope = crate::character::hair::Envelope {
        axis,
        z,
        azimuths: na,
        heights: nh,
        radius,
    };
    envelope.drop_inside(skin.iter().map(|&v| verts[v as usize]));
    Some(envelope)
}

/// [`FaceColors::hair_side`]: in the most frontal photo, over a band of
/// rows at the eyes, the outermost hair pixels (wide parse) against the
/// fitted head's outline (its projected skin, ears included) on each side.
fn hair_side(
    data: &AnnyData,
    meshes: &[Vec<V3>],
    cameras: &[Camera],
    photos: &[Photo],
) -> Option<f64> {
    let i = (0..cameras.len())
        .max_by(|&a, &b| cameras[a].forward()[1].total_cmp(&cameras[b].forward()[1]))?;
    let (cam, ph, verts) = (&cameras[i], &photos[i], &meshes[i]);
    if cam.forward()[1] < 0.9 {
        return None;
    }
    let eye_y = ph.lm[36..48].iter().map(|p| p[1]).sum::<f64>() / 12.0;
    let mid_x = ph.lm[27][0];
    let band = SIDE_BAND * cam.s;
    // The head's outline in the band.
    let (mut m0, mut m1) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in &crate::character::skin_vertices(data) {
        let q = cam.project(verts[v as usize]);
        if (q[1] - eye_y).abs() <= band {
            m0 = m0.min(q[0]);
            m1 = m1.max(q[0]);
        }
    }
    if !(m0 < mid_x && m1 > mid_x) {
        return None;
    }
    // Each row's outermost hair on either side of the face.
    let (w, h) = (ph.img.w as i64, ph.img.h as i64);
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for y in ((eye_y - band) as i64).max(0)..=((eye_y + band) as i64).min(h - 1) {
        let row = |x: i64| ph.wide[(y * w + x) as usize] == class::HAIR;
        if let Some(x) = (0..mid_x as i64).find(|&x| row(x)) {
            left.push(x as f64);
        }
        if let Some(x) = (mid_x as i64..w).rev().find(|&x| row(x)) {
            right.push(x as f64);
        }
    }
    let rows = 2.0 * band;
    if (left.len() as f64) < 0.5 * rows || (right.len() as f64) < 0.5 * rows {
        return None;
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let l = (m0 - median(&mut left)) / cam.s;
    let r = (median(&mut right) - m1) / cam.s;
    Some((l + r) / 2.0)
}

/// Each head texel's mirror across the face's midline `mid` (Anny is
/// symmetric in x): the nearest head texel within [`SYMMETRY_CELL`] of the
/// mirrored point.
fn mirrors(texels: &[Texel], head: &[usize], mid: f64) -> Vec<Option<usize>> {
    // Mirror texel: the nearest head texel within SYMMETRY_CELL of the
    // mirrored point. Texels bucketed in cells of MIRROR_GRID; the cells are
    // visited nearest first (by the least distance any point of theirs can
    // have) and the search ends once that passes the best so far (a scan of
    // every texel within reach cost ~30 s on a head).
    let cell = |p: V3| p.map(|v| (v / MIRROR_GRID).floor() as i64);
    let mut grid: std::collections::HashMap<[i64; 3], Vec<usize>> =
        std::collections::HashMap::new();
    for (k, &ti) in head.iter().enumerate() {
        grid.entry(cell(texels[ti].p)).or_default().push(k);
    }
    let reach = (SYMMETRY_CELL / MIRROR_GRID).ceil() as i64;
    let mut offsets: Vec<(f64, [i64; 3])> = Vec::new();
    for dx in -reach..=reach {
        for dy in -reach..=reach {
            for dz in -reach..=reach {
                let gap = |d: i64| ((d.abs() - 1).max(0) as f64 * MIRROR_GRID).powi(2);
                offsets.push((gap(dx) + gap(dy) + gap(dz), [dx, dy, dz]));
            }
        }
    }
    offsets.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mirror = |k: usize| -> Option<usize> {
        let p = texels[head[k]].p;
        let q = [2.0 * mid - p[0], p[1], p[2]];
        let c = cell(q);
        let mut best = (SYMMETRY_CELL * SYMMETRY_CELL, None);
        for (bound, o) in &offsets {
            if *bound >= best.0 {
                break;
            }
            let Some(ks) = grid.get(&[c[0] + o[0], c[1] + o[1], c[2] + o[2]]) else {
                continue;
            };
            for &j in ks {
                let r = texels[head[j]].p;
                let d = (0..3).map(|a| (r[a] - q[a]).powi(2)).sum::<f64>();
                if d < best.0 {
                    best = (d, Some(j));
                }
            }
        }
        best.1
    };
    (0..head.len()).map(mirror).collect()
}

/// Side light the delighting leaves (a photo lit from one side keeps a
/// darker cheek after the fit: sD's texture held 1.27x between the sides,
/// its frontal photo 1.7x) taken out with a symmetry prior: a face's broad
/// albedo is near symmetric, its light need not be. Each texel's broad
/// luminance (seen texels, smoothed over the mesh) moves toward the
/// geometric mean with its mirror texel's by [`SYMMETRY`]; detail, features
/// and color within the broad band stay.
fn symmetric_light(
    photo: &[[f64; 3]],
    conf: &[f64],
    smooth: &Smoother,
    mirrors: &[Option<usize>],
) -> Vec<[f64; 3]> {
    let num = smooth.run(
        &photo
            .iter()
            .zip(conf)
            .map(|(c, w)| lum(c) * w)
            .collect::<Vec<_>>(),
        SYMMETRY_SMOOTH,
    );
    let den = smooth.run(conf, SYMMETRY_SMOOTH);
    let broad: Vec<Option<f64>> = num
        .iter()
        .zip(&den)
        .map(|(n, d)| (*d > 0.3).then(|| (n / d).max(1e-5)))
        .collect();
    // The gain where a texel has a mirror; elsewhere (no texel near the
    // mirrored point: the fitted face is not exactly symmetric) the gain
    // around it, so the field stays as smooth as the light it removes (left
    // at 1 there, it drew hard pale bands along the lips' border).
    let gain: Vec<Option<f64>> = (0..photo.len())
        .map(|k| {
            let (b, bm) = (broad[k]?, broad[mirrors[k]?]?);
            Some(
                ((b * bm).sqrt() / b)
                    .powf(SYMMETRY)
                    .clamp(SYMMETRY_GAIN.0, SYMMETRY_GAIN.1),
            )
        })
        .collect();
    let known: Vec<f64> = gain.iter().map(|g| g.map_or(0.0, |_| 1.0)).collect();
    let num = smooth.run(
        &gain.iter().map(|g| g.unwrap_or(0.0)).collect::<Vec<_>>(),
        SYMMETRY_SMOOTH,
    );
    let den = smooth.run(&known, SYMMETRY_SMOOTH);
    (0..photo.len())
        .map(|k| {
            let g = gain[k].unwrap_or(if den[k] > 1e-6 { num[k] / den[k] } else { 1.0 });
            photo[k].map(|v| v * g)
        })
        .collect()
}

/// How far the broad light moves toward its mirror's (1: fully symmetric).
const SYMMETRY: f64 = 0.8;
/// Smoothing passes for the broad luminance (cheek-sized).
const SYMMETRY_SMOOTH: usize = 40;
/// Farthest (m) a texel may lie from the mirrored point to be its mirror.
const SYMMETRY_CELL: f64 = 0.004;
/// Cell of the mirror search's grid (m): a few texels each.
const MIRROR_GRID: f64 = 0.001;
/// Bounds of the symmetry gain.
const SYMMETRY_GAIN: (f64, f64) = (0.7, 1.45);

/// [`FaceColors::ears_shown`]: each ear's parsed area in the most frontal
/// photo against the face's size.
fn ears_shown(cameras: &[Camera], photos: &[Photo]) -> Option<bool> {
    let i = (0..cameras.len())
        .max_by(|&a, &b| cameras[a].forward()[1].total_cmp(&cameras[b].forward()[1]))?;
    if cameras[i].forward()[1] < 0.9 {
        return None;
    }
    let ph = &photos[i];
    let scale = dist(ph.lm[8], ph.lm[27]);
    let area = |c: u8| ph.classes.iter().filter(|&&k| k == c).count() as f64;
    let (l, r) = (
        area(class::L_EAR) / (scale * scale),
        area(class::R_EAR) / (scale * scale),
    );
    tracing::info!(target: "thinfer::diag", left = l, right = r, "ears in the frontal photo");
    Some(l >= EAR_SHOWN && r >= EAR_SHOWN)
}

/// An ear shows when its parsed area reaches this fraction of the face's
/// size squared (chin to nose bridge): shown ears measured 0.04-0.08 (rA q3
/// sH sC sM), ears mostly under hair 0.02 (sN).
const EAR_SHOWN: f64 = 0.03;

/// Half height (m) of the eye-level band [`hair_side`] reads.
const SIDE_BAND: f64 = 0.01;

fn hair_volume(
    data: &AnnyData,
    meshes: &[Vec<V3>],
    cameras: &[Camera],
    photos: &[Photo],
) -> Option<f64> {
    let (cam, ph, c) = frontal(data, meshes, cameras, photos)?;
    let (w, h) = (ph.img.w as i64, ph.img.h as i64);
    // A crown above the photo: its hair's top is cut off, unread.
    if c[1] < 0.0 {
        return None;
    }
    let half = (HAIR_BAND * cam.s) as i64;
    let mut tops = Vec::new();
    for x in (c[0] as i64 - half)..=(c[0] as i64 + half) {
        if x < 0 || x >= w {
            return None;
        }
        // Topmost hair pixel in the column, from above the crown down (the
        // wide parse: the face crop's top cuts tall hair).
        let class = |y: i64| ph.wide[(y * w + x) as usize];
        let bottom = (c[1] as i64).clamp(0, h - 1);
        let Some(y) = (0..=bottom).find(|&y| class(y) == class::HAIR) else {
            continue;
        };
        // Hair running out of the parse at the top still stands at least
        // that high.
        tops.push(y);
    }
    // No hair over the crown: it lies within the skull's outline (a close
    // crop or fade).
    if tops.len() < 3 {
        return Some(0.0);
    }
    tops.sort_unstable();
    let top = tops[tops.len() / 2] as f64;
    Some(((c[1] - top) / cam.s).max(0.0))
}

/// Half width (m) of the band over the crown where the hair's top is read.
const HAIR_BAND: f64 = 0.03;

/// The hairline across the forehead in the most frontal photo, as points on
/// the fitted head: columns from the face's midline out to the temples
/// ([`HAIRLINE_REACH`] interocular distances either way), each scanned up
/// from the eyes to where the wide parse turns to hair; the fitted head's
/// point drawn there (the most forward skin vertex on that pixel). A column
/// already in hair at the eyes (hair over the temple) is skipped.
fn parsed_hairline(
    data: &AnnyData,
    meshes: &[Vec<V3>],
    cameras: &[Camera],
    photos: &[Photo],
) -> Vec<V3> {
    let Some(i) = (0..cameras.len())
        .max_by(|&a, &b| cameras[a].forward()[1].total_cmp(&cameras[b].forward()[1]))
    else {
        return Vec::new();
    };
    let (cam, ph, verts) = (&cameras[i], &photos[i], &meshes[i]);
    if cam.forward()[1] < 0.9 {
        return Vec::new();
    }
    let (w, h) = (ph.img.w as i64, ph.img.h as i64);
    let eye = |r: std::ops::Range<usize>| {
        let n = r.len() as f64;
        r.fold([0.0, 0.0], |a, k| {
            [a[0] + ph.lm[k][0] / n, a[1] + ph.lm[k][1] / n]
        })
    };
    let (le, re) = (eye(36..42), eye(42..48));
    let iod = dist(le, re);
    let eye_y = (le[1] + re[1]) / 2.0;
    let mid_x = ph.lm[27][0];
    let skin: Vec<([f64; 2], V3)> = crate::character::skin_vertices(data)
        .iter()
        .map(|&v| (cam.project(verts[v as usize]), verts[v as usize]))
        .collect();
    // The brow line (68-pt 17..26) across the face, its ends held past them:
    // a hairline lies above it everywhere. Hair met lower in a column hangs
    // in front of the face (curls over the temples), not where it grows.
    let mut brow: Vec<[f64; 2]> = ph.lm[17..27].to_vec();
    brow.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let brow_y = |x: f64| {
        let k = brow.partition_point(|p| p[0] < x);
        if k == 0 {
            return brow[0][1];
        }
        if k == brow.len() {
            return brow[k - 1][1];
        }
        let (a, b) = (brow[k - 1], brow[k]);
        a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]).max(1e-9)
    };
    let steps = 10;
    (-steps..=steps)
        .filter_map(|k| {
            let x = (mid_x + HAIRLINE_REACH * iod * k as f64 / steps as f64).round() as i64;
            if x < 0 || x >= w {
                return None;
            }
            let hair = |y: i64| ph.wide[(y * w + x) as usize] == class::HAIR;
            let start = (eye_y as i64).clamp(0, h - 1);
            if hair(start) {
                return None;
            }
            let mut run = 0;
            let row = (0..start).rev().find(|&y| {
                run = if hair(y) { run + 1 } else { 0 };
                run >= 3
            })? + 2;
            if row as f64 >= brow_y(x as f64) {
                return None;
            }
            let tol = 0.004 * cam.s;
            skin.iter()
                .filter(|(q, _)| (q[0] - x as f64).abs() < tol && (q[1] - row as f64).abs() < tol)
                .min_by(|a, b| a.1[1].total_cmp(&b.1[1]))
                .map(|(_, p)| *p)
        })
        .collect()
}

/// How far either side of the midline [`parsed_hairline`] reads (interocular
/// distances): past the outer brow, onto the temples.
const HAIRLINE_REACH: f64 = 1.0;

fn front_hairline(texels: &[Texel], head: &[usize], conf: &[f64]) -> Option<f64> {
    let mid = head.iter().map(|&i| texels[i].p[0]).sum::<f64>() / head.len().max(1) as f64;
    let mut z: Vec<f64> = head
        .iter()
        .zip(conf)
        .filter(|&(&i, &c)| {
            let t = &texels[i];
            c > 0.6 && t.n[1] < -0.6 && (t.p[0] - mid).abs() < MIDLINE
        })
        .map(|(&i, _)| texels[i].p[2])
        .collect();
    if z.len() < 100 {
        return None;
    }
    z.sort_by(f64::total_cmp);
    Some(z[z.len() * 98 / 100])
}

/// Half width of the forehead midline band (m).
const MIDLINE: f64 = 0.015;

/// Per head texel, 0 at the head sheet's edge rising to 1 [`EDGE_RINGS`]
/// mesh rings inside it.
fn edge_fade(data: &AnnyData, atlas: &SkinAtlas, texels: &[Texel], head: &[usize]) -> Vec<f64> {
    let nv = data.vertex_count();
    let mut on = [vec![false; nv], vec![false; nv]];
    let mut nbr: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (i, t) in data.tris.iter().enumerate() {
        if data.tri_group[i] != 0 {
            continue;
        }
        let s = (atlas.tri_sheet[i] == Sheet::Head) as usize;
        for k in 0..3 {
            on[s][t[k] as usize] = true;
            nbr[t[k] as usize].push(t[(k + 1) % 3]);
            nbr[t[(k + 1) % 3] as usize].push(t[k]);
        }
    }
    // Breadth-first rings from the vertices both sheets share.
    let mut ring = vec![f64::INFINITY; nv];
    let mut queue: std::collections::VecDeque<u32> = (0..nv as u32)
        .filter(|&v| on[0][v as usize] && on[1][v as usize])
        .collect();
    for &v in &queue {
        ring[v as usize] = 0.0;
    }
    while let Some(v) = queue.pop_front() {
        let r = ring[v as usize];
        for &u in &nbr[v as usize] {
            if on[1][u as usize] && ring[u as usize] > r + 1.0 {
                ring[u as usize] = r + 1.0;
                queue.push_back(u);
            }
        }
    }
    head.iter()
        .map(|&ti| {
            let t = &texels[ti];
            let r: f64 = data.tris[t.tri as usize]
                .iter()
                .zip(t.w)
                .map(|(&v, w)| w * ring[v as usize].min(EDGE_RINGS))
                .sum();
            (r / EDGE_RINGS).clamp(0.0, 1.0)
        })
        .collect()
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Nearest-surface depth per pixel (larger = nearer), `-inf` where empty.
fn zbuffer(screen: &[[f64; 2]], depth: &[f64], tris: &[[u32; 3]], w: usize, h: usize) -> Vec<f64> {
    let mut z = vec![f64::NEG_INFINITY; w * h];
    for t in tris {
        let [a, b, c] = t.map(|v| screen[v as usize]);
        let [da, db, dc] = t.map(|v| depth[v as usize]);
        let den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if den.abs() < 1e-12 {
            continue;
        }
        let x0 = a[0].min(b[0]).min(c[0]).floor().max(0.0) as usize;
        let x1 = (a[0].max(b[0]).max(c[0]).ceil() as usize).min(w.saturating_sub(1));
        let y0 = a[1].min(b[1]).min(c[1]).floor().max(0.0) as usize;
        let y1 = (a[1].max(b[1]).max(c[1]).ceil() as usize).min(h.saturating_sub(1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let l0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / den;
                let l1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / den;
                let l2 = 1.0 - l0 - l1;
                if l0 < 0.0 || l1 < 0.0 || l2 < 0.0 {
                    continue;
                }
                let d = l0 * da + l1 * db + l2 * dc;
                let o = &mut z[y * w + x];
                if d > *o {
                    *o = d;
                }
            }
        }
    }
    z
}

/// One photo's view of a head texel.
struct Sample {
    /// Head texel index.
    k: usize,
    c: [f64; 3],
    /// The photo's color with its shine removed, before the rest of the
    /// processing (AO and delighting are grey gains: its chroma is the
    /// skin's own).
    bare: [f64; 3],
    /// The share of its brightness that was the skin's shine (removed as
    /// such; kept as how glossy the skin is there).
    shine: f64,
    /// Blend weight (detail band).
    wt: f64,
    /// Blend weight of the broad band.
    soft: f64,
    /// Coverage confidence.
    conf: f64,
    /// Unit surface normal (the photo's fitted mesh).
    n: V3,
    /// Clear skin (no brows, lips, beard by class): lighting fit input.
    clear: bool,
    /// A feature no beard grows on (nose, lips, eyes, brows, ears).
    feature: bool,
    /// An eyebrow.
    brow: bool,
    /// A lip.
    lip: bool,
}

/// A sample split into its view's broad color (the skin's, low-passed) and
/// detail (a ratio to it).
struct Band {
    base: [f64; 3],
    detail: [f64; 3],
}

/// Linear luminance.
fn lum(c: &[f64; 3]) -> f64 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// One view's samples in two bands (`n` head texels).
fn bands(v: &[Sample], smooth: &Smoother, n: usize) -> Vec<Band> {
    let mut wv = vec![0.0; n];
    let mut cv = vec![vec![0.0; n]; 3];
    for s in v {
        // The broad color is the skin's: a dark brow or lip blurred into it
        // would leave a bright halo around the feature in the detail.
        let w = s.conf * if s.clear { 1.0 } else { FEATURE_IN_BROAD };
        wv[s.k] = w;
        for (ch, c) in cv.iter_mut().zip(s.c) {
            ch[s.k] = w * c.min(1.0);
        }
    }
    let den = smooth.run(&wv, BAND_BLUR);
    let low: Vec<Vec<f64>> = cv.iter().map(|ch| smooth.run(ch, BAND_BLUR)).collect();
    v.iter()
        .map(|s| {
            let base = [0, 1, 2].map(|c| low[c][s.k] / den[s.k].max(1e-6));
            // Detail is mostly brightness; its own color only in part (a
            // turned view's shadows come out grey-green on pale skin).
            let cl = s.c.map(|v| v.min(1.0));
            let lr = lum(&cl) / lum(&base).max(1e-4);
            // Features (lips, brows) are not in the broad color: theirs is
            // all in the detail.
            let keep = if s.clear { DETAIL_CHROMA } else { 1.0 };
            let detail = [0, 1, 2].map(|c| {
                let ratio = cl[c] / base[c].max(1e-4);
                (lr * (ratio / lr.max(1e-4)).powf(keep)).min(DETAIL_MAX)
            });
            Band { base, detail }
        })
        .collect()
}

/// A photo's lighting as second-order spherical harmonics of the normal,
/// scaled to mean 1 over the clear skin it was fitted on.
struct Lighting {
    coef: [f64; 9],
}

fn sh9(n: V3) -> [f64; 9] {
    let [x, y, z] = n;
    [
        1.0,
        x,
        y,
        z,
        x * y,
        y * z,
        3.0 * z * z - 1.0,
        x * z,
        x * x - y * y,
    ]
}

impl Lighting {
    /// Weighted least squares of luminance on the basis, reweighted twice to
    /// drop texels far off the fit (stubble, moles, cast shadows), with a
    /// small ridge so unseen directions stay flat.
    fn fit(samples: &[Sample]) -> Self {
        let clear: Vec<&Sample> = samples.iter().filter(|s| s.clear).collect();
        // Start from the skin near the median brightness: stubble and brows
        // parse as skin and would read as shadow.
        let mut lums: Vec<f64> = clear.iter().map(|s| lum(&s.c)).collect();
        lums.sort_by(f64::total_cmp);
        let median = lums.get(lums.len() / 2).copied().unwrap_or(0.5);
        let mut wts: Vec<f64> = clear
            .iter()
            .map(|s| if lum(&s.c) > 0.33 * median { s.wt } else { 0.0 })
            .collect();
        let flat = Self {
            coef: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        if clear.len() < 200 {
            return flat;
        }
        let mut coef = [0.0; 9];
        for _ in 0..3 {
            let mut a = [[0.0f64; 9]; 9];
            let mut b = [0.0f64; 9];
            let mut wsum = 0.0;
            for (s, &w) in clear.iter().zip(&wts) {
                let f = sh9(s.n);
                let l = lum(&s.c);
                for i in 0..9 {
                    b[i] += w * f[i] * l;
                    for j in 0..9 {
                        a[i][j] += w * f[i] * f[j];
                    }
                }
                wsum += w;
            }
            for (i, row) in a.iter_mut().enumerate() {
                row[i] += wsum
                    * if i == 0 {
                        1e-6
                    } else if i < 4 {
                        0.02
                    } else {
                        0.05
                    };
            }
            let Some(c) = solve9(a, b) else {
                return flat;
            };
            coef = c;
            for (s, w) in clear.iter().zip(wts.iter_mut()) {
                let pred: f64 = sh9(s.n).iter().zip(&coef).map(|(f, c)| f * c).sum();
                let r = (lum(&s.c).max(1e-4) / pred.max(1e-4)).ln() / 0.66;
                *w = s.wt * (-r * r).exp();
            }
        }
        // Scale to mean 1 over the clear skin.
        let (mut num, mut den) = (0.0, 0.0);
        for s in &clear {
            let pred: f64 = sh9(s.n).iter().zip(&coef).map(|(f, c)| f * c).sum();
            num += s.wt * pred;
            den += s.wt;
        }
        let mean = num / den.max(1e-9);
        if mean <= 1e-3 {
            return flat;
        }
        Self {
            coef: coef.map(|c| c / mean),
        }
    }

    /// The factor that removes the light at normal `n` (unbounded).
    fn raw_gain(&self, n: V3) -> f64 {
        let s: f64 = sh9(n).iter().zip(&self.coef).map(|(f, c)| f * c).sum();
        1.0 / s.max(1e-3)
    }
}

/// Specular shine off the photo (dichromatic reflection): skin's own color
/// is strongly chromatic, a highlight adds roughly white light. With the
/// photo's skin chromaticity (green and blue against red, from its clear skin
/// near the median), whatever green and blue a sample has beyond it is shine,
/// taken off every channel (the smaller of the two estimates).
/// Skin chroma as green and blue against red (medians), from skin
/// `colors` near and below the median brightness: lit skin, past the
/// shadow, short of the shine.
/// Smoothing passes for [`neutral_casts`] (diffusion: the radius grows with
/// the square root, ~5 mm per edge on the face): the texel's own chroma
/// (~7 mm, features kept) and the broad skin around it (~7 cm, wider than a
/// cast, which would otherwise dilute itself into its own reference).
const CAST_LOCAL: usize = 4;
const CAST_FIELD: usize = 400;

/// Local color casts toward grey or green, where delighting divided a
/// photo's shadowed skin (the side of a nose) by a light it got wrong,
/// back to the skin's chroma around them. Only casts toward neutral are
/// undone (freckles, a flushed cheek, a nose's pink tip are redder than the
/// skin, not greyer), and on skin only (`skin`/`wsum`: the skin share), so
/// lips and brows keep their colors.
fn neutral_casts(
    photo: &[[f64; 3]],
    skin: &[f64],
    wsum: &[f64],
    conf: &[f64],
    smooth: &Smoother,
) -> Vec<[f64; 3]> {
    let n = photo.len();
    let share: Vec<f64> = (0..n)
        .map(|k| (skin[k] / wsum[k].max(1e-9)).clamp(0.0, 1.0))
        .collect();
    // Chromaticity (rgb over its sum): lighting-level free.
    let chroma: Vec<[f64; 3]> = photo
        .iter()
        .map(|c| {
            let t = (c[0] + c[1] + c[2]).max(1e-6);
            c.map(|v| v / t)
        })
        .collect();
    let field_of = |w: &[f64], it: usize| -> Vec<[f64; 3]> {
        let den = smooth.run(w, it);
        let ch: Vec<Vec<f64>> = (0..3)
            .map(|a| smooth.run(&(0..n).map(|k| chroma[k][a] * w[k]).collect::<Vec<_>>(), it))
            .collect();
        (0..n)
            .map(|k| [0, 1, 2].map(|a| ch[a][k] / den[k].max(1e-9)))
            .collect()
    };
    let w: Vec<f64> = (0..n).map(|k| share[k] * conf[k].max(0.05)).collect();
    let local = field_of(&w, CAST_LOCAL);
    let field = field_of(&w, CAST_FIELD);
    // Saturation of a chromaticity: its distance from neutral (1/3 each).
    let sat = |c: &[f64; 3]| {
        c.iter()
            .map(|v| (v - 1.0 / 3.0).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    // Luminance the same way: a shading residue the delighting left (the
    // shadowed side of a nose) is darker than the skin around it at the
    // same scale. Only deficits are lifted, and only partly: pores and
    // freckles are finer than `CAST_LOCAL` and stay.
    let lw: Vec<f64> = (0..n).map(|k| lum(&photo[k]) * w[k]).collect();
    let l_local = smooth.run(&lw, CAST_LOCAL);
    let l_field = smooth.run(&lw, CAST_FIELD);
    let den_local = smooth.run(&w, CAST_LOCAL);
    let den_field = smooth.run(&w, CAST_FIELD);
    let mut fixed = 0usize;
    let mut lifted = 0usize;
    let out = (0..n)
        .map(|k| {
            let mut c = photo[k];
            let (sl, sf) = (sat(&local[k]), sat(&field[k]));
            if sf > 1e-6 && sl < sf {
                let w = ((sf - sl) / sf * 3.0).clamp(0.0, 1.0) * share[k];
                if w > 0.2 {
                    fixed += 1;
                }
                c = [0, 1, 2].map(|a| c[a] * (field[k][a] / local[k][a].max(1e-6)).powf(w));
            }
            let ll = l_local[k] / den_local[k].max(1e-9);
            let lf = l_field[k] / den_field[k].max(1e-9);
            if ll > 1e-6 && ll < lf {
                // On surely bare skin only: a brow, a lash line, a lip's edge
                // (or makeup's definition) is dark on purpose, and a soft
                // share there lifted brows to half again the photo's.
                let bare = ((share[k] - 0.8) / 0.18).clamp(0.0, 1.0);
                let gain = (lf / ll).powf(SHADE_LIFT * bare);
                if gain > 1.05 {
                    lifted += 1;
                }
                c = c.map(|v| v * gain);
            }
            c
        })
        .collect();
    tracing::info!(target: "thinfer::diag", chroma = fixed, luminance = lifted, "face neutral casts");
    out
}

/// How much of a local shading deficit [`neutral_casts`] lifts (some of it
/// is the skin's own: under-eye darkness, a cheek's freckle cluster).
const SHADE_LIFT: f64 = 0.7;

fn skin_chroma(colors: impl Iterator<Item = [f64; 3]>) -> Option<(f64, f64)> {
    let mut skin: Vec<[f64; 3]> = colors.filter(|c| c[0] > 1e-3).collect();
    if skin.len() < 200 {
        return None;
    }
    skin.sort_by(|a, b| lum(a).total_cmp(&lum(b)));
    let band = &skin[skin.len() * 25 / 100..skin.len() * 55 / 100];
    let ratio = |c: usize| -> f64 {
        let mut r: Vec<f64> = band.iter().map(|s| s[c] / s[0]).collect();
        r.sort_by(f64::total_cmp);
        r[r.len() / 2]
    };
    Some((ratio(1), ratio(2)))
}

/// The median green against red of `colors` (linear; at least 200 of them).
fn green_red(colors: impl Iterator<Item = [f64; 3]>) -> Option<f64> {
    let mut r: Vec<f64> = colors
        .filter(|c| c[0] > 1e-3)
        .map(|c| c[1] / c[0])
        .collect();
    if r.len() < 200 {
        return None;
    }
    r.sort_by(f64::total_cmp);
    Some(r[r.len() / 2])
}

/// The saturation scale (about each color's luminance) that brings the
/// median green against red of `colors` ([`green_red`]) to `target`.
fn match_chroma(colors: &[[f64; 3]], target: f64) -> f64 {
    let at = |s: f64| {
        let scaled = colors.iter().map(|c| {
            let l = lum(c);
            c.map(|v| (l + (v - l) * s).max(0.0))
        });
        green_red(scaled)
    };
    // Green against red falls as the saturation grows.
    let (mut lo, mut hi) = CHROMA_RANGE;
    if at(1.0).is_none() {
        return 1.0;
    }
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        match at(mid) {
            Some(rg) if rg > target => lo = mid,
            Some(_) => hi = mid,
            None => return 1.0,
        }
    }
    0.5 * (lo + hi)
}

/// How far the skin's saturation may be scaled to match the photo's: the
/// target (raw photo skin, sheen and all) reads pale skin as greyer than it
/// is, so a deep cut is the target's error, not the texture's.
const CHROMA_RANGE: (f64, f64) = (0.8, 1.3);

fn remove_shine(samples: &mut [Sample], smooth: &Smoother, n: usize) {
    let Some((rg, rb)) = skin_chroma(samples.iter().filter(|s| s.clear).map(|s| s.c)) else {
        return;
    };
    if !(rg < 0.95 && rb < 0.95) {
        return; // too neutral to tell shine from skin
    }
    // Every sample, not only clear skin: a parse class's edge (a brow's
    // region is wider than its hairs) would otherwise keep its shine and
    // outline the feature in pale. Dark hair gives up little. Lips are
    // redder than skin: against the skin's chroma their shine read as none
    // and stayed in the texture as pale streaks (sP's lips rendered 1.48x
    // the photo's luminance at 0.73x its saturation, their texture's mean
    // matching the photo's), so theirs is read against their own.
    let lips = skin_chroma(samples.iter().filter(|s| s.lip).map(|s| s.c))
        .filter(|&(g, b)| g < rg && b < rb);
    // Near clipping the estimate is not trusted; there the shine is the
    // trusted estimates around it, smoothed over the surface.
    let est: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| {
            let [r, g, b] = s.c;
            let from = |x: f64, k: f64| ((x - k * r) / (1.0 - k)).max(0.0);
            let peak = r.max(g).max(b);
            let trust = ((SHINE_CLIP.1 - peak) / (SHINE_CLIP.1 - SHINE_CLIP.0)).clamp(0.0, 1.0);
            let (kg, kb) = match lips {
                Some(l) if s.lip => l,
                _ => (rg, rb),
            };
            (from(g, kg).min(from(b, kb)), trust)
        })
        .collect();
    let (mut num, mut den) = (vec![0.0; n], vec![0.0; n]);
    for (s, &(e, t)) in samples.iter().zip(&est) {
        num[s.k] = e * t;
        den[s.k] = t;
    }
    let (num, den) = (smooth.run(&num, SHINE_BLUR), smooth.run(&den, SHINE_BLUR));
    for (s, &(e, t)) in samples.iter_mut().zip(&est) {
        let around = if den[s.k] > 1e-3 {
            num[s.k] / den[s.k]
        } else {
            0.0
        };
        let shine = (e * t + around * (1.0 - t)).min(SHINE_MAX * s.c[2]);
        s.shine = shine / lum(&s.c).max(1e-6);
        s.c = s.c.map(|v| (v - shine).max(0.0));
    }
}

/// Photo values (0..1) to linear light, and back (clamped).
fn to_linear(v: f64) -> f64 {
    v.max(0.0).powf(2.2)
}

fn to_gamma(v: f64) -> f64 {
    v.clamp(0.0, 1.0).powf(1.0 / 2.2)
}

/// Gaussian elimination with partial pivoting.
fn solve9(mut a: [[f64; 9]; 9], mut b: [f64; 9]) -> Option<[f64; 9]> {
    for c in 0..9 {
        let p = (c..9).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        let pivot = a[c];
        for r in c + 1..9 {
            let f = a[r][c] / pivot[c];
            for (v, p) in a[r].iter_mut().zip(pivot).skip(c) {
                *v -= f * p;
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = [0.0; 9];
    for r in (0..9).rev() {
        let s: f64 = (r + 1..9).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// Hair-class pixels this near (a share of the nose-to-chin length) a
/// brow's landmarks are the brow's own hairs: the parse often labels a
/// brow's fringe as hair, which the skin mask drops, and the texture's brows
/// came out thin and grey, their edges filled with blurred skin.
const BROW_HAIR_REACH: f64 = 0.06;

/// `ph`'s classes with the brows' stray hair pixels relabelled as brow.
/// Only hair the parse detached from the rest is a brow's: a fringe reaching
/// down to the brows is one piece with the head's hair (relabelled, its tips
/// were painted on the forehead as smudges).
fn brow_hair(ph: &Photo, scale: f64) -> Vec<u8> {
    let mut classes = ph.classes.clone();
    let (w, h) = (ph.img.w, ph.img.h);
    let reach = BROW_HAIR_REACH * scale;
    let segments: Vec<([f64; 2], [f64; 2])> = [17..22, 22..27]
        .into_iter()
        .flat_map(|r| r.clone().zip(r.skip(1)).map(|(a, b)| (ph.lm[a], ph.lm[b])))
        .collect();
    let (bx0, bx1, by0, by1) = segments.iter().flat_map(|s| [s.0, s.1]).fold(
        (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ),
        |(a, b, c, d), p| (a.min(p[0]), b.max(p[0]), c.min(p[1]), d.max(p[1])),
    );
    let near_brow = |x: usize, y: usize| {
        let q = [x as f64 + 0.5, y as f64 + 0.5];
        q[0] >= bx0 - reach
            && q[0] <= bx1 + reach
            && q[1] >= by0 - reach
            && q[1] <= by1 + reach
            && segments.iter().any(|s| segment_dist(q, s.0, s.1) <= reach)
    };
    // Hair pieces (4-connected) that reach past the brows' reach.
    let mut attached = vec![false; w * h];
    let mut seen = vec![false; w * h];
    for start in 0..w * h {
        if seen[start] || classes[start] != class::HAIR {
            continue;
        }
        let (mut stack, mut piece, mut beyond) = (vec![start], Vec::new(), false);
        seen[start] = true;
        while let Some(i) = stack.pop() {
            piece.push(i);
            let (x, y) = (i % w, i / w);
            beyond = beyond || !near_brow(x, y);
            let around = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for j in around.into_iter().flatten() {
                if !seen[j] && classes[j] == class::HAIR {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        if beyond {
            for i in piece {
                attached[i] = true;
            }
        }
    }
    for (r, cls) in [(17..22, class::L_BROW), (22..27, class::R_BROW)] {
        let pts: Vec<[f64; 2]> = r.map(|l| ph.lm[l]).collect();
        let (x0, x1, y0, y1) = pts.iter().fold(
            (
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ),
            |(a, b, c, d), p| (a.min(p[0]), b.max(p[0]), c.min(p[1]), d.max(p[1])),
        );
        let xs = (x0 - reach).max(0.0) as usize..((x1 + reach).max(0.0) as usize).min(w);
        let ys = (y0 - reach).max(0.0) as usize..((y1 + reach).max(0.0) as usize).min(h);
        for y in ys {
            for x in xs.clone() {
                let i = y * w + x;
                if classes[i] != class::HAIR || attached[i] {
                    continue;
                }
                let q = [x as f64 + 0.5, y as f64 + 0.5];
                let near = pts.windows(2).any(|s| segment_dist(q, s[0], s[1]) <= reach);
                if near {
                    classes[i] = cls;
                }
            }
        }
    }
    classes
}

/// Distance from `q` to the segment `a`-`b`.
fn segment_dist(q: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    dist(q, [a[0] + t * dx, a[1] + t * dy])
}

/// Weight per pixel from the parse: class weights, eroded away from the
/// boundaries (hair strands, glasses rims) and feathered.
/// Per pixel: an eye-class pixel lies within `r` pixels of it.
/// Marks the photo's lash lines in `mask`: within [`LASH_BAND`] of the
/// face mesh's lid contours (and between them). The parse's eye class ends
/// short of the lashes; projected, their dark line landed on lid skin
/// wherever the fitted lid sits a little off the photo's, and rendered as
/// streaks past the eyes' corners (sD). The lashes are drawn by the lash
/// geometry and the lid's own lash line.
fn lash_lines(mask: &mut [bool], ph: &Photo, w: usize, h: usize) {
    let band = LASH_BAND * ph.parse_px.max(1.0);
    for e in super::lids::PhotoEye::from_mesh(&ph.mesh) {
        let pts: Vec<[f64; 2]> = e.upper.iter().chain(&e.lower).copied().collect();
        let (lo, hi) = pts
            .iter()
            .fold(([f64::MAX; 2], [f64::MIN; 2]), |(l, u), p| {
                (
                    [l[0].min(p[0]), l[1].min(p[1])],
                    [u[0].max(p[0]), u[1].max(p[1])],
                )
            });
        let x0 = (lo[0] - band).floor().max(0.0) as usize;
        let y0 = (lo[1] - band).floor().max(0.0) as usize;
        let x1 = ((hi[0] + band).ceil() as usize).min(w);
        let y1 = ((hi[1] + band).ceil() as usize).min(h);
        // Between the contours: above the lower, below the upper (image y down).
        let at = |c: &[[f64; 2]], x: f64| -> Option<f64> {
            c.windows(2).find_map(|s| {
                let (a, b) = (s[0], s[1]);
                let (l, r) = if a[0] <= b[0] { (a, b) } else { (b, a) };
                (x >= l[0] && x <= r[0] && r[0] > l[0])
                    .then(|| l[1] + (x - l[0]) / (r[0] - l[0]) * (r[1] - l[1]))
            })
        };
        for y in y0..y1 {
            for x in x0..x1 {
                let q = [x as f64 + 0.5, y as f64 + 0.5];
                let near = [&e.upper, &e.lower]
                    .iter()
                    .any(|c| c.windows(2).any(|s| segment_dist(q, s[0], s[1]) <= band));
                let inside = matches!(
                    (at(&e.upper, q[0]), at(&e.lower, q[0])),
                    (Some(u), Some(l)) if q[1] >= u && q[1] <= l
                );
                if near || inside {
                    mask[y * w + x] = true;
                }
            }
        }
    }
}

fn near_eye(classes: &[u8], w: usize, h: usize, r: f64) -> Vec<bool> {
    let span = r.ceil() as isize;
    let mut out = vec![false; w * h];
    for (o, &c) in classes.iter().enumerate() {
        if c != class::L_EYE && c != class::R_EYE {
            continue;
        }
        let (x, y) = ((o % w) as isize, (o / w) as isize);
        for dy in -span..=span {
            for dx in -span..=span {
                let (px, py) = (x + dx, y + dy);
                if ((dx * dx + dy * dy) as f64).sqrt() <= r
                    && px >= 0
                    && py >= 0
                    && (px as usize) < w
                    && (py as usize) < h
                {
                    out[py as usize * w + px as usize] = true;
                }
            }
        }
    }
    out
}

fn class_mask(classes: &[u8], w: usize, h: usize, face: f64, weights: &[(u8, f32)]) -> Vec<f32> {
    let mut m: Vec<f32> = classes
        .iter()
        .map(|c| {
            weights
                .iter()
                .find(|(k, _)| k == c)
                .map_or(0.0, |(_, v)| *v)
        })
        .collect();
    enclosed_by_hair(classes, w, h, &mut m);
    let r = (0.015 * face).max(1.0) as usize;
    m = filter(&m, w, h, r, |a, b| a.min(b), f32::INFINITY, false);
    // Against what is not the person, eroded past the two blurs' reach (2r)
    // and r more: the soft mask must end inside the silhouette (it blends
    // into the background, and the fitted mesh's is never exactly the
    // photo's). Only there: inside the face a wide erosion opens gaps along
    // every class edge (a brow parsed partly as hair).
    let person: Vec<f32> = classes
        .iter()
        .map(|c| (!NOT_PERSON.contains(c)) as u8 as f32)
        .collect();
    let person = filter(&person, w, h, 3 * r, |a, b| a.min(b), f32::INFINITY, false);
    for (mi, p) in m.iter_mut().zip(&person) {
        *mi *= p;
    }
    for _ in 0..2 {
        m = filter(&m, w, h, r, |a, b| a + b, 0.0, true);
    }
    m
}

/// Clears `m` on regions (4-connected, `m > 0`) that only hair borders: the
/// parse's holes in hair (a buzz cut's stubble in shade, parsed as skin
/// patches inside the hair: projected, they painted pale islands ringed by
/// dark stubble over the scalp), or scalp seen through a parting (the
/// hair's paint wins there anyway). Face skin always reaches something
/// else (the neck, an ear, the background).
fn enclosed_by_hair(classes: &[u8], w: usize, h: usize, m: &mut [f32]) {
    let mut seen = vec![false; w * h];
    let mut stack = Vec::new();
    let mut region = Vec::new();
    for start in 0..w * h {
        if seen[start] || m[start] <= 0.0 {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        region.clear();
        let mut only_hair = true;
        while let Some(i) = stack.pop() {
            region.push(i);
            let (x, y) = (i % w, i / w);
            let near = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            if near.iter().any(Option::is_none) {
                only_hair = false; // touches the frame
            }
            for j in near.into_iter().flatten() {
                if m[j] > 0.0 {
                    if !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                } else if classes[j] != class::HAIR {
                    only_hair = false;
                }
            }
        }
        if only_hair {
            for &i in &region {
                m[i] = 0.0;
            }
        }
    }
}

/// A view turned this far (sine of its yaw) starts trusting only the side of
/// the face toward it, fully from the second.
const TURNED: (f64, f64) = (0.25, 0.4);
/// How far past the face's midline (m) a turned view still reaches.
const FAR_REACH: f64 = 0.015;

/// The half of the face a view looks at: the sign of Anny's lateral axis
/// (x) toward its camera, and how turned the view is (0 frontal .. 1). A
/// turned photo's far half lies beyond the nose, where a fit even slightly
/// off the real nose and cheek drags the far eye and brow across the skin
/// by centimetres.
fn near_side(fwd: V3) -> (f64, f64) {
    let yaw = -fwd[0] / (fwd[0] * fwd[0] + fwd[1] * fwd[1]).sqrt().max(1e-9);
    let t = ((yaw.abs() - TURNED.0) / (TURNED.1 - TURNED.0)).clamp(0.0, 1.0);
    (yaw.signum(), t)
}

/// Separable square window `[-r, r]`: a fold (min, sum) per axis; `mean`
/// divides by the window size (edge-clamped).
fn filter(
    src: &[f32],
    w: usize,
    h: usize,
    r: usize,
    f: impl Fn(f32, f32) -> f32 + Copy,
    init: f32,
    mean: bool,
) -> Vec<f32> {
    let pass = |src: &[f32], horizontal: bool| -> Vec<f32> {
        let mut out = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = init;
                for d in -(r as isize)..=(r as isize) {
                    let (sx, sy) = if horizontal {
                        ((x as isize + d).clamp(0, w as isize - 1) as usize, y)
                    } else {
                        (x, (y as isize + d).clamp(0, h as isize - 1) as usize)
                    };
                    acc = f(acc, src[sy * w + sx]);
                }
                out[y * w + x] = if mean { acc / (2 * r + 1) as f32 } else { acc };
            }
        }
        out
    };
    pass(&pass(src, true), false)
}

/// Texel values smoothed over the mesh surface: scattered to vertices,
/// averaged with neighbours, gathered back.
struct Smoother<'a> {
    data: &'a AnnyData,
    texels: &'a [Texel],
    head: &'a [usize],
    neighbours: Vec<Vec<u32>>,
}

impl<'a> Smoother<'a> {
    fn new(data: &'a AnnyData, texels: &'a [Texel], head: &'a [usize]) -> Self {
        let mut neighbours = vec![Vec::new(); data.vertex_count()];
        for (t, g) in data.tris.iter().zip(&data.tri_group) {
            if *g != 0 {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                neighbours[a as usize].push(b);
                neighbours[b as usize].push(a);
            }
        }
        for n in &mut neighbours {
            n.sort_unstable();
            n.dedup();
        }
        Self {
            data,
            texels,
            head,
            neighbours,
        }
    }

    fn run(&self, vals: &[f64], iters: usize) -> Vec<f64> {
        let nv = self.data.vertex_count();
        let (mut acc, mut ws) = (vec![0.0; nv], vec![0.0; nv]);
        for (k, &ti) in self.head.iter().enumerate() {
            let t = &self.texels[ti];
            for (c, &v) in self.data.tris[t.tri as usize].iter().enumerate() {
                acc[v as usize] += t.w[c] * vals[k];
                ws[v as usize] += t.w[c];
            }
        }
        let mut v: Vec<f64> = acc
            .iter()
            .zip(&ws)
            .map(|(a, w)| if *w > 0.0 { a / w } else { 0.0 })
            .collect();
        for _ in 0..iters {
            v = (0..nv)
                .map(|i| {
                    let n = &self.neighbours[i];
                    if n.is_empty() {
                        return v[i];
                    }
                    0.5 * v[i]
                        + 0.5 * n.iter().map(|&j| v[j as usize]).sum::<f64>() / n.len() as f64
                })
                .collect();
        }
        self.head
            .iter()
            .map(|&ti| {
                let t = &self.texels[ti];
                self.data.tris[t.tri as usize]
                    .iter()
                    .zip(t.w)
                    .map(|(&i, w)| w * v[i as usize])
                    .sum()
            })
            .collect()
    }
}

fn median_rgb(mut px: Vec<[f32; 3]>) -> Option<[u8; 3]> {
    if px.is_empty() {
        return None;
    }
    let n = px.len();
    let mut out = [0u8; 3];
    for (c, o) in out.iter_mut().enumerate() {
        px.sort_by(|a, b| a[c].total_cmp(&b[c]));
        *o = px[n / 2][c].clamp(0.0, 255.0).round() as u8;
    }
    Some(out)
}

/// The brows as dark against the skin as the photos show them. The texture's
/// brows came out half again lighter against its skin than the photos'
/// (sD: 0.42 against 0.23, green): the blends, delighting and repairs all
/// pull a small dark feature toward its surroundings. Texels darken by
/// their brow share until the brows' dark band (as [`brows`] reads it) sits
/// at the photos' ratio to the clear skin; never lightened.
fn brow_depth(photo: Vec<[f64; 3]>, share: &[f64], photos: &[Photo]) -> Vec<[f64; 3]> {
    let band = |classes: &[u8], lo: usize, hi: usize| -> Option<f64> {
        let mut l: Vec<f64> = Vec::new();
        for ph in photos {
            for (i, &k) in ph.classes.iter().enumerate() {
                if classes.contains(&k) {
                    let p = pixel(ph, i % ph.img.w, i / ph.img.w);
                    l.push(lum(&p.map(|v| to_linear(v as f64 / 255.0))));
                }
            }
        }
        if l.len() <= 50 {
            return None;
        }
        l.sort_by(f64::total_cmp);
        let n = l.len();
        let part = &l[n * lo / 100..n * hi / 100];
        Some(part[part.len() / 2])
    };
    let (Some(brow_l), Some(skin_l)) = (
        band(&[class::L_BROW, class::R_BROW], 10, 50),
        band(&[class::SKIN], 25, 75),
    ) else {
        return photo;
    };
    let mut brows: Vec<f64> = (0..photo.len())
        .filter(|&k| share[k] > 0.5)
        .map(|k| lum(&photo[k]))
        .collect();
    let mut skins: Vec<f64> = (0..photo.len())
        .filter(|&k| share[k] < 0.01)
        .map(|k| lum(&photo[k]))
        .collect();
    if brows.len() < 50 || skins.len() < 50 {
        return photo;
    }
    brows.sort_by(f64::total_cmp);
    skins.sort_by(f64::total_cmp);
    let mid = |v: &[f64], lo: usize, hi: usize| {
        let part = &v[v.len() * lo / 100..v.len() * hi / 100];
        part[part.len() / 2]
    };
    let (have, skin) = (mid(&brows, 10, 50), mid(&skins, 25, 75));
    let want = brow_l / skin_l.max(1e-6) * skin;
    let gain = (want / have.max(1e-6)).min(1.0);
    tracing::info!(target: "thinfer::diag", photo_ratio = format!("{:.3}", brow_l / skin_l), texture_ratio = format!("{:.3}", have / skin), gain = format!("{gain:.3}"), "brow depth");
    photo
        .into_iter()
        .zip(share)
        // By the share squared: the share spreads past the hairs (blends of
        // views), and darkening all of it drew heavy, hard-edged brows.
        .map(|(c, &b)| c.map(|v| v * gain.powf(b * b)))
        .collect()
}

fn pixel(ph: &Photo, x: usize, y: usize) -> [f32; 3] {
    let o = (y * ph.img.w + x) * 3;
    [ph.img.data[o], ph.img.data[o + 1], ph.img.data[o + 2]]
}

/// Radius of the disk an iris is read from, against the eye's width.
const IRIS_DISK: f64 = 0.2;

/// Iris color: eye-class pixels near each eye's center, a middle
/// luminance band (see below).
fn iris(photos: &[Photo]) -> Option<[u8; 3]> {
    let mut px = Vec::new();
    for ph in photos {
        for (r, cls) in [(36..42, class::L_EYE), (42..48, class::R_EYE)] {
            let n = r.len() as f64;
            let c = r.clone().fold([0.0, 0.0], |a, i| {
                [a[0] + ph.lm[i][0] / n, a[1] + ph.lm[i][1] / n]
            });
            // The iris spans about 0.4..0.5 of the eye's width: a wider disk
            // takes in sclera, which greys a dark iris.
            let radius = IRIS_DISK * dist(ph.lm[r.start], ph.lm[r.start + 3]);
            let mut local = Vec::new();
            let (x0, x1) = (
                (c[0] - radius).max(0.0) as usize,
                ((c[0] + radius) as usize).min(ph.img.w - 1),
            );
            let (y0, y1) = (
                (c[1] - radius).max(0.0) as usize,
                ((c[1] + radius) as usize).min(ph.img.h - 1),
            );
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let k = ph.classes[y * ph.img.w + x];
                    if (k == cls || k == class::L_EYE || k == class::R_EYE)
                        && dist([x as f64, y as f64], c) <= radius
                    {
                        local.push(pixel(ph, x, y));
                    }
                }
            }
            // The iris is the middle of the disk's brightness once the pupil,
            // lashes and lid shadow (dark) and highlights (near white) go.
            let l = |p: &[f32; 3]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            local.retain(|p| l(p) < 200.0);
            local.sort_by(|a, b| l(a).total_cmp(&l(b)));
            let n = local.len();
            px.extend_from_slice(&local[n * 40 / 100..n * 80 / 100]);
        }
    }
    median_rgb(px)
}

/// Hair color: the lit strands (a bright-side luminance band; the median
/// is pulled dark by the shadows between strands).
fn hair(photos: &[Photo]) -> Option<[u8; 3]> {
    hair_color(hair_pixels(photos))
}

/// The hair color [`hair`] reads off hair pixels (sRGB 0..255, away from
/// the hair's edge): any image's, a render's too, so the two compare.
pub fn hair_color(mut px: Vec<[f32; 3]>) -> Option<[u8; 3]> {
    if px.len() <= 200 {
        return None;
    }
    let l = |p: &[f32; 3]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
    px.sort_by(|a, b| l(a).total_cmp(&l(b)));
    let n = px.len();
    median_rgb(px[n / 2..n * 4 / 5].to_vec())
}

/// Hair pixels at least this far (px) inside the parsed hair: its soft edge
/// mixes in skin and background.
pub const HAIR_CORE: usize = 2;

/// The colors of every photo's hair-class pixels, away from the class's edge.
fn hair_pixels(photos: &[Photo]) -> Vec<[f32; 3]> {
    let mut px = Vec::new();
    for ph in photos {
        let (w, h) = (ph.img.w, ph.img.h);
        let is_hair = |x: usize, y: usize| ph.classes[y * w + x] == class::HAIR;
        for y in HAIR_CORE..h.saturating_sub(HAIR_CORE) {
            for x in HAIR_CORE..w.saturating_sub(HAIR_CORE) {
                let core = (y - HAIR_CORE..=y + HAIR_CORE)
                    .all(|yy| (x - HAIR_CORE..=x + HAIR_CORE).all(|xx| is_hair(xx, yy)));
                if core {
                    px.push(pixel(ph, x, y));
                }
            }
        }
    }
    px
}

/// Percentiles of the strands' own variation the palette takes, dark to
/// light.
const PALETTE_PCT: [usize; 5] = [10, 30, 50, 70, 90];

/// Luminance percentiles of the hair pixels whose mean color centers the
/// palette: past the deepest shadow (the parse's dark edges), through the
/// lit strands. (Centered on the pixels' median instead, under a fixed
/// fiber lift, blonde hair rendered 1.8x its photo's luminance, orange;
/// the app now solves the fibers' brightness by rendering.)
const CENTER_PCT: [usize; 5] = [30, 45, 60, 75, 90];

/// The neighborhoods (parse pixels) hair is measured in, after hairspec's
/// bands: below the strand scale hair varies strand by strand; from it to
/// the lock scale (the middle of the 8-32 px band), lock by lock; above,
/// the light on the head.
const STRAND_SCALE: f64 = 3.0;
const LOCK_SCALE: f64 = 16.0;

/// How many locks' shades are measured (the card texture's lock columns).
pub const HAIR_LOCKS: usize = 8;

/// The hair as the photos show it at its two fine scales: strand colors
/// (dark to light; the hair's color ([`CENTER_PCT`]) times each strand's own
/// variation, a pixel against the hair within [`STRAND_SCALE`]) and lock
/// shades (the hair within [`STRAND_SCALE`] against the hair within
/// [`LOCK_SCALE`]). Taken from the hair pixels' overall spread instead, the
/// palette was the light on the hair, highlight to shadow: each strand drew
/// one, and the cards rendered as starkly colored noodles (the finest band
/// 1.7-3x the photo's); strand variation alone left the locks flat (their
/// bands half the photo's).
fn hair_strands(photos: &[Photo]) -> (Vec<[u8; 3]>, Vec<f32>) {
    let (mut all, mut strand, mut lock) = (Vec::new(), Vec::new(), Vec::new());
    for ph in photos {
        let (w, h) = (ph.img.w, ph.img.h);
        // Summed-area table of the hair pixels' colors and count.
        let mut sum = vec![[0.0f64; 4]; (w + 1) * (h + 1)];
        for y in 0..h {
            for x in 0..w {
                let v = if ph.classes[y * w + x] == class::HAIR {
                    let c = pixel(ph, x, y);
                    [c[0] as f64, c[1] as f64, c[2] as f64, 1.0]
                } else {
                    [0.0; 4]
                };
                let (a, b, c) = (
                    sum[y * (w + 1) + x + 1],
                    sum[(y + 1) * (w + 1) + x],
                    sum[y * (w + 1) + x],
                );
                sum[(y + 1) * (w + 1) + x + 1] = std::array::from_fn(|k| v[k] + a[k] + b[k] - c[k]);
            }
        }
        // The hair's mean color within `r` of (x, y).
        let mean = |x: usize, y: usize, r: usize| -> Option<[f64; 3]> {
            let (x0, y0, x1, y1) = (
                x.saturating_sub(r),
                y.saturating_sub(r),
                (x + r + 1).min(w),
                (y + r + 1).min(h),
            );
            let at = |x: usize, y: usize| sum[y * (w + 1) + x];
            let (a, b, c, d) = (at(x1, y1), at(x0, y1), at(x1, y0), at(x0, y0));
            let s: [f64; 4] = std::array::from_fn(|k| a[k] - b[k] - c[k] + d[k]);
            (s[3] > 0.0 && (0..3).all(|k| s[k] > 0.0)).then(|| [0, 1, 2].map(|k| s[k] / s[3]))
        };
        let scale = |s: f64| (s * ph.parse_px).round().max(1.0) as usize;
        let (rs, rl) = (scale(STRAND_SCALE), scale(LOCK_SCALE));
        let is_hair = |x: usize, y: usize| ph.classes[y * w + x] == class::HAIR;
        let l = |c: &[f64; 3]| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        for y in HAIR_CORE..h.saturating_sub(HAIR_CORE) {
            for x in HAIR_CORE..w.saturating_sub(HAIR_CORE) {
                let core = (y - HAIR_CORE..=y + HAIR_CORE)
                    .all(|yy| (x - HAIR_CORE..=x + HAIR_CORE).all(|xx| is_hair(xx, yy)));
                if !core {
                    continue;
                }
                let (Some(ms), Some(ml)) = (mean(x, y, rs), mean(x, y, rl)) else {
                    continue;
                };
                let c = pixel(ph, x, y);
                all.push(c);
                strand.push(std::array::from_fn::<f32, 3, _>(|k| {
                    (c[k] as f64 / ms[k]) as f32
                }));
                lock.push((l(&ms) / l(&ml).max(1e-6)) as f32);
            }
        }
    }
    if all.len() <= 200 {
        return (Vec::new(), Vec::new());
    }
    let l = |p: &[f32; 3]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
    let n = all.len();
    let band = |px: &mut Vec<[f32; 3]>, pct: usize| -> Vec<[f32; 3]> {
        let c = n * pct / 100;
        px[c.saturating_sub(n / 40)..(c + n / 40).min(n)].to_vec()
    };
    all.sort_by(|a, b| l(a).total_cmp(&l(b)));
    let centers: Vec<[u8; 3]> = CENTER_PCT
        .iter()
        .filter_map(|&p| median_rgb(band(&mut all, p)))
        .collect();
    if centers.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let base: [f32; 3] = std::array::from_fn(|k| {
        centers.iter().map(|c| c[k] as f32).sum::<f32>() / centers.len() as f32
    });
    strand.sort_by(|a, b| l(a).total_cmp(&l(b)));
    let palette = PALETTE_PCT
        .iter()
        .filter_map(|&p| {
            // Median residual per channel (scaled to median_rgb's 0..255).
            let m = median_rgb(
                band(&mut strand, p)
                    .iter()
                    .map(|v| v.map(|x| x * 100.0))
                    .collect(),
            )?;
            Some(std::array::from_fn(|k| {
                (base[k] * m[k] as f32 / 100.0).round().clamp(0.0, 255.0) as u8
            }))
        })
        .collect();
    lock.sort_by(f32::total_cmp);
    let locks = (0..HAIR_LOCKS)
        .map(|i| lock[(n * (2 * i + 1) / (2 * HAIR_LOCKS)).min(n - 1)])
        .collect();
    (palette, locks)
}

/// Eyebrow color: the darker part of the brow-class pixels (the hairs; the
/// lighter part is skin between them).
fn brows(photos: &[Photo]) -> Option<[u8; 3]> {
    let mut px = Vec::new();
    for ph in photos {
        for (i, &k) in ph.classes.iter().enumerate() {
            if k == class::L_BROW || k == class::R_BROW {
                px.push(pixel(ph, i % ph.img.w, i / ph.img.w));
            }
        }
    }
    if px.len() <= 50 {
        return None;
    }
    let l = |p: &[f32; 3]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
    px.sort_by(|a, b| l(a).total_cmp(&l(b)));
    let n = px.len();
    median_rgb(px[n / 10..n / 2].to_vec())
}

/// How far above the eye's top edge the lash line is read, in parse
/// pixels (the parse's eye class ends at the lid margin, the lashes on it).
const LASH_BAND: f64 = 2.0;

/// Upper lash line color: just above each column's topmost eye pixel, the
/// darker part (lashes; the lighter part is lid skin between them).
fn lashes(photos: &[Photo]) -> Option<[u8; 3]> {
    let mut px = Vec::new();
    for ph in photos {
        let (w, h) = (ph.img.w, ph.img.h);
        let band = (LASH_BAND * ph.parse_px).round().max(1.0) as usize;
        let eye = |x: usize, y: usize| matches!(ph.classes[y * w + x], class::L_EYE | class::R_EYE);
        for x in 0..w {
            let Some(top) = (0..h).find(|&y| eye(x, y)) else {
                continue;
            };
            for y in top.saturating_sub(band)..top {
                px.push(pixel(ph, x, y));
            }
        }
    }
    if px.len() <= 50 {
        return None;
    }
    let l = |p: &[f32; 3]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
    px.sort_by(|a, b| l(a).total_cmp(&l(b)));
    let n = px.len();
    median_rgb(px[..n * 3 / 10].to_vec())
}

/// Mean structure-tensor coherence over the hair (gradients smoothed over a
/// window a few strands wide): straight hair flows one way, curls every way.
fn hair_coherence(photos: &[Photo]) -> Option<f64> {
    let (mut sum, mut n) = (0.0f64, 0usize);
    for ph in photos {
        let (w, h) = (ph.img.w, ph.img.h);
        let g = |x: usize, y: usize| {
            let p = pixel(ph, x, y);
            0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
        };
        // Window: ~10% of the face height, wider than a curl.
        let r = (0.1 * dist(ph.lm[8], ph.lm[27])).clamp(4.0, 40.0) as usize;
        let step = (r / 2).max(1);
        for y in (r + 1..h.saturating_sub(r + 1)).step_by(step) {
            for x in (r + 1..w.saturating_sub(r + 1)).step_by(step) {
                if ph.classes[y * w + x] != class::HAIR {
                    continue;
                }
                let (mut jxx, mut jyy, mut jxy) = (0.0f64, 0.0f64, 0.0f64);
                for yy in y - r..=y + r {
                    for xx in x - r..=x + r {
                        let gx = (g(xx + 1, yy) - g(xx - 1, yy)) as f64;
                        let gy = (g(xx, yy + 1) - g(xx, yy - 1)) as f64;
                        jxx += gx * gx;
                        jyy += gy * gy;
                        jxy += gx * gy;
                    }
                }
                let tr = jxx + jyy;
                if tr < 1e-3 {
                    continue;
                }
                sum += ((jxx - jyy).powi(2) + 4.0 * jxy * jxy).sqrt() / tr;
                n += 1;
            }
        }
    }
    (n > 50).then(|| sum / n as f64)
}

/// The front hair's sideways lean in the most frontal photo: strand
/// orientation (structure tensor, doubled angles weighted by coherence) over
/// the hair above the forehead, between the outer eye corners. The comb runs
/// down from the parting, so the lean is the strands' downward sideways
/// component, shrunk when the strands disagree; turned into Anny's x
/// through the camera.
/// Strand lean samples over the hair inside `xs` x `ys` (pixels) of a photo:
/// per window a few strands wide, its x, the doubled angle's sine of its
/// strands (down and right positive, image y down; vertical or level none)
/// and its coherence (how much one direction dominates).
fn lean_samples(
    ph: &Photo,
    xs: std::ops::Range<usize>,
    ys: std::ops::Range<usize>,
) -> Vec<(usize, f64, f64)> {
    let (w, h) = (ph.img.w, ph.img.h);
    let g = |x: usize, y: usize| {
        let p = pixel(ph, x, y);
        (0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]) as f64
    };
    let r = (0.05 * dist(ph.lm[8], ph.lm[27])).clamp(3.0, 20.0) as usize;
    let mut out = Vec::new();
    for y in (ys.start.max(r + 1)..ys.end.min(h.saturating_sub(r + 1))).step_by(r) {
        for x in (xs.start.max(r + 1)..xs.end.min(w.saturating_sub(r + 1))).step_by(r) {
            // Inside the hair only: a window over its outline (against the
            // background or the forehead) reads the edge as a strand.
            let inside = [(0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)]
                .iter()
                .all(|(a, b)| {
                    let (xx, yy) = (
                        (x as i64 + a * r as i64) as usize,
                        (y as i64 + b * r as i64) as usize,
                    );
                    ph.classes[yy * w + xx] == class::HAIR
                });
            if !inside {
                continue;
            }
            let (mut jxx, mut jyy, mut jxy) = (0.0f64, 0.0f64, 0.0f64);
            for yy in y - r..=y + r {
                for xx in x - r..=x + r {
                    let gx = g(xx + 1, yy) - g(xx - 1, yy);
                    let gy = g(xx, yy + 1) - g(xx, yy - 1);
                    jxx += gx * gx;
                    jyy += gy * gy;
                    jxy += gx * gy;
                }
            }
            let tr = jxx + jyy;
            if tr < 1e-3 {
                continue;
            }
            let coh = ((jxx - jyy).powi(2) + 4.0 * jxy * jxy).sqrt() / tr;
            // Strands run across the dominant gradient: their doubled angle
            // is the gradient's plus pi (its sine negated).
            out.push((x, -2.0 * jxy / tr, coh));
        }
    }
    out
}

fn hair_sweep(
    data: &AnnyData,
    meshes: &[Vec<V3>],
    cameras: &[Camera],
    photos: &[Photo],
) -> Option<f64> {
    let (cam, ph, _) = frontal(data, meshes, cameras, photos)?;
    let x0 = ph.lm[36][0].max(0.0) as usize;
    let x1 = (ph.lm[45][0] as usize).min(ph.img.w - 1);
    let brow = (17..27).map(|l| ph.lm[l][1]).fold(f64::INFINITY, f64::min);
    let samples = lean_samples(ph, x0..x1, 0..brow.max(0.0) as usize);
    let wsum: f64 = samples.iter().map(|s| s.2).sum();
    if wsum < 10.0 {
        return None;
    }
    // The doubled angle's sine: strands running down and right (image y
    // down) positive, down and left negative, vertical or level none (a
    // level strand has no way to lean, and reading one as a full lean
    // either way would follow noise).
    let lean = samples.iter().map(|s| s.1 * s.2).sum::<f64>() / wsum;
    // Image x along Anny's x: the camera's first row.
    Some((lean * cam.r[0][0].signum()).clamp(-1.0, 1.0))
}

/// Whether the hair falls past the jaw: a good share of the hair lies
/// below the lower lip (the parse crop ends near the chin, so the hair below
/// it is out of view).
fn long_hair(photos: &[Photo]) -> Option<bool> {
    let ph = photos.first()?;
    let below = ph.lm[57][1];
    let (mut n, mut low) = (0usize, 0usize);
    for (i, &k) in ph.classes.iter().enumerate() {
        if k == class::HAIR {
            n += 1;
            if (i / ph.img.w) as f64 > below {
                low += 1;
            }
        }
    }
    (n > 200).then_some(low as f64 > 0.12 * n as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drawn view's person is what is darker than its background, which
    /// is read off the border (slightly off-white here); the floor is the
    /// person's lowest row, and only background above it rules points out.
    #[test]
    fn plain_silhouette_reads_the_person_off_the_border() {
        let (w, h) = (20, 20);
        let mut img = Image::new(w, h);
        img.data.iter_mut().for_each(|v| *v = 253.0);
        for y in 5..15 {
            for x in 6..12 {
                img.data[(y * w + x) * 3..][..3].copy_from_slice(&[120.0, 90.0, 60.0]);
            }
        }
        // Pixel = (p.x, -p.z) + (10, 10): image y down, z up.
        let cam = Camera {
            s: 1.0,
            r: [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            t: [10.0, 10.0],
        };
        let s = Silhouette::from_plain(cam, &img);
        assert_eq!(s.floor, 14);
        assert_eq!(
            s.mask.iter().filter(|&&m| m == Silhouette::PERSON).count(),
            60
        );
        assert!(!s.rules_out([-2.0, 0.0, 0.0])); // on the person (8, 10)
        assert!(s.rules_out([-8.0, 0.0, 0.0])); // background beside it (2, 10)
        assert!(!s.rules_out([-8.0, 0.0, -6.0])); // below the floor (2, 16)
        assert!(!s.rules_out([40.0, 0.0, 0.0])); // off the image
    }

    #[test]
    fn chroma_match_restores_the_saturation() {
        // Skin-like colors over a range of brightness, then greyed.
        let skin: Vec<[f64; 3]> = (0..400)
            .map(|i| {
                let b = 0.2 + 0.6 * i as f64 / 400.0;
                [b, b * 0.72, b * 0.58]
            })
            .collect();
        let target = green_red(skin.iter().copied()).unwrap();
        let grey: Vec<[f64; 3]> = skin
            .iter()
            .map(|c| {
                let l = lum(c);
                c.map(|v| l + (v - l) * 0.85)
            })
            .collect();
        let s = match_chroma(&grey, target);
        assert!((s - 1.0 / 0.85).abs() < 0.01, "scale {s}");
        assert!((match_chroma(&skin, target) - 1.0).abs() < 0.01);
    }

    #[test]
    fn segment_dist_clamps_to_the_ends() {
        let (a, b) = ([0.0, 0.0], [10.0, 0.0]);
        assert!((segment_dist([5.0, 3.0], a, b) - 3.0).abs() < 1e-12);
        assert!((segment_dist([-4.0, 3.0], a, b) - 5.0).abs() < 1e-12);
        assert!((segment_dist([13.0, 4.0], a, b) - 5.0).abs() < 1e-12);
        assert!((segment_dist([1.0, 1.0], a, a) - 2f64.sqrt()).abs() < 1e-12);
    }
}
