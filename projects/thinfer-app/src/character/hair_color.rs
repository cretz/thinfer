//! The hair fibers' color, solved by rendering the hair. A strand's own
//! color is not the hair's: layered fibers shadow each other and pass light
//! on through the volume, by amounts that vary with the color itself (pale
//! hair passes more on), the density and the style. So the baked character's
//! hair is rendered (thinfer-render, the viewer's renderer) in the views the
//! photos see it from, read with the same statistic as the photos' hair
//! ([`project::hair_color`]), and the fibers' color scaled per channel until
//! the two agree.

use glam::Vec3;
use thinfer_models::character::face::project;
use thinfer_render::glb::{self, Role};
use thinfer_render::{Renderer, Shaders, views};

use super::Doc;

/// The views the hair is read in: the front and the three-quarter views,
/// as the photos (and the head views drawn from them) show it.
const VIEWS: [&str; 3] = ["face", "l45", "r45"];
const SIZE: (u32, u32) = (400, 500);
/// Accumulated frames per render: the statistic is a band median over
/// thousands of hair pixels, so the fibers' sampling noise averages out
/// long before a still view's full count.
const SAMPLES: u32 = 32;
/// Renders the solve takes at most after the first.
const STEPS: usize = 5;

/// The renderer's hair shading the gain was solved under: a change to it
/// (the scatter gain kept out of light crossing fibers) re-solves stored
/// gains.
const SHADING: u32 = 2;

/// What the gain depends on: the hair's colors and style, and any hair
/// worn as an asset. A character whose hair is unchanged keeps its gain.
pub fn key(doc: &Doc) -> u64 {
    let worn: Vec<&str> = doc
        .assets
        .iter()
        .filter(|a| a.category == "hair")
        .map(|a| a.id.as_str())
        .collect();
    let bytes = serde_json::to_vec(&(
        SHADING,
        doc.look.hair,
        &doc.look.hair_palette,
        &doc.look.hair_locks,
        &doc.hair,
        worn,
    ))
    .unwrap_or_default();
    // FNV-1a: stable across builds (the key is stored in the document).
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The gain that renders `glb`'s hair (baked with fiber gain `baked`) as
/// `target` (sRGB, how the hair should look), per linear channel. `None`:
/// the character has no hair the renders see.
pub async fn solve(
    glb: &[u8],
    target: [u8; 3],
    baked: [f32; 3],
    sink: &dyn crate::progress::ProgressSink,
) -> Result<Option<[f32; 3]>, String> {
    let model = glb::load(glb, glb::Pose::AtEase).map_err(|e| format!("hair render: {e:?}"))?;
    let is_hair = |r: &Role| matches!(r, Role::Strand | Role::Card);
    if !model.roles.iter().any(is_hair) {
        return Ok(None);
    }
    let shaders = Shaders::default();
    let mut r = Renderer::headless(&shaders).await?;
    let cams: Vec<_> = {
        let ch = r.upload(&model);
        let aspect = SIZE.0 as f32 / SIZE.1 as f32;
        VIEWS
            .iter()
            .map(|v| views::camera(v, &ch, aspect, 0.0))
            .collect()
    };
    // Where the renders show hair, as a parse calls a pixel hair: hair
    // covers most of it. A pixel's coverage is what black fibers take from
    // the render without hair (any fiber at all marked stray strands across
    // the face as hair, and the statistic read the skin under them, which no
    // fiber color moves: sB's solve drove the fibers black).
    let mut ch = r.upload(&model);
    let masks: Vec<Vec<bool>> = cams
        .iter()
        .map(|c| {
            ch.hair_hidden = true;
            let bare = r.capture(&ch, c, SIZE, SAMPLES);
            ch.hair_hidden = false;
            ch.hair_tint = Vec3::ZERO;
            let black = r.capture(&ch, c, SIZE, SAMPLES);
            ch.hair_tint = Vec3::ONE;
            let lum = |p: &image::Rgba<u8>| p[0] as f32 + p[1] as f32 + p[2] as f32;
            let hair: Vec<bool> = bare
                .pixels()
                .zip(black.pixels())
                .map(|(b, k)| lum(b) > 0.0 && 1.0 - lum(k) / lum(b) > 0.5)
                .collect();
            core(&hair, bare.width() as usize, bare.height() as usize)
        })
        .collect();
    let lin = |v: f32| (v / 255.0).powf(2.2);
    let want = target.map(|v| lin(v as f32));
    // The hair's color (linear) with its fibers scaled by `s`.
    let mut measure = |s: [f32; 3]| -> Option<[f32; 3]> {
        ch.hair_tint = Vec3::from(s);
        let mut px = Vec::new();
        for (c, mask) in cams.iter().zip(&masks) {
            let img = r.capture(&ch, c, SIZE, SAMPLES);
            for (p, &m) in img.pixels().zip(mask) {
                if m {
                    px.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                }
            }
        }
        project::hair_color(px).map(|c| c.map(|v| lin(v as f32)))
    };
    let Some(mut got) = measure([1.0; 3]) else {
        return Ok(None);
    };
    let off = |g: &[f32; 3]| -> f32 {
        (0..3)
            .map(|k| (g[k].max(1e-6) / want[k].max(1e-6)).ln().abs())
            .fold(0.0, f32::max)
    };
    let mut s = [1.0f32; 3];
    let mut best = (off(&got), s, got);
    // Per channel the hair reads as an offset (what shows between the
    // fibers: skin, the far side's shadow) plus the fibers' share, which
    // grows with their color. The first step takes the offset as nothing;
    // each after, the line through the last two renders. A channel whose
    // render no longer answers its gain (or cannot reach the target past
    // its offset) stops where it is.
    let mut prev: Option<([f32; 3], [f32; 3])> = None;
    let mut held = [false; 3];
    for step in 0..STEPS {
        sink.check_cancel()?;
        // Within one sRGB code value of the target: done.
        let srgb = |v: f32| v.max(0.0).powf(1.0 / 2.2) * 255.0;
        for k in 0..3 {
            held[k] |= (srgb(got[k]) - target[k] as f32).abs() <= 1.0;
        }
        if held.iter().all(|&h| h) {
            break;
        }
        let next: [f32; 3] = std::array::from_fn(|k| {
            if held[k] {
                return s[k];
            }
            let ratio = match prev {
                None => want[k] / got[k].max(1e-6),
                Some((ps, pg)) => {
                    let slope = (got[k] - pg[k]) / (s[k] - ps[k]);
                    let offset = got[k] - slope * s[k];
                    // The line reaches the target at a positive gain only if
                    // the render rises with the gain and the offset (what no
                    // gain changes) is below the target: otherwise stop.
                    let reachable = slope > 0.0 && offset < want[k];
                    if !reachable {
                        held[k] = true;
                        return s[k];
                    }
                    (want[k] - offset) / (slope * s[k])
                }
            };
            s[k] * ratio
        });
        if next == s {
            break;
        }
        let Some(now) = measure(next) else { break };
        tracing::info!(
            target: "thinfer::diag",
            step,
            gain = ?next,
            render = ?now.map(|v| (v * 1000.0).round() / 1000.0),
            want = ?want.map(|v| (v * 1000.0).round() / 1000.0),
            ?held,
            "hair color solve"
        );
        prev = Some((s, got));
        (s, got) = (next, now);
        if off(&got) < best.0 {
            best = (off(&got), s, got);
        }
    }
    let gain = std::array::from_fn(|k| baked[k] * best.1[k]);
    tracing::info!(target: "thinfer::diag", ?gain, log_off = best.0, "hair color solved");
    Ok(Some(gain))
}

/// The hair pixels (`w` x `h`) at least [`project::HAIR_CORE`] pixels
/// inside (the hair's soft edge mixes in what is behind it), as the photos'
/// hair is read.
fn core(lit: &[bool], w: usize, h: usize) -> Vec<bool> {
    let r = project::HAIR_CORE;
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            x >= r
                && y >= r
                && x + r < w
                && y + r < h
                && (y - r..=y + r).all(|yy| (x - r..=x + r).all(|xx| lit[yy * w + xx]))
        })
        .collect()
}
