//! Facial hair: short strand cards rooted in the bearded skin (the density
//! measured from the photos), lying down the face and standing a little off
//! it, cut from the same strand texture as the scalp's cards. The painted
//! beard stays underneath; the cards give it volume at the jaw's silhouette
//! and strands up close. Each card follows its root (its bones, and through
//! its anchor the face units), so the beard moves with the jaw. Each card is
//! colored (vertex color over a neutral strand texture) like the photos'
//! beard where it roots: grey at a greying chin, brown on the cheeks.

use super::atlas::{Sheet, SkinAtlas};
use super::hair::{empty_layer, rnd};
use super::surface::Texel;
use super::{Layer, vertex_normals};
use crate::anny::AnnyData;
use crate::anny::geom::{V3, add, cross, dot, norm, scale, sub};
use crate::anny::model::Body;

/// Beard length (m): the sparsest kept, and a full beard.
const LENGTH: (f64, f64) = (0.004, 0.014);
/// Skin area (m^2) per card at full density. Sparse skin grows hair less
/// densely only by the square root of its density: more, shorter and finer
/// hairs, not a few full ones (which read as specks).
const ROOT_AREA: f64 = 0.06e-4;
const MAX_CARDS: usize = 14000;
/// Skin under this density (0..1) grows no hair (faint stubble stays
/// painted; a few cards there read as specks).
const MIN_DENSITY: f64 = 0.25;
/// A root's density threshold ranges over these multiples of
/// [`MIN_DENSITY`] (a soft edge).
const EDGE_JITTER: (f64, f64) = (0.7, 1.3);
/// The direction beard hair lies (Anny: -Y is forward, -Z down), before
/// projecting onto the skin.
const GROWTH: V3 = [0.0, -0.3, -1.0];
/// How much a strand stands off the skin (against lying along it).
const STAND: f64 = 0.25;
const SEGMENTS: usize = 3;
/// The part of the strand texture (root 0 .. tip 1) a card spans.
const STRAND_SPAN: (f64, f64) = (0.25, 1.0);
/// Card width (m) at the root.
const WIDTH: f64 = 0.010;
/// Brightness spread between neighbouring strands (a fraction either way).
const STRAND_TONE: f64 = 0.1;

fn unit(v: V3) -> V3 {
    let l = norm(v);
    if l > 1e-12 {
        scale(v, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// The growth direction on the skin at normal `n` (unit, tangent).
fn growth(n: V3) -> V3 {
    let along = sub(GROWTH, scale(n, dot(GROWTH, n)));
    if norm(along) > 1e-6 {
        unit(along)
    } else {
        [0.0, -1.0, 0.0]
    }
}

/// Beard cards on `body` from `density` (per texel of `texels`, 0..1; only
/// head-sheet texels count), UVs into the 8-band strand card texture. None
/// when no skin is bearded.
pub fn build(
    data: &AnnyData,
    body: &Body,
    atlas: &SkinAtlas,
    texels: &[Texel],
    density: &[f64],
    colors: &[[f64; 3]],
    seed: u64,
) -> Option<Layer> {
    // Density per vertex: texels scattered by their barycentrics; the color,
    // weighted by the density (the bearded texels' color, not the skin's).
    let nv = data.vertex_count();
    let (mut acc, mut ws) = (vec![0.0; nv], vec![0.0; nv]);
    let (mut rgb, mut dw) = (vec![[0.0; 3]; nv], vec![0.0; nv]);
    for ((t, &d), col) in texels.iter().zip(density).zip(colors) {
        if t.sheet != Sheet::Head {
            continue;
        }
        for (c, &v) in data.tris[t.tri as usize].iter().enumerate() {
            let v = v as usize;
            acc[v] += t.w[c] * d;
            ws[v] += t.w[c];
            rgb[v] = add(rgb[v], scale(*col, t.w[c] * d));
            dw[v] += t.w[c] * d;
        }
    }
    let vcol: Vec<V3> = rgb
        .iter()
        .zip(&dw)
        .map(|(c, w)| {
            if *w > 0.0 {
                scale(*c, 1.0 / w)
            } else {
                [0.0; 3]
            }
        })
        .collect();
    let vd: Vec<f64> = acc
        .iter()
        .zip(&ws)
        .map(|(a, w)| if *w > 0.0 { a / w } else { 0.0 })
        .collect();
    let at = |t: usize, w: [f64; 3], f: &dyn Fn(usize) -> V3| -> V3 {
        data.tris[t]
            .iter()
            .zip(w)
            .fold([0.0; 3], |p, (&v, wk)| add(p, scale(f(v as usize), wk)))
    };
    let area = |t: usize| {
        let [a, b, c] = data.tris[t].map(|v| body.vertices[v as usize]);
        norm(cross(sub(b, a), sub(c, a))) / 2.0
    };
    let mean_d = |t: usize| data.tris[t].iter().map(|&v| vd[v as usize]).sum::<f64>() / 3.0;
    let max_d = |t: usize| {
        data.tris[t]
            .iter()
            .map(|&v| vd[v as usize])
            .fold(0.0, f64::max)
    };
    // Every triangle the beard reaches; each root then tests the density
    // where it sits, so the edge follows the beard's line, not the mesh's
    // triangles (a whole-triangle test drew it in steps).
    let tris: Vec<usize> = (0..data.tris.len())
        .filter(|&i| {
            data.tri_group[i] == 0 && atlas.tri_sheet[i] == Sheet::Head && max_d(i) > MIN_DENSITY
        })
        .collect();
    let total: f64 = tris.iter().map(|&t| area(t) * mean_d(t).sqrt()).sum();
    if tris.is_empty() || total <= 0.0 {
        return None;
    }
    // Length from how full the beard is where it grows.
    let grown: Vec<f64> = vd.iter().copied().filter(|&d| d > 0.3).collect();
    let fullness = if grown.is_empty() {
        0.0
    } else {
        ((grown.iter().sum::<f64>() / grown.len() as f64 - 0.3) / 0.6).clamp(0.0, 1.0)
    };
    let length = LENGTH.0 + (LENGTH.1 - LENGTH.0) * fullness;
    let mut cdf = Vec::with_capacity(tris.len());
    let mut run = 0.0;
    for &t in &tris {
        run += area(t) * mean_d(t).sqrt() / total;
        cdf.push(run);
    }
    let normals = vertex_normals(&body.vertices, &data.tris);
    let n_cards = ((total / ROOT_AREA) as usize).min(MAX_CARDS);
    let mut cards = empty_layer("beard".into());
    for i in 0..n_cards as u64 {
        let s = seed ^ i.wrapping_mul(0x51_7cc1_b727_220a);
        let ti = tris[cdf.partition_point(|&c| c < rnd(s, 1)).min(tris.len() - 1)];
        let (mut a, mut b) = (rnd(s, 2), rnd(s, 3));
        if a + b > 1.0 {
            (a, b) = (1.0 - a, 1.0 - b);
        }
        let w = [1.0 - a - b, a, b];
        let d = at(ti, w, &|v| [vd[v], 0.0, 0.0])[0];
        // Thinning out across the edge rather than stopping at a line.
        if d < MIN_DENSITY * (EDGE_JITTER.0 + (EDGE_JITTER.1 - EDGE_JITTER.0) * rnd(s, 9)) {
            continue;
        }
        let root = at(ti, w, &|v| body.vertices[v]);
        let tone = 1.0 + STRAND_TONE * (2.0 * rnd(s, 6) - 1.0);
        let color = at(ti, w, &|v| vcol[v]).map(|c| (c * tone).clamp(0.0, 1.0) as f32);
        let nrm = unit(at(ti, w, &|v| normals[v]));
        let g = growth(nrm);
        let side = unit(cross(g, nrm));
        // A little scatter about the growth, so hairs do not run in lockstep.
        let g = unit(add(g, scale(side, 0.6 * (rnd(s, 4) - 0.5))));
        let mut dir = unit(add(g, scale(nrm, STAND)));
        // Sparse skin grows shorter hair.
        let d = d.clamp(0.0, 1.0);
        let len = length * (0.6 + 0.4 * rnd(s, 5)) * (0.3 + 0.7 * d);
        let width = WIDTH * (0.4 + 0.6 * d);
        let step = len / SEGMENTS as f64;
        let mut strand = vec![root];
        let mut p = root;
        for _ in 0..SEGMENTS {
            // Curving down along the skin toward the tip.
            dir = unit(add(dir, scale(g, 0.5)));
            p = add(p, scale(dir, step));
            strand.push(p);
        }
        // Skin of the triangle's strongest vertex; anchored to the root.
        let main = (0..3).max_by(|&x, &y| w[x].total_cmp(&w[y])).unwrap_or(0);
        let bones = data.skin[data.tris[ti][main] as usize].clone();
        let anchor: Vec<(u32, f64)> = (0..3).map(|k| (data.tris[ti][k], w[k])).collect();
        let band = 1.0 + (i % 7) as f64;
        let base = cards.positions.len() as u32;
        let n = strand.len();
        for (k, &q) in strand.iter().enumerate() {
            let f = k as f64 / (n - 1) as f64;
            let half = width * (1.0 - 0.6 * f) / 2.0;
            for (sgn, u) in [(-1.0, 0.0), (1.0, 1.0)] {
                cards.positions.push(add(q, scale(side, sgn * half)));
                cards.normals.push(nrm);
                // Across the strand, as the card's u runs (the head hair's
                // convention): renderers grow fibers along the cards.
                cards.tangents.push(side);
                // Layer UVs are v-up (flipped on export); the strand
                // texture has its roots at the image's top row. A beard's
                // short card skips the strands' dense, darkened roots (dots
                // at its edges) but keeps their tapering tips (a card cut
                // mid-strand ends in a square block).
                let v = STRAND_SPAN.0 + (STRAND_SPAN.1 - STRAND_SPAN.0) * f;
                cards.uvs.push([(band + u) / 8.0, 1.0 - v]);
                cards.colors.push(color);
                cards.skin.push(bones.clone());
                cards.anchor.push(anchor.clone());
            }
        }
        // Wind each card to face out of the skin like its shading normal.
        let pos = |j: u32| cards.positions[j as usize];
        let geo = cross(sub(pos(base + 1), pos(base)), sub(pos(base + 3), pos(base)));
        let flip = dot(geo, nrm) < 0.0;
        for k in 0..n as u32 - 1 {
            let (a, b, c, d) = (
                base + 2 * k,
                base + 2 * k + 1,
                base + 2 * k + 2,
                base + 2 * k + 3,
            );
            if flip {
                cards.tris.push([a, d, b]);
                cards.tris.push([a, c, d]);
            } else {
                cards.tris.push([a, b, d]);
                cards.tris.push([a, d, c]);
            }
        }
    }
    Some(cards)
}
