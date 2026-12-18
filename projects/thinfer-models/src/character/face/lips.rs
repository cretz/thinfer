//! Closed lips sealed at their corners. The rest fit closes the lips where
//! the landmarks measure them (the middle, and toward each corner), but
//! right at a corner the inner lips of the model can still part by a
//! millimeter or two: the mouth's inside shows there as a dark wedge. Here
//! the gap itself is found, by rays from the front through each corner
//! (one that lands well behind the lips went into the mouth), and the lip
//! edges either side of it are drawn together, column by column, until no
//! ray gets in.

use super::lm68::LM68;
use crate::anny::AnnyData;
use crate::anny::geom::{TriBvh, V3, add};

/// Rays over each corner: from this far inside the inner corner to this far
/// past the outer one (m), and this far above and below (m), every `STEP`.
const BEFORE: f64 = 0.003;
const PAST: f64 = 0.001;
const ACROSS: f64 = 0.005;
const STEP: f64 = 0.00025;
/// A hit this far behind its column's front went into the mouth (m).
const INSIDE: f64 = 0.004;
/// Lip vertices moved: within this of a gap's column (m, sideways), its
/// edges, and in front of the mouth's inside.
const COLUMN: f64 = 0.0008;
const EDGE: f64 = 0.0015;
/// Closing passes (each re-traces the gaps).
const PASSES: usize = 4;

/// Per vertex, the offset that seals the corners of `verts`' closed mouth
/// (the resting face), for the vertices it moves.
pub fn seal_corners(data: &AnnyData, verts: &[V3]) -> Vec<(u32, V3)> {
    let skin: Vec<[u32; 3]> = data
        .tris
        .iter()
        .zip(&data.tri_group)
        .filter(|(_, g)| **g == 0)
        .map(|(t, _)| *t)
        .collect();
    let lm = |i: usize| -> V3 {
        let (t, b) = LM68[i];
        let mut p = [0.0; 3];
        for k in 0..3 {
            for (pc, vc) in p.iter_mut().zip(verts[t[k] as usize]) {
                *pc += b[k] * vc;
            }
        }
        p
    };
    let mut cur = verts.to_vec();
    let mut moved = vec![[0.0f64; 3]; verts.len()];
    let mut any = false;
    for _ in 0..PASSES {
        let bvh = TriBvh::new(&cur, &skin);
        let mut push = vec![[0.0f64; 3]; verts.len()];
        let mut gaps = 0usize;
        // Inner corner, outer corner.
        for (inner, outer) in [(60, 48), (64, 54)] {
            let (c, o) = (lm(inner), lm(outer));
            let side = (o[0] - c[0]).signum();
            // From a little inside the inner corner to just past the outer.
            let reach = (o[0] - c[0]).abs() + PAST;
            let steps = (reach / STEP) as i64;
            for i in -(BEFORE / STEP) as i64..=steps {
                let x = c[0] + side * STEP * i as f64;
                // Each ray's depth; the column's front (its lips) is the
                // reference: the face turning away to the side is not a gap.
                let n = (ACROSS / STEP) as i64;
                let hits: Vec<(f64, f64)> = (-n..=n)
                    .filter_map(|j| {
                        let z = c[2] + STEP * j as f64;
                        let orig = [x, c[1] - 0.05, z];
                        bvh.ray(orig, [0.0, 1.0, 0.0], 0.2)
                            .map(|t| (z, orig[1] + t))
                    })
                    .collect();
                // A gap is seen past the lips' edge: the depth jumps from one
                // ray to the next. The corner's own groove deepens smoothly
                // and is no gap (counted as one, it never closed, and each
                // pass squeezed the corner's skin into a fold).
                let edge = hits
                    .windows(2)
                    .any(|w| (w[1].0 - w[0].0) < 1.5 * STEP && (w[1].1 - w[0].1).abs() > INSIDE);
                if !edge {
                    continue;
                }
                let front = hits.iter().map(|h| h.1).fold(f64::MAX, f64::min);
                let (mut lo, mut hi) = (f64::MAX, f64::MIN);
                for &(z, y) in &hits {
                    if y > front + INSIDE {
                        lo = lo.min(z);
                        hi = hi.max(z);
                    }
                }
                if lo > hi {
                    continue;
                }
                gaps += 1;
                let (mid, half) = ((lo + hi) / 2.0, (hi - lo) / 2.0 + STEP);
                // The lips' edges either side, drawn to the middle.
                for (v, p) in cur.iter().enumerate() {
                    if (p[0] - x).abs() > COLUMN || p[1] > front + INSIDE {
                        continue;
                    }
                    let d = p[2] - mid;
                    let reach = d.abs() - half;
                    if reach > EDGE || d.abs() < 1e-6 {
                        continue;
                    }
                    let w = 1.0 - (reach.max(0.0) / EDGE);
                    let dz = -d.signum() * half.min(d.abs()) * w;
                    if dz.abs() > push[v][2].abs() {
                        push[v][2] = dz;
                    }
                }
            }
        }
        if gaps == 0 {
            break;
        }
        any = true;
        for (v, d) in push.iter().enumerate() {
            cur[v] = add(cur[v], *d);
            moved[v] = add(moved[v], *d);
        }
        tracing::info!(target: "thinfer::diag", gap_columns = gaps, "lip corner seal");
    }
    if !any {
        return Vec::new();
    }
    moved
        .into_iter()
        .enumerate()
        .filter(|(_, d)| *d != [0.0; 3])
        .map(|(v, d)| (v as u32, d))
        .collect()
}
