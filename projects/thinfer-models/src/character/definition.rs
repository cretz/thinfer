//! Anatomical definition. A statistical body is an average, and averaging
//! blurs what every real body shows at small scale: the collarbones and the
//! hollows over them, the tendons of the neck, the sternum, the ribs and the
//! lines of the abdomen. MakeHuman's sculpted extremes keep them: the same
//! body made lean and muscular, less the body itself, high-passed on the
//! mesh (the broad slimming taken out), is that relief alone, at the
//! anatomically right places for this body's proportions. A share of it is
//! the definition the average lost.

use crate::anny::AnnyData;
use crate::anny::geom::{V3, add, dot, scale, sub};
use crate::anny::model::{Shape, coefficients, rest};

/// The lean, muscular extreme the relief is read from.
const LEAN: [(&str, f64); 2] = [("muscle", 1.0), ("weight", 0.0)];
/// Smoothing passes (one-ring averages) taken as the broad shape: on the
/// torso's ~1.5 cm edges, a radius of about 5 cm (sqrt(passes) rings).
const BROAD_PASSES: usize = 10;
/// Below the head only (m under the crown): the face has its own fit.
const BELOW_CROWN: f64 = 0.24;
/// Over this much further down the relief fades in (m).
const FADE: f64 = 0.06;

/// Per skin vertex, the definition offset (relief share `amount`), for
/// vertices it moves.
pub fn offsets(data: &AnnyData, shape: &Shape, amount: f64) -> Result<Vec<(u32, V3)>, String> {
    if amount <= 0.0 {
        return Ok(Vec::new());
    }
    let eval = |s: &Shape| -> Result<Vec<V3>, String> {
        Ok(rest(data, &coefficients(data, s).map_err(|e| e.to_string())?).vertices)
    };
    let mut lean = shape.clone();
    for (k, v) in LEAN {
        lean.set(k, v).map_err(|e| e.to_string())?;
    }
    let (base, lean) = (eval(shape)?, eval(&lean)?);
    let nv = base.len();
    let mut on = vec![false; nv];
    let mut nbr: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (t, g) in data.tris.iter().zip(&data.tri_group) {
        if *g != 0 {
            continue;
        }
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3]);
            on[a] = true;
            nbr[a].push(b);
            nbr[b as usize].push(t[k]);
        }
    }
    for n in &mut nbr {
        n.sort_unstable();
        n.dedup();
    }
    let d: Vec<V3> = (0..nv).map(|v| sub(lean[v], base[v])).collect();
    let mut broad = d.clone();
    for _ in 0..BROAD_PASSES {
        broad = (0..nv)
            .map(|v| {
                if nbr[v].is_empty() {
                    return broad[v];
                }
                let s = nbr[v]
                    .iter()
                    .fold(broad[v], |a, &u| add(a, broad[u as usize]));
                scale(s, 1.0 / (nbr[v].len() + 1) as f64)
            })
            .collect();
    }
    let crown = base.iter().map(|p| p[2]).fold(f64::MIN, f64::max);
    let out: Vec<(u32, V3)> = (0..nv)
        .filter(|&v| on[v])
        .filter_map(|v| {
            let below = crown - BELOW_CROWN - base[v][2];
            let w = (below / FADE).clamp(0.0, 1.0);
            (w > 0.0).then(|| (v as u32, scale(sub(d[v], broad[v]), amount * w)))
        })
        .collect();
    let mut mm: Vec<f64> = out
        .iter()
        .map(|(_, o)| crate::anny::geom::norm(*o) * 1e3)
        .collect();
    mm.sort_by(f64::total_cmp);
    if let Some(&max) = mm.last() {
        tracing::info!(target: "thinfer::diag", vertices = mm.len(), median_mm = format!("{:.2}", mm[mm.len() / 2]), p95_mm = format!("{:.2}", mm[mm.len() * 95 / 100]), max_mm = format!("{max:.2}"), "anatomical definition");
    }
    Ok(out)
}

/// Per vertex, how much more fat (m) covers this body than the same body at
/// average weight: how far its surface stands out along the normal past
/// that body's (0 where it does not). Generic relief (a skin's normal map,
/// sculpted on an average body) lies that much deeper under it: a feature
/// buried deeper spreads its relief by about its depth.
pub fn fat_excess(data: &AnnyData, shape: &Shape) -> Result<Vec<f64>, String> {
    let eval = |s: &Shape| -> Result<Vec<V3>, String> {
        Ok(rest(data, &coefficients(data, s).map_err(|e| e.to_string())?).vertices)
    };
    let mut average = shape.clone();
    average
        .set("weight", AVERAGE_WEIGHT)
        .map_err(|e| e.to_string())?;
    let (base, average) = (eval(shape)?, eval(&average)?);
    let normals = super::vertex_normals(&base, &data.tris);
    Ok((0..base.len())
        .map(|v| dot(sub(base[v], average[v]), normals[v]).max(0.0))
        .collect())
}

/// The weight phenotype of an average body (MakeHuman's middle).
const AVERAGE_WEIGHT: f64 = 0.5;

/// Per vertex, the skinning weight of the bones whose label contains `part`
/// (any case; 0..1): how much of it that part moves.
pub fn bone_share(data: &AnnyData, part: &str) -> Vec<f64> {
    let part = part.to_lowercase();
    let on: Vec<bool> = data
        .bone_labels
        .iter()
        .map(|l| l.to_lowercase().contains(&part))
        .collect();
    data.skin
        .iter()
        .map(|w| {
            w.iter()
                .filter(|(b, _)| on[*b as usize])
                .map(|(_, x)| *x as f64)
                .sum()
        })
        .collect()
}
