//! Cloth in motion: a draped garment's cloth simulated through every clip,
//! frame by frame, on the moving body (held where its waistband, shoulders
//! or knees hold it, colliding with the posed skin, in the clip's air),
//! then baked for any glTF player: what the simulation adds to the skinning
//! (the skirt rig's swing included) as a few morph targets, position and
//! normal deltas, whose weights the clip animates.

use std::ops::Range;

use thinfer_models::anny::AnnyData;
use thinfer_models::anny::geom::{
    V3, add, cross, dot, inverse, mat_vec, norm, scale, sub, transpose,
};
use thinfer_models::anny::model::{Rigid, pose};
use thinfer_models::character::{
    AddedJoint, ClipFrames, Layer, LayerMotion, Rest, cloth, top4, vertex_normals,
};

/// The most morph targets a garment gets: each is a full position and
/// normal delta of the garment's moving vertices in the file, so the count
/// bounds the GLB's growth (targets are added until the morphs land within
/// one mean cloth edge of the simulation, finer than the mesh draws).
const MOST_TARGETS: usize = 96;

/// Up in the posed space (SOMA's: Y up).
const UP: V3 = [0.0, 1.0, 0.0];

/// A garment draped as cloth: its layers and, per layer, which vertices
/// are cloth and which of them move freely (the rest are held where the
/// skinning puts them).
pub(super) struct Draped {
    pub layers: Range<usize>,
    pub cloth: Vec<Vec<bool>>,
    pub free: Vec<Vec<bool>>,
    /// Hung looser than it is long (its edges resist only stretching).
    pub slack: bool,
    pub clear: f64,
    pub areal: f64,
    pub bend: f64,
}

/// The posed space's skinning transforms of a clip frame: Anny's bones,
/// then the added joints.
fn transforms(
    data: &AnnyData,
    rest: &Rest,
    added: &[AddedJoint],
    clip: usize,
    frame: usize,
    deltas: &[Rigid],
) -> Vec<Rigid> {
    let (_, mut tr) = pose(data, &rest.body, deltas);
    for a in added {
        tr.push(match a.frames.get(clip).and_then(|f| f.get(frame)) {
            Some(w) => w.then(&a.rest.inverse()),
            None => Rigid::IDENTITY,
        });
    }
    tr
}

/// A vertex skinned as exported (four strongest influences): its posed
/// position and its blended linear map.
fn skin(tr: &[Rigid], s: &[(u32, f32)], x: V3) -> (V3, [[f64; 3]; 3]) {
    let (j, w) = top4(s, None);
    let mut p = [0.0; 3];
    let mut m = [[0.0; 3]; 3];
    for (&b, &w) in j.iter().zip(&w) {
        if w <= 0.0 {
            continue;
        }
        let t = &tr[b as usize];
        let w = w as f64;
        p = add(p, scale(t.apply(x), w));
        for (row, tr_row) in m.iter_mut().zip(&t.r) {
            for (c, &v) in row.iter_mut().zip(tr_row) {
                *c += w * v;
            }
        }
    }
    (p, m)
}

/// Simulate every draped garment's cloth through `clips` and give its
/// layers their motion. `air`: per clip, the air per frame (posed space).
#[allow(clippy::too_many_arguments)]
pub(super) fn animate(
    data: &AnnyData,
    rest: &Rest,
    clips: &[ClipFrames],
    added: &[AddedJoint],
    layers: &mut [Layer],
    draped: &[Draped],
    air: &[Vec<V3>],
    garments: &[Range<usize>],
    cancel: super::Cancel,
) -> Result<(), String> {
    let body = &rest.body.vertices;
    // Each layer's free cloth (draped garments'; other layers are held).
    let mut free_of: std::collections::HashMap<usize, &Vec<bool>> = Default::default();
    for d in draped {
        for (k, li) in d.layers.clone().enumerate() {
            free_of.insert(li, &d.free[k]);
        }
    }
    // Each clip's floor: the lowest any of the body reaches in it.
    let floors: Vec<f64> = clips
        .iter()
        .enumerate()
        .map(|(ci, ClipFrames { frames, .. })| {
            frames
                .iter()
                .enumerate()
                .flat_map(|(f, d)| {
                    let tr = transforms(data, rest, added, ci, f, d);
                    body.iter()
                        .zip(&rest.skin)
                        .map(|(&x, s)| dot(skin(&tr, s, x).0, UP))
                        .collect::<Vec<_>>()
                })
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    // Each draped garment's simulated sheet once done: its triangles and,
    // per clip, per frame, its points (garments worn over it keep out of it
    // where it moved, not where it was skinned).
    let mut simulated: Simulated = Default::default();
    for d in draped {
        let started = std::time::Instant::now();
        let others: Vec<Surface<'_>> = garments
            .iter()
            .filter(|r| r.start != d.layers.start)
            .map(|r| Surface::new(layers, &simulated, r))
            .collect();
        let layered = cloth::Layered {
            others: others.iter().map(|s| (&s.tris[..], &s.rest[..])).collect(),
            gap: super::LAYER_GAP,
        };
        // The garment's cloth vertices, over all its layers, as one sheet.
        let mut at: Vec<(usize, usize)> = Vec::new();
        let mut index: Vec<Vec<u32>> = Vec::new();
        for (k, li) in d.layers.clone().enumerate() {
            let mut ix = vec![u32::MAX; layers[li].positions.len()];
            for (v, &c) in d.cloth[k].iter().enumerate() {
                if c {
                    ix[v] = at.len() as u32;
                    at.push((li, v));
                }
            }
            index.push(ix);
        }
        let positions: Vec<V3> = at.iter().map(|&(l, v)| layers[l].positions[v]).collect();
        let free: Vec<bool> = at
            .iter()
            .map(|&(l, v)| d.free[l - d.layers.start][v])
            .collect();
        let free = held_under(layers, d, garments, &free_of, &at, free);
        if !free.iter().any(|&f| f) {
            continue;
        }
        let tris: Vec<[u32; 3]> = d
            .layers
            .clone()
            .enumerate()
            .flat_map(|(k, li)| {
                let ix = &index[k];
                layers[li]
                    .tris
                    .iter()
                    .map(|t| t.map(|v| ix[v as usize]))
                    .filter(|t| t.iter().all(|&v| v != u32::MAX))
                    .collect::<Vec<_>>()
            })
            .collect();
        let skins: Vec<&[(u32, f32)]> = at.iter().map(|&(l, v)| &layers[l].skin[v][..]).collect();
        // A normal turned a radian weighs as a point moved one mean edge.
        let edge = {
            let (sum, n) = tris.iter().fold((0.0, 0usize), |(s, n), t| {
                let e = (0..3)
                    .map(|k| {
                        norm(sub(
                            positions[t[k] as usize],
                            positions[t[(k + 1) % 3] as usize],
                        ))
                    })
                    .sum::<f64>();
                (s + e, n + 3)
            });
            sum / n.max(1) as f64
        };
        // The exported rest normals (the deltas are against them).
        let rest_normals: Vec<Vec<V3>> = d
            .layers
            .clone()
            .map(|li| {
                let l = &layers[li];
                if l.normals.len() == l.positions.len() {
                    l.normals.clone()
                } else {
                    vertex_normals(&l.positions, &l.tris)
                }
            })
            .collect();
        // What is not cloth (a rim's strip, trim) follows the cloth vertex
        // nearest it at rest.
        let mut follows: Vec<Vec<Option<usize>>> = Vec::new();
        for (k, li) in d.layers.clone().enumerate() {
            let l = &layers[li];
            follows.push(
                l.positions
                    .iter()
                    .enumerate()
                    .map(|(v, &x)| {
                        if index[k][v] != u32::MAX {
                            return Some(index[k][v] as usize);
                        }
                        (0..positions.len()).min_by(|&a, &b| {
                            norm(sub(positions[a], x)).total_cmp(&norm(sub(positions[b], x)))
                        })
                    })
                    .collect(),
            );
        }
        // Columns: the vertices that move beyond their skinning.
        let moving: Vec<(usize, usize, usize)> = follows
            .iter()
            .enumerate()
            .flat_map(|(k, f)| {
                f.iter()
                    .enumerate()
                    .filter_map(move |(v, c)| c.map(|c| (k, v, c)))
            })
            .filter(|&(_, _, c)| free[c])
            .collect();
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut frames_of: Vec<usize> = Vec::new();
        let mut sims: Vec<Vec<Vec<V3>>> = Vec::new();
        for (ci, ClipFrames { fps, frames, .. }) in clips.iter().enumerate() {
            cancel()?;
            let mut lin: Vec<Vec<[[f64; 3]; 3]>> = Vec::with_capacity(frames.len());
            let mut skinned: Vec<Vec<V3>> = Vec::with_capacity(frames.len());
            let mut posed = |f: usize| {
                let tr = transforms(data, rest, added, ci, f, &frames[f]);
                let b: Vec<V3> = body
                    .iter()
                    .zip(&rest.skin)
                    .map(|(&x, s)| skin(&tr, s, x).0)
                    .collect();
                let normals = vertex_normals(&b, &data.tris);
                let (c, m): (Vec<V3>, Vec<_>) = positions
                    .iter()
                    .zip(&skins)
                    .map(|(&x, s)| skin(&tr, s, x))
                    .unzip();
                skinned.push(c.clone());
                lin.push(m);
                cloth::Posed {
                    body: b,
                    normals,
                    cloth: c,
                    others: others.iter().map(|s| s.at(&tr, ci, f)).collect(),
                }
            };
            let sim = cloth::animate(
                &positions,
                &tris,
                &free,
                d.slack,
                d.areal,
                d.bend,
                d.clear,
                UP,
                floors[ci],
                *fps,
                &air[ci],
                &data.tris,
                &layered,
                frames.len(),
                &mut posed,
            );
            for (f, p) in sim.iter().enumerate() {
                // The simulated normals, one per place (seams split vertices).
                let mut by_place: std::collections::HashMap<[u64; 3], V3> = Default::default();
                for t in &tris {
                    let [a, b, c] = t.map(|v| p[v as usize]);
                    let n = cross(sub(b, a), sub(c, a));
                    for q in [a, b, c] {
                        let e = by_place.entry(q.map(f64::to_bits)).or_insert([0.0; 3]);
                        *e = add(*e, n);
                    }
                }
                let mut row = Vec::with_capacity(moving.len() * 6);
                for &(k, v, c) in &moving {
                    let m = lin[f][c];
                    let back = inverse(&m);
                    let dp = mat_vec(&back, sub(p[c], skinned[f][c]));
                    let ns = by_place
                        .get(&p[c].map(f64::to_bits))
                        .copied()
                        .unwrap_or([0.0; 3]);
                    // Normals skin by the inverse transpose: the rest normal
                    // that skins to the simulated one is M^T n.
                    let nr = mat_vec(&transpose(&m), ns);
                    let nr = scale(nr, 1.0 / norm(nr).max(1e-12));
                    let dn = if index[k][v] as usize == c {
                        sub(nr, rest_normals[k][v])
                    } else {
                        [0.0; 3]
                    };
                    row.extend(dp.map(|x| x as f32));
                    row.extend(dn.map(|x| (x * edge) as f32));
                }
                rows.push(row);
            }
            frames_of.push(sim.len());
            sims.push(sim);
        }
        simulated.insert(d.layers.start, (tris.clone(), positions.clone(), sims));
        let (targets, weights) = cloth::principal_targets(&rows, 6, edge, MOST_TARGETS);
        // How far the morphs land from the simulation (m).
        let worst = rows
            .iter()
            .zip(&weights)
            .map(|(row, w)| {
                (0..row.len() / 6)
                    .map(|i| {
                        let e: f64 = (0..3)
                            .map(|a| {
                                let fit: f32 =
                                    targets.iter().zip(w).map(|(t, &x)| t[i * 6 + a] * x).sum();
                                ((row[i * 6 + a] - fit) as f64).powi(2)
                            })
                            .sum();
                        e.sqrt()
                    })
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max);
        let most = rows
            .iter()
            .flat_map(|r| r.chunks(6).map(|c| norm([c[0], c[1], c[2]].map(f64::from))))
            .fold(0.0, f64::max);
        tracing::info!(
            target: thinfer_core::trace::DIAG,
            garment = layers[d.layers.start].name.as_str(),
            moving = moving.len(),
            frames = rows.len(),
            targets = targets.len(),
            most_offset_mm = format!("{:.0}", most * 1e3),
            worst_fit_mm = format!("{:.1}", worst * 1e3),
            edge_mm = format!("{:.1}", edge * 1e3),
            secs = format!("{:.1}", started.elapsed().as_secs_f64()),
            "cloth motion baked"
        );
        // Per layer: its targets' deltas, and the clips' weights.
        let mut per_clip: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut rest_w = weights.into_iter();
        for n in frames_of {
            per_clip.push(rest_w.by_ref().take(n).collect());
        }
        for (k, li) in d.layers.clone().enumerate() {
            let nv = layers[li].positions.len();
            let mut deltas: Vec<(Vec<V3>, Vec<V3>)> = targets
                .iter()
                .map(|_| (vec![[0.0; 3]; nv], vec![[0.0; 3]; nv]))
                .collect();
            for (col, &(kk, v, _)) in moving.iter().enumerate() {
                if kk != k {
                    continue;
                }
                for (t, (dp, dn)) in targets.iter().zip(&mut deltas) {
                    let c = &t[col * 6..col * 6 + 6];
                    dp[v] = [c[0], c[1], c[2]].map(f64::from);
                    dn[v] = [c[3], c[4], c[5]].map(|x| x as f64 / edge);
                }
            }
            layers[li].motion = Some(LayerMotion {
                targets: deltas,
                weights: per_clip.clone(),
            });
        }
    }
    Ok(())
}

/// `free` (per sheet vertex `at`) less what another garment holds down:
/// cloth whose outward normal runs into a held part of a garment over it
/// (a tee's hem tucked under a waistband) moves with that, not on its own
/// (it swung free inside the trousers and through them).
fn held_under(
    layers: &[Layer],
    d: &Draped,
    garments: &[Range<usize>],
    free_of: &std::collections::HashMap<usize, &Vec<bool>>,
    at: &[(usize, usize)],
    mut free: Vec<bool>,
) -> Vec<bool> {
    let outer: Vec<usize> = garments
        .iter()
        .filter(|r| r.start != d.layers.start)
        .flat_map(|r| r.clone())
        .collect();
    if outer.is_empty() {
        return free;
    }
    let mut points: Vec<V3> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let mut held: Vec<bool> = Vec::new();
    for &li in &outer {
        let l = &layers[li];
        let base = points.len() as u32;
        points.extend(&l.positions);
        held.extend((0..l.positions.len()).map(|v| !free_of.get(&li).is_some_and(|f| f[v])));
        tris.extend(l.tris.iter().map(|t| t.map(|v| v + base)));
    }
    let bvh = thinfer_models::anny::geom::TriBvh::new(&points, &tris);
    let normals: std::collections::HashMap<usize, Vec<V3>> = d
        .layers
        .clone()
        .map(|li| (li, vertex_normals(&layers[li].positions, &layers[li].tris)))
        .collect();
    let mut pinned = 0usize;
    for (f, &(li, v)) in free.iter_mut().zip(at) {
        if !*f {
            continue;
        }
        let n = normals[&li][v];
        let from = add(layers[li].positions[v], scale(n, 1e-5));
        let Some(t) = bvh.ray(from, n, f64::INFINITY) else {
            continue;
        };
        let hit = bvh.nearest(add(from, scale(n, t)));
        let tri = tris[hit.tri as usize];
        let k = (0..3)
            .max_by(|&a, &b| hit.bary[a].total_cmp(&hit.bary[b]))
            .unwrap_or(0);
        if held[tri[k] as usize] {
            *f = false;
            pinned += 1;
        }
    }
    tracing::info!(
        target: thinfer_core::trace::DIAG,
        garment = layers[d.layers.start].name.as_str(),
        pinned,
        "cloth held under another garment"
    );
    free
}

/// Each simulated garment's sheet, by its first layer: its triangles, its
/// rest points and, per clip, per frame, its points.
type Simulated = std::collections::HashMap<usize, (Vec<[u32; 3]>, Vec<V3>, Vec<Vec<Vec<V3>>>)>;

/// Another garment as a surface: simulated, its sheet as it moved; else
/// skinned.
struct Surface<'a> {
    tris: Vec<[u32; 3]>,
    rest: Vec<V3>,
    parts: Vec<Part<'a>>,
}

enum Part<'a> {
    Simulated(&'a [Vec<Vec<V3>>]),
    Skinned(&'a [V3], &'a [Vec<(u32, f32)>]),
}

impl<'a> Surface<'a> {
    fn new(layers: &'a [Layer], simulated: &'a Simulated, garment: &Range<usize>) -> Surface<'a> {
        if let Some((tris, rest, frames)) = simulated.get(&garment.start) {
            return Surface {
                tris: tris.clone(),
                rest: rest.clone(),
                parts: vec![Part::Simulated(frames)],
            };
        }
        let mut s = Surface {
            tris: Vec::new(),
            rest: Vec::new(),
            parts: Vec::new(),
        };
        for l in &layers[garment.clone()] {
            let base = s.rest.len() as u32;
            s.tris.extend(l.tris.iter().map(|t| t.map(|v| v + base)));
            s.rest.extend(&l.positions);
            s.parts.push(Part::Skinned(&l.positions, &l.skin));
        }
        s
    }

    /// Its points at frame `frame` of clip `clip`, skinned by `tr`.
    fn at(&self, tr: &[Rigid], clip: usize, frame: usize) -> Vec<V3> {
        let mut out = Vec::new();
        for p in &self.parts {
            match p {
                Part::Simulated(frames) => out.extend(&frames[clip][frame]),
                Part::Skinned(points, skins) => out.extend(
                    points
                        .iter()
                        .zip(skins.iter())
                        .map(|(&x, s)| skin(tr, s, x).0),
                ),
            }
        }
        out
    }
}
