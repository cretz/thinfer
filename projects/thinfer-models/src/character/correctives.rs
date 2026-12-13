//! SOMA pose correctives (NVIDIA SOMA-X `correctives_model.pt`): a two-layer
//! net from joint rotations to rest-space vertex offsets that keep volume at
//! bends (elbows, knees, hips, shoulders) where plain skinning collapses.
//! `z = relu(features(pose) . W1)`, `offsets = z . W2`: each W2 row is a
//! corrective shape and `z` its weight, so a clip's correctives export as
//! morph targets with animated weights (any glTF engine plays them).
//!
//! The net works on SOMA's own mesh. SOMA-X ships Anny's mesh as it uses it
//! (`base_body.obj`: Anny's rendered vertices in order, SOMA's frame) and
//! SOMA's vertices wrapped onto it (`SOMA_wrap.obj`), so each Anny skin
//! vertex maps to a point of SOMA's mesh. SOMA adds the
//! offsets in its bind pose (the checkpoint's parent-relative `bindpose`),
//! so for a body they go back to its rest through the inverse of that pose's
//! blended skinning rotation (which also undoes the Anny -> SOMA frame).
//!
//! Export: per joint, the clip frames' corrective offsets are compressed to a
//! few shapes (SVD in offset space), sparse like the correctives themselves.

use thinfer_core::format::pytorch::{PtTensor, PtValue, load_tree};

use crate::anny::AnnyData;
use crate::anny::geom::{M3, TriBvh, V3, mat_mul, mat_vec, transpose};
use crate::anny::mesh::parse_obj;
use crate::anny::model::{Body, Rigid, pose};

/// Correctives kept per joint: until this share of the joint's offset energy
/// over the clips...
const ENERGY: f64 = 0.995;
/// ...and none moving a vertex less than this (m).
const MIN_OFFSET: f64 = 5e-4;
/// Checkpoint offsets are in centimeters.
const CM: f64 = 0.01;

pub struct Correctives {
    /// Per joint (SOMA public order = Anny bones), its bind orientation.
    bindpose: Vec<M3>,
    /// `[6 J, K]`, masked.
    w1: Vec<f32>,
    /// Correctives per joint.
    per_joint: usize,
    /// Per corrective: Anny vertex offsets in SOMA's bind pose (SOMA frame,
    /// meters).
    shapes: Vec<Vec<(u32, V3)>>,
}

/// A morph target set for a body: sparse Anny-vertex offsets, and per clip
/// its weights per frame (`[frames][targets]`).
pub struct Baked {
    pub targets: Vec<Vec<(u32, V3)>>,
    pub weights: Vec<Vec<Vec<f32>>>,
}

fn tensor<'a>(root: &'a PtValue, key: &str) -> Result<&'a PtValue, String> {
    root.get(key)
        .ok_or_else(|| format!("correctives checkpoint has no {key}"))
}

/// A dense `[rows, cols]` f32 matrix from a COO or dense tensor.
fn matrix(v: &PtValue, what: &str) -> Result<(usize, usize, Vec<f32>), String> {
    match v {
        PtValue::SparseCoo {
            indices,
            values,
            size,
        } if size.len() == 2 => {
            let (r, c) = (size[0], size[1]);
            let idx = indices.to_i64();
            let val = values.to_f64();
            let nnz = val.len();
            let mut out = vec![0.0f32; r * c];
            for i in 0..nnz {
                let (a, b) = (idx[i] as usize, idx[nnz + i] as usize);
                if a >= r || b >= c {
                    return Err(format!("{what}: index out of range"));
                }
                out[a * c + b] += val[i] as f32;
            }
            Ok((r, c, out))
        }
        PtValue::Tensor(t) if t.shape.len() == 2 => Ok((
            t.shape[0],
            t.shape[1],
            t.to_f64().iter().map(|&x| x as f32).collect(),
        )),
        _ => Err(format!("{what}: expected a 2D tensor")),
    }
}

fn dense3x3(t: &PtTensor) -> Result<Vec<M3>, String> {
    if t.shape.len() != 3 || t.shape[1] != 3 || t.shape[2] != 3 {
        return Err("bindpose: expected [J, 3, 3]".into());
    }
    let v = t.to_f64();
    Ok(v.chunks_exact(9)
        .map(|m| [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]])
        .collect())
}

impl Correctives {
    /// From the checkpoint bytes, `SOMA_wrap.obj` and `base_body.obj`.
    pub fn load(
        data: &AnnyData,
        checkpoint: &[u8],
        wrap_obj: &str,
        base_obj: &str,
    ) -> Result<Self, String> {
        let root = load_tree(checkpoint).map_err(|e| format!("correctives: {e}"))?;
        let per_joint = tensor(&root, "C_max")?
            .int()
            .ok_or("correctives: C_max is not an int")? as usize;
        let bindpose = match tensor(&root, "bindpose")? {
            PtValue::Tensor(t) => dense3x3(t)?,
            _ => return Err("correctives: bindpose is not a tensor".into()),
        };
        let j = bindpose.len();
        if j != data.bone_count() {
            return Err(format!(
                "correctives are for {j} joints, the rig has {}",
                data.bone_count()
            ));
        }
        let (d, k, mut w1) = matrix(tensor(&root, "W1")?, "W1")?;
        let (k2, v3, mut w2) = matrix(tensor(&root, "W2")?, "W2")?;
        if d != 6 * j || k != j * per_joint || k2 != k || v3 % 3 != 0 {
            return Err("correctives: inconsistent W1/W2 shapes".into());
        }
        let nv = v3 / 3;
        // The training masks gate W1 (joint -> joint) and W2 (joint -> vertex).
        if let Some(m1) = root.get("M1_mask") {
            let (a, b, m) = matrix(m1, "M1_mask")?;
            if a != j || b != j {
                return Err("correctives: M1_mask shape".into());
            }
            for r in 0..d {
                for c in 0..k {
                    w1[r * k + c] *= m[(r / 6) * j + c / per_joint];
                }
            }
        }
        if let Some(m2) = root.get("M2_mask") {
            let (a, b, m) = matrix(m2, "M2_mask")?;
            if a != j || b != nv {
                return Err("correctives: M2_mask shape".into());
            }
            for r in 0..k {
                for c in 0..v3 {
                    w2[r * v3 + c] *= m[(r / per_joint) * nv + c / 3];
                }
            }
        }
        // Each Anny skin vertex sits at a point of the wrap mesh.
        let wrap = parse_obj(wrap_obj).map_err(|e| format!("SOMA_wrap.obj: {e}"))?;
        if wrap.verts.len() != nv {
            return Err(format!(
                "SOMA_wrap.obj has {} vertices, the correctives {nv}",
                wrap.verts.len()
            ));
        }
        let faces: Vec<Vec<u32>> = wrap
            .order
            .iter()
            .flat_map(|g| wrap.groups[g].faces.clone())
            .collect();
        let (wtris, _) = crate::anny::mesh::triangulate(&wrap.verts, &faces, None);
        let bvh = TriBvh::new(&wrap.verts, &wtris);
        // base_body.obj lists the vertices the rendered triangles use, in order.
        let base = parse_obj(base_obj).map_err(|e| format!("base_body.obj: {e}"))?;
        let mut used: Vec<u32> = data.tris.iter().flatten().copied().collect();
        used.sort_unstable();
        used.dedup();
        if used.len() != base.verts.len() {
            return Err(format!(
                "base_body.obj has {} vertices, the body uses {}",
                base.verts.len(),
                used.len()
            ));
        }
        let skin = super::skin_vertices(data);
        let binds: Vec<(u32, [u32; 3], [f64; 3])> = skin
            .iter()
            .filter_map(|&v| {
                let i = used.binary_search(&v).ok()?;
                let hit = bvh.nearest(base.verts[i]);
                Some((v, wtris[hit.tri as usize], hit.bary))
            })
            .collect();
        // The helper meshes garments are cut from (tights, skirt, ...) hug the
        // skin: they take the skin's offsets at their nearest skin point.
        let bound: std::collections::HashMap<u32, usize> =
            binds.iter().enumerate().map(|(i, b)| (b.0, i)).collect();
        let skin_tris: Vec<[u32; 3]> = data
            .tris
            .iter()
            .zip(&data.tri_group)
            .filter(|(t, g)| **g == 0 && t.iter().all(|v| bound.contains_key(v)))
            .map(|(t, _)| *t)
            .collect();
        let near = TriBvh::new(&data.template, &skin_tris);
        let helpers: Vec<(u32, [u32; 3], [f64; 3])> = (0..data.vertex_count() as u32)
            .filter(|v| used.binary_search(v).is_err())
            .map(|v| {
                let hit = near.nearest(data.template[v as usize]);
                (v, skin_tris[hit.tri as usize], hit.bary)
            })
            .collect();
        let shapes = (0..k)
            .map(|r| {
                let row = &w2[r * v3..(r + 1) * v3];
                if row.iter().all(|&x| x == 0.0) {
                    return Vec::new();
                }
                let on_skin: Vec<(u32, V3)> = binds
                    .iter()
                    .filter_map(|(v, t, b)| {
                        let mut o = [0.0; 3];
                        for (&s, &w) in t.iter().zip(b) {
                            for a in 0..3 {
                                o[a] += w * row[s as usize * 3 + a] as f64 * CM;
                            }
                        }
                        (o.iter().any(|x| x.abs() > 1e-7)).then_some((*v, o))
                    })
                    .collect();
                let at: std::collections::HashMap<u32, V3> = on_skin.iter().copied().collect();
                let mut all = on_skin;
                all.extend(helpers.iter().filter_map(|(v, t, b)| {
                    let mut o = [0.0; 3];
                    for (sv, &w) in t.iter().zip(b) {
                        if let Some(x) = at.get(sv) {
                            for a in 0..3 {
                                o[a] += w * x[a];
                            }
                        }
                    }
                    (o.iter().any(|x| x.abs() > 1e-7)).then_some((*v, o))
                }));
                all
            })
            .collect();
        Ok(Self {
            bindpose,
            w1,
            per_joint,
            shapes,
        })
    }

    /// Corrective weights of one pose: `local` are the rig's local rotations
    /// (T-pose relative, Root first, as Kimodo makes them), `reference` the
    /// T-pose world orientations, `parents` the bone parents.
    pub fn weights(&self, local: &[M3], reference: &[M3], parents: &[i32]) -> Vec<f32> {
        let j = self.bindpose.len();
        let k = self.w1.len() / (6 * j);
        let mut feat = Vec::with_capacity(6 * j);
        for b in 0..j {
            // SOMA's joint orient: parent's T-pose^T . local . own T-pose (the
            // root is its own parent), then relative to the bind orientation.
            let p = parents[b].max(0) as usize;
            let abs = mat_mul(
                &mat_mul(&transpose(&reference[p]), &local[b]),
                &reference[b],
            );
            let x = mat_mul(&transpose(&self.bindpose[b]), &abs);
            for row in x.iter().enumerate() {
                let (r, m) = row;
                feat.push(m[0] - if r == 0 { 1.0 } else { 0.0 });
                feat.push(m[1] - if r == 1 { 1.0 } else { 0.0 });
            }
        }
        let mut z = vec![0.0f32; k];
        for (i, &f) in feat.iter().enumerate() {
            if f == 0.0 {
                continue;
            }
            let row = &self.w1[i * k..(i + 1) * k];
            for (zc, &w) in z.iter_mut().zip(row) {
                *zc += f as f32 * w;
            }
        }
        for zc in &mut z {
            *zc = zc.max(0.0);
        }
        z
    }

    /// The corrective shapes as SOMA adds them (its bind pose, SOMA frame).
    pub fn bind_shapes(&self) -> &[Vec<(u32, V3)>] {
        &self.shapes
    }

    /// The corrective shapes in `body`'s rest space (Anny frame).
    pub fn rest_shapes(&self, data: &AnnyData, body: &Body) -> Vec<Vec<(u32, V3)>> {
        let u = &data.reference;
        let bind: Vec<Rigid> = (0..self.bindpose.len())
            .map(|b| {
                let p = data.bone_parents[b].max(0) as usize;
                Rigid {
                    r: mat_mul(&mat_mul(&u[p], &self.bindpose[b]), &transpose(&u[b])),
                    t: [0.0; 3],
                }
            })
            .collect();
        let (_, tr) = pose(data, body, &bind);
        let mut inv: std::collections::HashMap<u32, M3> = Default::default();
        let mut back = |v: u32| -> M3 {
            *inv.entry(v).or_insert_with(|| {
                let mut m = [[0.0; 3]; 3];
                for &(b, w) in &data.skin[v as usize] {
                    let r = &tr[b as usize].r;
                    for i in 0..3 {
                        for k in 0..3 {
                            m[i][k] += w as f64 * r[i][k];
                        }
                    }
                }
                inverse3(&m)
            })
        };
        self.shapes
            .iter()
            .map(|s| s.iter().map(|&(v, o)| (v, mat_vec(&back(v), o))).collect())
            .collect()
    }

    /// Morph targets (rest space of `body`) and per-frame weights reproducing
    /// the correctives of `clips` (per clip, per frame: the corrective
    /// weights).
    pub fn bake(&self, data: &AnnyData, body: &Body, clips: &[Vec<Vec<f32>>]) -> Baked {
        let shapes = self.rest_shapes(data, body);
        let c = self.per_joint;
        let joints = shapes.len() / c;
        let mut targets: Vec<Vec<(u32, V3)>> = Vec::new();
        // Per target: its per-corrective coefficients for the weights.
        let mut weight_of: Vec<(usize, Vec<f64>)> = Vec::new();
        for j in 0..joints {
            let rows: Vec<usize> = (j * c..(j + 1) * c)
                .filter(|&r| !shapes[r].is_empty())
                .collect();
            if rows.is_empty() {
                continue;
            }
            let n = rows.len();
            // Gram of the shapes (offset space).
            let mut g = vec![0.0f64; n * n];
            let index = |s: &Vec<(u32, V3)>| -> std::collections::HashMap<u32, V3> {
                s.iter().copied().collect()
            };
            let maps: Vec<_> = rows.iter().map(|&r| index(&shapes[r])).collect();
            for a in 0..n {
                for b in a..n {
                    let (small, big) = if maps[a].len() < maps[b].len() {
                        (&maps[a], &maps[b])
                    } else {
                        (&maps[b], &maps[a])
                    };
                    let d: f64 = small
                        .iter()
                        .filter_map(|(v, x)| {
                            big.get(v).map(|y| x[0] * y[0] + x[1] * y[1] + x[2] * y[2])
                        })
                        .sum();
                    g[a * n + b] = d;
                    g[b * n + a] = d;
                }
            }
            // Weights covariance over every frame of every clip.
            let mut cz = vec![0.0f64; n * n];
            let mut frames = 0usize;
            for clip in clips {
                for z in clip {
                    frames += 1;
                    for a in 0..n {
                        let za = z[rows[a]] as f64;
                        if za == 0.0 {
                            continue;
                        }
                        for b in 0..n {
                            cz[a * n + b] += za * z[rows[b]] as f64;
                        }
                    }
                }
            }
            if frames == 0 {
                continue;
            }
            // G = Q L Q^T; in the whitened basis the offset energy is
            // L^1/2 Q^T Cz Q L^1/2.
            let (lam, q) = sym_eigen(&g, n);
            let keep: Vec<usize> = (0..n)
                .filter(|&i| lam[i] > 1e-12 * lam[0].max(1e-30))
                .collect();
            let m = keep.len();
            let lq = |i: usize, kk: usize| q[i * n + keep[kk]] * lam[keep[kk]].sqrt();
            let mut e = vec![0.0f64; m * m];
            for a in 0..m {
                for b in 0..m {
                    let mut s = 0.0;
                    for i in 0..n {
                        let la = lq(i, a);
                        if la == 0.0 {
                            continue;
                        }
                        for jj in 0..n {
                            s += la * cz[i * n + jj] * lq(jj, b);
                        }
                    }
                    e[a * m + b] = s;
                }
            }
            let (sig, vecs) = sym_eigen(&e, m);
            let total: f64 = sig.iter().map(|s| s.max(0.0)).sum();
            let mut acc = 0.0;
            for comp in 0..m {
                if total <= 0.0 || acc >= ENERGY * total || sig[comp] <= 0.0 {
                    break;
                }
                acc += sig[comp];
                // Target = sum_i coef_i shape_i, coef = Q L^-1/2 V; weight =
                // z . (Q L^1/2 V).
                let coef: Vec<f64> = (0..n)
                    .map(|i| {
                        (0..m)
                            .map(|kk| {
                                q[i * n + keep[kk]] / lam[keep[kk]].sqrt() * vecs[kk * m + comp]
                            })
                            .sum()
                    })
                    .collect();
                let wvec: Vec<f64> = (0..n)
                    .map(|i| (0..m).map(|kk| lq(i, kk) * vecs[kk * m + comp]).sum())
                    .collect();
                let mut t: std::collections::HashMap<u32, V3> = Default::default();
                for (i, &r) in rows.iter().enumerate() {
                    for &(v, o) in &shapes[r] {
                        let e = t.entry(v).or_insert([0.0; 3]);
                        for a in 0..3 {
                            e[a] += coef[i] * o[a];
                        }
                    }
                }
                // Drop targets whose largest move over the clips is negligible.
                let peak = clips
                    .iter()
                    .flatten()
                    .map(|z| {
                        rows.iter()
                            .zip(&wvec)
                            .map(|(&r, w)| z[r] as f64 * w)
                            .sum::<f64>()
                            .abs()
                    })
                    .fold(0.0, f64::max);
                let reach = t
                    .values()
                    .map(|o| (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt())
                    .fold(0.0, f64::max);
                if peak * reach < MIN_OFFSET {
                    continue;
                }
                let mut t: Vec<(u32, V3)> = t
                    .into_iter()
                    .filter(|(_, o)| o.iter().any(|x| x.abs() > 1e-7))
                    .collect();
                t.sort_by_key(|x| x.0);
                targets.push(t);
                let mut full = vec![0.0f64; shapes.len()];
                for (&r, w) in rows.iter().zip(&wvec) {
                    full[r] = *w;
                }
                weight_of.push((j, full));
            }
        }
        let weights = clips
            .iter()
            .map(|clip| {
                clip.iter()
                    .map(|z| {
                        weight_of
                            .iter()
                            .map(|(j, w)| {
                                (j * c..(j + 1) * c)
                                    .map(|r| z[r] as f64 * w[r])
                                    .sum::<f64>() as f32
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        Baked { targets, weights }
    }
}

/// Inverse of a 3x3 (the identity when singular).
fn inverse3(m: &M3) -> M3 {
    let c =
        |r0: usize, c0: usize, r1: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let det = m[0][0] * c(1, 1, 2, 2) - m[0][1] * c(1, 0, 2, 2) + m[0][2] * c(1, 0, 2, 1);
    if det.abs() < 1e-12 {
        return crate::anny::geom::I3;
    }
    let adj = [
        [c(1, 1, 2, 2), -c(0, 1, 2, 2), c(0, 1, 1, 2)],
        [-c(1, 0, 2, 2), c(0, 0, 2, 2), -c(0, 0, 1, 2)],
        [c(1, 0, 2, 1), -c(0, 0, 2, 1), c(0, 0, 1, 1)],
    ];
    adj.map(|r| r.map(|x| x / det))
}

/// Eigen-decomposition of a symmetric `n x n` matrix (cyclic Jacobi):
/// eigenvalues descending, eigenvectors as columns (`v[i * n + k]`).
fn sym_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m[i * n + j] * m[i * n + j])
            .sum();
        let scale: f64 = (0..n)
            .map(|i| m[i * n + i] * m[i * n + i])
            .sum::<f64>()
            .max(1e-300);
        if off <= 1e-24 * scale {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (mkp, mkq) = (m[k * n + p], m[k * n + q]);
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let (mpk, mqk) = (m[p * n + k], m[q * n + k]);
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| m[b * n + b].total_cmp(&m[a * n + a]));
    let vals = order.iter().map(|&i| m[i * n + i]).collect();
    let mut vecs = vec![0.0; n * n];
    for (k, &i) in order.iter().enumerate() {
        for r in 0..n {
            vecs[r * n + k] = v[r * n + i];
        }
    }
    (vals, vecs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_reconstructs_symmetric_matrix() {
        let a = [4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 1.0];
        let (l, v) = sym_eigen(&a, 3);
        assert!(l[0] >= l[1] && l[1] >= l[2]);
        for i in 0..3 {
            for j in 0..3 {
                let r: f64 = (0..3).map(|k| v[i * 3 + k] * l[k] * v[j * 3 + k]).sum();
                assert!((r - a[i * 3 + j]).abs() < 1e-9);
            }
        }
    }
}
