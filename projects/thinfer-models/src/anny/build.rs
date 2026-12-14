//! Builds the Anny body model on the SOMA rig from the upstream wheel: Anny's
//! `Anny(rig="soma", topology="anny-full", local_changes="all",
//! facial_actions="all", phenotypes="all", phenotype_blendshapes="original")`.
//!
//! Path (anny `models/soma.py`, `retopology.py`, `model_transforms.py`):
//! 1. MakeHuman base mesh + all targets in Anny's world frame (Z up, meters).
//! 2. SOMA topology: each `SOMA_wrap` vertex projected onto `base_body` (the
//!    "anny" topology at default phenotypes); template and blendshapes
//!    interpolated barycentrically from the Anny vertices.
//! 3. SOMA rig: bone origins RBF-regressed from the SOMA vertices, SOMA skin
//!    weights, precomputed orientation covariances (`cached/soma.pth`).
//! 4. Back to the full MakeHuman topology (helpers included): every vertex
//!    projected onto the SOMA surface; blendshapes and skin weights
//!    interpolated from SOMA, the template kept native.
//!
//! Every blendshape row is streamed through 2-4 independently, so peak memory
//! is the final model.

use std::collections::BTreeSet;

use thinfer_core::format::pytorch::{PtTensor, PtValue, load_tree};
use thinfer_core::format::zip::{ZipArchive, gunzip};

use super::geom::{M3, TriBvh, V3, special_procrustes};
use super::mesh::{Obj, parse_obj, parse_target, triangulate};
use super::{AnnyData, AnnyError, Children, FACIAL_ACTIONS, PHENOTYPE_VARIATIONS};

const DATA: &str = "anny/data";

/// The MakeHuman vertices removed by Anny's nudity edit, and its cap quads.
const DISCARD: [std::ops::Range<u32>; 2] = [1778..1794, 8450..8466];
const CAPS: [[u32; 4]; 14] = [
    [8437, 8438, 8439, 8440],
    [8436, 8437, 8440, 8441],
    [8435, 8436, 8441, 8442],
    [8434, 8435, 8442, 8443],
    [8449, 8434, 8443, 8444],
    [8448, 8449, 8444, 8445],
    [8447, 8448, 8445, 8446],
    [1762, 1771, 1770, 1763],
    [1763, 1770, 1769, 1764],
    [1764, 1769, 1768, 1765],
    [1765, 1768, 1767, 1766],
    [1762, 1777, 1772, 1771],
    [1777, 1776, 1773, 1772],
    [1776, 1775, 1774, 1773],
];

/// Groups of the rendered body (Anny topology "anny"): skin, eyes, tongue.
pub const BODY_GROUPS: [&str; 4] = ["body", "helper-l-eye", "helper-r-eye", "helper-tongue"];

struct Wheel<'a> {
    zip: ZipArchive<'a>,
}

impl Wheel<'_> {
    fn bytes(&self, path: &str) -> Result<Vec<u8>, AnnyError> {
        let raw = self
            .zip
            .read(&format!("{DATA}/{path}"))
            .map_err(|e| AnnyError::Asset(format!("{path}: {e:?}")))?;
        if path.ends_with(".gz") {
            gunzip(&raw).map_err(|e| AnnyError::Asset(format!("{path}: {e:?}")))
        } else {
            Ok(raw)
        }
    }
    fn text(&self, path: &str) -> Result<String, AnnyError> {
        String::from_utf8(self.bytes(path)?)
            .map_err(|_| AnnyError::Asset(format!("{path}: not utf-8")))
    }
    fn exists(&self, path: &str) -> bool {
        self.zip.contains(&format!("{DATA}/{path}"))
    }
    fn obj(&self, path: &str) -> Result<Obj, AnnyError> {
        parse_obj(&self.text(path)?).map_err(|e| AnnyError::Asset(format!("{path}: {e}")))
    }
    fn tree(&self, path: &str) -> Result<PtValue, AnnyError> {
        load_tree(&self.bytes(path)?).map_err(|e| AnnyError::Asset(format!("{path}: {e:?}")))
    }
}

/// Rotation about X by `deg` degrees with the cosine evaluated like roma
/// (`cos(pi/2)` is 6e-17, not 0), times `s`.
fn rot_x(deg: f64, s: f64) -> M3 {
    let (sn, c) = deg.to_radians().sin_cos();
    [[s, 0.0, 0.0], [0.0, s * c, -s * sn], [0.0, s * sn, s * c]]
}

fn apply(m: &M3, v: V3) -> V3 {
    super::geom::mat_vec(m, v)
}

/// Where one blendshape's offsets come from.
enum Source {
    /// A MakeHuman target (gzipped text unless `.target`), optionally with
    /// Anny's newborn rescale.
    Target { path: String, newborn: bool },
}

struct Spec {
    label: String,
    source: Source,
}

/// Newborn shapes are loaded from the baby targets (then rescaled).
fn load_age(a: &str) -> &str {
    if a == "newborn" { "baby" } else { a }
}

/// Blendshape specs, their phenotype masks and the local-change labels.
type BlendshapeSpecs = (Vec<Spec>, Vec<[f64; 26]>, Vec<String>);

/// One local change as MPFB lists it: its region (`target.json`'s key:
/// neck, nose, measure, ...) and its two targets. `positive` is the label
/// the model knows it by ([`super::AnnyData::local_change_labels`]).
#[derive(Clone, Debug, PartialEq)]
pub struct LocalChange {
    pub region: String,
    pub negative: String,
    pub positive: String,
}

/// Every local change the model has, in its order, from the wheel.
pub fn local_changes(wheel: &[u8]) -> Result<Vec<LocalChange>, AnnyError> {
    let w = Wheel {
        zip: ZipArchive::new(wheel).map_err(|e| AnnyError::Asset(format!("wheel: {e:?}")))?,
    };
    let mut out = Vec::new();
    for_each_local_change(&w, |region, neg, pos| {
        out.push(LocalChange {
            region: region.to_string(),
            negative: neg.to_string(),
            positive: pos.to_string(),
        })
    })?;
    Ok(out)
}

/// `target.json`'s local changes (region, negative, positive) in order;
/// the genitals' are left out.
fn for_each_local_change(w: &Wheel, mut f: impl FnMut(&str, &str, &str)) -> Result<(), AnnyError> {
    for (key, meta) in ordered_object(&w.text("mpfb2/targets/target.json")?)? {
        if key == "genitals" {
            continue;
        }
        let cats = meta
            .get("categories")
            .and_then(|c| c.as_array())
            .ok_or_else(|| AnnyError::Asset(format!("target.json {key}: no categories")))?;
        for cat in cats {
            let Some(opp) = cat.get("opposites") else {
                continue;
            };
            for side in ["left", "right", "unsided"] {
                let get = |k: String| opp.get(&k).and_then(|v| v.as_str()).unwrap_or("");
                let (neg, pos) = (
                    get(format!("negative-{side}")),
                    get(format!("positive-{side}")),
                );
                if neg.is_empty() || pos.is_empty() {
                    continue;
                }
                f(&key, neg, pos);
            }
        }
    }
    Ok(())
}

fn blendshape_specs(w: &Wheel) -> Result<BlendshapeSpecs, AnnyError> {
    let pv = PHENOTYPE_VARIATIONS;
    let names: Vec<&str> = pv.iter().flat_map(|(_, v)| v.iter().copied()).collect();
    let vals = |k: &str| pv.iter().find(|(n, _)| *n == k).map(|(_, v)| *v).unwrap();
    let mut specs = Vec::new();
    let mut masks = Vec::new();
    let mut push =
        |specs: &mut Vec<Spec>, block: &str, comps: &[&str], path: String, newborn: bool| {
            let mut m = [0.0; 26];
            for c in comps {
                m[names.iter().position(|n| n == c).unwrap()] = 1.0;
            }
            masks.push(m);
            specs.push(Spec {
                label: format!("{block}:{}", comps.join("-")),
                source: Source::Target { path, newborn },
            });
        };
    let md = "mpfb2/targets/macrodetails";
    for g in vals("gender") {
        for a in vals("age") {
            for m in vals("muscle") {
                for wt in vals("weight") {
                    let p = format!("{md}/universal-{g}-{}-{m}-{wt}.target.gz", load_age(a));
                    push(&mut specs, "universal", &[g, a, m, wt], p, *a == "newborn");
                }
            }
        }
    }
    for r in vals("race") {
        for g in vals("gender") {
            for a in vals("age") {
                let p = format!("{md}/{r}-{g}-{}.target.gz", load_age(a));
                push(&mut specs, "race", &[r, g, a], p, *a == "newborn");
            }
        }
    }
    for g in vals("gender") {
        for a in vals("age") {
            for m in vals("muscle") {
                for wt in vals("weight") {
                    for h in vals("height") {
                        let p = format!("{md}/height/{g}-{}-{m}-{wt}-{h}.target.gz", load_age(a));
                        push(&mut specs, "height", &[g, a, m, wt, h], p, *a == "newborn");
                    }
                }
            }
        }
    }
    for g in vals("gender") {
        for a in vals("age")
            .iter()
            .filter(|a| !["newborn", "baby"].contains(a))
        {
            for m in vals("muscle") {
                for wt in vals("weight") {
                    for p in vals("proportions") {
                        let path = format!("{md}/proportions/{g}-{a}-{m}-{wt}-{p}.target.gz");
                        push(&mut specs, "proportions", &[g, a, m, wt, p], path, false);
                    }
                }
            }
        }
    }
    for a in vals("age") {
        for m in vals("muscle") {
            for wt in vals("weight") {
                for c in vals("cupsize") {
                    for f in vals("firmness") {
                        let path =
                            format!("mpfb2/targets/breast/female-{a}-{m}-{wt}-{c}-{f}.target.gz");
                        if w.exists(&path) {
                            push(
                                &mut specs,
                                "breast",
                                &["female", a, m, wt, c, f],
                                path,
                                false,
                            );
                        }
                    }
                }
            }
        }
    }
    for label in FACIAL_ACTIONS {
        specs.push(Spec {
            label: format!("facial_action:{label}"),
            source: Source::Target {
                path: format!("faceunits01/targets/faceunits/{label}.target"),
                newborn: false,
            },
        });
    }
    let mut local_labels = Vec::new();
    for_each_local_change(w, |key, neg, pos| {
        local_labels.push(pos.to_string());
        for name in [pos, neg] {
            specs.push(Spec {
                label: format!("local_change:{name}"),
                source: Source::Target {
                    path: format!("mpfb2/targets/{key}/{name}.target.gz"),
                    newborn: false,
                },
            });
        }
    })?;
    Ok((specs, masks, local_labels))
}

/// A JSON object's entries in document order (serde_json's map sorts keys).
fn ordered_object(text: &str) -> Result<Vec<(String, serde_json::Value)>, AnnyError> {
    use serde::de::{Deserializer, MapAccess, Visitor};
    struct V;
    impl<'de> Visitor<'de> for V {
        type Value = Vec<(String, serde_json::Value)>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a JSON object")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut out = Vec::new();
            while let Some(e) = map.next_entry()? {
                out.push(e);
            }
            Ok(out)
        }
    }
    serde_json::Deserializer::from_str(text)
        .deserialize_map(V)
        .map_err(|e| AnnyError::Asset(format!("target.json: {e}")))
}

fn f64s(t: Option<&PtValue>, what: &str) -> Result<(Vec<f64>, Vec<usize>), AnnyError> {
    let t: &PtTensor = t
        .and_then(PtValue::tensor)
        .ok_or_else(|| AnnyError::Asset(format!("missing tensor {what}")))?;
    Ok((t.to_f64(), t.shape.clone()))
}

fn strings(v: Option<&PtValue>, what: &str) -> Result<Vec<String>, AnnyError> {
    v.and_then(PtValue::list)
        .ok_or_else(|| AnnyError::Asset(format!("missing list {what}")))?
        .iter()
        .map(|s| {
            s.str()
                .map(str::to_string)
                .ok_or_else(|| AnnyError::Asset(format!("{what}: not a string")))
        })
        .collect()
}

/// The top-left 3x3 of the `i`-th row-major `n x n` matrix in `v`.
fn m3_at(v: &[f64], i: usize, n: usize) -> M3 {
    let o = i * n * n;
    [
        [v[o], v[o + 1], v[o + 2]],
        [v[o + n], v[o + n + 1], v[o + n + 2]],
        [v[o + 2 * n], v[o + 2 * n + 1], v[o + 2 * n + 2]],
    ]
}

/// Interpolation of a target topology from a source one: per target vertex,
/// three source vertices and their weights.
type Interp = Vec<[(u32, f64); 3]>;

fn project(
    points: &[V3],
    verts: &[V3],
    tris: &[[u32; 3]],
    max_dist: Option<f64>,
) -> Result<Interp, AnnyError> {
    let bvh = TriBvh::new(verts, tris);
    let hits: Vec<_> = parallel_map(points.len(), |i| bvh.nearest(points[i]));
    hits.iter()
        .map(|h| {
            if let Some(m) = max_dist
                && h.dist >= m
            {
                return Err(AnnyError::Asset(format!(
                    "vertex {:.4} m from the reference surface",
                    h.dist
                )));
            }
            let t = tris[h.tri as usize];
            Ok([(t[0], h.bary[0]), (t[1], h.bary[1]), (t[2], h.bary[2])])
        })
        .collect()
}

fn interp_rows(src: &[V3], ip: &Interp) -> Vec<V3> {
    ip.iter()
        .map(|r| {
            let mut v = [0.0; 3];
            for &(i, w) in r {
                let s = src[i as usize];
                v[0] += w * s[0];
                v[1] += w * s[1];
                v[2] += w * s[2];
            }
            v
        })
        .collect()
}

/// `rows x cols` CSR matrix times dense `cols x 3`.
struct Csr {
    crow: Vec<usize>,
    col: Vec<usize>,
    val: Vec<f64>,
}

impl Csr {
    fn mul(&self, x: &[V3]) -> Vec<V3> {
        (0..self.crow.len() - 1)
            .map(|r| {
                let mut v = [0.0; 3];
                for k in self.crow[r]..self.crow[r + 1] {
                    let s = x[self.col[k]];
                    for d in 0..3 {
                        v[d] += self.val[k] * s[d];
                    }
                }
                v
            })
            .collect()
    }
}

/// Bone origins regressed from SOMA vertices; the root reuses the hips.
fn regress_heads(rbf: &Csr, soma: &[V3]) -> Vec<V3> {
    let mut h = rbf.mul(soma);
    h[0] = h[1];
    h
}

/// Map `f` over `0..n` on all cores, results in index order.
pub(crate) fn parallel_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(4, |p| p.get())
        .min(16);
    let chunk = n.div_ceil(threads).max(1);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    std::thread::scope(|s| {
        for (ci, part) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, slot) in part.iter_mut().enumerate() {
                    *slot = Some(f(ci * chunk + j));
                }
            });
        }
    });
    out.into_iter()
        .map(|x| x.expect("every index mapped"))
        .collect()
}

pub fn build(wheel: &[u8]) -> Result<AnnyData, AnnyError> {
    let w = Wheel {
        zip: ZipArchive::new(wheel).map_err(|e| AnnyError::Asset(format!("wheel: {e:?}")))?,
    };
    // 1. MakeHuman base mesh in Anny's frame: 0.1 * Rx(90 deg).
    let world = rot_x(90.0, 0.1);
    let base = w.obj("mpfb2/3dobjs/base.obj")?;
    let template: Vec<V3> = base.verts.iter().map(|&v| apply(&world, v)).collect();
    let nv = template.len();

    // Anny topology "anny": body + eyes + tongue, nudity edit, unattached
    // vertices removed. Its vertex order is `base_body.obj`'s.
    let mut faces: Vec<Vec<u32>> = Vec::new();
    for g in BODY_GROUPS {
        faces.extend(
            base.group(g)
                .ok_or_else(|| AnnyError::Asset(format!("base.obj: no {g}")))?
                .faces
                .iter()
                .cloned(),
        );
    }
    let discarded = |v: &u32| DISCARD.iter().any(|r| r.contains(v));
    faces.retain(|f| !f.iter().any(discarded));
    faces.extend(CAPS.iter().map(|c| c.to_vec()));
    let kept: Vec<u32> = faces
        .iter()
        .flatten()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    // 2. SOMA topology from the default-phenotype Anny body.
    let rot = rot_x(90.0, 1.0);
    let ref_obj = w.obj("soma/base_body.obj")?;
    if ref_obj.verts.len() != kept.len() {
        return Err(AnnyError::Asset(format!(
            "base_body has {} vertices, the anny topology {}",
            ref_obj.verts.len(),
            kept.len()
        )));
    }
    let ref_verts: Vec<V3> = ref_obj.verts.iter().map(|&v| apply(&rot, v)).collect();
    let ref_faces: Vec<Vec<u32>> = ref_obj
        .order
        .iter()
        .flat_map(|g| ref_obj.groups[g].faces.clone())
        .collect();
    let (ref_tris, _) = triangulate(&ref_verts, &ref_faces, None);
    let wrap = w.obj("soma/SOMA_wrap.obj")?;
    let wrap_verts: Vec<V3> = wrap.verts.iter().map(|&v| apply(&rot, v)).collect();
    // Anny-topology indices -> MakeHuman indices.
    let to_soma: Interp = project(&wrap_verts, &ref_verts, &ref_tris, Some(1.5e-2))?
        .into_iter()
        .map(|r| r.map(|(i, wt)| (kept[i as usize], wt)))
        .collect();
    let soma_template = interp_rows(&template, &to_soma);
    let soma_faces: Vec<[u32; 3]> = {
        let t = w.tree("soma/soma_faces.pt")?;
        let f = t
            .tensor()
            .ok_or_else(|| AnnyError::Asset("soma_faces".into()))?
            .to_i64();
        f.chunks(3)
            .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
            .collect()
    };

    // 3. SOMA rig.
    let rig = w.tree("soma/soma_rig.pt")?;
    let rbf = match rig.get("sparse_rbf_matrix") {
        Some(PtValue::SparseCsr {
            crow, col, values, ..
        }) => Csr {
            crow: crow.to_i64().into_iter().map(|x| x as usize).collect(),
            col: col.to_i64().into_iter().map(|x| x as usize).collect(),
            val: values.to_f64(),
        },
        _ => return Err(AnnyError::Asset("soma_rig: sparse_rbf_matrix".into())),
    };
    let bone_labels = strings(rig.get("bone_labels"), "bone_labels")?;
    let bone_parents: Vec<i32> = rig
        .get("bone_parents")
        .and_then(PtValue::list)
        .ok_or_else(|| AnnyError::Asset("bone_parents".into()))?
        .iter()
        .map(|p| p.int().unwrap_or(-1) as i32)
        .collect();
    let nb = bone_labels.len();
    let (skin, skin_shape) = f64s(rig.get("skinning_weights"), "skinning_weights")?;
    let (bind, _) = f64s(rig.get("bind_world_transforms"), "bind_world_transforms")?;
    let (tpose, _) = f64s(rig.get("t_pose_world"), "t_pose_world")?;
    let reference: Vec<M3> = (0..nb)
        .map(|b| special_procrustes(&m3_at(&tpose, b, 4)))
        .collect();
    let bind_rot: Vec<M3> = (0..nb)
        .map(|b| special_procrustes(&m3_at(&bind, b, 4)))
        .collect();
    let bind_t: Vec<V3> = (0..nb)
        .map(|b| [bind[b * 16 + 3], bind[b * 16 + 7], bind[b * 16 + 11]])
        .collect();
    let children: Vec<Children> = (0..nb)
        .map(|k| {
            (0..nb)
                .filter(|&c| bone_parents[c] == k as i32)
                .map(|c| {
                    let off = super::geom::sub(bind_t[c], bind_t[k]);
                    (
                        c,
                        super::geom::mat_vec(&super::geom::transpose(&bind_rot[k]), off),
                    )
                })
                .collect()
        })
        .collect();

    // SOMA skin, per vertex sorted by weight (stable), top-k with k the max
    // non-zero count.
    let ns = skin_shape[0];
    let mut soma_skin: Vec<Vec<(u32, f64)>> = (0..ns)
        .map(|v| {
            let mut row: Vec<(u32, f64)> = (0..nb).map(|b| (b as u32, skin[v * nb + b])).collect();
            row.sort_by(|a, b| b.1.total_cmp(&a.1));
            row
        })
        .collect();
    let k_lbs = soma_skin
        .iter()
        .map(|r| r.iter().filter(|x| x.1 > 0.0).count())
        .max()
        .unwrap_or(1);
    for r in &mut soma_skin {
        r.truncate(k_lbs);
    }

    // Orientation covariances, rows selected by blendshape label.
    let orient = w.tree("cached/soma.pth")?;
    if strings(orient.get("bone_labels"), "soma.pth bone_labels")? != bone_labels {
        return Err(AnnyError::Asset(
            "soma.pth bones differ from the SOMA rig".into(),
        ));
    }
    let orient_labels = strings(
        orient.get("blendshape_labels"),
        "soma.pth blendshape_labels",
    )?;
    let (orient_bs, _) = f64s(
        orient.get("bone_orientation_blendshapes"),
        "bone_orientation_blendshapes",
    )?;
    let (orient_t, _) = f64s(
        orient.get("bone_template_orientation_matrices"),
        "bone_template_orientation_matrices",
    )?;

    // 4. Full MakeHuman topology over the SOMA surface.
    let to_full = project(&template, &soma_template, &soma_faces, None)?;

    // Skin weights interpolated from SOMA (anny `interpolate_skinning_weights`).
    let full_skin = interpolate_skin(&to_full, &soma_skin, nb);

    // Blendshapes, streamed one row at a time.
    let (specs, masks, local_labels) = blendshape_specs(&w)?;
    let nc = specs.len();
    type Row = Result<(Vec<f32>, Vec<V3>), AnnyError>;
    let rows: Vec<Row> = parallel_map(nc, |c| {
        let Source::Target { path, newborn } = &specs[c].source;
        let text = w.text(path)?;
        let mut dense = vec![[0.0f64; 3]; nv];
        for (i, d) in parse_target(&text).map_err(|e| AnnyError::Asset(format!("{path}: {e}")))? {
            if i as usize >= nv {
                return Err(AnnyError::Asset(format!("{path}: vertex {i} out of range")));
            }
            dense[i as usize] = apply(&world, d);
        }
        if *newborn {
            let s = [0.922, 0.922, 0.75];
            for (d, t) in dense.iter_mut().zip(&template) {
                for k in 0..3 {
                    d[k] = s[k] * d[k] + ((s[k] - 1.0) / 3.0) * t[k];
                }
            }
        }
        let soma_row = interp_rows(&dense, &to_soma);
        let heads = regress_heads(&rbf, &soma_row);
        let full = interp_rows(&soma_row, &to_full);
        let flat: Vec<f32> = full.iter().flat_map(|v| v.map(|x| x as f32)).collect();
        Ok((flat, heads))
    });
    let mut blendshapes = Vec::with_capacity(nc * nv * 3);
    let mut head_bs = Vec::with_capacity(nc * nb);
    for r in rows {
        let (flat, heads) = r?;
        blendshapes.extend_from_slice(&flat);
        head_bs.extend_from_slice(&heads);
    }
    let labels: Vec<String> = specs.iter().map(|s| s.label.clone()).collect();
    let mut orient_rows = vec![[[0.0; 3]; 3]; nc * nb];
    for (c, label) in labels.iter().enumerate() {
        if let Some(src) = orient_labels.iter().position(|l| l == label) {
            for b in 0..nb {
                orient_rows[c * nb + b] = m3_at(&orient_bs, src * nb + b, 3);
            }
        } else if !label.starts_with("facial_action:") {
            return Err(AnnyError::Asset(format!(
                "soma.pth has no orientation rows for {label}"
            )));
        }
    }

    // Rendered faces (MakeHuman indices) with texture coordinates, in
    // Anny's order (groups, then the cap quads), each triangle tagged with
    // its group.
    let mut corner_uv = std::collections::HashMap::new();
    for g in BODY_GROUPS {
        let grp = base.group(g).unwrap();
        for (f, t) in grp.faces.iter().zip(&grp.uv_faces) {
            if f.iter().any(discarded) {
                for (v, u) in f.iter().zip(t) {
                    corner_uv.entry(*v).or_insert(*u);
                }
            }
        }
    }
    let mut tris = Vec::new();
    let mut uv_tris = Vec::new();
    let mut tri_group = Vec::new();
    for (gi, g) in BODY_GROUPS.iter().enumerate() {
        let grp = base.group(g).unwrap();
        let (f, u): (Vec<Vec<u32>>, Vec<Vec<u32>>) = grp
            .faces
            .iter()
            .zip(&grp.uv_faces)
            .filter(|(f, _)| !f.iter().any(discarded))
            .map(|(f, u)| (f.clone(), u.clone()))
            .unzip();
        let (t, ut) = triangulate(&template, &f, Some(&u));
        tri_group.extend(std::iter::repeat_n(gi as u8, t.len()));
        tris.extend(t);
        uv_tris.extend(ut);
    }
    // Cap quads borrow the texture indices of the discarded faces' corners.
    let caps: Vec<Vec<u32>> = CAPS.iter().map(|c| c.to_vec()).collect();
    let cap_uv: Vec<Vec<u32>> = CAPS
        .iter()
        .map(|c| {
            c.iter()
                .map(|v| corner_uv.get(v).copied().unwrap_or(0))
                .collect()
        })
        .collect();
    let (t, ut) = triangulate(&template, &caps, Some(&cap_uv));
    tri_group.extend(std::iter::repeat_n(0u8, t.len()));
    tris.extend(t);
    uv_tris.extend(ut);

    Ok(AnnyData {
        template,
        blendshapes,
        labels,
        phenotype_masks: masks,
        local_change_labels: local_labels,
        bone_labels,
        bone_parents,
        template_heads: regress_heads(&rbf, &soma_template),
        head_blendshapes: head_bs,
        orient_template: (0..nb).map(|b| m3_at(&orient_t, b, 3)).collect(),
        orient_blendshapes: orient_rows,
        reference,
        children,
        skin: full_skin,
        tris,
        uv_tris,
        tri_group,
        uvs: base.uvs.clone(),
        base,
    })
}

/// Anny `interpolate_skinning_weights`: per target, accumulate the source
/// bindings weighted by the interpolation coefficients, keep bones with a
/// non-negligible total in first-appearance order, renormalize.
fn interpolate_skin(ip: &Interp, src: &[Vec<(u32, f64)>], nb: usize) -> Vec<Vec<(u32, f32)>> {
    let slots = src.first().map_or(0, Vec::len);
    ip.iter()
        .map(|r| {
            let mut acc = vec![0.0f64; nb];
            let mut first = vec![usize::MAX; nb];
            for (i, &(sv, coef)) in r.iter().enumerate() {
                for (j, &(b, wt)) in src[sv as usize].iter().enumerate() {
                    acc[b as usize] += coef * wt;
                    first[b as usize] = first[b as usize].min(i * slots + j);
                }
            }
            let mut kept: Vec<usize> = (0..nb)
                .filter(|&b| acc[b].abs() > 1e-12 && first[b] != usize::MAX)
                .collect();
            kept.sort_by_key(|&b| first[b]);
            let sum: f64 = kept.iter().map(|&b| acc[b]).sum();
            kept.into_iter()
                .map(|b| (b as u32, (acc[b] / sum) as f32))
                .collect()
        })
        .collect()
}

/// Raw bytes of a packaged asset (`anny/data/<path>`, gunzipped if `.gz`):
/// textures, masks and calibration files beside the model.
pub fn asset(wheel: &[u8], path: &str) -> Result<Vec<u8>, AnnyError> {
    let w = Wheel {
        zip: ZipArchive::new(wheel).map_err(|e| AnnyError::Asset(format!("wheel: {e:?}")))?,
    };
    w.bytes(path)
}
