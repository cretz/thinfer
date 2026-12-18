//! Anny (rig=soma, topology=anny-full) parity vs the reference package. CPU
//! only. Gated on `character-e2e`; needs the pinned wheel in the cache and
//! the reference dumps of `pyref_anny.py` in `THINFER_ANNY_PARITY` (skips
//! otherwise): the built model data (`data.*.npy`, `labels.json`) and forward
//! cases (`<case>/inputs.json`, `pose.npy`, outputs).

#![cfg(feature = "character-e2e")]

use std::path::{Path, PathBuf};

use thinfer_models::anny::geom::{M3, V3};
use thinfer_models::anny::model::{Rigid, Shape, coefficients, pose, rest, skin};
use thinfer_models::anny::{AnnyData, PHENOTYPES, build, manifest};
use thinfer_models::kimodo::motion::parse_npy;

fn parity_dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var("THINFER_ANNY_PARITY").ok()?);
    d.join("labels.json").exists().then_some(d)
}

fn npy(p: &Path) -> Vec<f64> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    if let Ok(v) = parse_npy(&b) {
        return v;
    }
    // int64 payloads
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    assert!(
        std::str::from_utf8(&b[10..10 + hl])
            .unwrap()
            .contains("'<i8'")
    );
    b[10 + hl..]
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64)
        .collect()
}

fn compare(label: &str, exp: &[f64], got: &[f64]) -> f64 {
    assert_eq!(exp.len(), got.len(), "{label}: length");
    let (mut se, mut ee, mut maxe) = (0f64, 0f64, 0f64);
    for (&e, &g) in exp.iter().zip(got) {
        se += (g - e) * (g - e);
        ee += e * e;
        maxe = maxe.max((g - e).abs());
    }
    let rel = (se / ee.max(1e-30)).sqrt();
    println!(
        "[{label}] n={} rel={:.6}% max_abs={maxe:.3e}",
        exp.len(),
        rel * 100.0
    );
    rel
}

fn flat3(v: &[V3]) -> Vec<f64> {
    v.iter().flatten().copied().collect()
}

fn flat_m(v: &[M3]) -> Vec<f64> {
    v.iter().flat_map(|m| m.iter().flatten().copied()).collect()
}

fn flat_rigid(v: &[Rigid]) -> Vec<f64> {
    v.iter()
        .flat_map(|x| {
            let mut m = [0.0; 16];
            for i in 0..3 {
                m[i * 4..i * 4 + 3].copy_from_slice(&x.r[i]);
                m[i * 4 + 3] = x.t[i];
            }
            m[15] = 1.0;
            m
        })
        .collect()
}

fn load() -> Option<(PathBuf, AnnyData)> {
    let dir = parity_dir()?;
    let wheel = thinfer_native::cache::resolve(&manifest::WHEEL)?;
    let bytes = std::fs::read(wheel).unwrap();
    let t = std::time::Instant::now();
    let data = build::build(&bytes).expect("build");
    println!("build {:.1}s", t.elapsed().as_secs_f64());
    Some((dir, data))
}

#[test]
fn anny_parity() {
    let Some((dir, data)) = load() else {
        eprintln!("skip: no THINFER_ANNY_PARITY dumps or no cached wheel");
        return;
    };
    let labels: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("labels.json")).unwrap()).unwrap();
    let want: Vec<String> = serde_json::from_value(labels["blendshape_labels"].clone()).unwrap();
    assert_eq!(data.labels, want, "blendshape labels");
    let want: Vec<String> = serde_json::from_value(labels["bone_labels"].clone()).unwrap();
    assert_eq!(data.bone_labels, want, "bone labels");
    let want: Vec<String> = serde_json::from_value(labels["local_change_labels"].clone()).unwrap();
    assert_eq!(data.local_change_labels, want, "local change labels");

    let d = |n: &str| npy(&dir.join(format!("data.{n}.npy")));
    let tol = 1e-5;
    assert!(compare("template", &d("template_vertices"), &flat3(&data.template)) < tol);
    let bs: Vec<f64> = data.blendshapes.iter().map(|&x| x as f64).collect();
    let ebs = d("blendshapes");
    // Nearest-surface ties (a helper vertex equidistant to two places) may
    // resolve differently from the reference's f32 search: allow a handful,
    // none on the visible skin, and compare everything else exactly.
    let nv = data.vertex_count();
    let mut worst = vec![0f64; nv];
    for (i, (e, g)) in ebs.iter().zip(&bs).enumerate() {
        let v = (i / 3) % nv;
        worst[v] = worst[v].max((e - g).abs());
    }
    let ties: Vec<usize> = (0..nv).filter(|&v| worst[v] > 1e-4).collect();
    let skin_verts: std::collections::HashSet<u32> = data
        .base
        .group("body")
        .unwrap()
        .faces
        .iter()
        .flatten()
        .copied()
        .collect();
    println!("[blendshapes] tie vertices: {ties:?}");
    assert!(
        ties.len() <= 8,
        "too many projection mismatches: {}",
        ties.len()
    );
    assert!(
        ties.iter().all(|v| !skin_verts.contains(&(*v as u32))),
        "mismatch on the skin"
    );
    let keep = |v: usize| !ties.contains(&v);
    let masked = |x: &[f64], per: usize| -> Vec<f64> {
        x.chunks(per)
            .enumerate()
            .filter(|(i, _)| keep(i % nv))
            .flat_map(|(_, c)| c.to_vec())
            .collect()
    };
    assert!(compare("blendshapes", &masked(&ebs, 3), &masked(&bs, 3)) < 1e-5);
    assert!(
        compare(
            "template_heads",
            &d("template_bone_heads"),
            &flat3(&data.template_heads)
        ) < tol
    );
    assert!(
        compare(
            "head_blendshapes",
            &d("bone_heads_blendshapes"),
            &flat3(&data.head_blendshapes)
        ) < 1e-4
    );
    assert!(
        compare(
            "orient_template",
            &d("bone_template_orientation_matrices"),
            &flat_m(&data.orient_template)
        ) < tol
    );
    assert!(
        compare(
            "orient_blendshapes",
            &d("bone_orientation_blendshapes"),
            &flat_m(&data.orient_blendshapes)
        ) < tol
    );
    assert!(
        compare(
            "reference",
            &d("reference_bone_orientations"),
            &flat_m(&data.reference)
        ) < tol
    );

    // Skin: dense per vertex, compared as a whole.
    let (wi, ww) = (d("vertex_bone_indices"), d("vertex_bone_weights"));
    let nb = data.bone_count();
    let k = wi.len() / data.vertex_count();
    let mut exp = vec![0.0; data.vertex_count() * nb];
    let mut got = vec![0.0; data.vertex_count() * nb];
    for v in 0..data.vertex_count() {
        for j in 0..k {
            exp[v * nb + wi[v * k + j] as usize] += ww[v * k + j];
        }
        for &(b, w) in &data.skin[v] {
            got[v * nb + b as usize] += w as f64;
        }
    }
    assert!(compare("skin", &masked(&exp, nb), &masked(&got, nb)) < 1e-5);

    // Rendered faces.
    let faces: Vec<f64> = data.tris.iter().flatten().map(|&x| x as f64).collect();
    let ef = d("faces");
    let same = ef.iter().zip(&faces).filter(|(a, b)| a == b).count();
    println!(
        "[faces] {} of {} equal (n {} vs {})",
        same,
        ef.len(),
        ef.len(),
        faces.len()
    );
    assert_eq!(ef.len(), faces.len());
    assert!(same as f64 / ef.len() as f64 > 0.999);

    for case in ["neutral", "shaped", "child"] {
        let cd = dir.join(case);
        let inputs: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(cd.join("inputs.json")).unwrap())
                .unwrap();
        let mut shape = Shape::default();
        for (k, v) in inputs["phenotype"].as_object().unwrap() {
            shape.set(k, v.as_f64().unwrap()).unwrap();
        }
        for (k, v) in inputs["local_changes"].as_object().unwrap() {
            shape.local_changes.push((k.clone(), v.as_f64().unwrap()));
        }
        for (k, v) in inputs["facial_actions"].as_object().unwrap() {
            shape.facial_actions.push((k.clone(), v.as_f64().unwrap()));
        }
        assert_eq!(PHENOTYPES.len(), shape.phenotypes.len());
        let c = coefficients(&data, &shape).unwrap();
        let body = rest(&data, &c);
        let deltas: Vec<Rigid> = if cd.join("pose.npy").exists() {
            let p = npy(&cd.join("pose.npy"));
            (0..nb)
                .map(|b| {
                    let m = &p[b * 16..b * 16 + 16];
                    Rigid {
                        r: [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]],
                        t: [m[3], m[7], m[11]],
                    }
                })
                .collect()
        } else {
            vec![Rigid::IDENTITY; nb]
        };
        let (world, transforms) = pose(&data, &body, &deltas);
        let verts = skin(&data, &body, &transforms);
        let cmp = |n: &str, got: &[f64], t: f64| {
            let exp = npy(&cd.join(format!("{n}.npy")));
            let (exp, got) = if exp.len() == nv * 3 {
                (masked(&exp, 3), masked(got, 3))
            } else {
                (exp, got.to_vec())
            };
            let r = compare(&format!("{case} {n}"), &exp, &got);
            assert!(r < t, "{case} {n}: rel {r}");
        };
        cmp("rest_vertices", &flat3(&body.vertices), 1e-5);
        cmp("rest_bone_heads", &flat3(&body.heads), 1e-5);
        cmp("rest_bone_poses", &flat_rigid(&body.rest), 1e-5);
        cmp("bone_poses", &flat_rigid(&world), 1e-5);
        cmp("vertices", &flat3(&verts), 1e-5);
    }
}

/// Kimodo output decode vs the reference pipeline's final outputs: the last
/// recorded DDIM state decoded to `somaskel77` local rotations, hips path,
/// contacts and FK joints (`THINFER_KIMODO_PARITY`, `pyref_kimodo.py`).
#[test]
fn kimodo_decode_parity() {
    use thinfer_models::kimodo::manifest::{MANIFEST_Q8, role};
    use thinfer_models::kimodo::motion::{MotionStats, Stats, decode};
    let Some(dir) = std::env::var("THINFER_KIMODO_PARITY")
        .ok()
        .map(PathBuf::from)
    else {
        eprintln!("skip: no THINFER_KIMODO_PARITY");
        return;
    };
    let path = |r: &str| thinfer_native::cache::resolve(MANIFEST_Q8.get(r).unwrap());
    let s =
        |m: &str, d: &str| Stats::new(&npy(&path(m).unwrap()), &npy(&path(d).unwrap())).unwrap();
    let Some(_) = path(role::STATS_BODY_MEAN) else {
        eprintln!("skip: Kimodo stats not cached");
        return;
    };
    let stats = MotionStats::new(
        s(role::STATS_ROOT_MEAN, role::STATS_ROOT_STD),
        s(role::STATS_LOCAL_MEAN, role::STATS_LOCAL_STD),
        s(role::STATS_BODY_MEAN, role::STATS_BODY_STD),
    )
    .unwrap();
    for case in ["walk", "wave_turn"] {
        let cd = dir.join(case);
        let steps = npy(&cd.join("steps.npy"));
        let per = steps.len() / 100;
        let last: Vec<f32> = steps[99 * per..].iter().map(|&x| x as f32).collect();
        let m = decode(&stats, &last);
        let local: Vec<f64> = m
            .local
            .iter()
            .flat_map(|f| f.iter().flat_map(|r| r.iter().flatten().copied()))
            .collect();
        let root: Vec<f64> = m.root.iter().flatten().copied().collect();
        let fk = m.fk();
        let posed: Vec<f64> = fk
            .iter()
            .flat_map(|(_, p)| p.iter().flatten().copied())
            .collect();
        let r1 = compare(
            &format!("{case} local_rot_mats"),
            &npy(&cd.join("out_local_rot_mats.npy")),
            &local,
        );
        let r2 = compare(
            &format!("{case} root_positions"),
            &npy(&cd.join("out_root_positions.npy")),
            &root,
        );
        let r3 = compare(
            &format!("{case} posed_joints"),
            &npy(&cd.join("out_posed_joints.npy")),
            &posed,
        );
        let fc = npy(&cd.join("out_foot_contacts.npy"));
        let agree = m
            .contacts
            .iter()
            .enumerate()
            .filter(|(t, c)| {
                let e = &fc[t * 6..t * 6 + 6];
                [e[0], e[1], e[3], e[4]]
                    .iter()
                    .zip(c.iter())
                    .all(|(e, &g)| (*e > 0.5) == g)
            })
            .count();
        println!("[{case} contacts] {agree}/{} frames agree", m.frames());
        assert!(r1 < 1e-5 && r2 < 1e-5 && r3 < 1e-5);
        assert_eq!(agree, m.frames());
    }
}

/// End to end on the CPU: a shaped body, the reference walk decoded and
/// retargeted, exported as GLB to `THINFER_CHARACTER_OUT` for inspection.
#[test]
fn character_glb() {
    use thinfer_models::character::gltf::Material;
    use thinfer_models::character::{Look, Rest, export_glb};
    use thinfer_models::kimodo::manifest::{MANIFEST_Q8, role};
    use thinfer_models::kimodo::motion::{MotionStats, Stats, decode};
    let (Some(out), Some(kdir)) = (
        std::env::var("THINFER_CHARACTER_OUT")
            .ok()
            .map(PathBuf::from),
        std::env::var("THINFER_KIMODO_PARITY")
            .ok()
            .map(PathBuf::from),
    ) else {
        eprintln!("skip: THINFER_CHARACTER_OUT / THINFER_KIMODO_PARITY unset");
        return;
    };
    let Some(wheel) = thinfer_native::cache::resolve(&manifest::WHEEL) else {
        eprintln!("skip: wheel not cached");
        return;
    };
    let data = build::build(&std::fs::read(wheel).unwrap()).unwrap();
    let path = |r: &str| thinfer_native::cache::resolve(MANIFEST_Q8.get(r).unwrap()).unwrap();
    let s = |m: &str, d: &str| Stats::new(&npy(&path(m)), &npy(&path(d))).unwrap();
    let stats = MotionStats::new(
        s(role::STATS_ROOT_MEAN, role::STATS_ROOT_STD),
        s(role::STATS_LOCAL_MEAN, role::STATS_LOCAL_STD),
        s(role::STATS_BODY_MEAN, role::STATS_BODY_STD),
    )
    .unwrap();
    std::fs::create_dir_all(&out).unwrap();
    for (name, ph) in [
        ("adult", vec![("gender", 0.8), ("age", 0.75)]),
        ("child", vec![("gender", 0.3), ("age", 0.4)]),
    ] {
        let mut shape = Shape::default();
        for (k, v) in ph {
            shape.set(k, v).unwrap();
        }
        let body = rest(&data, &coefficients(&data, &shape).unwrap());
        let r = Rest::new(&data, body);
        let mut clips = Vec::new();
        for case in ["walk", "wave_turn"] {
            let steps = npy(&kdir.join(case).join("steps.npy"));
            let per = steps.len() / 100;
            let last: Vec<f32> = steps[99 * per..].iter().map(|&x| x as f32).collect();
            let m = decode(&stats, &last);
            clips.push(thinfer_models::character::ClipFrames {
                name: case.to_string(),
                fps: m.fps,
                frames: r.retarget(&m),
                face: Vec::new(),
            });
        }
        let flat = |c: [f32; 4]| Look {
            material: Material {
                color: c,
                ..Material::default()
            },
            texture: None,
            normal: None,
            roughness: None,
        };
        let looks = [
            ("skin", flat([0.8, 0.62, 0.52, 1.0])),
            ("head", flat([0.8, 0.62, 0.52, 1.0])),
            ("eye_l", flat([0.9, 0.9, 0.9, 1.0])),
            ("eye_r", flat([0.9, 0.9, 0.9, 1.0])),
            ("teeth_upper", flat([0.95, 0.93, 0.85, 1.0])),
            ("teeth_lower", flat([0.95, 0.93, 0.85, 1.0])),
            ("tongue", flat([0.7, 0.3, 0.3, 1.0])),
        ];
        let glb = export_glb(
            &r,
            &looks,
            &[],
            &clips,
            None,
            &[],
            serde_json::json!({"test": name}),
        );
        let p = out.join(format!("{name}.glb"));
        std::fs::write(&p, &glb).unwrap();
        println!("wrote {} ({} KB)", p.display(), glb.len() / 1024);
    }
}

/// SOMA pose correctives vs SOMA-X itself (`scratch/3d/pyref_correctives.py`
/// on a clip; `THINFER_CORRECTIVES_PARITY` holds its `ref.npz` plus the
/// checkpoint, `SOMA_wrap.obj` and `base_body.obj`): corrective weights, the
/// bind-space
/// offsets on Anny's skin, and their posed effect through our skinning
/// (SOMA skins with twist helpers we do not have: close, not exact).
#[test]
fn soma_correctives() {
    use thinfer_models::character::correctives::Correctives;
    let Some(dir) = std::env::var("THINFER_CORRECTIVES_PARITY")
        .ok()
        .map(PathBuf::from)
    else {
        eprintln!("skip: no THINFER_CORRECTIVES_PARITY");
        return;
    };
    let Some(wheel) = thinfer_native::cache::resolve(&manifest::WHEEL) else {
        eprintln!("skip: no cached wheel");
        return;
    };
    let data = build::build(&std::fs::read(wheel).unwrap()).expect("build");
    let ckpt = std::fs::read(dir.join("correctives_model.pt")).unwrap();
    let wrap = std::fs::read_to_string(dir.join("SOMA_wrap.obj")).unwrap();
    let t = std::time::Instant::now();
    let base_obj = std::fs::read_to_string(dir.join("base_body.obj")).unwrap();
    let corr = Correctives::load(&data, &ckpt, &wrap, &base_obj).expect("load correctives");
    println!("load {:.1}s", t.elapsed().as_secs_f64());
    let npz = std::fs::read(dir.join("ref.npz")).unwrap();
    let zip = thinfer_core::format::zip::ZipArchive::new(&npz).unwrap();
    let arr = |n: &str| parse_npy(&zip.read(&format!("{n}.npy")).unwrap()).unwrap();
    let (quat, z_ref, out_ref, posed_ref) = (arr("quat"), arr("z"), arr("out"), arr("posed_delta"));
    let frames = quat.len() / (77 * 4);
    let k = z_ref.len() / frames;
    let nsoma = out_ref.len() / (frames * 3);
    let body = rest(&data, &coefficients(&data, &Shape::default()).unwrap());
    let rest_shapes = corr.rest_shapes(&data, &body);
    let skin_set: std::collections::HashSet<u32> = data
        .base
        .group("body")
        .unwrap()
        .faces
        .iter()
        .flatten()
        .copied()
        .collect();
    // The reference's SOMA-vertex fields at Anny skin vertices (the same
    // projection the loader makes).
    let wo = thinfer_models::anny::mesh::parse_obj(&wrap).unwrap();
    let faces: Vec<Vec<u32>> = wo
        .order
        .iter()
        .flat_map(|g| wo.groups[g].faces.clone())
        .collect();
    let (wt, _) = thinfer_models::anny::mesh::triangulate(&wo.verts, &faces, None);
    let bvh = thinfer_models::anny::geom::TriBvh::new(&wo.verts, &wt);
    let mut skin_verts: Vec<u32> = skin_set.iter().copied().collect();
    skin_verts.sort_unstable();
    let bo = thinfer_models::anny::mesh::parse_obj(&base_obj).unwrap();
    let mut used: Vec<u32> = data.tris.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    skin_verts.retain(|v| used.binary_search(v).is_ok());
    let at = |field: &[f64], f: usize, v: u32| -> V3 {
        let h = bvh.nearest(bo.verts[used.binary_search(&v).unwrap()]);
        let mut o = [0.0; 3];
        for (c, &s) in wt[h.tri as usize].iter().enumerate() {
            for a in 0..3 {
                o[a] += h.bary[c] * field[(f * nsoma + s as usize) * 3 + a];
            }
        }
        o
    };
    let sum = |shapes: &[Vec<(u32, V3)>], z: &[f32]| -> std::collections::HashMap<u32, V3> {
        let mut m: std::collections::HashMap<u32, V3> = Default::default();
        for (s, &w) in shapes.iter().zip(z) {
            if w == 0.0 {
                continue;
            }
            for &(v, o) in s {
                let e = m.entry(v).or_insert([0.0; 3]);
                for a in 0..3 {
                    e[a] += w as f64 * o[a];
                }
            }
        }
        m
    };
    for f in 0..frames {
        let mut local = vec![thinfer_models::anny::geom::I3; data.bone_count()];
        for j in 0..77 {
            let q = &quat[(f * 77 + j) * 4..(f * 77 + j) * 4 + 4];
            local[j + 1] = thinfer_models::anny::geom::quat_mat([q[0], q[1], q[2], q[3]]);
        }
        let z = corr.weights(&local, &data.reference, &data.bone_parents);
        let zf: Vec<f64> = z.iter().map(|&x| x as f64).collect();
        // Anny's rig carries T-pose orientations from an older SOMA template
        // than the correctives were trained on (spine and finger tips differ by
        // up to a few degrees), so the weights agree to ~2-3%, not exactly.
        assert!(compare(&format!("z f{f}"), &z_ref[f * k..(f + 1) * k], &zf) < 0.04);
        // Bind-space offsets on the skin.
        let bind = sum(corr.bind_shapes(), &z);
        let (e, g): (Vec<f64>, Vec<f64>) = skin_verts
            .iter()
            .flat_map(|&v| {
                let r = at(&out_ref, f, v);
                let o = bind.get(&v).copied().unwrap_or([0.0; 3]);
                (0..3).map(move |a| (r[a], o[a]))
            })
            .unzip();
        assert!(compare(&format!("bind offsets f{f}"), &e, &g) < 0.04);
        // Posed effect: our skinning of rest + offsets, minus plain.
        let offs = sum(&rest_shapes, &z);
        let deltas: Vec<Rigid> = local.iter().map(|&r| Rigid { r, t: [0.0; 3] }).collect();
        let (_, tr) = pose(&data, &body, &deltas);
        let mut shifted = thinfer_models::anny::model::Body {
            vertices: body.vertices.clone(),
            heads: body.heads.clone(),
            rest: body.rest.clone(),
        };
        for (&v, o) in &offs {
            for (p, d) in shifted.vertices[v as usize].iter_mut().zip(o) {
                *p += d;
            }
        }
        let (p0, p1) = (skin(&data, &body, &tr), skin(&data, &shifted, &tr));
        let (e, g): (Vec<f64>, Vec<f64>) = skin_verts
            .iter()
            .flat_map(|&v| {
                let r = at(&posed_ref, f, v);
                let d: Vec<f64> = (0..3)
                    .map(|a| p1[v as usize][a] - p0[v as usize][a])
                    .collect();
                (0..3).map(move |a| (r[a], d[a]))
            })
            .unzip();
        let rel = compare(&format!("posed effect f{f}"), &e, &g);
        // SOMA skins with its own weights and twist helpers: ~15%.
        assert!(
            rel < 0.25,
            "posed corrective effect too far from SOMA: {rel}"
        );
    }
}

/// Pixel3DMM's UV network vs `p3dmm_ref.py`: each `<stem>.rgb.npy` crop
/// (512 x 512 x 3, 0..255) through [`Pixel3dmm::raw`] against `<stem>.uv.npy`
/// (the mirrored-average output, `[2, 512, 512]`). Needs the GPU, the
/// checkpoint in the cache and `THINFER_PIXEL3DMM_PARITY` (skips otherwise).
#[tokio::test(flavor = "current_thread")]
async fn pixel3dmm_uv() {
    use std::sync::Arc;
    use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
    use thinfer_models::character::face::pixel3dmm::{Pixel3dmm, SIZE};
    use thinfer_models::faceswap::image::Image;

    let Some(dir) = std::env::var("THINFER_PIXEL3DMM_PARITY")
        .ok()
        .map(PathBuf::from)
    else {
        eprintln!("skip: THINFER_PIXEL3DMM_PARITY unset");
        return;
    };
    let ckpt = thinfer_core::manifest::FileRef::new("alexnasa/pixel3dmm", "uv.ckpt");
    let Some(path) = thinfer_native::cache::resolve(&ckpt) else {
        eprintln!("skip: uv.ckpt not in the cache");
        return;
    };
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    let t = std::time::Instant::now();
    let net = Pixel3dmm::load(backend, &std::fs::read(path).unwrap())
        .await
        .unwrap();
    println!("load {:.1} s", t.elapsed().as_secs_f64());
    let mut stems: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let n = e.ok()?.file_name().into_string().ok()?;
            n.strip_suffix(".rgb.npy").map(str::to_string)
        })
        .collect();
    stems.sort();
    assert!(!stems.is_empty(), "no <stem>.rgb.npy in {}", dir.display());
    for stem in stems {
        let rgb = npy(&dir.join(format!("{stem}.rgb.npy")));
        let exp = npy(&dir.join(format!("{stem}.uv.npy")));
        let img = Image {
            w: SIZE,
            h: SIZE,
            data: rgb.iter().map(|&v| v as f32).collect(),
        };
        let t = std::time::Instant::now();
        let got = net.raw(&img).await.unwrap();
        println!("{stem}: {:.2} s", t.elapsed().as_secs_f64());
        let got: Vec<f64> = got.iter().flatten().map(|&v| v as f64).collect();
        let rel = compare(&format!("pixel3dmm {stem}"), &exp, &got);
        // Matching uses UV distances of ~7e-3: the port must sit well inside that.
        let max = exp
            .iter()
            .zip(&got)
            .map(|(e, g)| (e - g).abs())
            .fold(0.0, f64::max);
        assert!(rel < 1e-3 && max < 2e-3, "{stem}: rel {rel} max {max}");
    }
}

/// SOAP's multi-view head diffusion vs `mvdump.py` (diffusers, fp16): the
/// reference's own noise draws (initial latents, then one per DDIM step) fed
/// through [`views::generate`], every stage compared: the CLIP image token,
/// the photo's latent, the first step's noise prediction, the final latents.
/// Needs the GPU, the checkpoint in the cache and `THINFER_VIEWS_PARITY` (the
/// dump's safetensors; skips otherwise).
#[tokio::test(flavor = "current_thread")]
async fn views_parity() {
    use std::sync::Arc;
    use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
    use thinfer_models::character::graph::{Safetensors, Tensors};
    use thinfer_models::character::views::{self, Noise, Part, Trace};
    use thinfer_models::faceswap::image::Image;

    let Some(dump) = std::env::var("THINFER_VIEWS_PARITY").ok() else {
        eprintln!("skip: THINFER_VIEWS_PARITY unset");
        return;
    };
    let path = |part: Part| {
        let name = match part {
            Part::Unet => "unet/diffusion_pytorch_model.safetensors",
            Part::Vae => "vae/diffusion_pytorch_model.safetensors",
            Part::ImageEncoder => "image_encoder/model.safetensors",
        };
        let r = thinfer_core::manifest::FileRef::new("Luffuly/head-mvimage-diffuser", name);
        thinfer_native::cache::resolve(&r)
    };
    if [Part::Unet, Part::Vae, Part::ImageEncoder]
        .iter()
        .any(|&p| path(p).is_none())
    {
        eprintln!("skip: head-mvimage-diffuser not in the cache");
        return;
    }
    let read = |part: Part| {
        let p = path(part).expect("resolved above");
        std::fs::read(&p).map_err(|e| thinfer_core::onnx::OnnxError::Io(e.to_string()))
    };
    let bytes = std::fs::read(&dump).unwrap();
    let r = Safetensors::new(&bytes).unwrap();
    let get = |k: &str| r.f32s(k).unwrap();
    let shape = r.shape("input_rgb").unwrap();
    let photo = Image {
        w: shape[1],
        h: shape[0],
        data: get("input_rgb"),
    };
    let mut draws = vec![get("init_latents")];
    draws.extend((0..50).map(|i| get(&format!("noise{i}"))));
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    let mut trace = Trace::default();
    let t = std::time::Instant::now();
    let imgs = views::generate(
        &backend,
        &read,
        &photo,
        Noise::Given(draws),
        Some(&mut trace),
        &|| false,
    )
    .await
    .unwrap();
    println!("generate {:.1} s", t.elapsed().as_secs_f64());
    let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<_>>();
    // The reference repeats the token and the latent once per view; the port
    // computes each once: compare the first copy.
    let embeds = compare(
        "clip image token",
        &f(&get("image_embeds")[..trace.embeds.len()]),
        &f(&trace.embeds),
    );
    let cond_all = get("unet0_cond");
    let cond = compare(
        "photo latent",
        &f(&cond_all[cond_all.len() / 2..][..trace.cond.len()]),
        &f(&trace.cond),
    );
    let eps = compare("step 0 eps", &f(&get("unet0_eps")), &f(&trace.eps0));
    let lat = compare("final latents", &f(&get("latents49")), &f(&trace.latents));
    let decoded = get("decoded");
    let got: Vec<f64> = imgs
        .iter()
        .flat_map(|im| {
            (0..3).flat_map(move |c| {
                (0..im.w * im.h).map(move |p| im.data[p * 3 + c] as f64 / 127.5 - 1.0)
            })
        })
        .collect();
    let dec = compare("decoded views", &f(&decoded), &got);
    // The reference runs fp16 end to end: stage inputs differ by its rounding.
    assert!(embeds < 1e-2 && cond < 1e-2 && eps < 2e-2, "stage drift");
    assert!(
        lat < 5e-2 && dec < 5e-2,
        "sampling drift: latents {lat} decoded {dec}"
    );
}

/// One step of the multi-view head UNet, timed (warm, the second run); with
/// `THINFER_ONNX_OPPROF` the executor prints its per-op cost. Needs the GPU,
/// the checkpoint in the cache and `THINFER_VIEWS_PROFILE` (skips otherwise).
#[tokio::test(flavor = "current_thread")]
async fn views_unet_profile() {
    use std::collections::HashMap;
    use std::sync::Arc;
    use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
    use thinfer_core::onnx::{LoadOptions, OnnxModel};
    use thinfer_models::character::graph::Safetensors;
    use thinfer_models::character::views::unet_graph;

    if std::env::var_os("THINFER_VIEWS_PROFILE").is_none() {
        eprintln!("skip: THINFER_VIEWS_PROFILE unset");
        return;
    }
    let r = thinfer_core::manifest::FileRef::new(
        "Luffuly/head-mvimage-diffuser",
        "unet/diffusion_pytorch_model.safetensors",
    );
    let Some(path) = thinfer_native::cache::resolve(&r) else {
        eprintln!("skip: head-mvimage-diffuser not in the cache");
        return;
    };
    let graph = {
        let bytes = std::fs::read(path).unwrap();
        unet_graph(&Safetensors::new(&bytes).unwrap()).unwrap()
    };
    println!("unet graph: {} nodes", graph.nodes.len());
    let shapes: HashMap<String, Vec<i64>> = graph
        .inputs
        .iter()
        .map(|vi| {
            (
                vi.name.clone(),
                vi.dims.iter().map(|d| d.unwrap_or(1)).collect(),
            )
        })
        .collect();
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    let model = OnnxModel::load_graph(backend, graph, &shapes, LoadOptions::default())
        .await
        .unwrap();
    let inputs: HashMap<String, Vec<f32>> = shapes
        .iter()
        .map(|(n, s)| {
            let len = s.iter().product::<i64>() as usize;
            (
                n.clone(),
                (0..len).map(|i| ((i % 97) as f32 / 97.0) - 0.5).collect(),
            )
        })
        .collect();
    for run in 0..2 {
        let t = std::time::Instant::now();
        model.run(&inputs).await.unwrap();
        println!("run {run}: {:.2} s", t.elapsed().as_secs_f64());
    }
}

/// A measured hem cuts every hanging strand at one height (within its
/// jitter), whether it roots at the crown or the temple: none hangs past
/// it, and the cut is reached all round (the hem is not just a cap).
#[test]
fn hair_hem_cuts_every_strand_at_its_height() {
    use thinfer_models::character::atlas::SkinAtlas;
    use thinfer_models::character::hair::{Style, build as hair};
    let Some(wheel) = thinfer_native::cache::resolve(&manifest::WHEEL) else {
        eprintln!("skip: wheel not cached");
        return;
    };
    let data = build::build(&std::fs::read(wheel).unwrap()).unwrap();
    let body = rest(&data, &coefficients(&data, &Shape::default()).unwrap());
    let atlas = SkinAtlas::new(&data);
    let crown = body
        .vertices
        .iter()
        .map(|v| v[2])
        .fold(f64::NEG_INFINITY, f64::max);
    let hem = 0.2;
    let style = Style {
        hem: Some(hem),
        ..Style::named("medium")
    };
    let cards = hair(&data, &body, &atlas, &style, 7)
        .and_then(|h| h.cards)
        .expect("hanging hair has cards");
    let low = cards
        .positions
        .iter()
        .map(|p| crown - p[2])
        .fold(0.0f64, f64::max);
    // The jitter (3%) plus a card's half width and curl allowance.
    assert!(
        low < hem * 1.03 + 0.015,
        "a strand hangs {low:.3} m below the crown"
    );
    assert!(
        low > hem * 0.97 - 0.01,
        "the hair never reaches its hem ({low:.3} m)"
    );
    // Strands from the temples end on the hem too, not a hem's length below
    // their root: near the hem on both sides of the head.
    let near_hem = |left: bool| {
        cards
            .positions
            .iter()
            .any(|p| (crown - p[2]) > hem * 0.9 && (p[0] < 0.0) == left && p[0].abs() > 0.05)
    };
    assert!(
        near_hem(true) && near_hem(false),
        "the hem is not reached at the sides"
    );
}

/// SAFE-Hair's DINOv2-B on the ONNX executor against the reference: the
/// normalized class and patch tokens of the same 518 px image. Needs the GPU,
/// `THINFER_SAFEHAIR_CKPT` (`safehair_hair20k.pt`) and
/// `THINFER_SAFEHAIR_PARITY` (the dump directory; skips otherwise).
#[tokio::test(flavor = "current_thread")]
async fn safehair_dino_parity() {
    use std::sync::Arc;
    use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
    use thinfer_core::format::pytorch::load_tree;
    use thinfer_models::character::dinov2::{self, Config};
    use thinfer_models::character::graph::{Safetensors, Tensors};
    use thinfer_models::faceswap::image::Image;

    let (Ok(dir), Ok(ckpt)) = (
        std::env::var("THINFER_SAFEHAIR_PARITY"),
        std::env::var("THINFER_SAFEHAIR_CKPT"),
    ) else {
        eprintln!("skip: THINFER_SAFEHAIR_PARITY / THINFER_SAFEHAIR_CKPT unset");
        return;
    };
    let dump = std::fs::read(format!("{dir}/dino_rB.safetensors")).unwrap();
    let r = Safetensors::new(&dump).unwrap();
    let chw = r.f32s("image").unwrap();
    let s = 518;
    let mut data = vec![0.0f32; s * s * 3];
    for c in 0..3 {
        for i in 0..s * s {
            data[i * 3 + c] = chw[c * s * s + i] * 255.0;
        }
    }
    let img = Image { w: s, h: s, data };
    let want = r.f32s("tokens").unwrap();
    let tree = load_tree(&std::fs::read(&ckpt).unwrap()).unwrap();
    let sd = tree.get("model").expect("model state dict");
    let cfg = Config {
        prefix: "conditioner.backbone".into(),
        dim: 768,
        depth: 12,
        heads: 12,
        size: s,
        pos: dinov2::PosResize::Bicubic { offset: 0.1 },
    };
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    let t = std::time::Instant::now();
    let f = dinov2::run(&backend, sd, &cfg, &img).await.unwrap();
    eprintln!("dinov2-b {:.2}s", t.elapsed().as_secs_f64());
    let got: Vec<f32> = f.cls.iter().chain(&f.patches).copied().collect();
    assert_eq!(got.len(), want.len());
    let (mut num, mut den, mut max) = (0.0f64, 0.0f64, 0.0f32);
    for (a, b) in got.iter().zip(&want) {
        num += ((a - b) as f64).powi(2);
        den += (*b as f64).powi(2);
        max = max.max((a - b).abs());
    }
    let rel = (num / den).sqrt();
    eprintln!(
        "[dino tokens] n={} rel={:.6}% max_abs={max:.3e}",
        want.len(),
        100.0 * rel
    );
    assert!(rel < 0.02, "dino tokens rel {rel}");
}

/// SAFE-Hair on the ONNX executor against the reference trace: the same
/// framed photo, camera and noise; the conditioning, the flow's velocity, and
/// every follicle's occupancy and strand. Needs the GPU,
/// `THINFER_SAFEHAIR_CKPT` and `THINFER_SAFEHAIR_PARITY` (the dump
/// directory with `pipe_rB.safetensors` and `template.safetensors`).
#[tokio::test(flavor = "current_thread")]
async fn safehair_parity() {
    use std::sync::Arc;
    use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
    use thinfer_core::format::pytorch::load_tree;
    use thinfer_models::character::graph::{Safetensors, Tensors};
    use thinfer_models::character::safehair::{self, Camera, Template, Trace};
    use thinfer_models::faceswap::image::Image;

    let (Ok(dir), Ok(ckpt)) = (
        std::env::var("THINFER_SAFEHAIR_PARITY"),
        std::env::var("THINFER_SAFEHAIR_CKPT"),
    ) else {
        eprintln!("skip: THINFER_SAFEHAIR_PARITY / THINFER_SAFEHAIR_CKPT unset");
        return;
    };
    let dump = std::fs::read(format!("{dir}/pipe_rB.safetensors")).unwrap();
    let r = Safetensors::new(&dump).unwrap();
    let get = |k: &str| r.f32s(k).unwrap();
    let tpl =
        Template::from_safetensors(&std::fs::read(format!("{dir}/template.safetensors")).unwrap())
            .unwrap();
    let s = safehair::SIZE;
    let chw = get("image");
    let mut data = vec![0.0f32; s * s * 3];
    for c in 0..3 {
        for i in 0..s * s {
            data[i * 3 + c] = chw[c * s * s + i] * 255.0;
        }
    }
    let img = Image { w: s, h: s, data };
    let m3 = |v: Vec<f32>| -> [[f64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| v[i * 3 + j] as f64))
    };
    let t = get("cam_t");
    let cam = Camera {
        r: m3(get("cam_R")),
        t: [t[0] as f64, t[1] as f64, t[2] as f64],
        k: m3(get("cam_K")),
        size: s,
    };
    let tree = load_tree(&std::fs::read(&ckpt).unwrap()).unwrap();
    let sd = tree.get("model").expect("model state dict");
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    let mut trace = Trace::default();
    let t0 = std::time::Instant::now();
    let d = safehair::reconstruct(&backend, sd, &tpl, &img, &cam, &get("z0"), Some(&mut trace))
        .await
        .unwrap();
    eprintln!("safehair reconstruct {:.2}s", t0.elapsed().as_secs_f64());
    let report = |name: &str, got: &[f32], want: &[f32]| -> f64 {
        assert_eq!(got.len(), want.len(), "{name} length");
        let (mut num, mut den, mut max) = (0.0f64, 0.0f64, 0.0f32);
        for (a, b) in got.iter().zip(want) {
            num += ((a - b) as f64).powi(2);
            den += (*b as f64).powi(2);
            max = max.max((a - b).abs());
        }
        let rel = (num / den.max(1e-30)).sqrt();
        eprintln!(
            "[{name}] n={} rel={:.6}% max_abs={max:.3e}",
            want.len(),
            100.0 * rel
        );
        rel
    };
    let vis_got: Vec<f32> = trace.cond[768 * 128 * 128..769 * 128 * 128].to_vec();
    let vis_want = get("vis");
    let vis_diff = vis_got
        .iter()
        .zip(&vis_want)
        .filter(|(a, b)| (*a - *b).abs() > 0.5)
        .count();
    eprintln!("[vis] differing cells {vis_diff} of {}", vis_want.len());
    let rc = report("cond", &trace.cond, &get("cond"));
    let rv = report("v", &trace.v, &get("v"));
    let ro = report("occ", &d.occ, &get("occ"));
    let pts: Vec<f32> = d
        .pts
        .iter()
        .flatten()
        .flatten()
        .map(|&v| v as f32)
        .collect();
    let rp = report("pts", &pts, &get("pts"));
    let occ_want = get("occ");
    let flips = d
        .occ
        .iter()
        .zip(&occ_want)
        .filter(|(a, b)| (**a > safehair::TAU_OCC) != (**b > safehair::TAU_OCC))
        .count();
    eprintln!(
        "[active] follicles flipping across tau: {flips} of {}",
        occ_want.len()
    );
    // Visibility here is the head mesh's exact distance; the reference
    // samples a 1.5 mm voxel field blended with a torso, so a few scalp
    // cells at the silhouette flip, and the hole fill spreads their
    // features: the conditioning carries a few percent, the outputs little.
    assert!(vis_diff <= 16, "visibility differs in {vis_diff} cells");
    assert!(
        rc < 0.05 && rv < 0.01 && ro < 0.01 && rp < 0.005,
        "cond {rc} v {rv} occ {ro} pts {rp}"
    );
}

/// The SAFE-Hair template built here from the USC-HairSalon head and roots
/// against the one SAFE-Hair's `build_template.py` and `HeadTemplate` make:
/// the scalp mask and grid positions (the follicles' jitter comes from a
/// different generator). Needs `THINFER_SAFEHAIR_PARITY` (with
/// `template.safetensors`) and `THINFER_SAFEHAIR_USC` (`head_model.obj`,
/// `roots10k.obj`).
#[test]
fn safehair_template_parity() {
    use thinfer_models::character::safehair::{GRID, Template};
    let (Ok(dir), Ok(usc)) = (
        std::env::var("THINFER_SAFEHAIR_PARITY"),
        std::env::var("THINFER_SAFEHAIR_USC"),
    ) else {
        eprintln!("skip: THINFER_SAFEHAIR_PARITY / THINFER_SAFEHAIR_USC unset");
        return;
    };
    let want =
        Template::from_safetensors(&std::fs::read(format!("{dir}/template.safetensors")).unwrap())
            .unwrap();
    let t0 = std::time::Instant::now();
    let got = Template::build(
        &std::fs::read_to_string(format!("{usc}/head_model.obj")).unwrap(),
        &std::fs::read_to_string(format!("{usc}/roots10k.obj")).unwrap(),
    )
    .unwrap();
    eprintln!("template build {:.2}s", t0.elapsed().as_secs_f64());
    let mask_diff = got
        .uv_mask
        .iter()
        .zip(&want.uv_mask)
        .filter(|(a, b)| a != b)
        .count();
    let both: Vec<usize> = (0..GRID * GRID)
        .filter(|&i| got.uv_mask[i] && want.uv_mask[i])
        .collect();
    let mut errs: Vec<f64> = both
        .iter()
        .map(|&i| {
            (0..3)
                .map(|k| (got.grid_pos[i][k] - want.grid_pos[i][k]).powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    errs.sort_by(f64::total_cmp);
    let med = errs[errs.len() / 2];
    let p99 = errs[errs.len() * 99 / 100];
    eprintln!(
        "[template] mask cells {} vs {}, differing {mask_diff}; grid_pos mm median {med:.4} p99 {p99:.4}; follicles {} vs {}",
        got.uv_mask.iter().filter(|m| **m).count(),
        want.uv_mask.iter().filter(|m| **m).count(),
        got.fol_uv.len(),
        want.fol_uv.len()
    );
    assert!(mask_diff <= 20 && p99 < 0.5, "mask {mask_diff} p99 {p99}");
}

/// DiffLocks on the ONNX executor against the reference: DINOv2-L (with
/// registers, 770 px) on the same crop, and the denoiser's first step from
/// the same input. Needs the GPU, `THINFER_DIFFLOCKS_PARITY` (the dump),
/// `THINFER_DIFFLOCKS_CKPT` (the EMA weights, safetensors) and
/// `THINFER_DINOV2_L` (`dinov2_vitl14_reg4_pretrain.pth`).
#[tokio::test(flavor = "current_thread")]
async fn difflocks_parity() {
    use std::sync::Arc;
    use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
    use thinfer_core::format::pytorch::load_tree;
    use thinfer_models::character::difflocks::{self, CH, FEAT, Mapping, SIZE};
    use thinfer_models::character::dinov2::{self, Config};
    use thinfer_models::character::graph::{Safetensors, Tensors};
    use thinfer_models::faceswap::image::Image;

    let (Ok(dump), Ok(ckpt), Ok(dino)) = (
        std::env::var("THINFER_DIFFLOCKS_PARITY"),
        std::env::var("THINFER_DIFFLOCKS_CKPT"),
        std::env::var("THINFER_DINOV2_L"),
    ) else {
        eprintln!("skip: THINFER_DIFFLOCKS_PARITY / _CKPT / THINFER_DINOV2_L unset");
        return;
    };
    let report = |name: &str, got: &[f32], want: &[f32]| -> f64 {
        assert_eq!(got.len(), want.len(), "{name} length");
        let (mut num, mut den, mut max) = (0.0f64, 0.0f64, 0.0f32);
        for (a, b) in got.iter().zip(want) {
            num += ((a - b) as f64).powi(2);
            den += (*b as f64).powi(2);
            max = max.max((a - b).abs());
        }
        let rel = (num / den.max(1e-30)).sqrt();
        eprintln!(
            "[{name}] n={} rel={:.6}% max_abs={max:.3e}",
            want.len(),
            100.0 * rel
        );
        rel
    };
    let bytes = std::fs::read(&dump).unwrap();
    let r = Safetensors::new(&bytes).unwrap();
    let get = |k: &str| r.f32s(k).unwrap();
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    // DINOv2-L on the 770 px crop.
    let crop = get("crop");
    let img = Image {
        w: 770,
        h: 770,
        data: crop,
    };
    let tree = load_tree(&std::fs::read(&dino).unwrap()).unwrap();
    let cfg = Config {
        prefix: String::new(),
        dim: FEAT,
        depth: 24,
        heads: 16,
        size: 770,
        pos: dinov2::PosResize::Antialiased,
    };
    let t0 = std::time::Instant::now();
    let f = dinov2::run(&backend, &tree, &cfg, &img).await.unwrap();
    eprintln!("dinov2-l {:.2}s", t0.elapsed().as_secs_f64());
    let rp = report("dino patches", &f.patches, &get("patches"));
    let rc = report("dino cls", &f.cls, &get("cls"));
    drop(tree);
    // The denoiser's first step on the reference's own features and input.
    let w_bytes = std::fs::read(&ckpt).unwrap();
    let w = Safetensors::new(&w_bytes).unwrap();
    let map = Mapping::load(&w).unwrap();
    let patches = get("patches");
    let cls = get("cls");
    let tc = difflocks::FEAT_GRID * difflocks::FEAT_GRID;
    let mean: Vec<f32> = (0..FEAT)
        .map(|c| (0..tc).map(|i| patches[i * FEAT + c]).sum::<f32>() / tc as f32)
        .collect();
    let global: Vec<f32> = mean.iter().chain(&cls).copied().collect();
    let sigma = get("step0_sigma")[0] as f64;
    let (cond, noise_cond) = map.at(sigma, &global);
    let hw = SIZE * SIZE;
    let x_in = get("step0_in");
    let x: Vec<f32> = (0..hw)
        .flat_map(|p| (0..CH).map(move |c| (c, p)))
        .map(|(c, p)| x_in[c * hw + p])
        .collect();
    let t0 = std::time::Instant::now();
    let m = difflocks::Denoiser::load(&backend, &w).await.unwrap();
    eprintln!("denoiser load {:.2}s", t0.elapsed().as_secs_f64());
    let t0 = std::time::Instant::now();
    let out = m.run(x, cond, noise_cond, &patches).await.unwrap();
    eprintln!("denoiser step {:.2}s", t0.elapsed().as_secs_f64());
    let want = get("step0_out");
    let got: Vec<f32> = (0..CH * hw).map(|k| out[(k % hw) * CH + k / hw]).collect();
    let ro = report("step0 out", &got, &want);
    assert!(
        rp < 0.02 && rc < 0.02 && ro < 0.03,
        "patches {rp} cls {rc} out {ro}"
    );
}

/// DiffLocks' strand decoder and scalp placement against the reference: the
/// same 64 roots (UV and latent) decoded on the executor and placed on the
/// scalp. Needs the GPU, `THINFER_DIFFLOCKS_DECODE` (the decode dump),
/// `THINFER_DIFFLOCKS_CODEC` (`strand_codec.pt`) and
/// `THINFER_DIFFLOCKS_SCALP` (`scalp.ply`).
#[tokio::test(flavor = "current_thread")]
async fn difflocks_decode_parity() {
    use std::sync::Arc;
    use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
    use thinfer_core::format::pytorch::load_tree;
    use thinfer_models::character::difflocks::{self, Ply, Scalp};
    use thinfer_models::character::graph::{Safetensors, Tensors};

    let (Ok(dump), Ok(codec), Ok(scalp)) = (
        std::env::var("THINFER_DIFFLOCKS_DECODE"),
        std::env::var("THINFER_DIFFLOCKS_CODEC"),
        std::env::var("THINFER_DIFFLOCKS_SCALP"),
    ) else {
        eprintln!("skip: THINFER_DIFFLOCKS_DECODE / _CODEC / _SCALP unset");
        return;
    };
    let bytes = std::fs::read(&dump).unwrap();
    let r = Safetensors::new(&bytes).unwrap();
    let uv = r.f32s("uv").unwrap();
    let lat = r.f32s("latents").unwrap();
    let roots: Vec<([f64; 2], Vec<f32>)> = (0..uv.len() / 2)
        .map(|i| {
            (
                [uv[2 * i] as f64, uv[2 * i + 1] as f64],
                lat[i * 64..(i + 1) * 64].to_vec(),
            )
        })
        .collect();
    let t0 = std::time::Instant::now();
    let scalp = Scalp::build(&Ply::parse(&std::fs::read(&scalp).unwrap()).unwrap()).unwrap();
    eprintln!("scalp map {:.2}s", t0.elapsed().as_secs_f64());
    let tree = load_tree(&std::fs::read(&codec).unwrap()).unwrap();
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    let local = difflocks::decode_local(&backend, &tree, &roots)
        .await
        .unwrap();
    let want_l = r.f32s("tbn").unwrap();
    let got_l: Vec<f32> = local.iter().flatten().flatten().copied().collect();
    let (mut num, mut den, mut max) = (0.0f64, 0.0f64, 0.0f32);
    for (a, b) in got_l.iter().zip(&want_l) {
        num += ((a - b) as f64).powi(2);
        den += (*b as f64).powi(2);
        max = max.max((a - b).abs());
    }
    eprintln!(
        "[strands local] n={} rel={:.6}% max_abs={max:.3e} m",
        want_l.len(),
        100.0 * (num / den).sqrt()
    );
    let strands = difflocks::decode(&backend, &tree, &scalp, &roots)
        .await
        .unwrap();
    let want = r.f32s("world").unwrap();
    let got: Vec<f32> = strands
        .iter()
        .flatten()
        .flatten()
        .map(|&v| v as f32)
        .collect();
    assert_eq!(got.len(), want.len());
    let (mut num, mut den, mut max) = (0.0f64, 0.0f64, 0.0f32);
    for (a, b) in got.iter().zip(&want) {
        num += ((a - b) as f64).powi(2);
        den += (*b as f64).powi(2);
        max = max.max((a - b).abs());
    }
    let rel = (num / den).sqrt();
    eprintln!(
        "[strands world] n={} rel={:.6}% max_abs={max:.3e} m",
        want.len(),
        100.0 * rel
    );
    // Per strand: where the root lands, and the worst point.
    let per = 256 * 3;
    let (mut root_max, mut bad) = (0.0f32, Vec::new());
    for s in 0..want.len() / per {
        let (g, w) = (&got[s * per..(s + 1) * per], &want[s * per..(s + 1) * per]);
        let root = (0..3).map(|d| (g[d] - w[d]).powi(2)).sum::<f32>().sqrt();
        root_max = root_max.max(root);
        let worst = g
            .iter()
            .zip(w)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if worst > 1e-3 {
            bad.push((s, root, worst));
        }
    }
    eprintln!("[strands world] root max {root_max:.3e} m; strands off by > 1 mm: {bad:?}");
    assert!(max < 2e-3, "max {max} m");
}
