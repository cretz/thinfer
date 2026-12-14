//! Anny forward: controls -> blendshape coefficients -> rest body (vertices,
//! bone origins, procrustes bone frames refined toward their children) ->
//! forward kinematics in the `local-ref` parameterization -> linear blend
//! skinning. Mirrors anny `phenotype.py`, `rigged_model.py`,
//! `orientation_refinement.py`, `utils/kinematics.py`.

use super::geom::{
    I3, M3, V3, add, cross, dot, mat_add, mat_mul, mat_vec, norm, outer, scale, special_procrustes,
    sub, transpose,
};
use super::{AnnyData, AnnyError, FACIAL_ACTIONS, PHENOTYPE_VARIATIONS, PHENOTYPES};

/// A rigid transform `x -> r x + t`.
#[derive(Clone, Copy, Debug)]
pub struct Rigid {
    pub r: M3,
    pub t: V3,
}

impl Rigid {
    pub const IDENTITY: Self = Self { r: I3, t: [0.0; 3] };
    pub fn apply(&self, v: V3) -> V3 {
        add(mat_vec(&self.r, v), self.t)
    }
    pub fn then(&self, b: &Rigid) -> Rigid {
        // self * b
        Rigid {
            r: mat_mul(&self.r, &b.r),
            t: add(mat_vec(&self.r, b.t), self.t),
        }
    }
    pub fn inverse(&self) -> Rigid {
        let rt = transpose(&self.r);
        Rigid {
            r: rt,
            t: scale(mat_vec(&rt, self.t), -1.0),
        }
    }
}

/// Body shape controls. Phenotypes in [`PHENOTYPES`] order (0.5 default),
/// local changes by label (0 default, -1..1), face units by
/// [`FACIAL_ACTIONS`] label (0 default, 0..1).
#[derive(Clone, Debug)]
pub struct Shape {
    pub phenotypes: [f64; 11],
    pub local_changes: Vec<(String, f64)>,
    pub facial_actions: Vec<(String, f64)>,
}

impl Default for Shape {
    fn default() -> Self {
        Self {
            phenotypes: [0.5; 11],
            local_changes: Vec::new(),
            facial_actions: Vec::new(),
        }
    }
}

impl Shape {
    pub fn set(&mut self, name: &str, v: f64) -> Result<(), AnnyError> {
        let i = PHENOTYPES
            .iter()
            .position(|p| *p == name)
            .ok_or_else(|| AnnyError::Param(format!("unknown phenotype {name}")))?;
        self.phenotypes[i] = v;
        Ok(())
    }
}

/// Anny `linear_interpolation_coefficients` without extrapolation.
fn interp_weights(value: f64, anchors: &[f64]) -> Vec<f64> {
    let n = anchors.len();
    let v = value.clamp(anchors[0], anchors[n - 1]);
    // searchsorted(side="left"): first index with anchors[i] >= v.
    let idx = anchors
        .iter()
        .position(|&a| a >= v)
        .unwrap_or(n)
        .clamp(1, n - 1);
    let alpha = (v - anchors[idx - 1]) / (anchors[idx] - anchors[idx - 1]);
    let mut w = vec![0.0; n];
    w[idx - 1] = 1.0 - alpha;
    w[idx] = alpha;
    w
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

/// All blendshape coefficients for `shape`, in [`AnnyData::labels`] order.
pub fn coefficients(data: &AnnyData, shape: &Shape) -> Result<Vec<f64>, AnnyError> {
    let ph = |name: &str| shape.phenotypes[PHENOTYPES.iter().position(|p| *p == name).unwrap()];
    // Per-variation weights in PHENOTYPE_VARIATIONS order.
    let mut phens = Vec::with_capacity(26);
    for (feature, variations) in PHENOTYPE_VARIATIONS {
        if feature == "race" {
            let r = [ph("african"), ph("asian"), ph("caucasian")];
            let s: f64 = r.iter().sum();
            phens.extend(r.map(|x| {
                if s == 0.0 || !(x / s).is_finite() {
                    1.0 / 3.0
                } else {
                    x / s
                }
            }));
            continue;
        }
        let anchors = if feature == "age" {
            linspace(-1.0 / 3.0, 1.0, variations.len())
        } else {
            linspace(0.0, 1.0, variations.len())
        };
        phens.extend(interp_weights(ph(feature), &anchors));
    }
    let mut c = Vec::with_capacity(data.blendshape_count());
    for m in &data.phenotype_masks {
        c.push(
            phens
                .iter()
                .zip(m)
                .map(|(p, m)| p * m + (1.0 - m))
                .product::<f64>(),
        );
    }
    let mut face = [0.0; 52];
    for (name, v) in &shape.facial_actions {
        let i = FACIAL_ACTIONS
            .iter()
            .position(|f| f == name)
            .ok_or_else(|| AnnyError::Param(format!("unknown facial action {name}")))?;
        face[i] = *v;
    }
    c.extend(face);
    let mut local = vec![0.0; 2 * data.local_change_labels.len()];
    for (name, v) in &shape.local_changes {
        let i = data
            .local_change_labels
            .iter()
            .position(|l| l == name)
            .ok_or_else(|| AnnyError::Param(format!("unknown local change {name}")))?;
        local[2 * i] = v.max(0.0);
        local[2 * i + 1] = (-v).max(0.0);
    }
    c.extend(local);
    debug_assert_eq!(c.len(), data.blendshape_count());
    Ok(c)
}

/// An evaluated body at rest.
pub struct Body {
    pub vertices: Vec<V3>,
    pub heads: Vec<V3>,
    /// Rest bone poses `P_b = [R_b | h_b]`.
    pub rest: Vec<Rigid>,
}

pub fn rest(data: &AnnyData, coeffs: &[f64]) -> Body {
    let nv = data.vertex_count();
    let nb = data.bone_count();
    let active: Vec<(usize, f64)> = coeffs
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, c)| *c != 0.0)
        .collect();
    let vertices = super::build::parallel_map(nv, |v| {
        let mut p = data.template[v];
        for &(c, w) in &active {
            let o = (c * nv + v) * 3;
            let b = &data.blendshapes[o..o + 3];
            p[0] += w * b[0] as f64;
            p[1] += w * b[1] as f64;
            p[2] += w * b[2] as f64;
        }
        p
    });
    let mut heads = data.template_heads.clone();
    let mut cov = data.orient_template.clone();
    for &(c, w) in &active {
        for b in 0..nb {
            heads[b] = add(heads[b], scale(data.head_blendshapes[c * nb + b], w));
            let o = data.orient_blendshapes[c * nb + b];
            cov[b] = mat_add(&cov[b], &o.map(|row| scale(row, w)));
        }
    }
    let rot: Vec<M3> = cov.iter().map(special_procrustes).collect();
    let rot = refine(data, &rot, &heads);
    let rest = (0..nb)
        .map(|b| Rigid {
            r: rot[b],
            t: heads[b],
        })
        .collect();
    Body {
        vertices,
        heads,
        rest,
    }
}

/// Anny `_shortest_arc_rotation(target, source)`.
fn shortest_arc(target: V3, source: V3) -> M3 {
    let eps = 1e-8;
    let tu = scale(target, 1.0 / norm(target).max(eps));
    let su = scale(source, 1.0 / norm(source).max(eps));
    let d = dot(tu, su).clamp(-1.0, 1.0);
    if d < -1.0 + 1e-6 {
        let basis = if su[0].abs() > 0.6 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let axis = cross(su, basis);
        let axis = scale(axis, 1.0 / norm(axis));
        let o = outer(axis, axis);
        return [0, 1, 2].map(|i| [0, 1, 2].map(|j| 2.0 * o[i][j] - I3[i][j]));
    }
    let v = cross(su, tu);
    let k: M3 = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]];
    let k2 = mat_mul(&k, &k);
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| I3[i][j] + k[i][j] + k2[i][j] / (1.0 + d)))
}

/// Anny `ChildOffsetOrientationRefiner`: rotate each non-root bone with
/// children so its bind-pose child offsets follow the current ones (Kabsch
/// with a virtual normal for several children, shortest arc for one); end
/// bones copy their parent's refined frame.
fn refine(data: &AnnyData, rot: &[M3], heads: &[V3]) -> Vec<M3> {
    let mut out = rot.to_vec();
    for (k, kids) in data.children.iter().enumerate().skip(1) {
        let a: Vec<V3> = kids.iter().map(|&(c, _)| sub(heads[c], heads[k])).collect();
        let b: Vec<V3> = kids.iter().map(|&(_, off)| mat_vec(&rot[k], off)).collect();
        let align = match kids.len() {
            0 => continue,
            1 => shortest_arc(a[0], b[0]),
            _ => {
                let mut h = [[0.0; 3]; 3];
                for (x, y) in a.iter().zip(&b) {
                    h = mat_add(&h, &outer(*x, *y));
                }
                let eps = 1e-8;
                let (nt, ns) = (cross(a[0], a[1]), cross(b[0], b[1]));
                let (lt, ls) = (norm(nt), norm(ns));
                if lt > 1e-9 && ls > 1e-9 {
                    let vt = scale(nt, norm(a[0]) / (lt + eps));
                    let vs = scale(ns, norm(b[0]) / (ls + eps));
                    h = mat_add(&h, &outer(vt, vs));
                }
                special_procrustes(&h)
            }
        };
        out[k] = mat_mul(&align, &rot[k]);
    }
    for (b, kids) in data.children.iter().enumerate().skip(1) {
        if kids.is_empty() {
            out[b] = out[data.bone_parents[b] as usize];
        }
    }
    out
}

/// Forward kinematics, `local-ref`: each delta `D_b` is the bone's rotation
/// relative to its SOMA T-pose reference frame, in world-aligned axes (the
/// convention of Kimodo's local rotations); the root's delta translation is
/// its world position. Returns the posed bone poses `W_b` and the skinning
/// transforms `T_b = W_b P_b^-1`.
pub fn pose(data: &AnnyData, body: &Body, deltas: &[Rigid]) -> (Vec<Rigid>, Vec<Rigid>) {
    let nb = data.bone_count();
    let u = &data.reference;
    let parent = |b: usize| {
        if b == 0 {
            0
        } else {
            data.bone_parents[b] as usize
        }
    };
    let mut world = vec![Rigid::IDENTITY; nb];
    for b in 0..nb {
        let d = deltas[b];
        let m = mat_mul(&d.r, &u[b]);
        if b == 0 {
            let ut = transpose(&u[0]);
            world[0] = Rigid {
                r: mat_mul(&ut, &m),
                t: mat_vec(&ut, d.t),
            };
            continue;
        }
        let p = parent(b);
        // q offset: A_p (h_b - h_p), A_p = U_p R_p^T (A_0 = I).
        let off = sub(body.heads[b], body.heads[p]);
        let q = if p == 0 {
            off
        } else {
            mat_vec(&mat_mul(&u[p], &transpose(&body.rest[p].r)), off)
        };
        let upt = transpose(&u[p]);
        let k = Rigid {
            r: mat_mul(&upt, &m),
            t: mat_vec(&upt, add(d.t, q)),
        };
        world[b] = world[p].then(&k);
    }
    let transforms = (0..nb)
        .map(|b| {
            let r = mat_mul(&world[b].r, &transpose(&body.rest[b].r));
            Rigid {
                r,
                t: sub(world[b].t, mat_vec(&r, body.rest[b].t)),
            }
        })
        .collect();
    (world, transforms)
}

/// How far a relaxed upper arm hangs out from vertical (rad): standing at
/// ease, the upper arm is abducted about 10 degrees, clear of the torso.
const RELAXED_ABDUCTION: f64 = 0.17;

/// The body standing at ease: each upper arm (and everything below it)
/// turned about its shoulder joint to hang beside the torso. What hair rests
/// against (it lies over the shoulders, not between arm and torso).
pub fn arms_down(data: &AnnyData, body: &Body) -> Vec<V3> {
    let nb = data.bone_count();
    let bone = |n: &str| data.bone_labels.iter().position(|b| b == n);
    let below = |mut b: usize, top: usize| loop {
        if b == top {
            return true;
        }
        if b == 0 {
            return false;
        }
        b = data.bone_parents[b] as usize;
    };
    let mut t = vec![Rigid::IDENTITY; nb];
    for (arm, fore) in [("LeftArm", "LeftForeArm"), ("RightArm", "RightForeArm")] {
        let (Some(a), Some(f)) = (bone(arm), bone(fore)) else {
            continue;
        };
        let h = body.heads[a];
        let d = sub(body.heads[f], h);
        let want = [
            d[0].signum() * RELAXED_ABDUCTION.sin(),
            0.0,
            -RELAXED_ABDUCTION.cos(),
        ];
        let r = rotation_onto(scale(d, 1.0 / norm(d).max(1e-12)), want);
        let turn = Rigid {
            r,
            t: sub(h, mat_vec(&r, h)),
        };
        for (b, tb) in t.iter_mut().enumerate() {
            if below(b, a) {
                *tb = turn;
            }
        }
    }
    skin(data, body, &t)
}

/// The rotation taking unit `a` onto unit `b` (Rodrigues).
fn rotation_onto(a: V3, b: V3) -> M3 {
    let v = cross(a, b);
    let c = dot(a, b);
    if norm(v) < 1e-12 {
        return I3;
    }
    let k = 1.0 / (1.0 + c);
    [
        [
            c + k * v[0] * v[0],
            k * v[0] * v[1] - v[2],
            k * v[0] * v[2] + v[1],
        ],
        [
            k * v[1] * v[0] + v[2],
            c + k * v[1] * v[1],
            k * v[1] * v[2] - v[0],
        ],
        [
            k * v[2] * v[0] - v[1],
            k * v[2] * v[1] + v[0],
            c + k * v[2] * v[2],
        ],
    ]
}

/// Linear blend skinning of the rest vertices.
pub fn skin(data: &AnnyData, body: &Body, transforms: &[Rigid]) -> Vec<V3> {
    super::build::parallel_map(data.vertex_count(), |v| {
        let p = body.vertices[v];
        let mut o = [0.0; 3];
        for &(b, w) in &data.skin[v] {
            o = add(o, scale(transforms[b as usize].apply(p), w as f64));
        }
        o
    })
}
