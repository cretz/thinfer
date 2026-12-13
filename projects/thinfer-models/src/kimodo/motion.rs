//! Host-side Kimodo math: feature layout, normalization stats, the global ->
//! local root conversion between the two denoiser stages, the DDIM schedule
//! and step, and classifier-free guidance. Everything here is a few thousand
//! floats per step; the transformers run on the GPU (`denoiser`).
use super::skeleton;
use crate::anny::geom::{M3, V3, add, cross, mat_mul, mat_vec, norm, scale, sub, transpose};

/// Frames per second of every Kimodo-SOMA model.
pub const FPS: f32 = 30.0;
/// Joints of the model's working skeleton (`SOMASkeleton30`).
pub const JOINTS: usize = 30;
/// Global root block: smooth root position (3) + heading (cos, sin).
pub const ROOT: usize = 5;
/// Local root block: rot-vel (1) + planar vel (2) + root height (1).
pub const LOCAL_ROOT: usize = 4;
/// Body block: local joint positions, global rot 6D, velocities, contacts.
pub const BODY: usize = JOINTS * 3 + JOINTS * 6 + JOINTS * 3 + 4;
/// Feature width of one frame.
pub const FEATS: usize = ROOT + BODY;
/// Diffusion steps the models were trained with.
pub const BASE_STEPS: usize = 1000;

/// `Stats` eps: `(x - mean) / sqrt(std^2 + eps)`.
const STATS_EPS: f64 = 1e-5;

#[derive(Debug)]
pub enum MotionError {
    Npy(String),
    Shape(String),
}

impl core::fmt::Display for MotionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Npy(s) => write!(f, "npy: {s}"),
            Self::Shape(s) => write!(f, "shape: {s}"),
        }
    }
}

/// A little-endian f32 or f64 C-order `.npy`, flattened, as f64 (the stats
/// files are f64).
pub fn parse_npy(bytes: &[u8]) -> Result<Vec<f64>, MotionError> {
    let err = |s: &str| MotionError::Npy(s.to_string());
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(err("bad magic"));
    }
    let (hlen, hstart) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 if bytes.len() >= 12 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        _ => return Err(err("unsupported version")),
    };
    let header = std::str::from_utf8(
        bytes
            .get(hstart..hstart + hlen)
            .ok_or_else(|| err("header"))?,
    )
    .map_err(|_| err("header utf8"))?;
    if header.contains("'fortran_order': True") {
        return Err(err("fortran order"));
    }
    let data = &bytes[hstart + hlen..];
    let width = if header.contains("'<f4'") {
        4
    } else if header.contains("'<f8'") {
        8
    } else {
        return Err(err("not little-endian f32 / f64"));
    };
    if !data.len().is_multiple_of(width) {
        return Err(err("ragged data"));
    }
    Ok(data
        .chunks_exact(width)
        .map(|c| match width {
            8 => f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
            _ => f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64,
        })
        .collect())
}

/// Per-feature normalization: `(x - mean) / sqrt(std^2 + eps)`. The file
/// stats are f64; like the reference, `sqrt(std^2 + eps)` is formed in f64
/// and both terms then narrow to the f32 the features run in.
#[derive(Clone, Debug)]
pub struct Stats {
    mean: Vec<f32>,
    scale: Vec<f32>,
}

impl Stats {
    pub fn new(mean: &[f64], std: &[f64]) -> Result<Self, MotionError> {
        if mean.len() != std.len() {
            return Err(MotionError::Shape(format!(
                "mean {} vs std {}",
                mean.len(),
                std.len()
            )));
        }
        Ok(Self {
            mean: mean.iter().map(|&m| m as f32).collect(),
            scale: std
                .iter()
                .map(|s| (s * s + STATS_EPS).sqrt() as f32)
                .collect(),
        })
    }

    pub fn len(&self) -> usize {
        self.mean.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mean.is_empty()
    }

    /// Normalize rows of width [`Self::len`] in place.
    pub fn normalize(&self, rows: &mut [f32]) {
        for r in rows.chunks_exact_mut(self.len()) {
            for ((x, m), s) in r.iter_mut().zip(&self.mean).zip(&self.scale) {
                *x = (*x - m) / s;
            }
        }
    }

    pub fn unnormalize(&self, rows: &mut [f32]) {
        for r in rows.chunks_exact_mut(self.len()) {
            for ((x, m), s) in r.iter_mut().zip(&self.mean).zip(&self.scale) {
                *x = *x * s + m;
            }
        }
    }
}

/// The checkpoint's three stats blocks (`stats/motion/{global_root,
/// local_root, body}`); the motion features are `[global_root | body]`.
#[derive(Clone, Debug)]
pub struct MotionStats {
    pub global_root: Stats,
    pub local_root: Stats,
    pub body: Stats,
}

impl MotionStats {
    pub fn new(global_root: Stats, local_root: Stats, body: Stats) -> Result<Self, MotionError> {
        for (name, s, want) in [
            ("global_root", &global_root, ROOT),
            ("local_root", &local_root, LOCAL_ROOT),
            ("body", &body, BODY),
        ] {
            if s.len() != want {
                return Err(MotionError::Shape(format!("{name}: {} != {want}", s.len())));
            }
        }
        Ok(Self {
            global_root,
            local_root,
            body,
        })
    }

    /// Normalize `[frames, FEATS]` features in place.
    pub fn normalize(&self, feats: &mut [f32]) {
        for r in feats.chunks_exact_mut(FEATS) {
            let (root, body) = r.split_at_mut(ROOT);
            self.global_root.normalize(root);
            self.body.normalize(body);
        }
    }

    /// Unnormalize `[frames, FEATS]` features in place.
    pub fn unnormalize(&self, feats: &mut [f32]) {
        for r in feats.chunks_exact_mut(FEATS) {
            let (root, body) = r.split_at_mut(ROOT);
            self.global_root.unnormalize(root);
            self.body.unnormalize(body);
        }
    }

    /// Normalized global root `[frames, ROOT]` -> normalized local root
    /// `[frames, LOCAL_ROOT]` (`MotionRepBase.global_root_to_local_root`, all
    /// frames valid): heading angular velocity, planar xz velocity, root
    /// height. Finite differences at `FPS`; the last frame repeats the
    /// previous velocity.
    pub fn global_root_to_local_root(&self, root: &[f32]) -> Vec<f32> {
        let n = root.len() / ROOT;
        let mut g = root.to_vec();
        self.global_root.unnormalize(&mut g);
        let frame = |t: usize| &g[t * ROOT..(t + 1) * ROOT];
        let mut out = vec![0f32; n * LOCAL_ROOT];
        for t in 0..n {
            // Velocity of frame t: (t+1) - t; the last valid frame repeats t-1.
            let (a, b) = if t + 1 < n {
                (t, t + 1)
            } else if t > 0 {
                (t - 1, t)
            } else {
                (t, t)
            };
            let (fa, fb) = (frame(a), frame(b));
            let rot_vel = if a == b {
                0.0
            } else {
                let ang = |f: &[f32]| f[4].atan2(f[3]);
                let (aa, ab) = (ang(fa), ang(fb));
                let (ca, sa, cb, sb) = (aa.cos(), aa.sin(), ab.cos(), ab.sin());
                FPS * (sb * ca - cb * sa).atan2(cb * ca + sb * sa)
            };
            let o = &mut out[t * LOCAL_ROOT..(t + 1) * LOCAL_ROOT];
            o[0] = rot_vel;
            o[1] = FPS * (fb[0] - fa[0]);
            o[2] = FPS * (fb[2] - fa[2]);
            o[3] = frame(t)[1];
        }
        self.local_root.normalize(&mut out);
        out
    }
}

/// The DDIM schedule of an `steps`-step sample (`Diffusion.space_timesteps` +
/// `calc_diffusion_vars`, reproduced in f32 in the same op order).
#[derive(Clone, Debug)]
pub struct Schedule {
    /// Base timestep fed to the denoiser's timestep embedding, per step index.
    pub t_map: Vec<u32>,
    /// `alphas_cumprod` per step index.
    acp: Vec<f32>,
}

impl Schedule {
    pub fn new(steps: usize) -> Self {
        let alpha_bar = |t: f64| {
            ((t + 0.008) / 1.008 * core::f64::consts::FRAC_PI_2)
                .cos()
                .powi(2)
        };
        let betas: Vec<f32> = (0..BASE_STEPS)
            .map(|i| {
                let (t1, t2) = (
                    i as f64 / BASE_STEPS as f64,
                    (i + 1) as f64 / BASE_STEPS as f64,
                );
                (1.0 - alpha_bar(t2) / alpha_bar(t1)).min(0.999) as f32
            })
            .collect();
        let mut acp_base = Vec::with_capacity(BASE_STEPS);
        let mut c = 1f32;
        for b in &betas {
            c *= 1.0 - b;
            acp_base.push(c);
        }
        // space_timesteps: round(arange(1000) * stride) clamped to 999 (1000
        // entries; a sample only indexes the first `steps`).
        let stride = (BASE_STEPS - 1) as f32 / (steps.max(2) - 1) as f32;
        let used: Vec<usize> = (0..BASE_STEPS)
            .map(|i| ((i as f32 * stride).round_ties_even() as usize).min(BASE_STEPS - 1))
            .collect();
        // calc_diffusion_vars: betas from consecutive used acp, re-cumprod.
        let mut acp = Vec::with_capacity(BASE_STEPS);
        let (mut prev, mut c) = (1f32, 1f32);
        for &u in &used {
            let a = acp_base[u];
            let beta = 1.0 - a / prev;
            c *= 1.0 - beta;
            acp.push(c.max(1e-9));
            prev = a;
        }
        Self {
            t_map: used[..steps].iter().map(|&u| u as u32).collect(),
            acp: acp[..steps].to_vec(),
        }
    }

    pub fn steps(&self) -> usize {
        self.acp.len()
    }

    /// Deterministic DDIM (eta 0) from step `t` to `t - 1`: `x_t` and the
    /// clean prediction `x0` -> `x_{t-1}` (written into `x_t`).
    pub fn step(&self, t: usize, x_t: &mut [f32], x0: &[f32]) {
        let a = self.acp[t];
        let a_prev = if t == 0 { 1.0 } else { self.acp[t - 1] };
        let recip = 1.0 / a.sqrt();
        let recipm1 = 1.0 / (a / (1.0 - a)).sqrt();
        let (sp, sm) = (a_prev.sqrt(), (1.0 - a_prev).sqrt());
        for (x, &p) in x_t.iter_mut().zip(x0) {
            let eps = (recip * *x - p) / recipm1;
            *x = p * sp + sm * eps;
        }
    }
}

/// Separated classifier-free guidance:
/// `uncond + w_text (text - uncond) + w_constraint (constraint - uncond)`.
/// Without constraints the constraint pass equals the uncond pass, so its
/// term vanishes and callers skip it (`constraint = None`).
pub fn cfg_combine(
    text: &[f32],
    constraint: Option<&[f32]>,
    uncond: &[f32],
    w_text: f32,
    w_constraint: f32,
) -> Vec<f32> {
    let mut out: Vec<f32> = uncond
        .iter()
        .zip(text)
        .map(|(&u, &t)| u + w_text * (t - u))
        .collect();
    if let Some(c) = constraint {
        for ((o, &u), &c) in out.iter_mut().zip(uncond).zip(c) {
            *o += w_constraint * (c - u);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(n: usize) -> Stats {
        Stats::new(&vec![0.0; n], &vec![(1.0 - STATS_EPS).sqrt(); n]).unwrap()
    }

    #[test]
    fn layout_is_369() {
        assert_eq!(FEATS, 369);
        assert_eq!(BODY, 364);
    }

    fn npy(descr: &str, payload: &[u8]) -> Vec<u8> {
        let header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': (3,), }}");
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        let pad = (64 - (10 + header.len() + 1) % 64) % 64;
        let h = format!("{header}{}\n", " ".repeat(pad));
        b.extend_from_slice(&(h.len() as u16).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        b.extend_from_slice(payload);
        b
    }

    #[test]
    fn npy_f32_and_f64() {
        let vals = [1.5, -2.0, 0.25];
        let f4: Vec<u8> = vals
            .iter()
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect();
        let f8: Vec<u8> = vals.iter().flat_map(|&v: &f64| v.to_le_bytes()).collect();
        assert_eq!(parse_npy(&npy("<f4", &f4)).unwrap(), vals);
        assert_eq!(parse_npy(&npy("<f8", &f8)).unwrap(), vals);
        assert!(parse_npy(&npy("<i8", &f8)).is_err());
    }

    /// A root moving at constant velocity with a constant heading has zero
    /// rot-vel, that velocity everywhere (the last frame repeating it), and
    /// its height.
    #[test]
    fn local_root_of_straight_walk() {
        let stats = MotionStats::new(identity(ROOT), identity(LOCAL_ROOT), identity(BODY)).unwrap();
        let n = 4;
        let mut root = Vec::new();
        for t in 0..n {
            root.extend_from_slice(&[0.1 * t as f32, 0.9, 0.05 * t as f32, 1.0, 0.0]);
        }
        let l = stats.global_root_to_local_root(&root);
        for t in 0..n {
            let r = &l[t * LOCAL_ROOT..(t + 1) * LOCAL_ROOT];
            assert!(r[0].abs() < 1e-5);
            assert!(
                (r[1] - 3.0).abs() < 1e-4 && (r[2] - 1.5).abs() < 1e-4,
                "{r:?}"
            );
            assert!((r[3] - 0.9).abs() < 1e-6);
        }
    }

    /// Turning at a constant rate across the +-pi seam still reads as that
    /// rate (atan2 of the angle difference, not a raw subtraction).
    #[test]
    fn rot_vel_wraps() {
        let stats = MotionStats::new(identity(ROOT), identity(LOCAL_ROOT), identity(BODY)).unwrap();
        let step = 0.1f32;
        let mut root = Vec::new();
        for t in 0..3 {
            let a = core::f32::consts::PI - step + step * t as f32;
            root.extend_from_slice(&[0.0, 0.0, 0.0, a.cos(), a.sin()]);
        }
        let l = stats.global_root_to_local_root(&root);
        for t in 0..3 {
            assert!(
                (l[t * LOCAL_ROOT] - FPS * step).abs() < 1e-3,
                "{}",
                l[t * LOCAL_ROOT]
            );
        }
    }

    /// The telescoping re-cumprod reproduces the base table at the mapped
    /// timesteps, and the map spans 0..=999.
    #[test]
    fn schedule_maps_onto_base_table() {
        let s = Schedule::new(100);
        assert_eq!(s.t_map[0], 0);
        assert_eq!(*s.t_map.last().unwrap(), 999);
        assert!(s.acp.windows(2).all(|w| w[1] < w[0]));
        assert!(s.acp[0] > 0.99 && *s.acp.last().unwrap() < 1e-3);
    }

    /// The last step (t = 0, alpha_prev = 1) returns the clean prediction.
    #[test]
    fn ddim_last_step_is_x0() {
        let s = Schedule::new(10);
        let mut x = vec![0.3, -1.2];
        s.step(0, &mut x, &[0.5, 0.25]);
        assert!((x[0] - 0.5).abs() < 1e-6 && (x[1] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn cfg_without_constraints_is_text_guidance() {
        let out = cfg_combine(&[1.0], None, &[0.0], 2.0, 2.0);
        assert_eq!(out, vec![2.0]);
        let out = cfg_combine(&[1.0], Some(&[3.0]), &[0.0], 2.0, 0.5);
        assert_eq!(out, vec![3.5]);
    }
}

/// A decoded motion on `somaskel77` (Kimodo `KimodoMotionRep.inverse` +
/// `output_to_SOMASkeleton77`): local joint rotations relative to the SOMA
/// T-pose in world-aligned axes, hips world positions (meters, Y up, +Z
/// forward) and foot contacts `[L heel, L toe, R heel, R toe]`.
#[derive(Clone, Debug)]
pub struct Motion {
    pub fps: f32,
    pub local: Vec<[M3; 77]>,
    pub root: Vec<V3>,
    pub contacts: Vec<[bool; 4]>,
}

/// Kimodo `cont6d_to_matrix`: Gram-Schmidt on the two stored columns.
fn cont6d(c: &[f32]) -> M3 {
    let x_raw = [c[0] as f64, c[1] as f64, c[2] as f64];
    let y_raw = [c[3] as f64, c[4] as f64, c[5] as f64];
    let x = scale(x_raw, 1.0 / norm(x_raw));
    let z = cross(x, y_raw);
    let z = scale(z, 1.0 / norm(z));
    let y = cross(z, x);
    // Columns x, y, z.
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}

/// Decode normalized `[frames, FEATS]` features.
pub fn decode(stats: &MotionStats, x: &[f32]) -> Motion {
    let mut f = x.to_vec();
    stats.unnormalize(&mut f);
    decode_features(&f)
}

/// Global rotations of one unnormalized feature row.
pub fn row_globals(r: &[f32]) -> [M3; JOINTS] {
    let rot0 = ROOT + JOINTS * 3;
    std::array::from_fn(|j| cont6d(&r[rot0 + j * 6..rot0 + j * 6 + 6]))
}

/// Hips position of one unnormalized feature row: the root's local joint
/// position plus the smooth root (x, z).
pub fn row_root(r: &[f32]) -> V3 {
    [
        (r[ROOT] + r[0]) as f64,
        r[ROOT + 1] as f64,
        (r[ROOT + 2] + r[2]) as f64,
    ]
}

/// Decode unnormalized `[frames, FEATS]` features.
pub fn decode_features(f: &[f32]) -> Motion {
    let n = f.len() / FEATS;
    let contact0 = ROOT + JOINTS * 12;
    let mut local = Vec::with_capacity(n);
    let mut root = Vec::with_capacity(n);
    let mut contacts = Vec::with_capacity(n);
    for t in 0..n {
        let r = &f[t * FEATS..(t + 1) * FEATS];
        let global = row_globals(r);
        let mut l77 = skeleton::RELAXED_HANDS77;
        for j in 0..JOINTS {
            let p = skeleton::PARENTS30[j];
            l77[skeleton::SLICE30[j]] = if p < 0 {
                global[j]
            } else {
                mat_mul(&transpose(&global[p as usize]), &global[j])
            };
        }
        local.push(l77);
        root.push(row_root(r));
        contacts.push([0, 1, 2, 3].map(|k| r[contact0 + k] > 0.5));
    }
    Motion {
        fps: FPS,
        local,
        root,
        contacts,
    }
}

impl Motion {
    pub fn frames(&self) -> usize {
        self.local.len()
    }

    /// Kimodo `fk` on its neutral `somaskel77`: global rotations and joint
    /// positions per frame.
    pub fn fk(&self) -> Vec<([M3; 77], [V3; 77])> {
        self.local
            .iter()
            .zip(&self.root)
            .map(|(l, &r)| {
                let mut g = [[[0.0; 3]; 3]; 77];
                let mut p = [[0.0; 3]; 77];
                for j in 0..77 {
                    let par = skeleton::PARENTS[j];
                    if par < 0 {
                        g[j] = l[j];
                        p[j] = r;
                    } else {
                        let pi = par as usize;
                        g[j] = mat_mul(&g[pi], &l[j]);
                        let off = sub(skeleton::NEUTRAL77[j], skeleton::NEUTRAL77[pi]);
                        p[j] = add(p[pi], mat_vec(&g[pi], off));
                    }
                }
                (g, p)
            })
            .collect()
    }
}
