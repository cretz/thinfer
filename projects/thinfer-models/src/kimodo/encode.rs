//! Motion -> Kimodo features (`KimodoMotionRep.__call__`, unnormalized): the
//! smooth root (multigrid ADMM smoothing of the hips path), heading from
//! the hips, joint positions relative to the smooth root, global rotations
//! (6D), velocities and detected foot contacts. Multi-prompt generation
//! re-encodes every corrected segment, and its transitions read the
//! encoded frames back.

use super::band;
use super::motion::{FEATS, JOINTS, Motion, ROOT};
use super::skeleton::{NEUTRAL77, PARENTS30, SLICE30};
use crate::anny::geom::{M3, V3, add, mat_mul, mat_vec, norm, scale, sub};

/// `somaskel30` hips (`hip_joint_names`: right, left).
const RIGHT_LEG: usize = 26;
const LEFT_LEG: usize = 22;
/// `[LeftFoot, LeftToeBase, RightFoot, RightToeBase]`.
const FEET: [usize; 4] = [24, 25, 28, 29];
/// `foot_detect_from_pos_and_vel` thresholds (m/s, m).
const CONTACT_SPEED: f64 = 0.15;
const CONTACT_HEIGHT: f64 = 0.10;
/// `get_smooth_root_pos`: the smooth root stays within this of the hips.
const SMOOTH_MARGIN: f64 = 0.06;
const SMOOTH_ITERS: usize = 500;
const SMOOTH_OVERRELAX: f64 = 1.8;

fn parent(j: usize) -> Option<usize> {
    usize::try_from(PARENTS30[j]).ok()
}

/// Neutral offset of `j` from its parent.
fn offset(j: usize) -> V3 {
    let p = parent(j).expect("non-root");
    sub(NEUTRAL77[SLICE30[j]], NEUTRAL77[SLICE30[p]])
}

/// Joint positions from global rotations and the hips position
/// (`joints_from_global_rots`).
pub fn joints_from_globals(global: &[M3; JOINTS], root: V3) -> [V3; JOINTS] {
    let mut p = [[0.0; 3]; JOINTS];
    p[0] = root;
    for j in 1..JOINTS {
        let par = parent(j).unwrap();
        p[j] = add(p[par], mat_vec(&global[par], offset(j)));
    }
    p
}

/// Global rotations of one frame's local rotations.
pub fn globals(local: &[M3; JOINTS]) -> [M3; JOINTS] {
    let mut g = *local;
    for j in 1..JOINTS {
        g[j] = mat_mul(&g[parent(j).unwrap()], &local[j]);
    }
    g
}

/// Facing angle about +Y from the hips (`compute_heading_angle`).
pub fn heading_angle(pos: &[V3; JOINTS]) -> f64 {
    let d = sub(pos[RIGHT_LEG], pos[LEFT_LEG]);
    d[2].atan2(-d[0])
}

/// Per-frame velocities at `fps`; the last frame repeats the one before.
fn velocities(pos: &[[V3; JOINTS]], fps: f64) -> Vec<[V3; JOINTS]> {
    let n = pos.len();
    (0..n)
        .map(|t| {
            let (a, b) = match n {
                1 => (0, 0),
                _ if t + 1 < n => (t, t + 1),
                _ => (t - 1, t),
            };
            std::array::from_fn(|j| scale(sub(pos[b][j], pos[a][j]), fps))
        })
        .collect()
}

/// `foot_detect_from_pos_and_vel`: `[L foot, L toe, R foot, R toe]` slow
/// and low.
pub fn foot_contacts(pos: &[[V3; JOINTS]], fps: f64) -> Vec<[bool; 4]> {
    velocities(pos, fps)
        .iter()
        .zip(pos)
        .map(|(v, p)| FEET.map(|j| norm(v[j]) < CONTACT_SPEED && p[j][1] < CONTACT_HEIGHT))
        .collect()
}

/// `get_smooth_root_pos`: the hips path with x/z smoothed, y kept.
pub fn smooth_root(root: &[V3]) -> Vec<V3> {
    let xz: Vec<[f64; 2]> = root.iter().map(|r| [r[0], r[2]]).collect();
    smooth_signal(&xz)
        .iter()
        .zip(root)
        .map(|(s, r)| [s[0], r[1], s[1]])
        .collect()
}

/// `smooth_signal`: coarse-to-fine ADMM smoothing (every point within
/// `SMOOTH_MARGIN` of the input, minimal acceleration). Matches the
/// reference's last pass too, whose "interpolate to the next level" at step
/// 1 extrapolates the final frame and averages each frame with the next.
fn smooth_signal(x: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = x.len();
    if n < 5 {
        return x.to_vec();
    }
    let mean = x
        .iter()
        .fold([0.0; 2], |a, v| [a[0] + v[0], a[1] + v[1]])
        .map(|s| s / n as f64);
    let mut xs = vec![mean; n];
    let levels = ((n as f64).log2().floor() as i64 - 4).max(1);
    let mut step = 1usize << levels;
    loop {
        let idx: Vec<usize> = (0..n).step_by(step).collect();
        let targets: Vec<[f64; 2]> = idx.iter().map(|&i| x[i]).collect();
        let start: Vec<[f64; 2]> = idx.iter().map(|&i| xs[i]).collect();
        for (&i, v) in idx.iter().zip(admm_smooth(&targets, &start)) {
            xs[i] = v;
        }
        let next = step / 2;
        let inter: Vec<usize> = (next..n).step_by(step).collect();
        let mut m = inter.len();
        if m == idx.len() {
            let (l, p) = (xs[idx[idx.len() - 1]], xs[idx[idx.len() - 2]]);
            xs[inter[m - 1]] = [l[0] + (l[0] - p[0]) / 2.0, l[1] + (l[1] - p[1]) / 2.0];
            m -= 1;
        }
        let mids: Vec<[f64; 2]> = (0..m)
            .map(|k| {
                let (a, b) = (xs[idx[k]], xs[idx[k + 1]]);
                [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]
            })
            .collect();
        for (&i, v) in inter.iter().zip(mids) {
            xs[i] = v;
        }
        if step == 1 {
            break;
        }
        step /= 2;
    }
    xs
}

/// `TrajectorySmoother.smooth` (no position weight, margins everywhere).
fn admm_smooth(targets: &[[f64; 2]], start: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = targets.len();
    let mut m: band::Band = vec![[0.0; 3]; n];
    for i in 1..n.saturating_sub(1) {
        band::add_outer(&mut m, &[(i - 1, -1.0), (i, 2.0), (i + 1, -1.0)], 1.0);
    }
    let diag_max = m.iter().map(|r| r[0].abs()).fold(0.0, f64::max);
    let rho = 0.25 * diag_max.sqrt();
    for r in m.iter_mut() {
        r[0] += rho;
    }
    let chol = band::cholesky(&m);
    let mut x = start.to_vec();
    let mut z = vec![[0.0; 2]; n];
    let mut u = vec![[0.0; 2]; n];
    for _ in 0..SMOOTH_ITERS {
        for i in 0..n {
            let d = [
                x[i][0] + u[i][0] - targets[i][0],
                x[i][1] + u[i][1] - targets[i][1],
            ];
            let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
            let s = if len > SMOOTH_MARGIN {
                SMOOTH_MARGIN / len
            } else {
                1.0
            };
            z[i] = [targets[i][0] + d[0] * s, targets[i][1] + d[1] * s];
        }
        for i in 0..n {
            for c in 0..2 {
                u[i][c] += SMOOTH_OVERRELAX * (x[i][c] - z[i][c]);
            }
        }
        for c in 0..2 {
            let mut r: Vec<f64> = (0..n).map(|i| rho * (z[i][c] - u[i][c])).collect();
            band::solve(&chol, &mut r);
            for (xi, v) in x.iter_mut().zip(r) {
                xi[c] = v;
            }
        }
    }
    x
}

/// `[frames, FEATS]` unnormalized features of a motion (its `somaskel30`
/// joints; the 77-joint hands are not modeled).
pub fn encode(motion: &Motion) -> Vec<f32> {
    let n = motion.frames();
    let global: Vec<[M3; JOINTS]> = motion
        .local
        .iter()
        .map(|l| globals(&std::array::from_fn(|j| l[SLICE30[j]])))
        .collect();
    let pos: Vec<[V3; JOINTS]> = global
        .iter()
        .zip(&motion.root)
        .map(|(g, &r)| joints_from_globals(g, r))
        .collect();
    let smooth = smooth_root(&motion.root);
    let fps = motion.fps as f64;
    let vel = velocities(&pos, fps);
    let contacts = foot_contacts(&pos, fps);
    let mut out = Vec::with_capacity(n * FEATS);
    for t in 0..n {
        let s = smooth[t];
        let h = heading_angle(&pos[t]);
        out.extend([s[0], s[1], s[2], h.cos(), h.sin()].map(|v| v as f32));
        let reference = [s[0], 0.0, s[2]];
        for p in &pos[t] {
            out.extend(sub(*p, reference).map(|v| v as f32));
        }
        for g in &global[t] {
            out.extend(cont6d(g).map(|v| v as f32));
        }
        for v in &vel[t] {
            out.extend(v.map(|v| v as f32));
        }
        out.extend(contacts[t].map(|c| if c { 1.0 } else { 0.0 }));
    }
    debug_assert_eq!(out.len(), n * FEATS);
    out
}

/// `matrix_to_cont6d`: the first two columns.
pub fn cont6d(m: &M3) -> [f64; 6] {
    [m[0][0], m[1][0], m[2][0], m[0][1], m[1][1], m[2][1]]
}

/// `translate_2d`: shift the smooth root of `[frames, FEATS]` features on
/// the ground plane.
pub fn translate_2d(feats: &mut [f32], dx: f32, dz: f32) {
    for r in feats.chunks_exact_mut(FEATS) {
        r[0] += dx;
        r[2] += dz;
    }
}

/// The ground-plane smooth root of a feature row.
pub fn smooth_root_2d(row: &[f32]) -> [f32; 2] {
    debug_assert!(row.len() >= ROOT);
    [row[0], row[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A straight path is its own smooth root (within the margin).
    #[test]
    fn straight_path_stays() {
        let root: Vec<V3> = (0..90)
            .map(|t| [0.02 * t as f64, 0.9, 0.01 * t as f64])
            .collect();
        let s = smooth_root(&root);
        for (a, b) in s.iter().zip(&root) {
            assert!(norm(sub(*a, *b)) < SMOOTH_MARGIN + 0.02, "{a:?} {b:?}");
            assert_eq!(a[1], b[1]);
        }
    }
}
