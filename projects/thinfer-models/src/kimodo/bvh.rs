//! BVH export of a motion (Kimodo `motion_to_bvh`, default BONES-SEED rest
//! pose): a `Root` wrapper at the origin over the `somaskel77` hierarchy,
//! centimeters, ZYX rotation channels (degrees), leaf joints without End
//! Site, values rounded to 6 decimals.

use std::fmt::Write;

use super::motion::Motion;
use super::skeleton::{BVH_NEUTRAL77, JOINT_NAMES, PARENTS, TPOSE_OFFSETS77};
use crate::anny::geom::{M3, mat_mul, transpose};

const JOINTS: usize = 77;
const ROOT_CHANNELS: &str =
    "CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation";
const JOINT_CHANNELS: &str = "CHANNELS 3 Zrotation Yrotation Xrotation";
/// Meters -> centimeters (the BONES-SEED BVH scale).
const CM: f64 = 100.0;

fn children(j: usize) -> impl Iterator<Item = usize> {
    (0..JOINTS).filter(move |&c| PARENTS[c] == j as i8)
}

/// Python `round(v, 6)` printed as Python prints a float.
fn num(v: f64) -> String {
    let r = (v * 1e6).round() / 1e6;
    let s = format!("{r}");
    if s.contains(['.', 'e', 'N', 'i']) {
        s
    } else {
        format!("{s}.0")
    }
}

/// Intrinsic Z-Y-X Euler angles (degrees) of `r = Rz Ry Rx`.
fn euler_zyx(r: &M3) -> [f64; 3] {
    let y = (-r[2][0]).clamp(-1.0, 1.0).asin();
    let (z, x) = if r[2][0].abs() < 1.0 - 1e-9 {
        (r[1][0].atan2(r[0][0]), r[2][1].atan2(r[2][2]))
    } else {
        // Gimbal lock: fold the roll into the yaw.
        ((-r[0][1]).atan2(r[1][1]), 0.0)
    };
    [z, y, x].map(f64::to_degrees)
}

/// Local rotations re-expressed against the BVH rest pose
/// (`from_standard_tpose`: each global rotation times its offset).
fn bvh_locals(local: &[M3; JOINTS]) -> [M3; JOINTS] {
    let mut g = [[[0.0; 3]; 3]; JOINTS];
    for j in 0..JOINTS {
        g[j] = match usize::try_from(PARENTS[j]) {
            Ok(p) => mat_mul(&g[p], &local[j]),
            Err(_) => local[j],
        };
    }
    let shifted: Vec<M3> = (0..JOINTS)
        .map(|j| mat_mul(&g[j], &TPOSE_OFFSETS77[j]))
        .collect();
    std::array::from_fn(|j| match usize::try_from(PARENTS[j]) {
        Ok(p) => mat_mul(&transpose(&shifted[p]), &shifted[j]),
        Err(_) => shifted[j],
    })
}

/// The motion as BVH text.
pub fn to_bvh(motion: &Motion) -> String {
    let mut s = String::from("HIERARCHY\nROOT Root\n{\n  OFFSET 0.0 0.0 0.0\n");
    let _ = writeln!(s, "  {ROOT_CHANNELS}");
    joint(&mut s, 0, 1);
    s.push_str("}\nMOTION\n");
    let _ = writeln!(s, "Frames: {}", motion.frames());
    let _ = writeln!(s, "Frame Time: {}", 1.0 / motion.fps as f64);
    let order = depth_first(0);
    for (local, root) in motion.local.iter().zip(&motion.root) {
        let locals = bvh_locals(local);
        let mut line = String::from("0.0 0.0 0.0 0.0 0.0 0.0 ");
        for &j in &order {
            if j == 0 {
                for v in root {
                    line.push_str(&num(v * CM));
                    line.push(' ');
                }
            }
            for a in euler_zyx(&locals[j]) {
                line.push_str(&num(a));
                line.push(' ');
            }
        }
        s.push_str(&line);
        s.push('\n');
    }
    s
}

fn depth_first(j: usize) -> Vec<usize> {
    let mut out = vec![j];
    for c in children(j) {
        out.extend(depth_first(c));
    }
    out
}

fn joint(s: &mut String, j: usize, depth: usize) {
    let pad = "  ".repeat(depth);
    let _ = writeln!(s, "{pad}JOINT {}\n{pad}{{", JOINT_NAMES[j]);
    let offset = match usize::try_from(PARENTS[j]) {
        Ok(p) => {
            std::array::from_fn::<f64, 3, _>(|k| (BVH_NEUTRAL77[j][k] - BVH_NEUTRAL77[p][k]) * CM)
        }
        // The hips sit at the origin of the rest pose: a nominal 1 m keeps
        // the hierarchy non-degenerate (as Kimodo does).
        Err(_) if BVH_NEUTRAL77[j] == [0.0; 3] => [0.0, CM, 0.0],
        Err(_) => BVH_NEUTRAL77[j].map(|v| v * CM),
    };
    let _ = writeln!(
        s,
        "{pad}  OFFSET {} {} {}",
        num(offset[0]),
        num(offset[1]),
        num(offset[2])
    );
    let channels = if j == 0 {
        ROOT_CHANNELS
    } else {
        JOINT_CHANNELS
    };
    let _ = writeln!(s, "{pad}  {channels}");
    for c in children(j) {
        joint(s, c, depth + 1);
    }
    let _ = writeln!(s, "{pad}}}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anny::geom::I3;

    /// `euler_zyx` inverts `Rz Ry Rx`.
    #[test]
    fn euler_round_trip() {
        let rot = |axis: usize, deg: f64| -> M3 {
            let (s, c) = deg.to_radians().sin_cos();
            let mut m = I3;
            let (a, b) = match axis {
                0 => (1, 2),
                1 => (2, 0),
                _ => (0, 1),
            };
            m[a][a] = c;
            m[b][b] = c;
            m[a][b] = -s;
            m[b][a] = s;
            m
        };
        let (z, y, x) = (30.0, -50.0, 120.0);
        let r = mat_mul(&mat_mul(&rot(2, z), &rot(1, y)), &rot(0, x));
        let e = euler_zyx(&r);
        for (g, w) in e.iter().zip([z, y, x]) {
            assert!((g - w).abs() < 1e-9, "{e:?}");
        }
    }

    #[test]
    fn numbers_print_like_python() {
        assert_eq!(num(1.0), "1.0");
        assert_eq!(num(-0.0), "-0.0");
        assert_eq!(num(12.3456789), "12.345679");
    }
}
