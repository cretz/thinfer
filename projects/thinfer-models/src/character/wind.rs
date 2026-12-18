//! A steady wind for the secondary motion (loose hair, a ponytail, a
//! skirt): the air's velocity in the posed space [`pose`] returns, set
//! by a speed and the heading it blows from, taken against the way the
//! character faces in a clip's first frame (so "from the front" stays the
//! face's side whatever the clip's world).
//!
//! The hair's chains take it into their drag (they settle to the air's
//! velocity, not to still air); a skirt, hanging at rest from its hinges,
//! takes the wind's push against its weight (see [`Wind::cloth_lean`]).

use serde::{Deserialize, Serialize};

use crate::anny::AnnyData;
use crate::anny::geom::{V3, add, dot, mat_vec, norm, scale, sub};
use crate::anny::model::{Body, Rigid, pose};

/// Air's density at sea level (kg/m^3).
const AIR: f64 = 1.2;
/// A cylinder's drag coefficient across the flow (subcritical Reynolds
/// numbers, which a skirt in a breeze is at).
const CYLINDER_CD: f64 = 1.2;
/// A flat plate's drag coefficient broadside to the flow.
const PLATE_CD: f64 = 1.17;
/// A light dress fabric's areal density (kg/m^2): cotton lawn to poplin
/// run 0.08 to 0.15. A garment's own when it gives none.
pub const LIGHT_FABRIC: f64 = 0.12;
/// Gravity (m/s^2).
const G: f64 = 9.81;
/// The roughness length (m) of open level ground with short grass
/// (Davenport's "open" class, as WMO tabulates it): how turbulent the wind
/// is near the ground.
const Z0: f64 = 0.03;
/// Up in the posed space (Kimodo's world, Y up).
const UP: V3 = [0.0, 1.0, 0.0];

/// A steady wind.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Wind {
    /// Speed (m/s): 3 a light breeze, 6 a moderate one, 10 a strong one.
    pub speed: f64,
    /// Where it blows from (degrees about up, from the character's front:
    /// 0 in the face, 90 from the character's left, 180 from behind).
    #[serde(default)]
    pub from: f64,
}

/// The air (m/s, posed space) at each of `frames` frames at `fps`: the mean
/// `mean` gusting as a wind does at `height` (m) above the ground. Along
/// and across the wind, turbulence of the Kaimal spectrum
/// `S(f) = 4 sigma^2 (L/U) / (1 + 6 f L/U)^(5/3)` (IEC 61400-1 ed. 3: scale
/// parameter 0.7 z below 60 m, length scales 8.1 and 2.7 times it, the
/// across-wind deviation 0.8 the along-wind's), the along-wind deviation
/// the log law's `U / ln(z / z0)`. Summed from cosines at the frequencies a
/// clip resolves (multiples of one over its length, up to half its frame
/// rate), their phases drawn from `seed`.
pub fn gusts(mean: V3, height: f64, frames: usize, fps: f32, seed: u64) -> Vec<V3> {
    let level = sub(mean, scale(UP, dot(mean, UP)));
    let u = norm(level);
    let fps = fps.max(1.0) as f64;
    if u <= 0.0 || frames < 2 {
        return vec![mean; frames];
    }
    let along = scale(level, 1.0 / u);
    let across = [
        UP[1] * along[2] - UP[2] * along[1],
        UP[2] * along[0] - UP[0] * along[2],
        UP[0] * along[1] - UP[1] * along[0],
    ];
    let z = height.max(2.0 * Z0);
    let sigma_u = u / (z / Z0).ln();
    let scale_param = 0.7 * z;
    let kaimal = |f: f64, sigma: f64, l: f64| {
        4.0 * sigma * sigma * (l / u) / (1.0 + 6.0 * f * l / u).powf(5.0 / 3.0)
    };
    let df = fps / frames as f64;
    let mut state = seed;
    let mut phase = || {
        // splitmix64
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        std::f64::consts::TAU * (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let waves: Vec<(f64, f64, f64, f64, f64)> = (1..=frames / 2)
        .map(|k| {
            let f = k as f64 * df;
            let a_u = (2.0 * kaimal(f, sigma_u, 8.1 * scale_param) * df).sqrt();
            let a_v = (2.0 * kaimal(f, 0.8 * sigma_u, 2.7 * scale_param) * df).sqrt();
            (f, a_u, phase(), a_v, phase())
        })
        .collect();
    (0..frames)
        .map(|i| {
            let t = i as f64 / fps;
            let (mut du, mut dv) = (0.0, 0.0);
            for &(f, a_u, p_u, a_v, p_v) in &waves {
                let w = std::f64::consts::TAU * f * t;
                du += a_u * (w + p_u).cos();
                dv += a_v * (w + p_v).cos();
            }
            add(mean, add(scale(along, du), scale(across, dv)))
        })
        .collect()
}

/// A hinged cloth panel swinging through still air: the drag on it over
/// its moment of inertia, per unit length and squared swing rate (`phi'' =
/// -k L phi' |phi'|`). Each strip `s` down a panel of length `L` moves at
/// `s phi'` against drag `rho Cd s^2 phi'^2 / 2` per area; its torque over
/// the panel's `sigma L^3 / 3` gives `k = 3 rho Cd / (8 sigma)`, for
/// cloth of areal density `areal` (sigma, kg/m^2).
pub fn panel_drag(areal: f64) -> f64 {
    3.0 * AIR * PLATE_CD / (8.0 * areal)
}

impl Wind {
    /// The air's velocity (m/s, posed space) for a clip whose first frame
    /// is `first`.
    pub fn air(&self, data: &AnnyData, body: &Body, first: &[Rigid]) -> V3 {
        let Some(hips) = data.bone_labels.iter().position(|b| b == "Hips") else {
            return [0.0; 3];
        };
        let (_, tr) = pose(data, body, first);
        // The hips' front (Anny's -Y), level.
        let f = mat_vec(&tr[hips].r, [0.0, -1.0, 0.0]);
        let f = sub(f, scale(UP, dot(f, UP)));
        let n = norm(f);
        if n < 1e-9 || self.speed <= 0.0 {
            return [0.0; 3];
        }
        let front = scale(f, 1.0 / n);
        // The character's left: up x front in a right-handed Y-up space.
        let left = [
            UP[1] * front[2] - UP[2] * front[1],
            UP[2] * front[0] - UP[0] * front[2],
            UP[0] * front[1] - UP[1] * front[0],
        ];
        let (s, c) = self.from.to_radians().sin_cos();
        // Blowing from `from`: toward the opposite side.
        let toward = [
            -(front[0] * c + left[0] * s),
            -(front[1] * c + left[1] * s),
            -(front[2] * c + left[2] * s),
        ];
        scale(toward, self.speed)
    }

    /// The air's velocity (m/s) in the rest frame (Anny's: Z up, the
    /// character facing -Y, its left +X).
    pub fn rest_air(&self) -> V3 {
        if self.speed <= 0.0 {
            return [0.0; 3];
        }
        let (s, c) = self.from.to_radians().sin_cos();
        // Blowing from `from`: toward the opposite side.
        [-s * self.speed, c * self.speed, 0.0]
    }

    /// The acceleration air moving at `rel` (m/s, relative to the cloth)
    /// gives cloth of areal density `areal` (kg/m^2) whose unit normal is
    /// `n`: the pressure on a flat plate, `rho Cd (v.n)|v.n| / 2` along the
    /// normal, over the cloth's areal density.
    pub fn fabric_push(rel: V3, n: V3, areal: f64) -> V3 {
        let vn = dot(rel, n);
        scale(n, 0.5 * AIR * PLATE_CD * vn * vn.abs() / areal)
    }

    /// How far a hanging skirt leans downwind under air velocity `air`:
    /// the tangent of its lean off straight down. The skirt is a tube of
    /// fabric across the flow; the drag on its frontal area (its diameter
    /// times its length) against the weight of its cloth (pi times that)
    /// gives `tan = rho Cd v^2 / (2 pi sigma g)`, the same for every
    /// sector of it, along the wind; sigma is the cloth's `areal` density.
    pub fn cloth_lean(air: V3, areal: f64) -> V3 {
        let v = norm(sub(air, scale(UP, dot(air, UP))));
        if v < 1e-9 {
            return [0.0; 3];
        }
        let tan = AIR * CYLINDER_CD * v * v / (2.0 * std::f64::consts::PI * areal * G);
        scale(air, tan / v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gusts_keep_the_mean_and_the_log_law_deviation() {
        // A minute at 30 fps, 6 m/s along +x at a meter up.
        let mean = [6.0, 0.0, 0.0];
        let air = gusts(mean, 1.0, 1800, 30.0, 7);
        assert_eq!(air.len(), 1800);
        let n = air.len() as f64;
        let avg: V3 = air.iter().fold([0.0; 3], |a, v| add(a, scale(*v, 1.0 / n)));
        let sd = |k: usize| (air.iter().map(|v| (v[k] - avg[k]).powi(2)).sum::<f64>() / n).sqrt();
        let sigma = 6.0 / (1.0 / Z0).ln();
        // The minute resolves most of the spectrum's variance (its longest
        // gusts are cut), none of it vertical.
        assert!((avg[0] - 6.0).abs() < 0.5 * sigma, "{avg:?}");
        assert!(
            sd(0) > 0.5 * sigma && sd(0) < 1.1 * sigma,
            "{} vs {sigma}",
            sd(0)
        );
        assert!(sd(2) > 0.3 * sigma, "across: {}", sd(2));
        assert!(sd(1) < 1e-9, "vertical: {}", sd(1));
        // Still air stays still.
        assert!(
            gusts([0.0; 3], 1.0, 10, 30.0, 7)
                .iter()
                .all(|v| norm(*v) == 0.0)
        );
    }
}
