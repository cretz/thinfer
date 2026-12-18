//! Soft tissue's secondary motion: the bust as a mass on a spring and
//! damper riding the chest, so it lags, overshoots and settles as the body
//! moves instead of following the ribs rigidly. One joint per breast (a
//! plain child of the chest bone, posed per frame), so it moves the same in
//! any glTF viewer.
//!
//! Everything is measured from the body or taken from measurements of real
//! breasts:
//! - the tissue: what the body has over the same body with no bust (the
//!   cup size phenotype at its least), per vertex (its share of the move)
//!   and in volume (each side's closed-mesh volume difference), its mass at
//!   breast tissue's density;
//! - the spring: Cai et al. 2018 (a piecewise mass-spring-damper fitted to
//!   breast free fall): 73.5 N/m displaced up from rest, 658 N/m down;
//! - the damping: ratio 0.215 (a finite element model's free vibration of
//!   an 80B breast), `c = 2 zeta sqrt(k m)` for this breast's mass.

use crate::anny::AnnyData;
use crate::anny::geom::{V3, add, dot, mat_vec, norm, scale, sub};
use crate::anny::model::{Body, Rigid, pose};

/// Breast spring (N/m) displaced up from rest, and down (Cai 2018).
const K_UP: f64 = 73.5;
const K_DOWN: f64 = 658.0;
/// Damping ratio (free vibration of an 80B breast, FE model).
const ZETA: f64 = 0.215;
/// Breast tissue density (kg/m^3): fat 920 and glandular 1040, mostly fat.
const DENSITY: f64 = 950.0;
/// Less tissue than this (kg) per side moves with the chest.
const LEAST_MASS: f64 = 0.04;
/// Integration steps per frame.
const SUBSTEPS: usize = 16;
/// Gravity in the rest frame (Anny, Z up) and in the posed one (Y up).
const G_REST: V3 = [0.0, 0.0, -9.81];
const G_POSED: V3 = [0.0, -9.81, 0.0];

/// One breast's joint.
#[derive(Clone, Debug)]
pub struct Mass {
    /// Its tissue's center (rest, Anny frame) and mass (kg).
    pub center: V3,
    pub mass: f64,
    /// How far (m) it can move from rest: its own radius (a sphere of its
    /// volume).
    reach: f64,
    /// Each vertex's share of the joint's move (vertex, weight).
    share: Vec<(u32, f64)>,
}

/// The bust's rig on a rest body.
#[derive(Clone, Debug)]
pub struct JiggleRig {
    /// The bone the masses ride.
    pub parent: usize,
    pub masses: Vec<Mass>,
}

impl JiggleRig {
    /// The bust of `body`, against `flat` (the same body with no bust).
    /// None when neither side has tissue enough to move.
    pub fn bust(data: &AnnyData, body: &Body, flat: &Body) -> Option<JiggleRig> {
        let parent = data.bone_labels.iter().position(|b| b == "Spine2")?;
        let moved: Vec<f64> = body
            .vertices
            .iter()
            .zip(&flat.vertices)
            .map(|(a, b)| norm(sub(*a, *b)))
            .collect();
        let top = moved.iter().copied().fold(0.0, f64::max);
        if top <= 1e-5 {
            return None;
        }
        let axis = body.heads[parent][0];
        let mut masses = Vec::new();
        for side in [1.0, -1.0] {
            let on = |p: V3| (p[0] - axis) * side > 0.0;
            // The side's volume difference (closed mesh: the divergence
            // theorem over its triangles, the rest of the mesh unmoved).
            let vol = |vs: &[V3]| -> f64 {
                data.tris
                    .iter()
                    .zip(&data.tri_group)
                    .filter(|(t, g)| **g == 0 && on(vs[t[0] as usize]))
                    .map(|(t, _)| {
                        let [a, b, c] = t.map(|v| vs[v as usize]);
                        dot(a, crate::anny::geom::cross(b, c)) / 6.0
                    })
                    .sum()
            };
            let volume = (vol(&body.vertices) - vol(&flat.vertices)).abs();
            let mass = volume * DENSITY;
            if mass < LEAST_MASS {
                continue;
            }
            // Each vertex moves as far as it is tissue: its share the
            // thickness over the thickest.
            let share: Vec<(u32, f64)> = moved
                .iter()
                .enumerate()
                .filter(|&(v, &d)| d > 1e-4 && on(body.vertices[v]))
                .map(|(v, &d)| (v as u32, d / top))
                .collect();
            let wsum: f64 = share.iter().map(|s| s.1).sum();
            let center = share.iter().fold([0.0; 3], |c, &(v, w)| {
                add(c, scale(body.vertices[v as usize], w / wsum))
            });
            let reach = (3.0 * volume / (4.0 * std::f64::consts::PI)).cbrt();
            masses.push(Mass {
                center,
                mass,
                reach,
                share,
            });
        }
        (!masses.is_empty()).then_some(JiggleRig { parent, masses })
    }

    /// The joints' rest poses (Anny frame): unturned, at the tissue centers.
    pub fn rest(&self) -> Vec<Rigid> {
        self.masses
            .iter()
            .map(|m| Rigid {
                r: crate::anny::geom::I3,
                t: m.center,
            })
            .collect()
    }

    /// Reweight `skin` (the body's) onto the joints, numbered from `first`:
    /// each vertex gives its share to its breast's joint, the rest of its
    /// weights scaled down to make room.
    pub fn skin(&self, skin: &mut [Vec<(u32, f32)>], first: u32) {
        for (j, m) in self.masses.iter().enumerate() {
            for &(v, w) in &m.share {
                give(&mut skin[v as usize], first + j as u32, w);
            }
        }
    }

    /// The same for a layer on the body (clothing over the bust moves with
    /// it): each vertex's share its anchors' blend of the body's.
    pub fn skin_anchored(
        &self,
        anchor: &[Vec<(u32, f64)>],
        skin: &mut [Vec<(u32, f32)>],
        first: u32,
    ) {
        for (j, m) in self.masses.iter().enumerate() {
            let share: std::collections::HashMap<u32, f64> = m.share.iter().copied().collect();
            for (a, s) in anchor.iter().zip(skin.iter_mut()) {
                let on: f64 = a.iter().map(|&(_, w)| w).sum();
                if on <= 0.0 {
                    continue;
                }
                let w: f64 = a
                    .iter()
                    .map(|&(v, w)| share.get(&v).copied().unwrap_or(0.0) * w)
                    .sum::<f64>()
                    / on;
                if w > 1e-4 {
                    give(s, first + j as u32, w);
                }
            }
        }
    }

    /// The joints' posed world poses (posed space, [`pose`]'s) per frame of
    /// a clip at `fps`: each mass pulled toward where the chest carries its
    /// rest place, by the spring (stiffer below rest than above), the
    /// damper and gravity less the spring's preload at rest (turned with
    /// the chest: upside down the bust hangs the other way).
    pub fn animate(
        &self,
        data: &AnnyData,
        body: &Body,
        frames: &[Vec<Rigid>],
        fps: f32,
    ) -> Vec<Vec<Rigid>> {
        let dt = 1.0 / (fps.max(1.0) as f64 * SUBSTEPS as f64);
        let chest: Vec<Rigid> = frames
            .iter()
            .map(|d| pose(data, body, d).1[self.parent])
            .collect();
        let mut state: Vec<Option<(V3, V3)>> = vec![None; self.masses.len()];
        let mut peak = vec![0.0f64; self.masses.len()];
        let mut out = Vec::with_capacity(frames.len());
        for f in 0..chest.len() {
            let (now, next) = (&chest[f], &chest[(f + 1).min(chest.len() - 1)]);
            let mut poses = Vec::with_capacity(self.masses.len());
            for (m, st) in self.masses.iter().zip(state.iter_mut()) {
                let a0 = now.apply(m.center);
                let a1 = next.apply(m.center);
                let anchor_v = scale(sub(a1, a0), 1.0 / (dt * SUBSTEPS as f64));
                let (mut x, mut v) = st.unwrap_or((a0, anchor_v));
                // Gravity less the preload holding the rest shape up, in
                // the chest's turn.
                let lift = sub(G_POSED, mat_vec(&now.r, G_REST));
                let up = mat_vec(&now.r, [0.0, 0.0, 1.0]);
                for s in 0..SUBSTEPS {
                    let t = s as f64 / SUBSTEPS as f64;
                    let a = add(a0, scale(sub(a1, a0), t));
                    let off = sub(x, a);
                    let k = if dot(off, up) >= 0.0 { K_UP } else { K_DOWN };
                    let c = 2.0 * ZETA * (k * m.mass).sqrt();
                    let acc = add(
                        scale(
                            add(scale(off, -k), scale(sub(v, anchor_v), -c)),
                            1.0 / m.mass,
                        ),
                        lift,
                    );
                    v = add(v, scale(acc, dt));
                    x = add(x, scale(v, dt));
                    // Tissue stretches no further than its own size.
                    let off = sub(x, a);
                    let d = norm(off);
                    if d > m.reach {
                        x = add(a, scale(off, m.reach / d));
                        let n = scale(off, 1.0 / d);
                        let out_v = dot(sub(v, anchor_v), n).max(0.0);
                        v = sub(v, scale(n, out_v));
                    }
                }
                *st = Some((x, v));
                let i = poses.len();
                peak[i] = peak[i].max(norm(sub(x, a1)));
                poses.push(Rigid { r: now.r, t: x });
            }
            out.push(poses);
        }
        tracing::info!(target: "thinfer::diag",
            peak_mm = ?peak.iter().map(|p| (p * 1000.0).round()).collect::<Vec<_>>(),
            "bust swing");
        out
    }
}

/// Give `joint` the share `w` of a vertex's skin, the rest scaled to make room.
fn give(s: &mut Vec<(u32, f32)>, joint: u32, w: f64) {
    let keep = (1.0 - w) as f32;
    s.iter_mut().for_each(|x| x.1 *= keep);
    s.push((joint, w as f32));
    s.retain(|x| x.1 > 1e-4);
}
