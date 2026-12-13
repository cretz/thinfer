//! Kimodo multi-prompt generation (`_multiprompt` with post-processing, as
//! Kimodo's CLI runs every prompt): one segment per sentence, sampled one
//! after another. Each later segment re-samples the previous segment's last
//! [`TRANSITION_FRAMES`] frames, held by full-body + hand/foot constraints
//! (moved to the origin), so the junction stays continuous. Waypoints (the
//! hips' ground position at given frames, Kimodo `Root2DConstraintSet`) join
//! the same guide. Every segment is corrected (`Motion::correct`, transition
//! frames and waypoints pinned) and re-encoded before the next one reads it.
//!
//! The GPU sampling sits between [`Timeline::begin`] and
//! [`Timeline::commit`]; everything here is host math.

use std::collections::BTreeMap;

use super::correct::{Pin, Pins};
use super::encode::{
    cont6d, encode, heading_angle, joints_from_globals, smooth_root_2d, translate_2d,
};
use super::motion::{
    FEATS, JOINTS, Motion, MotionStats, ROOT, decode_features, row_globals, row_root,
};
use super::skeleton::PARENTS30;
use crate::anny::geom::{I3, M3, mat_mul, transpose};

/// Frames of the previous segment each later one re-samples.
pub const TRANSITION_FRAMES: usize = 5;
/// `somaskel30` LeftHand, RightHand, LeftFoot, RightFoot: the end-effector
/// rotations a transition also holds.
const EFFECTORS: [usize; 4] = [13, 19, 24, 28];

/// What the denoiser sees besides the text.
#[derive(Clone, Debug)]
pub struct Guide {
    /// Normalized `[frames, FEATS]` given values (only masked cells matter).
    pub observed: Vec<f32>,
    /// `[frames, FEATS]` 1 where a value is given.
    pub mask: Vec<f32>,
}

/// One segment to sample.
#[derive(Clone, Debug)]
pub struct Segment {
    pub frames: usize,
    /// Facing of the first frame (radians about +Y; 0 faces +Z).
    pub heading: f32,
    pub guide: Option<Guide>,
}

#[derive(Default)]
pub struct Timeline {
    /// Committed unnormalized features.
    feats: Vec<f32>,
    pending: Option<Pending>,
}

struct Pending {
    shift: [f32; 2],
    pins: Pins,
}

impl Timeline {
    pub fn new() -> Self {
        Self::default()
    }

    /// Start the next segment of `frames` new frames; `waypoints` pin the
    /// hips' ground position (world x, z in meters; Kimodo `Root2D`) on
    /// frames of this segment (0 = its first new frame).
    pub fn begin(
        &mut self,
        frames: usize,
        stats: &MotionStats,
        waypoints: &[(usize, [f32; 2])],
    ) -> Segment {
        let have = self.feats.len() / FEATS;
        let k = if have > TRANSITION_FRAMES {
            TRANSITION_FRAMES
        } else {
            0
        };
        let total = k + frames;
        let mut pins = Pins {
            local: vec![[I3; JOINTS]; total],
            root: vec![[0.0; 3]; total],
            frames: BTreeMap::new(),
        };
        if k == 0 && waypoints.is_empty() {
            self.pending = Some(Pending {
                shift: [0.0; 2],
                pins: Pins::none(),
            });
            return Segment {
                frames,
                heading: 0.0,
                guide: None,
            };
        }
        let last = self.feats.split_off((have - k) * FEATS);
        let mut observed = vec![0f32; total * FEATS];
        let mut mask = vec![false; total * FEATS];
        for &(f, [x, z]) in waypoints.iter().filter(|(f, _)| *f < frames) {
            let t = k + f;
            for (c, v) in [(0, x), (2, z)] {
                observed[t * FEATS + c] = v;
                mask[t * FEATS + c] = true;
            }
            pins.root[t] = [x as f64, 0.0, z as f64];
            pins.frames.entry(t).or_default().push(Pin::Root);
        }
        let mut heading = 0.0;
        for (f, row) in last.chunks_exact(FEATS).enumerate() {
            let global = row_globals(row);
            let root = row_root(row);
            let pos = joints_from_globals(&global, root);
            let [sx, sz] = smooth_root_2d(row).map(|v| v as f64);
            let h = heading_angle(&pos);
            if f == 0 {
                heading = h as f32;
            }
            let o = &mut observed[f * FEATS..(f + 1) * FEATS];
            let m = &mut mask[f * FEATS..(f + 1) * FEATS];
            let mut put = |c: usize, v: f64| {
                o[c] = v as f32;
                m[c] = true;
            };
            put(0, sx);
            put(2, sz);
            put(1, pos[0][1]);
            put(3, h.cos());
            put(4, h.sin());
            for (j, p) in pos.iter().enumerate() {
                for (k, v) in [p[0] - sx, p[1], p[2] - sz].into_iter().enumerate() {
                    put(ROOT + 3 * j + k, v);
                }
            }
            for &j in &EFFECTORS {
                for (k, v) in cont6d(&global[j]).into_iter().enumerate() {
                    put(ROOT + 3 * JOINTS + 6 * j + k, v);
                }
            }
            pins.local[f] = locals(&global);
            pins.root[f] = root;
            pins.frames.entry(f).or_default().push(Pin::FullBody);
        }
        let shift = if k > 0 {
            smooth_root_2d(&last[..FEATS])
        } else {
            [0.0; 2]
        };
        translate_2d(&mut observed, -shift[0], -shift[1]);
        for (o, &m) in observed.iter_mut().zip(&mask) {
            if !m {
                *o = 0.0;
            }
        }
        stats.normalize(&mut observed);
        self.pending = Some(Pending { shift, pins });
        Segment {
            frames: total,
            heading,
            guide: Some(Guide {
                observed,
                mask: mask.iter().map(|&m| if m { 1.0 } else { 0.0 }).collect(),
            }),
        }
    }

    /// The sampled normalized features of the segment begun last.
    pub fn commit(&mut self, stats: &MotionStats, mut x: Vec<f32>) {
        let Pending { shift, pins } = self.pending.take().expect("begin before commit");
        stats.unnormalize(&mut x);
        translate_2d(&mut x, shift[0], shift[1]);
        let mut motion = decode_features(&x);
        motion.correct(&pins);
        self.feats.extend(encode(&motion));
    }

    /// The committed unnormalized `[frames, FEATS]` features.
    pub fn features(&self) -> &[f32] {
        &self.feats
    }

    /// The whole clip.
    pub fn motion(&self) -> Motion {
        decode_features(&self.feats)
    }
}

/// Local rotations of a frame's global rotations.
fn locals(global: &[M3; JOINTS]) -> [M3; JOINTS] {
    std::array::from_fn(|j| match usize::try_from(PARENTS30[j]) {
        Ok(p) => mat_mul(&transpose(&global[p]), &global[j]),
        Err(_) => global[j],
    })
}
