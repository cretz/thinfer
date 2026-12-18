//! A groom: hair strands grown by a strand model (or imported) on that
//! model's own head mesh, registered onto the shaped body's head. The head
//! the strands came with is the registration's source: the two heads are
//! aligned by a trimmed ICP (scale and shift) above the eyes, then every strand is
//! moved so its root lands on the body's scalp (heads differ in shape, and
//! a root left floating or buried shows).

use super::graph::{Safetensors, Tensors};
use super::safehair::Camera;
use crate::anny::geom::{M3, V3, add, dot, mat_vec, norm, scale, sub};

/// Strands and the head they were grown on, in Anny's axes (-y front, z up,
/// right-handed) and metres; placement and scale are the source model's.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Groom {
    /// Polylines, root first.
    pub strands: Vec<Vec<V3>>,
    /// Linear RGB per strand, when the model estimated it.
    pub colors: Vec<[f32; 3]>,
    pub head: Vec<V3>,
    pub head_tris: Vec<[u32; 3]>,
    /// The photo the strands were fitted to, when they were.
    pub photo: Option<GroomPhoto>,
}

/// What the photo a groom was fitted to shows, in the groom's frame: where
/// it saw the hair (there the strands already hang as the hair rests), and
/// where it saw no hair in front of the body or the background.
#[derive(Clone, Debug, PartialEq)]
pub struct GroomPhoto {
    /// Groom frame to pixels at `res` (camera z in millimetres).
    pub cam: Camera,
    /// The camera's position, groom frame.
    pub eye: V3,
    pub res: usize,
    /// What each pixel shows.
    pub px: Vec<PhotoPx>,
    /// The fit's head and torso nearest surface per pixel (camera z, mm;
    /// infinity where nothing).
    pub depth: Vec<f64>,
}

/// What a photo pixel shows, as far as hair goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhotoPx {
    /// Outside what the face parse looked at.
    Unknown,
    Hair,
    /// The body or clothes, no hair in front.
    Body,
    /// The background, no hair in front.
    Empty,
}

/// A point within this (mm) behind the head's or torso's nearest surface
/// still counts as seen (the fit's own `DEPTH_SLACK` + `FRONT_SLACK`).
const SEEN_SLACK: f64 = 13.0;

impl GroomPhoto {
    /// The pixel `p` (groom frame) lands on, and its camera z (mm).
    fn look(&self, p: V3) -> Option<(usize, f64)> {
        let (px, z) = self.cam.project(p);
        let (x, y) = (px[0].floor(), px[1].floor());
        let n = self.res as f64;
        (x >= 0.0 && y >= 0.0 && x < n && y < n && z > 0.0)
            .then(|| (y as usize * self.res + x as usize, z))
    }

    /// Whether the photo saw `p` as hair: on its hair and not behind the
    /// head or torso.
    pub fn seen(&self, p: V3) -> bool {
        self.look(p)
            .is_some_and(|(i, z)| self.px[i] == PhotoPx::Hair && z <= self.depth[i] + SEEN_SLACK)
    }

    /// What the photo shows where `p` lands.
    pub fn at(&self, p: V3) -> PhotoPx {
        self.look(p).map_or(PhotoPx::Unknown, |(i, _)| self.px[i])
    }
}

/// `p -> s R p + t`.
#[derive(Clone, Copy, Debug)]
pub struct Similarity {
    pub s: f64,
    pub r: M3,
    pub t: V3,
}

impl Similarity {
    pub fn apply(&self, p: V3) -> V3 {
        add(scale(mat_vec(&self.r, p), self.s), self.t)
    }

    /// `p -> R^T (p - t) / s`.
    pub fn invert(&self, p: V3) -> V3 {
        let d = sub(p, self.t);
        let rt = crate::anny::geom::transpose(&self.r);
        scale(mat_vec(&rt, d), 1.0 / self.s)
    }
}

/// ICP rounds; each re-pairs and re-solves.
const ICP_ITERS: usize = 30;
/// The share of pairs kept each round (the closest): the heads' necks,
/// ears and faces differ; their crania agree.
const ICP_KEEP: f64 = 0.8;

impl Groom {
    /// A groom file: `strands` [S, P, 3] (each strand ends at its first
    /// repeated point or at P), optional `colors` [S, 3], `head_vertices`
    /// [V, 3] and `head_faces` [F, 3] (indices as floats); f32/f16.
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, String> {
        let st = Safetensors::new(bytes).map_err(|e| format!("groom: {e:?}"))?;
        let get = |k: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
            Ok((
                st.shape(k).map_err(|e| format!("groom: {e:?}"))?,
                st.f32s(k).map_err(|e| format!("groom: {e:?}"))?,
            ))
        };
        let v3 = |c: &[f32]| [c[0] as f64, c[1] as f64, c[2] as f64];
        let (shape, pts) = get("strands")?;
        let [s, p, 3] = shape[..] else {
            return Err(format!("groom: strands shape {shape:?}, want [S, P, 3]"));
        };
        let strands = (0..s)
            .map(|i| {
                let mut l: Vec<V3> = pts[i * p * 3..(i + 1) * p * 3]
                    .chunks_exact(3)
                    .map(v3)
                    .collect();
                // Padding repeats the tip.
                while l.len() > 1 && l[l.len() - 1] == l[l.len() - 2] {
                    l.pop();
                }
                l
            })
            .filter(|l| l.len() > 1)
            .collect();
        let colors = if st.has("colors") {
            get("colors")?
                .1
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect()
        } else {
            Vec::new()
        };
        let head = get("head_vertices")?
            .1
            .chunks_exact(3)
            .map(v3)
            .collect::<Vec<_>>();
        let head_tris = get("head_faces")?
            .1
            .chunks_exact(3)
            .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
            .collect::<Vec<[u32; 3]>>();
        if head_tris
            .iter()
            .flatten()
            .any(|&v| v as usize >= head.len())
        {
            return Err("groom: head face index past the vertices".into());
        }
        Ok(Self {
            strands,
            colors,
            head,
            head_tris,
            photo: None,
        })
    }

    /// The similarity taking this groom's head onto `target` (the body's
    /// head skin points) above `eye_z`, the body's eye height: started from
    /// the crowns and widths agreeing, then trimmed ICP (scale and shift)
    /// over the crania.
    pub fn fit(&self, target: &[V3], eye_z: f64) -> Similarity {
        let cap: Vec<V3> = target.iter().copied().filter(|p| p[2] > eye_z).collect();
        let top = |pts: &[V3]| pts.iter().map(|p| p[2]).fold(f64::MIN, f64::max);
        let width = |pts: &[V3]| {
            let (lo, hi) = pts.iter().fold((f64::MAX, f64::MIN), |(lo, hi), p| {
                (lo.min(p[0]), hi.max(p[0]))
            });
            hi - lo
        };
        let mid = |pts: &[V3]| {
            let n = pts.len().max(1) as f64;
            pts.iter().fold([0.0; 3], |a, p| add(a, scale(*p, 1.0 / n)))
        };
        // Start: the same width (ears included in both), crowns together,
        // centred across and front to back.
        let s0 = width(&cap) / width(&self.head).max(1e-9);
        let (ms, mt) = (mid(&self.head), mid(&cap));
        let t0 = [
            mt[0] - s0 * ms[0],
            mt[1] - s0 * ms[1],
            top(&cap) - s0 * top(&self.head),
        ];
        let mut sim = Similarity {
            s: s0,
            r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            t: t0,
        };
        for _ in 0..ICP_ITERS {
            // Source points over the body's eyes, each paired with its
            // nearest cap point.
            let mut pairs: Vec<(V3, V3, f64)> = self
                .head
                .iter()
                .filter_map(|&a| {
                    let x = sim.apply(a);
                    (x[2] > eye_z).then(|| {
                        let b = nearest(&cap, x);
                        (a, b, norm(sub(x, b)))
                    })
                })
                .collect();
            if pairs.len() < 8 {
                break;
            }
            pairs.sort_by(|a, b| a.2.total_cmp(&b.2));
            pairs.truncate(((pairs.len() as f64) * ICP_KEEP) as usize);
            sim = scale_shift(&pairs.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>());
        }
        sim
    }
}

fn nearest(pts: &[V3], x: V3) -> V3 {
    *pts.iter()
        .min_by(|a, b| dot(sub(**a, x), sub(**a, x)).total_cmp(&dot(sub(**b, x), sub(**b, x))))
        .expect("non-empty")
}

/// Least-squares scale and translation `b ~ s a + t`. No rotation: both
/// heads stand upright facing front by construction, and the crania alone
/// leave a rotation free to tilt (the face's landmarks then arrived tilted,
/// a person's camera turned 8 degrees to make up for it).
fn scale_shift(pairs: &[(V3, V3)]) -> Similarity {
    let n = pairs.len() as f64;
    let (ma, mb) = pairs.iter().fold(([0.0; 3], [0.0; 3]), |(x, y), (a, b)| {
        (add(x, scale(*a, 1.0 / n)), add(y, scale(*b, 1.0 / n)))
    });
    let (mut num, mut var) = (0.0, 0.0);
    for (a, b) in pairs {
        let (da, db) = (sub(*a, ma), sub(*b, mb));
        num += dot(da, db);
        var += dot(da, da);
    }
    let s = num / var.max(1e-30);
    Similarity {
        s,
        r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: sub(mb, scale(ma, s)),
    }
}

/// The median distance from each point to its nearest other (0 for fewer
/// than two).
pub fn median_spacing(pts: &[V3]) -> f64 {
    let mut d: Vec<f64> = pts
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            pts.iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(_, &q)| dot(sub(q, p), sub(q, p)))
                .fold(f64::INFINITY, f64::min)
                .sqrt()
        })
        .filter(|d| d.is_finite())
        .collect();
    if d.is_empty() {
        return 0.0;
    }
    let mid = d.len() / 2;
    *d.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// `line` resampled to `n` points evenly by arc length (`n` >= 2).
pub fn resample(line: &[V3], n: usize) -> Vec<V3> {
    let mut acc = vec![0.0];
    for w in line.windows(2) {
        acc.push(acc.last().unwrap() + norm(sub(w[1], w[0])));
    }
    let total = *acc.last().unwrap();
    if total <= 0.0 {
        return vec![line[0]; n];
    }
    let mut j = 0;
    (0..n)
        .map(|k| {
            let d = total * k as f64 / (n - 1) as f64;
            while j + 2 < acc.len() && acc[j + 1] < d {
                j += 1;
            }
            let f = ((d - acc[j]) / (acc[j + 1] - acc[j]).max(1e-12)).clamp(0.0, 1.0);
            add(line[j], scale(sub(line[j + 1], line[j]), f))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sphere(r: f64, c: V3) -> Vec<V3> {
        let mut v = Vec::new();
        for i in 1..20 {
            for j in 0..40 {
                let (th, ph) = (
                    std::f64::consts::PI * i as f64 / 20.0,
                    std::f64::consts::TAU * j as f64 / 40.0,
                );
                // A slightly egg-shaped head (longer front to back).
                v.push(add(
                    c,
                    [
                        r * th.sin() * ph.cos(),
                        1.2 * r * th.sin() * ph.sin(),
                        r * th.cos(),
                    ],
                ));
            }
        }
        v
    }

    #[test]
    fn fit_recovers_scale_and_offset_between_heads() {
        // The groom's head: millimetre-ish scale, elsewhere; the body's: 9 cm
        // radius at 1.6 m.
        let src = sphere(100.0, [5.0, -3.0, 20.0]);
        let dst = sphere(0.09, [0.01, 0.02, 1.6]);
        let g = Groom {
            head: src.clone(),
            ..Default::default()
        };
        let sim = g.fit(&dst, 1.6);
        let err = src
            .iter()
            .zip(&dst)
            .map(|(a, b)| norm(sub(sim.apply(*a), *b)))
            .fold(0.0, f64::max);
        assert!(err < 2e-3, "max error {err} m, s {}", sim.s);
    }

    #[test]
    fn resample_is_even_by_arc_length() {
        let l = resample(&[[0.0; 3], [1.0, 0.0, 0.0], [1.0, 3.0, 0.0]], 5);
        assert_eq!(l.len(), 5);
        for w in l.windows(2) {
            assert!((norm(sub(w[1], w[0])) - 1.0).abs() < 1e-9);
        }
    }
}
