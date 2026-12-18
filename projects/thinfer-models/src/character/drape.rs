//! Hair settling: a groom's strands brought to rest on the body as real hair
//! hangs. A strand model's strands come fitted to one photo (they can stand
//! out where only depth was free, and their tips kink where they were grown
//! to length); here each strand is an elastic rod clamped at its follicle,
//! bent by its own weight, resting on the head and upper body, and kept
//! apart from the others (the hair's volume).
//!
//! The rod: a joint bends under the weight of the hair beyond it against
//! its bending stiffness, by `c = ds T^2 / (2 l^3)` for a tail `T` long,
//! with `l = (B / (rho g A))^(1/3)` the hair's elastogravity length
//! (Goldstein, Warren, Ball 2012, "Shape of a ponytail"). Around what: its
//! natural shape, straight, or the groom's own turns as far as the hair
//! curls. Solved as a relaxation (bend, collide, keep lengths, keep apart)
//! from the groom's shape, so where a strand falls (front or back of a
//! shoulder) stays the groom's.
//!
//! Where the photo saw a strand, the groom already shows it at rest (fitted
//! to the hair as it hung): there it keeps the groom's direction but for
//! contacts and its neighbours. Bent under its weight from straight, long
//! hair beside the face hung in a narrow curtain where the photo's widened
//! to the jaw. (A rest shape balancing the weight through stiffness alone,
//! inverse statics, cannot: crown and temple joints carry nearly all the
//! hair below them, held up in life by the scalp and the hair beneath, and
//! needed rest directions pointing straight up.)

use crate::anny::geom::{V3, add, cross, dot, norm, scale, sub};

use super::safehair_refine::par;

/// The elastogravity length of a human hair (m): Young's modulus ~3.9 GPa,
/// radius ~40 um, density 1320 kg/m^3 give `(E pi r^2 / 4 / (rho g))^(1/3)`.
const ELASTOGRAVITY: f64 = 0.05;
/// The rod's segment while settling (m).
pub const SEGMENT: f64 = 0.01;
/// Relaxation rounds, and how far a round moves toward its solution.
const ROUNDS: usize = 80;
const RELAX: f64 = 0.5;
/// How far strands closer than their spacing are pushed apart per round
/// (share of the overlap).
const APART: f64 = 0.5;

/// Hairs on a head (about 100k; 90k red to 140k blond), a hair's radius
/// (m, ~70 um thick), and the share of loose hair's volume its fibers fill
/// (loose straight hair is mostly air: at 0.25, a tight lock's, the hair lay
/// in a thin layer half as wide past the face as the photo's).
const HEAD_HAIRS: f64 = 100_000.0;
const HAIR_RADIUS: f64 = 35e-6;
const PACKING: f64 = 0.1;

/// Neighbouring strands within this (m, about a lock's width) run together
/// as far as the hair is straight ([`settle`]'s `curl`): combed hair lies
/// parallel; strands crossed each other at angles over the crown.
const FLOW_REACH: f64 = 0.01;
/// Neighbours read per point (the nearest found first), and how often (in
/// rounds) the flow is read again.
const FLOW_NEIGHBOURS: usize = 24;
const FLOW_EVERY: usize = 4;

/// Hair on skin or hair: friction coefficient about 0.5 (fibers measured
/// 0.2 to 0.6), so it holds on slopes up to atan(0.5) ~ 27 degrees; the
/// slope's cosine.
const HOLD_COS: f64 = 0.894;

/// How far apart `guides` strands keep, each standing for its share of a
/// head's hairs packed as hair packs: the hair's real volume. (The roots'
/// spacing, five times this, spread a cape of hair out over the shoulders.)
pub fn guide_spacing(guides: usize) -> f64 {
    let per_guide = HEAD_HAIRS / guides.max(1) as f64;
    (per_guide * std::f64::consts::PI * HAIR_RADIUS * HAIR_RADIUS / PACKING).sqrt()
}

/// The settled strands (root first, each its own segment count at
/// [`SEGMENT`]). `curl` 0..1 keeps that share of the groom's own turns (its
/// curls); `spacing` is how far apart strands keep (their roots' spacing);
/// `seen` says where the groom's shape was seen at rest (a photo saw the
/// hair there); `collide` moves a point out of the body (and wherever hair
/// may not be), and gives the surface's normal where it rests against it.
pub fn settle(
    strands: &[Vec<V3>],
    curl: f64,
    spacing: f64,
    seen: &(dyn Fn(V3) -> bool + Sync),
    collide: &(dyn Fn(V3) -> (V3, Option<V3>) + Sync),
) -> Vec<Vec<V3>> {
    // Flat points, each strand resampled to the rod's segment.
    let lines: Vec<Vec<V3>> = strands
        .iter()
        .map(|s| {
            let length: f64 = s.windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
            let n = ((length / SEGMENT).round() as usize + 1).max(2);
            super::groom::resample(s, n)
        })
        .collect();
    let mut offs = vec![0usize];
    for l in &lines {
        offs.push(offs.last().unwrap() + l.len());
    }
    let rest: Vec<V3> = lines.iter().flatten().copied().collect();
    let l3 = ELASTOGRAVITY.powi(3);
    let at_rest: Vec<bool> = par(rest.len(), |range| {
        range.map(|i| seen(rest[i])).collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect();
    tracing::info!(target: thinfer_core::trace::DIAG, points = rest.len(), seen = format!("{:.3}", at_rest.iter().filter(|&&s| s).count() as f64 / rest.len().max(1) as f64), "hair settle: share seen at rest");
    let mut pts = rest.clone();
    let strand_of: Vec<u32> = (0..lines.len())
        .flat_map(|k| std::iter::repeat_n(k as u32, lines[k].len()))
        .collect();
    let curl = curl.clamp(0.0, 1.0);
    let align = 1.0 - curl;
    let mut flow = vec![[0.0; 3]; pts.len()];
    for round in 0..ROUNDS {
        if align > 0.0 && round % FLOW_EVERY == 0 {
            flow = flow_field(&pts, &strand_of, &offs);
        }
        // Bend, rebuild from the root, collide, per strand.
        let moved: Vec<Vec<V3>> = par(lines.len(), |range| {
            range
                .map(|k| {
                    let (a, b) = (offs[k], offs[k + 1]);
                    let f = Flow {
                        dirs: &flow[a..b],
                        align,
                    };
                    let rod = Rod {
                        rest: &rest[a..b],
                        at_rest: &at_rest[a..b],
                        curl,
                        l3,
                    };
                    rod.round(&pts[a..b], &f, collide)
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();
        for (k, m) in moved.into_iter().enumerate() {
            pts[offs[k]..offs[k + 1]].copy_from_slice(&m);
        }
        keep_apart(&mut pts, &strand_of, &offs, spacing);
    }
    (0..lines.len())
        .map(|k| pts[offs[k]..offs[k + 1]].to_vec())
        .collect()
}

/// One round for one strand: every joint turned toward hanging as far as
/// the weight it holds up outweighs its stiffness, about its natural shape;
/// the strand rebuilt from its clamped root at its segment lengths, each
/// point kept out of the body.
///
/// A joint holding `T` of hair out sideways bends about `c = ds T^2 / (2 l^3)`
/// under its weight: the root of long hair hangs (`c >> 1`), a tip, light,
/// keeps on straight (`c << 1`). Hair resting on something is held up by
/// it, and held there by friction: a joint only holds the hair up to the
/// next point in contact, and a segment ending on something stays (hair
/// lying on the skull keeps its comb instead of dropping down the forehead
/// into a wall beside the face). Turning each joint `c / (1 + c)`
/// of the way to hanging is that balance without overshoot (a joint turned
/// by its full torque, summed along a strand, curled long strands into
/// loops). A segment seen at rest turns back to the groom's own direction
/// there (combed with its neighbours): what holds it so (the scalp, the
/// hair beneath, its stiffness) the rod does not model, but the photo saw
/// it held. Its turn from the segment before, kept instead, carried every
/// push near the root out along the strand like a lever (strands stood out
/// from the temples).
struct Rod<'a> {
    /// The groom's shape.
    rest: &'a [V3],
    /// Per point, whether that shape was seen at rest.
    at_rest: &'a [bool],
    curl: f64,
    /// The elastogravity length, cubed.
    l3: f64,
}

impl Rod<'_> {
    fn round(
        &self,
        cur: &[V3],
        flow: &Flow,
        collide: &(dyn Fn(V3) -> (V3, Option<V3>) + Sync),
    ) -> Vec<V3> {
        let (rest, curl, l3) = (self.rest, self.curl, self.l3);
        let n = cur.len();
        let dir = |p: &[V3], i: usize| unit(sub(p[i + 1], p[i]));
        // Per joint, how far beyond it the next supported point lies (or the
        // tip): the hair it holds up.
        let support: Vec<Option<V3>> = cur.iter().map(|&q| collide(q).1).collect();
        let touching: Vec<bool> = support.iter().map(Option::is_some).collect();
        // Friction holds hair only on a slope gentler than its friction angle
        // (Coulomb): on top of a shoulder it stays; on the steep front of the
        // collarbones it slides down the chest (held everywhere it touched,
        // hair landing on the shoulders sat out over them like a cape).
        let held_fast = |n: &Option<V3>| n.is_some_and(|n| n[2] >= HOLD_COS);
        let held = held_up(&touching);
        let mut out = Vec::with_capacity(n);
        out.push(cur[0]);
        // The follicle: the first segment keeps the groom's direction.
        let mut prev_cur = dir(rest, 0);
        let mut prev_rest = prev_cur;
        out.push(collide(add(cur[0], scale(prev_cur, norm(sub(rest[1], rest[0]))))).0);
        for i in 1..n - 1 {
            let len = norm(sub(rest[i + 1], rest[i]));
            let d_rest = dir(rest, i);
            // Resting on something, friction holds it where it lies (hair on
            // skin or hair holds on all but steep slopes, mu ~ 0.3 to 0.5):
            // without it, hair landing on the shoulders slid out over them into
            // a cape. Free, the natural shape (straight on from the previous
            // segment, turned toward the groom's own turn as far as the hair
            // curls) bends toward hanging.
            let bent = if held_fast(&support[i + 1]) {
                flow.comb(i, dir(cur, i))
            } else if self.at_rest[i] && self.at_rest[i + 1] {
                flow.comb(i, d_rest)
            } else {
                let carried = rotate_onto(prev_rest, prev_cur, d_rest);
                let natural = flow.comb(
                    i,
                    unit(add(scale(prev_cur, 1.0 - curl), scale(carried, curl))),
                );
                slerp(natural, DOWN, sag(len, held[i], l3))
            };
            let d = unit(add(scale(dir(cur, i), 1.0 - RELAX), scale(bent, RELAX)));
            let q = collide(add(out[i], scale(d, len))).0;
            // Back to the segment's length after the push out, and out again
            // (the length's pull can dip it back in).
            out.push(collide(add(out[i], scale(unit(sub(q, out[i])), len))).0);
            prev_cur = unit(sub(out[i + 1], out[i]));
            prev_rest = d_rest;
        }
        out
    }
}

const DOWN: V3 = [0.0, 0.0, -1.0];

/// Per point, how many segments of hair beyond it it holds up: up to the
/// next point resting on something, or the tip.
fn held_up(touching: &[bool]) -> Vec<usize> {
    let n = touching.len();
    let mut held = vec![0usize; n];
    let mut next = n - 1;
    for i in (0..n).rev() {
        held[i] = next - i;
        if touching[i] {
            next = i;
        }
    }
    held
}

/// The share of the way to hanging a joint turns, holding up `held`
/// segments of `len` beyond it: `c / (1 + c)`, `c = ds T^2 / (2 l^3)`.
fn sag(len: f64, held: usize, l3: f64) -> f64 {
    let tail = len * held as f64;
    let c = len * tail * tail / (2.0 * l3);
    (c / (1.0 + c)).min(1.0)
}

/// The direction neighbouring strands run at each point of one strand, and
/// how far its own turns toward it.
struct Flow<'a> {
    dirs: &'a [V3],
    align: f64,
}

impl Flow<'_> {
    /// `d` (unit) turned toward the neighbours' run at point `i` (either way
    /// along it: hair has no sign across a parting), as far as the two
    /// already run together: across it (where which way is ambiguous) a
    /// fringe strand was turned back on itself into a loop.
    fn comb(&self, i: usize, d: V3) -> V3 {
        let f = self.dirs.get(i).copied().unwrap_or([0.0; 3]);
        if f == [0.0; 3] {
            return d;
        }
        let c = dot(f, d);
        let f = if c < 0.0 { scale(f, -1.0) } else { f };
        unit(add(d, scale(f, self.align * c.abs())))
    }
}

/// Per point, the mean direction (unit, or zero alone) of other strands'
/// segments within [`FLOW_REACH`], each turned to agree with this point's
/// own and weighted by nearness.
fn flow_field(pts: &[V3], strand_of: &[u32], offs: &[usize]) -> Vec<V3> {
    let last: Vec<bool> = {
        let mut l = vec![false; pts.len()];
        for &o in &offs[1..] {
            l[o - 1] = true;
        }
        l
    };
    let seg = |i: usize| -> V3 {
        if last[i] {
            [0.0; 3]
        } else {
            unit(sub(pts[i + 1], pts[i]))
        }
    };
    let cell = |p: V3| p.map(|x| (x / FLOW_REACH).floor() as i64);
    let mut grid: std::collections::HashMap<[i64; 3], Vec<u32>> = Default::default();
    for (i, &p) in pts.iter().enumerate() {
        if !last[i] {
            grid.entry(cell(p)).or_default().push(i as u32);
        }
    }
    par(pts.len(), |range| {
        range
            .map(|i| {
                if last[i] {
                    return [0.0; 3];
                }
                let (p, d) = (pts[i], seg(i));
                let c = cell(p);
                let mut acc = [0.0; 3];
                let mut seen = 0usize;
                'cells: for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            let Some(near) = grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) else {
                                continue;
                            };
                            for &j in near {
                                let j = j as usize;
                                if strand_of[j] == strand_of[i] {
                                    continue;
                                }
                                let dist = norm(sub(pts[j], p));
                                if dist >= FLOW_REACH {
                                    continue;
                                }
                                let dj = seg(j);
                                let dj = if dot(dj, d) < 0.0 {
                                    scale(dj, -1.0)
                                } else {
                                    dj
                                };
                                acc = add(acc, scale(dj, 1.0 - dist / FLOW_REACH));
                                seen += 1;
                                if seen >= FLOW_NEIGHBOURS {
                                    break 'cells;
                                }
                            }
                        }
                    }
                }
                if norm(acc) < 1e-9 {
                    [0.0; 3]
                } else {
                    unit(acc)
                }
            })
            .collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect()
}

/// Points of different strands closer than `spacing` pushed apart (roots
/// stay): hair keeps its volume instead of every strand lying on the scalp.
fn keep_apart(pts: &mut [V3], strand_of: &[u32], offs: &[usize], spacing: f64) {
    if spacing <= 0.0 {
        return;
    }
    let cell = |p: V3| p.map(|x| (x / spacing).floor() as i64);
    let mut grid: std::collections::HashMap<[i64; 3], Vec<u32>> = Default::default();
    for (i, &p) in pts.iter().enumerate() {
        grid.entry(cell(p)).or_default().push(i as u32);
    }
    let is_root: Vec<bool> = {
        let mut r = vec![false; pts.len()];
        for &o in &offs[..offs.len() - 1] {
            r[o] = true;
        }
        r
    };
    let snapshot: &[V3] = pts;
    let shifts: Vec<V3> = par(snapshot.len(), |range| {
        range
            .map(|i| {
                if is_root[i] {
                    return [0.0; 3];
                }
                let p = snapshot[i];
                let c = cell(p);
                let mut push = [0.0; 3];
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            let Some(near) = grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) else {
                                continue;
                            };
                            for &j in near {
                                if strand_of[j as usize] == strand_of[i] {
                                    continue;
                                }
                                let d = sub(p, snapshot[j as usize]);
                                let dist = norm(d);
                                if dist < spacing && dist > 1e-9 {
                                    push = add(push, scale(d, (spacing - dist) / dist));
                                }
                            }
                        }
                    }
                }
                scale(push, 0.5 * APART)
            })
            .collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect();
    for (p, s) in pts.iter_mut().zip(shifts) {
        *p = add(*p, s);
    }
}

fn unit(v: V3) -> V3 {
    let n = norm(v);
    if n > 1e-12 {
        scale(v, 1.0 / n)
    } else {
        [0.0, 0.0, -1.0]
    }
}

/// `v` turned by `angle` about the unit `axis` (Rodrigues).
fn rotate(v: V3, axis: V3, angle: f64) -> V3 {
    if angle == 0.0 {
        return v;
    }
    let (s, c) = angle.sin_cos();
    add(
        add(scale(v, c), scale(cross(axis, v), s)),
        scale(axis, dot(axis, v) * (1.0 - c)),
    )
}

/// Unit `a` turned the share `t` of the way onto unit `b` (about the axis
/// between them; straight opposite, about any axis across).
fn slerp(a: V3, b: V3, t: f64) -> V3 {
    let axis = cross(a, b);
    let s = norm(axis);
    let c = dot(a, b);
    let axis = if s > 1e-9 {
        scale(axis, 1.0 / s)
    } else if c > 0.0 {
        return a;
    } else {
        unit(cross(a, [1.0, 0.0, 0.0]))
    };
    rotate(a, axis, t * s.atan2(c))
}

/// `v` turned by the rotation taking unit `a` onto unit `b`.
fn rotate_onto(a: V3, b: V3, v: V3) -> V3 {
    let axis = cross(a, b);
    let s = norm(axis);
    let c = dot(a, b);
    if s < 1e-9 {
        return if c > 0.0 { v } else { scale(v, -1.0) };
    }
    rotate(v, scale(axis, 1.0 / s), s.atan2(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strand rooted at the origin sticking out sideways, nothing to rest
    /// on: past the elastogravity length it hangs, its length kept.
    #[test]
    fn a_long_strand_hangs_and_keeps_its_length() {
        let line: Vec<V3> = (0..=30).map(|i| [0.01 * i as f64, 0.0, 0.0]).collect();
        let out = settle(&[line], 0.0, 0.0, &|_| false, &|q| (q, None));
        let s = &out[0];
        let length: f64 = s.windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
        assert!((length - 0.3).abs() < 0.005, "length {length}");
        let tip = s[s.len() - 1];
        assert!(tip[2] < -0.2, "tip {tip:?} should hang well below the root");
        assert!(tip[0] < 0.12, "tip {tip:?} should not stay out sideways");
    }

    /// A strand that would fall through a floor rests on it.
    #[test]
    fn a_strand_rests_on_what_it_collides_with() {
        let line: Vec<V3> = (0..=20).map(|i| [0.01 * i as f64, 0.0, 0.001]).collect();
        let out = settle(&[line], 0.0, 0.0, &|_| false, &|q| {
            (
                [q[0], q[1], q[2].max(0.0)],
                (q[2] < 0.002).then_some([0.0, 0.0, 1.0]),
            )
        });
        assert!(out[0].iter().all(|p| p[2] >= -1e-9));
    }

    /// Straight hair lying crossed on a surface is combed parallel where
    /// strands overlap: two short strands held on a floor by friction,
    /// rooted 2 mm apart and running 30 degrees apart, end up closer to
    /// parallel; curly hair keeps its own turns.
    #[test]
    fn straight_hair_is_combed_parallel() {
        let line = |angle: f64, y0: f64| -> Vec<V3> {
            let (c, s) = (angle.to_radians().cos(), angle.to_radians().sin());
            (0..=4)
                .map(|i| [0.005 * i as f64 * c, y0 + 0.005 * i as f64 * s, 0.0])
                .collect()
        };
        let strands = [line(-15.0, 0.0), line(15.0, 0.002)];
        let floor = |q: V3| ([q[0], q[1], q[2].max(0.0)], Some([0.0, 0.0, 1.0]));
        let spread = |out: &[Vec<V3>]| {
            let angle = |s: &[V3]| {
                let d = sub(s[s.len() - 1], s[1]);
                d[1].atan2(d[0]).to_degrees()
            };
            (angle(&out[0]) - angle(&out[1])).abs()
        };
        let combed = spread(&settle(&strands, 0.0, 0.0, &|_| false, &floor));
        let curly = spread(&settle(&strands, 1.0, 0.0, &|_| false, &floor));
        assert!(
            combed < 20.0,
            "straight strands still {combed} degrees apart"
        );
        assert!(curly > combed, "curly {curly} vs straight {combed}");
    }

    /// Two strands hanging side by side keep their spacing.
    #[test]
    fn strands_keep_apart() {
        let a: Vec<V3> = (0..=20).map(|i| [0.0, 0.0, -0.01 * i as f64]).collect();
        let b: Vec<V3> = (0..=20).map(|i| [0.003, 0.0, -0.01 * i as f64]).collect();
        let out = settle(&[a, b], 0.0, 0.004, &|_| false, &|q| (q, None));
        let gap = norm(sub(out[0][20], out[1][20]));
        assert!(gap > 0.0035, "tips {gap} apart");
    }

    /// A strand fanning out and down at 45 degrees, seen at rest as far as
    /// 10 cm out, keeps that part's shape; past it, unseen, it hangs.
    #[test]
    fn a_strand_seen_at_rest_keeps_its_shape() {
        let line: Vec<V3> = (0..=30)
            .map(|i| {
                let s = 0.01 * i as f64 / 2f64.sqrt();
                [s, 0.0, -s]
            })
            .collect();
        let seen = |q: V3| q[0] <= 0.1 / 2f64.sqrt() + 1e-6;
        let out = settle(&[line.clone()], 0.0, 0.0, &seen, &|q| (q, None));
        let s = &out[0];
        let drift = (0..=10)
            .map(|i| norm(sub(s[i], line[i])))
            .fold(0.0, f64::max);
        assert!(drift < 2e-3, "seen part moved {drift} m");
        let hung = settle(&[line.clone()], 0.0, 0.0, &|_| false, &|q| (q, None));
        assert!(
            hung[0][10][0] < s[10][0] - 0.01,
            "unseen {:?} vs seen {:?}",
            hung[0][10],
            s[10]
        );
        let tip = s[s.len() - 1];
        let slope = sub(tip, s[20]);
        assert!(
            slope[2] < -0.7 * norm(slope),
            "unseen tail should hang: {slope:?}"
        );
    }
}
