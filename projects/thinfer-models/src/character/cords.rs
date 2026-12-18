//! Cords and narrow bands of a garment (a string bikini's ties, a bra's
//! straps, a halter's strings): built as their own geometry along a path
//! instead of cut from the body's shell. A cut follows the coverage field on
//! the shell's vertices, about a centimeter apart: a strip narrower than two
//! of its edges fell between them in pieces, and it lay in every hollow of
//! the skin where a real tie runs taut across it.
//!
//! A tie around the body (a bikini's hip strings, a bra's string band) lies
//! on the convex hull of the body's section at its height (a taut loop
//! touches only the hull); a strap between two points runs the shortest way
//! over the skin between them ([`taut`]).

use crate::anny::geom::{V3, add, cross, dot, norm, scale, sub};

/// A path along the body: its points (already off the skin by the cord's
/// clearance) and the outward direction at each.
#[derive(Clone, Debug, Default)]
pub struct Path {
    pub points: Vec<V3>,
    pub out: Vec<V3>,
    /// The path closes on itself.
    pub closed: bool,
}

fn unit(v: V3) -> V3 {
    scale(v, 1.0 / norm(v).max(1e-12))
}

/// Resample a polyline at about `step` (m), ends kept.
fn resample(pts: &[V3], step: f64, closed: bool) -> Vec<V3> {
    let mut ring = pts.to_vec();
    if closed && let Some(&p0) = pts.first() {
        ring.push(p0);
    }
    let lens: Vec<f64> = ring.windows(2).map(|w| norm(sub(w[1], w[0]))).collect();
    let total: f64 = lens.iter().sum();
    if total <= 0.0 || ring.len() < 2 {
        return pts.to_vec();
    }
    let n = ((total / step).ceil() as usize).max(2);
    let mut out = Vec::with_capacity(n + 1);
    let (mut seg, mut acc) = (0usize, 0.0);
    let last = if closed { n } else { n + 1 };
    for k in 0..last {
        let s = total * k as f64 / n as f64;
        while seg + 1 < lens.len() && acc + lens[seg] < s {
            acc += lens[seg];
            seg += 1;
        }
        let t = ((s - acc) / lens[seg].max(1e-12)).clamp(0.0, 1.0);
        out.push(add(ring[seg], scale(sub(ring[seg + 1], ring[seg]), t)));
    }
    out
}

/// The loop a tie makes around a body section: `section` the section's
/// points (any order, all at `z`), the tie `clear` (m) off them, every
/// `step` (m). Counter-clockwise seen from above.
pub fn around(section: &[[f64; 2]], z: f64, clear: f64, step: f64) -> Path {
    let h = super::garment::hull(section.to_vec());
    if h.len() < 3 {
        return Path::default();
    }
    let n = h.len();
    // Each hull corner out along the mean of its two edges' outward normals
    // (counter-clockwise: an edge's outward normal is its direction turned
    // clockwise).
    let edge_out = |i: usize| {
        let (a, b) = (h[i], h[(i + 1) % n]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = d[0].hypot(d[1]).max(1e-12);
        [d[1] / l, -d[0] / l]
    };
    let mut pts = Vec::with_capacity(n);
    for (i, c) in h.iter().enumerate() {
        let (e0, e1) = (edge_out((i + n - 1) % n), edge_out(i));
        let o = [e0[0] + e1[0], e0[1] + e1[1]];
        let l = o[0].hypot(o[1]).max(1e-12);
        pts.push([c[0] + clear * o[0] / l, c[1] + clear * o[1] / l, z]);
    }
    let points = resample(&pts, step, true);
    let m = points.len();
    let out = (0..m)
        .map(|i| {
            let d = sub(points[(i + 1) % m], points[(i + m - 1) % m]);
            unit([d[1], -d[0], 0.0])
        })
        .collect();
    Path {
        points,
        out,
        closed: true,
    }
}

/// The shortest path over the skin from `via[0]` to its last point, starting
/// from the polyline through `via` (its middle points only a first guess,
/// on the side of the body the path should pass): each point is pulled to
/// the middle of its neighbors (a taut string is straight where free) and
/// kept `clear` (m) outside the tangent plane of the skin point nearest it
/// (`skin` the points, `normals` their outward normals; a convex body's
/// tangent planes lie outside it).
pub fn taut(via: &[V3], skin: &[V3], normals: &[V3], clear: f64, step: f64) -> Path {
    let mut p = resample(via, step, false);
    let nearest = |q: V3| {
        let mut best = (f64::INFINITY, 0usize);
        for (i, s) in skin.iter().enumerate() {
            let d = sub(q, *s);
            let d2 = dot(d, d);
            if d2 < best.0 {
                best = (d2, i);
            }
        }
        best.1
    };
    let push = |q: V3, i: usize| {
        let d = dot(sub(q, skin[i]), normals[i]);
        if d < clear {
            add(q, scale(normals[i], clear - d))
        } else {
            q
        }
    };
    if skin.is_empty() || p.len() < 3 {
        return Path::default();
    }
    // Midpoint relaxation spreads a change by about one point per pass:
    // settled in a few times the points' count squared.
    let passes = (4 * p.len() * p.len()).clamp(200, 4000);
    let n = p.len();
    let mut near: Vec<usize> = p.iter().map(|&q| nearest(q)).collect();
    for pass in 0..passes {
        for i in 1..n - 1 {
            let m = scale(add(p[i - 1], p[i + 1]), 0.5);
            p[i] = push(m, near[i]);
        }
        if pass % 16 == 15 {
            for i in 1..n - 1 {
                near[i] = nearest(p[i]);
                p[i] = push(p[i], near[i]);
            }
        }
    }
    let out = p.iter().map(|&q| normals[nearest(q)]).collect();
    Path {
        points: p,
        out,
        closed: false,
    }
}

/// A cord's or band's surface along a path: its cross-section a half
/// ellipse over the path, `width` across and `rise` (m) high (a round
/// cord: rise half its width; a flat strap: its thickness), its flat side
/// on the skin. Returns positions, triangles and each vertex's (across,
/// along) arc lengths (m) for its UVs, and the path point it belongs to.
pub struct Ribbon {
    pub positions: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
    pub arc: Vec<[f64; 2]>,
    pub on: Vec<usize>,
}

/// Vertices across a ribbon's section.
const ACROSS: usize = 7;

pub fn ribbon(path: &Path, width: f64, rise: f64) -> Ribbon {
    let n = path.points.len();
    let mut r = Ribbon {
        positions: Vec::with_capacity(n * ACROSS),
        tris: Vec::new(),
        arc: Vec::with_capacity(n * ACROSS),
        on: Vec::with_capacity(n * ACROSS),
    };
    if n < 2 {
        return r;
    }
    // The section's arc length at each of its vertices (Ramanujan's
    // ellipse perimeter is not needed: summed chords).
    let a = 0.5 * width;
    let section: Vec<[f64; 2]> = (0..ACROSS)
        .map(|k| {
            let t = std::f64::consts::PI * k as f64 / (ACROSS - 1) as f64;
            [a * t.cos(), rise * t.sin()]
        })
        .collect();
    let mut across = [0.0; ACROSS];
    for k in 1..ACROSS {
        let d = [
            section[k][0] - section[k - 1][0],
            section[k][1] - section[k - 1][1],
        ];
        across[k] = across[k - 1] + d[0].hypot(d[1]);
    }
    let mut along = 0.0;
    for i in 0..n {
        let (prev, next) = if path.closed {
            (path.points[(i + n - 1) % n], path.points[(i + 1) % n])
        } else {
            (
                path.points[i.saturating_sub(1)],
                path.points[(i + 1).min(n - 1)],
            )
        };
        if i > 0 {
            along += norm(sub(path.points[i], path.points[i - 1]));
        }
        let t = unit(sub(next, prev));
        let o = path.out[i];
        let o = unit(sub(o, scale(t, dot(o, t))));
        let b = cross(t, o);
        for (k, s) in section.iter().enumerate() {
            r.positions
                .push(add(path.points[i], add(scale(b, s[0]), scale(o, s[1]))));
            r.arc.push([across[k], along]);
            r.on.push(i);
        }
    }
    let rings = if path.closed { n } else { n - 1 };
    for i in 0..rings {
        let (r0, r1) = ((i * ACROSS) as u32, (((i + 1) % n) * ACROSS) as u32);
        for k in 0..ACROSS as u32 - 1 {
            r.tris.push([r0 + k, r0 + k + 1, r1 + k]);
            r.tris.push([r0 + k + 1, r1 + k + 1, r1 + k]);
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A loop around a square's corners lies the clearance outside its
    /// hull, and a taut path over a sphere from pole to pole stays the
    /// clearance off it and keeps to the great circle it started on.
    #[test]
    fn loops_and_taut_paths_keep_off_the_body() {
        let sq = [
            [0.1, 0.1],
            [-0.1, 0.1],
            [-0.1, -0.1],
            [0.1, -0.1],
            [0.0, 0.0],
        ];
        let l = around(&sq, 1.0, 0.01, 0.01);
        assert!(l.points.len() > 70);
        for p in &l.points {
            assert!(p[0].abs().max(p[1].abs()) > 0.1 - 1e-9, "{p:?}");
            assert!((p[2] - 1.0).abs() < 1e-12);
        }
        // A unit sphere's points and normals.
        let mut skin = Vec::new();
        for i in 0..40 {
            for j in 0..80 {
                let th = std::f64::consts::PI * (i as f64 + 0.5) / 40.0;
                let ph = std::f64::consts::TAU * j as f64 / 80.0;
                skin.push([th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]);
            }
        }
        let c = 0.02;
        let path = taut(
            &[[0.0, 0.0, 1.0 + c], [1.5, 0.0, 0.0], [0.0, 0.0, -1.0 - c]],
            &skin,
            &skin,
            c,
            0.05,
        );
        for p in &path.points[1..path.points.len() - 1] {
            let r = norm(*p);
            assert!(r > 1.0 + c - 0.01 && r < 1.0 + c + 0.01, "{r}");
            assert!(p[1].abs() < 0.02 && p[0] > 0.0, "{p:?}");
        }
        let rib = ribbon(&path, 0.006, 0.003);
        assert_eq!(rib.positions.len(), path.points.len() * ACROSS);
        assert_eq!(rib.tris.len(), (path.points.len() - 1) * (ACROSS - 1) * 2);
    }
}
