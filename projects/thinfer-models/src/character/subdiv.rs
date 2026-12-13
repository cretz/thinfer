//! Loop subdivision as linear stencils, so every per-vertex field (rest
//! positions, morph deltas, skin weights) follows the smooth surface with
//! the same weights. Attributes that are face-varying across seams (UVs) get
//! their own linear stencil: corners keep their value, edge points average.

use std::collections::HashMap;

use crate::anny::geom::V3;

/// Weights of a new point over the old ones.
pub type Stencil = Vec<(u32, f64)>;

pub struct Subdivided {
    /// Smoothed points (the old vertices first, then one per edge).
    pub points: Vec<Stencil>,
    /// Linear attribute points over the old attribute ids.
    pub attrs: Vec<Stencil>,
    /// Four children per input triangle (child `4 i + k` of triangle `i`).
    pub tris: Vec<[u32; 3]>,
    pub attr_tris: Vec<[u32; 3]>,
}

fn edge(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// One Loop step over `tris` (`n` vertices) with corner attributes
/// `attr_tris` (`attr_n` of them). Edges with one face (or more than two)
/// are creases: their points and end vertices follow the boundary curve.
pub fn loop_subdivide(
    n: usize,
    tris: &[[u32; 3]],
    attr_n: usize,
    attr_tris: &[[u32; 3]],
) -> Subdivided {
    let mut opposite: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for t in tris {
        for k in 0..3 {
            opposite
                .entry(edge(t[k], t[(k + 1) % 3]))
                .or_default()
                .push(t[(k + 2) % 3]);
        }
    }
    let mut ring: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut crease: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (&(a, b), opp) in &opposite {
        ring[a as usize].push(b);
        ring[b as usize].push(a);
        if opp.len() != 2 {
            crease[a as usize].push(b);
            crease[b as usize].push(a);
        }
    }
    let mut points: Vec<Stencil> = (0..n)
        .map(|v| {
            let (r, c) = (&ring[v], &crease[v]);
            if r.is_empty() {
                vec![(v as u32, 1.0)]
            } else if c.is_empty() {
                let k = r.len() as f64;
                let beta = if r.len() == 3 {
                    3.0 / 16.0
                } else {
                    3.0 / (8.0 * k)
                };
                std::iter::once((v as u32, 1.0 - k * beta))
                    .chain(r.iter().map(|&u| (u, beta)))
                    .collect()
            } else if c.len() == 2 {
                vec![(v as u32, 0.75), (c[0], 0.125), (c[1], 0.125)]
            } else {
                vec![(v as u32, 1.0)] // a corner of the crease graph
            }
        })
        .collect();
    let mut edge_point: HashMap<(u32, u32), u32> = HashMap::new();
    let mut point_of = |a: u32, b: u32, points: &mut Vec<Stencil>| -> u32 {
        let e = edge(a, b);
        *edge_point.entry(e).or_insert_with(|| {
            let opp = &opposite[&e];
            points.push(if opp.len() == 2 {
                vec![(e.0, 0.375), (e.1, 0.375), (opp[0], 0.125), (opp[1], 0.125)]
            } else {
                vec![(e.0, 0.5), (e.1, 0.5)]
            });
            (points.len() - 1) as u32
        })
    };
    let mut attrs: Vec<Stencil> = (0..attr_n as u32).map(|a| vec![(a, 1.0)]).collect();
    let mut attr_edge: HashMap<(u32, u32), u32> = HashMap::new();
    let mut attr_of = |a: u32, b: u32, attrs: &mut Vec<Stencil>| -> u32 {
        let e = edge(a, b);
        *attr_edge.entry(e).or_insert_with(|| {
            attrs.push(vec![(e.0, 0.5), (e.1, 0.5)]);
            (attrs.len() - 1) as u32
        })
    };
    let mut out = Vec::with_capacity(tris.len() * 4);
    let mut out_attr = Vec::with_capacity(tris.len() * 4);
    for (t, u) in tris.iter().zip(attr_tris) {
        let [a, b, c] = *t;
        let (ab, bc, ca) = (
            point_of(a, b, &mut points),
            point_of(b, c, &mut points),
            point_of(c, a, &mut points),
        );
        let [ua, ub, uc] = *u;
        let (uab, ubc, uca) = (
            attr_of(ua, ub, &mut attrs),
            attr_of(ub, uc, &mut attrs),
            attr_of(uc, ua, &mut attrs),
        );
        out.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]);
        out_attr.extend([
            [ua, uab, uca],
            [uab, ub, ubc],
            [uca, ubc, uc],
            [uab, ubc, uca],
        ]);
    }
    Subdivided {
        points,
        attrs,
        tris: out,
        attr_tris: out_attr,
    }
}

/// A stencil applied to a vector field.
pub fn mix(s: &[(u32, f64)], f: impl Fn(usize) -> V3) -> V3 {
    let mut o = [0.0; 3];
    for &(i, w) in s {
        let v = f(i as usize);
        for k in 0..3 {
            o[k] += w * v[k];
        }
    }
    o
}

/// A stencil applied to sparse skin weights.
pub fn mix_skin(s: &[(u32, f64)], skin: &[Vec<(u32, f32)>]) -> Vec<(u32, f32)> {
    let mut acc: Vec<(u32, f32)> = Vec::new();
    for &(i, w) in s {
        for &(b, x) in &skin[i as usize] {
            match acc.iter_mut().find(|e| e.0 == b) {
                Some(e) => e.1 += w as f32 * x,
                None => acc.push((b, w as f32 * x)),
            }
        }
    }
    acc.retain(|e| e.1 > 0.0);
    acc
}

/// A stencil applied to sparse weights over some index (anchors).
pub fn mix_sparse(s: &[(u32, f64)], field: &[Vec<(u32, f64)>]) -> Vec<(u32, f64)> {
    let mut acc: Vec<(u32, f64)> = Vec::new();
    for &(i, w) in s {
        for &(b, x) in &field[i as usize] {
            match acc.iter_mut().find(|e| e.0 == b) {
                Some(e) => e.1 += w * x,
                None => acc.push((b, w * x)),
            }
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stencils_are_affine() {
        // A closed octahedron: every point's weights sum to one.
        let tris = [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        let s = loop_subdivide(6, &tris, 6, &tris);
        assert_eq!(s.points.len(), 6 + 12);
        assert_eq!(s.tris.len(), 32);
        for p in &s.points {
            assert!((p.iter().map(|x| x.1).sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn flat_open_patch_stays_flat_and_seams_split_attributes() {
        // Two triangles on z = 0 with a UV seam along the shared edge.
        let tris = [[0, 1, 2], [2, 1, 3]];
        let uv = [[0, 1, 2], [3, 4, 5]];
        let s = loop_subdivide(4, &tris, 6, &uv);
        let pos = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        for p in &s.points {
            assert_eq!(mix(p, |i| pos[i])[2], 0.0);
        }
        // The shared edge is one smooth point but two attribute points.
        assert_eq!(s.points.len(), 4 + 5);
        assert_eq!(s.attrs.len(), 6 + 6);
    }
}
