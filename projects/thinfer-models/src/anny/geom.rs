//! Small f64 geometry: 3-vectors, 3x3 matrices, the special-orthogonal
//! Procrustes projection (roma `special_procrustes`), closest points on
//! triangles and a triangle BVH for nearest-surface queries.

pub type V3 = [f64; 3];
/// Row-major 3x3.
pub type M3 = [[f64; 3]; 3];

pub const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

pub fn mat_mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}
pub fn transpose(a: &M3) -> M3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}
pub fn mat_vec(a: &M3, v: V3) -> V3 {
    [dot(a[0], v), dot(a[1], v), dot(a[2], v)]
}
pub fn det(a: &M3) -> f64 {
    dot(a[0], cross(a[1], a[2]))
}
/// Inverse of a 3x3 (the identity when singular).
pub fn inverse(m: &M3) -> M3 {
    let c =
        |r0: usize, c0: usize, r1: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    let det = m[0][0] * c(1, 1, 2, 2) - m[0][1] * c(1, 0, 2, 2) + m[0][2] * c(1, 0, 2, 1);
    if det.abs() < 1e-12 {
        return I3;
    }
    let adj = [
        [c(1, 1, 2, 2), -c(0, 1, 2, 2), c(0, 1, 1, 2)],
        [-c(1, 0, 2, 2), c(0, 0, 2, 2), -c(0, 0, 1, 2)],
        [c(1, 0, 2, 1), -c(0, 0, 2, 1), c(0, 0, 1, 1)],
    ];
    adj.map(|r| r.map(|x| x / det))
}

pub fn outer(a: V3, b: V3) -> M3 {
    [scale(b, a[0]), scale(b, a[1]), scale(b, a[2])]
}
pub fn mat_add(a: &M3, b: &M3) -> M3 {
    [add(a[0], b[0]), add(a[1], b[1]), add(a[2], b[2])]
}

/// Unit quaternion, xyzw, Hamilton product, rotating `v` as `q v q*`.
pub type Q4 = [f64; 4];

pub const QI: Q4 = [0.0, 0.0, 0.0, 1.0];

/// A rotation matrix as a unit quaternion.
pub fn quat(m: &M3) -> Q4 {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        ]
    };
    qnormalize(q)
}

/// The rotation matrix of a unit quaternion.
pub fn quat_mat(q: Q4) -> M3 {
    let [x, y, z, w] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

pub fn qnormalize(q: Q4) -> Q4 {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    q.map(|x| x / n)
}

/// `a ⊗ b`: rotate by `b`, then by `a`.
pub fn qmul(a: Q4, b: Q4) -> Q4 {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

pub fn qconj(q: Q4) -> Q4 {
    [-q[0], -q[1], -q[2], q[3]]
}

pub fn qrot(q: Q4, v: V3) -> V3 {
    let u = [q[0], q[1], q[2]];
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, q[3])), cross(u, t))
}

/// Thin SVD `a = U diag(s) V^T` by one-sided Jacobi (Hestenes) on the
/// columns of `a`, singular values descending. Works on `a` directly (no
/// `a^T a`), so ill-conditioned covariances keep full precision.
pub fn svd(a: &M3) -> (M3, V3, M3) {
    // Columns of W = A V are orthogonalized in place.
    let mut w = *a;
    let mut v = I3;
    for _sweep in 0..64 {
        let mut off = 0.0f64;
        for p in 0..2 {
            for q in p + 1..3 {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for row in &w {
                    alpha += row[p] * row[p];
                    beta += row[q] * row[q];
                    gamma += row[p] * row[q];
                }
                if gamma.abs() <= 1e-300 {
                    continue;
                }
                off = off.max(gamma.abs() / (alpha * beta).sqrt().max(1e-300));
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let t = if zeta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for m in [&mut w, &mut v] {
                    for row in m.iter_mut() {
                        let (x, y) = (row[p], row[q]);
                        row[p] = c * x - s * y;
                        row[q] = s * x + c * y;
                    }
                }
            }
        }
        if off < 1e-15 {
            break;
        }
    }
    let mut sv = [0.0; 3];
    for (j, s) in sv.iter_mut().enumerate() {
        *s = (w[0][j] * w[0][j] + w[1][j] * w[1][j] + w[2][j] * w[2][j]).sqrt();
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| sv[j].total_cmp(&sv[i]));
    let col = |m: &M3, j: usize| [m[0][j], m[1][j], m[2][j]];
    let mut uc = [[0.0; 3]; 3];
    let mut vc = [[0.0; 3]; 3];
    let mut s = [0.0; 3];
    for (k, &j) in order.iter().enumerate() {
        s[k] = sv[j];
        vc[k] = col(&v, j);
        uc[k] = if sv[j] > 1e-12 * sv[order[0]].max(1e-300) {
            scale(col(&w, j), 1.0 / sv[j])
        } else {
            [0.0; 3]
        };
    }
    // Complete U for rank-deficient inputs.
    if norm(uc[1]) == 0.0 {
        let a0 = uc[0];
        let t = if a0[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let u1 = cross(a0, t);
        uc[1] = scale(u1, 1.0 / norm(u1));
    }
    if norm(uc[2]) == 0.0 {
        uc[2] = cross(uc[0], uc[1]);
    }
    // Columns -> matrices.
    let u = transpose(&uc);
    let vt = vc; // rows of V^T are the columns of V
    (u, s, vt)
}

/// The rotation closest to `m` in Frobenius norm: `U diag(1, 1, det(U V^T)) V^T`.
pub fn special_procrustes(m: &M3) -> M3 {
    let (u, _, vt) = svd(m);
    let d = det(&u) * det(&vt);
    let mut u = u;
    if d < 0.0 {
        for row in u.iter_mut() {
            row[2] = -row[2];
        }
    }
    mat_mul(&u, &vt)
}

/// Closest point on triangle `abc` to `p` (Ericson, RTCD 5.1.5): barycentric
/// weights `(wa, wb, wc)` summing to 1 and the squared distance.
pub fn closest_on_triangle(p: V3, a: V3, b: V3, c: V3) -> ([f64; 3], f64) {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    let w = if d1 <= 0.0 && d2 <= 0.0 {
        [1.0, 0.0, 0.0]
    } else {
        let bp = sub(p, b);
        let d3 = dot(ab, bp);
        let d4 = dot(ac, bp);
        if d3 >= 0.0 && d4 <= d3 {
            [0.0, 1.0, 0.0]
        } else {
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                let v = d1 / (d1 - d3);
                [1.0 - v, v, 0.0]
            } else {
                let cp = sub(p, c);
                let d5 = dot(ab, cp);
                let d6 = dot(ac, cp);
                if d6 >= 0.0 && d5 <= d6 {
                    [0.0, 0.0, 1.0]
                } else {
                    let vb = d5 * d2 - d1 * d6;
                    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                        let w = d2 / (d2 - d6);
                        [1.0 - w, 0.0, w]
                    } else {
                        let va = d3 * d6 - d5 * d4;
                        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                            [0.0, 1.0 - w, w]
                        } else {
                            let denom = 1.0 / (va + vb + vc);
                            let v = vb * denom;
                            let w = vc * denom;
                            [1.0 - v - w, v, w]
                        }
                    }
                }
            }
        }
    };
    let q = add(add(scale(a, w[0]), scale(b, w[1])), scale(c, w[2]));
    let d = sub(p, q);
    (w, dot(d, d))
}

/// Bounding-volume hierarchy over a triangle mesh, for nearest-surface queries.
pub struct TriBvh<'a> {
    verts: &'a [V3],
    tris: &'a [[u32; 3]],
    nodes: Vec<Node>,
    order: Vec<u32>,
}

struct Node {
    lo: V3,
    hi: V3,
    /// Leaf: `(first, count)` into `order`; inner: `count == 0`, children at
    /// `first` and `first + 1`.
    first: u32,
    count: u32,
}

/// The nearest surface point of a query: triangle index, barycentrics over its
/// three vertices (in the triangle's vertex order) and the distance.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub tri: u32,
    pub bary: [f64; 3],
    pub dist: f64,
}

impl<'a> TriBvh<'a> {
    /// The vertices the tree was built over.
    pub fn verts(&self) -> &'a [V3] {
        self.verts
    }

    pub fn new(verts: &'a [V3], tris: &'a [[u32; 3]]) -> Self {
        let mut order: Vec<u32> = (0..tris.len() as u32).collect();
        let centroid = |t: u32| {
            let [a, b, c] = tris[t as usize].map(|i| verts[i as usize]);
            scale(add(add(a, b), c), 1.0 / 3.0)
        };
        let cents: Vec<V3> = (0..tris.len() as u32).map(centroid).collect();
        let mut nodes = Vec::with_capacity(2 * tris.len() / 4 + 1);
        nodes.push(Node {
            lo: [0.0; 3],
            hi: [0.0; 3],
            first: 0,
            count: tris.len() as u32,
        });
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let (first, count) = (nodes[n].first as usize, nodes[n].count as usize);
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for &t in &order[first..first + count] {
                for &vi in &tris[t as usize] {
                    let v = verts[vi as usize];
                    for k in 0..3 {
                        lo[k] = lo[k].min(v[k]);
                        hi[k] = hi[k].max(v[k]);
                    }
                }
            }
            nodes[n].lo = lo;
            nodes[n].hi = hi;
            if count <= 4 {
                continue;
            }
            let ext = sub(hi, lo);
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let slice = &mut order[first..first + count];
            let mid = count / 2;
            slice.select_nth_unstable_by(mid, |&x, &y| {
                cents[x as usize][axis].total_cmp(&cents[y as usize][axis])
            });
            let child = nodes.len();
            nodes.push(Node {
                lo,
                hi,
                first: first as u32,
                count: mid as u32,
            });
            nodes.push(Node {
                lo,
                hi,
                first: (first + mid) as u32,
                count: (count - mid) as u32,
            });
            nodes[n].first = child as u32;
            nodes[n].count = 0;
            stack.push(child);
            stack.push(child + 1);
        }
        Self {
            verts,
            tris,
            nodes,
            order,
        }
    }

    fn box_dist2(n: &Node, p: V3) -> f64 {
        (0..3)
            .map(|k| {
                let e = (n.lo[k] - p[k]).max(0.0).max(p[k] - n.hi[k]);
                e * e
            })
            .sum()
    }

    /// The nearest point of the surface to `p`. Ties keep the lowest triangle
    /// index, like a brute-force scan.
    pub fn nearest(&self, p: V3) -> Hit {
        let mut best = (f64::INFINITY, u32::MAX, [0.0; 3]);
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            if Self::box_dist2(node, p) > best.0 {
                continue;
            }
            if node.count > 0 {
                let (f, c) = (node.first as usize, node.count as usize);
                for &t in &self.order[f..f + c] {
                    let [a, b, cc] = self.tris[t as usize].map(|i| self.verts[i as usize]);
                    let (w, d2) = closest_on_triangle(p, a, b, cc);
                    if d2 < best.0 || (d2 == best.0 && t < best.1) {
                        best = (d2, t, w);
                    }
                }
            } else {
                let (l, r) = (node.first as usize, node.first as usize + 1);
                let (dl, dr) = (
                    Self::box_dist2(&self.nodes[l], p),
                    Self::box_dist2(&self.nodes[r], p),
                );
                // Visit the nearer child first (pushed last).
                if dl <= dr {
                    stack.push(r);
                    stack.push(l);
                } else {
                    stack.push(l);
                    stack.push(r);
                }
            }
        }
        Hit {
            tri: best.1,
            bary: best.2,
            dist: best.0.sqrt(),
        }
    }

    /// Distance along the ray `o + t d` (`d` unit) to the first surface hit
    /// within `tmax`, either side of a triangle.
    pub fn ray(&self, o: V3, d: V3, tmax: f64) -> Option<f64> {
        let inv = d.map(|x| 1.0 / x);
        // Slab test: entry distance into a node's box, or none.
        let enter = |n: &Node, best: f64| -> Option<f64> {
            let (mut t0, mut t1) = (0.0f64, best);
            for k in 0..3 {
                let (a, b) = ((n.lo[k] - o[k]) * inv[k], (n.hi[k] - o[k]) * inv[k]);
                t0 = t0.max(a.min(b));
                t1 = t1.min(a.max(b));
            }
            (t0 <= t1).then_some(t0)
        };
        let mut best = tmax;
        let mut found = false;
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            if enter(node, best).is_none() {
                continue;
            }
            if node.count > 0 {
                let (f, c) = (node.first as usize, node.count as usize);
                for &t in &self.order[f..f + c] {
                    let [a, b, cc] = self.tris[t as usize].map(|i| self.verts[i as usize]);
                    if let Some(h) = ray_triangle(o, d, a, b, cc)
                        && h < best
                    {
                        best = h;
                        found = true;
                    }
                }
            } else {
                stack.push(node.first as usize);
                stack.push(node.first as usize + 1);
            }
        }
        found.then_some(best)
    }
}

/// Möller-Trumbore: distance along `o + t d` to triangle `abc`, if hit
/// ahead of `o`.
fn ray_triangle(o: V3, d: V3, a: V3, b: V3, c: V3) -> Option<f64> {
    let (e1, e2) = (sub(b, a), sub(c, a));
    let p = cross(d, e2);
    let det = dot(e1, p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = sub(o, a);
    let u = dot(s, p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let v = dot(d, q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot(e2, q) * inv;
    (t > 0.0).then_some(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &M3, b: &M3, tol: f64) -> bool {
        (0..3).all(|i| (0..3).all(|j| (a[i][j] - b[i][j]).abs() < tol))
    }

    #[test]
    fn procrustes_recovers_rotation() {
        let (c, s) = (0.3f64.cos(), 0.3f64.sin());
        let r: M3 = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let m = mat_mul(&r, &[[2.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 0.5]]);
        let got = special_procrustes(&mat_mul(&r, &I3));
        assert!(close(&got, &r, 1e-12));
        let p = special_procrustes(&m);
        assert!((det(&p) - 1.0).abs() < 1e-12);
        assert!(close(&mat_mul(&p, &transpose(&p)), &I3, 1e-12));
    }

    #[test]
    fn procrustes_flips_reflection() {
        let m: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -0.2]];
        let p = special_procrustes(&m);
        assert!((det(&p) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn svd_reconstructs() {
        let m: M3 = [[0.3, -1.2, 0.5], [2.0, 0.1, -0.7], [0.4, 0.9, 1.1]];
        let (u, s, vt) = svd(&m);
        let us = [
            scale(transpose(&u)[0], s[0]),
            scale(transpose(&u)[1], s[1]),
            scale(transpose(&u)[2], s[2]),
        ];
        let r = mat_mul(&transpose(&us), &vt);
        assert!(close(&r, &m, 1e-12));
        assert!(s[0] >= s[1] && s[1] >= s[2]);
    }

    #[test]
    fn bvh_matches_brute_force() {
        let verts: Vec<V3> = (0..60)
            .map(|i| {
                let t = i as f64 * 0.37;
                [t.sin() * (1.0 + 0.1 * t), t.cos(), (t * 0.7).sin()]
            })
            .collect();
        let tris: Vec<[u32; 3]> = (0..58).map(|i| [i, i + 1, i + 2]).collect();
        let bvh = TriBvh::new(&verts, &tris);
        for q in 0..40 {
            let p = [q as f64 * 0.05 - 1.0, (q as f64 * 0.3).cos(), 0.2];
            let h = bvh.nearest(p);
            let brute = tris
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| verts[i as usize]);
                    closest_on_triangle(p, a, b, c).1
                })
                .fold(f64::INFINITY, f64::min);
            assert!((h.dist * h.dist - brute).abs() < 1e-12);
        }
    }

    #[test]
    fn ray_matches_brute_force() {
        // A bumpy closed sphere about the ray origins: every ray hits it.
        let (rings, segs) = (12u32, 20u32);
        let mut verts: Vec<V3> = Vec::new();
        for i in 0..=rings {
            let th = std::f64::consts::PI * i as f64 / rings as f64;
            for k in 0..segs {
                let ph = std::f64::consts::TAU * k as f64 / segs as f64;
                let r = 1.0 + 0.15 * (3.0 * ph).sin() * th.sin();
                verts.push([
                    r * th.sin() * ph.cos(),
                    r * th.sin() * ph.sin(),
                    r * th.cos(),
                ]);
            }
        }
        let at = |i: u32, k: u32| i * segs + k % segs;
        let tris: Vec<[u32; 3]> = (0..rings)
            .flat_map(|i| {
                (0..segs).flat_map(move |k| {
                    [
                        [at(i, k), at(i + 1, k), at(i + 1, k + 1)],
                        [at(i, k), at(i + 1, k + 1), at(i, k + 1)],
                    ]
                })
            })
            .collect();
        let bvh = TriBvh::new(&verts, &tris);
        let mut hits = 0;
        for q in 0..200 {
            let a = q as f64 * 2.399_963;
            let z = 1.0 - 2.0 * (q as f64 + 0.5) / 200.0;
            let r = (1.0 - z * z).sqrt();
            let d = [r * a.cos(), r * a.sin(), z];
            let o = [0.05 * (q % 7) as f64, -0.1, 0.03 * (q % 5) as f64];
            let brute = tris
                .iter()
                .filter_map(|t| {
                    let [a, b, c] = t.map(|i| verts[i as usize]);
                    ray_triangle(o, d, a, b, c)
                })
                .filter(|&t| t < 3.0)
                .fold(None, |m: Option<f64>, t| Some(m.map_or(t, |m| m.min(t))));
            let got = bvh.ray(o, d, 3.0);
            match (got, brute) {
                (Some(g), Some(b)) => {
                    assert!((g - b).abs() < 1e-12);
                    hits += 1;
                }
                (None, None) => {}
                other => panic!("ray {q}: bvh {:?} vs brute {:?}", other.0, other.1),
            }
        }
        assert!(
            hits > 190,
            "rays escaped the closed sphere: {hits} of 200 hit"
        );
    }

    #[test]
    fn ray_hits_axis_aligned_square() {
        let verts = vec![
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let bvh = TriBvh::new(&verts, &tris);
        // Axis-aligned direction (zero components): the slab test must still work.
        assert_eq!(bvh.ray([0.2, 0.3, 0.0], [0.0, 0.0, 1.0], 5.0), Some(1.0));
        assert_eq!(bvh.ray([0.2, 0.3, 0.0], [0.0, 0.0, -1.0], 5.0), None);
        assert_eq!(bvh.ray([0.2, 0.3, 0.0], [0.0, 0.0, 1.0], 0.5), None);
        assert_eq!(bvh.ray([3.0, 0.3, 0.0], [0.0, 0.0, 1.0], 5.0), None);
    }
}
