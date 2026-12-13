//! Symmetric positive-definite band-2 systems (the trajectory solves of
//! motion correction and root smoothing: position / velocity / acceleration
//! penalties couple a frame to its two neighbors on each side).

/// `a[i][k] = A(i, i + k)`, `k` in `0..=2`.
pub type Band = Vec<[f64; 3]>;

/// Add `w * r r^T` for the sparse row `r` (`(column, coefficient)`).
pub fn add_outer(a: &mut Band, row: &[(usize, f64)], w: f64) {
    for &(i, ci) in row {
        for &(j, cj) in row {
            if j >= i {
                a[i][j - i] += w * ci * cj;
            }
        }
    }
}

/// `A x` for a symmetric band.
pub fn mul(a: &Band, x: &[f64]) -> Vec<f64> {
    let n = a.len();
    (0..n)
        .map(|i| {
            let mut s = a[i][0] * x[i];
            for k in 1..3 {
                if i + k < n {
                    s += a[i][k] * x[i + k];
                }
                if i >= k {
                    s += a[i - k][k] * x[i - k];
                }
            }
            s
        })
        .collect()
}

/// Cholesky factor `L` of `a`, stored `l[i][k] = L(i, i - k)`.
pub fn cholesky(a: &Band) -> Band {
    let m = a.len();
    let mut l = vec![[0.0; 3]; m];
    for i in 0..m {
        for j in i.saturating_sub(2)..=i {
            let mut s = a[j][i - j];
            for k in i.saturating_sub(2)..j {
                s -= l[i][i - k] * l[j][j - k];
            }
            if i == j {
                l[i][0] = s.sqrt();
            } else {
                l[i][i - j] = s / l[j][0];
            }
        }
    }
    l
}

/// Solve `L L^T x = b` in place.
pub fn solve(l: &Band, b: &mut [f64]) {
    let m = l.len();
    for i in 0..m {
        let mut s = b[i];
        for k in 1..3 {
            if i >= k {
                s -= l[i][k] * b[i - k];
            }
        }
        b[i] = s / l[i][0];
    }
    for i in (0..m).rev() {
        let mut s = b[i];
        for k in 1..3 {
            if i + k < m {
                s -= l[i + k][k] * b[i + k];
            }
        }
        b[i] = s / l[i][0];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solves() {
        // Pentadiagonal SPD: 6 on the diagonal, -2 and 0.5 off it.
        let m = 7;
        let a: Band = (0..m).map(|_| [6.0, -2.0, 0.5]).collect();
        let want: Vec<f64> = (0..m).map(|i| i as f64 - 2.5).collect();
        let mut b = mul(&a, &want);
        solve(&cholesky(&a), &mut b);
        for (g, w) in b.iter().zip(&want) {
            assert!((g - w).abs() < 1e-12, "{b:?}");
        }
    }
}
