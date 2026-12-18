//! Curls on generated strands from a bank of real ones (SAFE-Hair's
//! `add_curls`): strands are grouped into clumps; each clump takes a real
//! strand's curl (its residual about its own smoothed centreline, from the
//! bank entries nearest the clump's wanted curl and length), turned at
//! random about the strand, laid along the clump's smoothed medoid in a
//! parallel-transported frame, faded in from the root, and scaled so the
//! clump's curl matches what the network asked for.
//!
//! Ground truth: `safe_hair/curl.py` (`CurlBank`, `strand_clumps`,
//! `add_curls`); the random draws come from this crate's generator.

use crate::anny::geom::{V3, add, cross, dot, norm, scale, sub};
use thinfer_core::format::zip::ZipArchive;

/// A bank of curls: each entry's length (mm), curl (mean turn between
/// segments, radians) and residual `[T][2]` about its smoothed centreline in
/// the transported frame.
pub struct Bank {
    pub length: Vec<f32>,
    pub curl: Vec<f32>,
    pub res: Vec<[f32; 2]>,
    /// Points per entry.
    pub t: usize,
    /// The centreline smoothing's Gaussian sigma (points).
    pub sigma: f64,
}

/// Clumps hold about this many strands (`clump_size`).
const CLUMP: usize = 48;
const KMEANS_ITERS: usize = 8;
/// Bank entries considered per clump (`k_nn`).
const K_NN: usize = 16;
/// Query scales: curl and log-length units (`/ 0.05`, `/ 0.15`).
const CURL_UNIT: f32 = 0.05;
const LOG_LEN_UNIT: f32 = 0.15;
/// The curl amplitude searched per clump: `0 ..= MAX_SCALE` in `SCALES`.
const MAX_SCALE: f64 = 2.0;
const SCALES: usize = 17;
/// Curl fades in over this share of the strand from the root.
const ROOT_FADE: f64 = 0.2;
/// Per-strand amplitude jitter (relative).
const JITTER: f64 = 0.08;
/// The network's curl is asked for times this (`infer.curl_gain`).
pub const GAIN: f32 = 1.3;

impl Bank {
    /// The curl (mean turn, radians) at quantile `q` of the bank's own real
    /// strands: 0 its straightest, 1 its tightest.
    pub fn curl_at(&self, q: f64) -> f32 {
        let mut c = self.curl.clone();
        c.sort_by(f32::total_cmp);
        match c.len() {
            0 => 0.0,
            n => c[(q.clamp(0.0, 1.0) * (n - 1) as f64).round() as usize],
        }
    }

    /// From the bank's `.npz` (`length`, `curl`, `res` f16, `sigma`).
    pub fn from_npz(bytes: &[u8]) -> Result<Self, String> {
        let z = ZipArchive::new(bytes).map_err(|e| format!("curl bank: {e:?}"))?;
        let get = |k: &str| -> Result<(Vec<usize>, Vec<f32>), String> {
            npy(&z
                .read(&format!("{k}.npy"))
                .map_err(|e| format!("curl bank {k}: {e:?}"))?)
        };
        let (_, length) = get("length")?;
        let (_, curl) = get("curl")?;
        let (shape, res) = get("res")?;
        let (_, sigma) = get("sigma")?;
        let t = *shape.get(1).ok_or("curl bank: res is not [n, t, 2]")?;
        Ok(Self {
            length,
            curl,
            res: res.chunks_exact(2).map(|c| [c[0], c[1]]).collect(),
            t,
            sigma: *sigma.first().ok_or("curl bank: no sigma")? as f64,
        })
    }
}

/// A little-endian `.npy` array of f2/f4/f8 as f32, with its shape.
fn npy(b: &[u8]) -> Result<(Vec<usize>, Vec<f32>), String> {
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err("npy: no magic".into());
    }
    let (hl, start) = if b[6] == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
    };
    let header = std::str::from_utf8(&b[start..start + hl]).map_err(|e| e.to_string())?;
    let field = |k: &str| {
        let i = header.find(k)? + k.len();
        Some(header[i..].trim_start_matches([' ', ':', '\'']).to_string())
    };
    let descr = field("'descr'").ok_or("npy: no descr")?;
    if field("'fortran_order'").is_some_and(|f| f.starts_with("True")) {
        return Err("npy: fortran order".into());
    }
    let shape_s = field("'shape'").ok_or("npy: no shape")?;
    let inner = &shape_s
        [shape_s.find('(').ok_or("npy: shape")? + 1..shape_s.find(')').ok_or("npy: shape")?];
    let shape: Vec<usize> = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|e| format!("npy shape: {e}")))
        .collect::<Result<_, _>>()?;
    let data = &b[start + hl..];
    let v: Vec<f32> = if descr.starts_with("<f2") {
        data.chunks_exact(2)
            .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    } else if descr.starts_with("<f4") {
        data.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    } else if descr.starts_with("<f8") {
        data.chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
            .collect()
    } else {
        return Err(format!("npy: dtype {descr}"));
    };
    Ok((shape, v))
}

/// SplitMix64 draws: uniform, normal (Box-Muller), index.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.uniform() * n as f64) as usize).min(n - 1)
    }
}

/// `smooth_strands`: a Gaussian along the strand, its ends extended by
/// point reflection.
fn smooth(p: &[V3], sigma: f64) -> Vec<V3> {
    let r = (3.0 * sigma) as usize;
    let k: Vec<f64> = (0..=2 * r)
        .map(|i| (-0.5 * ((i as f64 - r as f64) / sigma).powi(2)).exp())
        .collect();
    let ks: f64 = k.iter().sum();
    let n = p.len();
    let at = |i: i64| -> V3 {
        if i < 0 {
            sub(scale(p[0], 2.0), p[(-i) as usize])
        } else if i as usize >= n {
            let j = 2 * (n as i64 - 1) - i;
            sub(scale(p[n - 1], 2.0), p[j as usize])
        } else {
            p[i as usize]
        }
    };
    (0..n)
        .map(|i| {
            let mut s = [0.0; 3];
            for (j, w) in k.iter().enumerate() {
                s = add(s, scale(at(i as i64 + j as i64 - r as i64), w / ks));
            }
            s
        })
        .collect()
}

fn unit(v: V3) -> V3 {
    scale(v, 1.0 / norm(v).max(1e-6))
}

/// Segment directions, the last repeated.
fn tangents(c: &[V3]) -> Vec<V3> {
    let n = c.len();
    (0..n)
        .map(|i| {
            if i + 1 < n {
                unit(sub(c[i + 1], c[i]))
            } else {
                unit(sub(c[n - 1], c[n - 2]))
            }
        })
        .collect()
}

/// `transport_frames`: normals and binormals carried along `c` without twist.
fn frames(c: &[V3]) -> (Vec<V3>, Vec<V3>) {
    let t = tangents(c);
    let r = if dot(t[0], [0.0, 0.0, 1.0]).abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let mut n = unit(cross(t[0], r));
    let mut ns = vec![n];
    for ti in &t[1..] {
        n = unit(sub(n, scale(*ti, dot(n, *ti))));
        ns.push(n);
    }
    let bs = t.iter().zip(&ns).map(|(t, n)| cross(*t, *n)).collect();
    (ns, bs)
}

/// `curl_descriptor`: the mean angle between consecutive segments.
fn curl(p: &[V3]) -> f64 {
    let d: Vec<V3> = p.windows(2).map(|w| unit(sub(w[1], w[0]))).collect();
    let n = d.len().saturating_sub(1).max(1);
    d.windows(2)
        .map(|w| dot(w[0], w[1]).clamp(-1.0, 1.0).acos())
        .sum::<f64>()
        / n as f64
}

fn length(p: &[V3]) -> f64 {
    p.windows(2).map(|w| norm(sub(w[1], w[0]))).sum()
}

/// `strand_clumps`: k-means over (root, middle, tip), then each clump's
/// medoid (the member nearest its mean).
fn clumps(pts: &[Vec<V3>], rng: &mut Rng) -> (Vec<usize>, Vec<usize>) {
    let n = pts.len();
    let t = pts[0].len();
    let f: Vec<[f64; 9]> = pts
        .iter()
        .map(|p| {
            let (a, b, c) = (p[0], p[t / 2], p[t - 1]);
            [a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]]
        })
        .collect();
    let d2 =
        |a: &[f64; 9], b: &[f64; 9]| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    let k = (n / CLUMP).max(1);
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        order.swap(i, rng.below(i + 1));
    }
    let mut c: Vec<[f64; 9]> = order[..k].iter().map(|&i| f[i]).collect();
    let assign = |c: &[[f64; 9]]| -> Vec<usize> {
        f.iter()
            .map(|x| {
                (0..c.len())
                    .min_by(|&a, &b| d2(x, &c[a]).total_cmp(&d2(x, &c[b])))
                    .unwrap()
            })
            .collect()
    };
    for _ in 0..KMEANS_ITERS {
        let a = assign(&c);
        let mut sum = vec![[0.0; 9]; k];
        let mut cnt = vec![0usize; k];
        for (i, &j) in a.iter().enumerate() {
            cnt[j] += 1;
            for q in 0..9 {
                sum[j][q] += f[i][q];
            }
        }
        for j in 0..k {
            if cnt[j] > 0 {
                c[j] = sum[j].map(|s| s / cnt[j] as f64);
            }
        }
    }
    // Renumber the clumps in use, then each one's mean and medoid.
    let a = assign(&c);
    let mut id = vec![usize::MAX; k];
    let mut next = 0;
    let mut used: Vec<usize> = a.clone();
    used.sort_unstable();
    used.dedup();
    for &u in &used {
        id[u] = next;
        next += 1;
    }
    let a: Vec<usize> = a.iter().map(|&j| id[j]).collect();
    let mut mean = vec![[0.0; 9]; next];
    let mut cnt = vec![0usize; next];
    for (i, &j) in a.iter().enumerate() {
        cnt[j] += 1;
        for q in 0..9 {
            mean[j][q] += f[i][q];
        }
    }
    for j in 0..next {
        mean[j] = mean[j].map(|s| s / cnt[j].max(1) as f64);
    }
    let mut medoid = vec![0usize; next];
    let mut best = vec![f64::INFINITY; next];
    for (i, &j) in a.iter().enumerate() {
        let d = d2(&f[i], &mean[j]);
        if d <= best[j] {
            best[j] = d;
            medoid[j] = i;
        }
    }
    (a, medoid)
}

/// `add_curls`: the strands (equal point counts, the bank's) curled toward
/// `target` (per strand, the network's curl descriptor), each point kept out
/// of the head by `outside` (a point to its corrected position).
pub fn curl_strands(
    pts: &[Vec<V3>],
    target: &[f32],
    bank: &Bank,
    seed: u64,
    outside: impl Fn(V3) -> V3,
) -> Vec<Vec<V3>> {
    let n = pts.len();
    if n == 0 {
        return Vec::new();
    }
    let t = pts[0].len();
    let mut rng = Rng(seed);
    let target: Vec<f64> = target.iter().map(|c| (c * GAIN) as f64).collect();
    let (clump, medoid) = clumps(pts, &mut rng);
    let n_cl = medoid.len();
    let mut cl_cur = vec![0.0f64; n_cl];
    let mut cnt = vec![0.0f64; n_cl];
    for (i, &j) in clump.iter().enumerate() {
        cl_cur[j] += target[i];
        cnt[j] += 1.0;
    }
    // Each clump's curl: a random pick among the bank's nearest entries.
    let kb: Vec<[f32; 2]> = bank
        .curl
        .iter()
        .zip(&bank.length)
        .map(|(c, l)| [c / CURL_UNIT, l.max(1.0).ln() / LOG_LEN_UNIT])
        .collect();
    let field: Vec<Vec<V3>> = (0..n_cl)
        .map(|j| {
            let q = [
                (cl_cur[j] / cnt[j].max(1.0)) as f32 / CURL_UNIT,
                (length(&pts[medoid[j]]).max(1.0) as f32).ln() / LOG_LEN_UNIT,
            ];
            let mut near: Vec<(f32, usize)> = Vec::with_capacity(K_NN + 1);
            for (e, k) in kb.iter().enumerate() {
                let d = (k[0] - q[0]).powi(2) + (k[1] - q[1]).powi(2);
                if near.len() < K_NN || d < near[near.len() - 1].0 {
                    let at = near.partition_point(|x| x.0 <= d);
                    near.insert(at, (d, e));
                    near.truncate(K_NN);
                }
            }
            let pick = near[rng.below(near.len())].1;
            let ang = rng.uniform() * std::f64::consts::TAU;
            let (s, c) = ang.sin_cos();
            let (ns, bs) = frames(&smooth(&pts[medoid[j]], bank.sigma));
            (0..t)
                .map(|i| {
                    let r = bank.res[pick * bank.t + i.min(bank.t - 1)];
                    let (r0, r1) = (r[0] as f64, r[1] as f64);
                    let (a, b) = (c * r0 - s * r1, s * r0 + c * r1);
                    add(scale(ns[i], a), scale(bs[i], b))
                })
                .collect()
        })
        .collect();
    // Each strand's displacement: its clump's field across its own tangent,
    // faded in from the root (smoothstep).
    let disp: Vec<Vec<V3>> = (0..n)
        .map(|i| {
            let tg = tangents(&smooth(&pts[i], bank.sigma));
            (0..t)
                .map(|k| {
                    let d = field[clump[i]][k];
                    let d = sub(d, scale(tg[k], dot(d, tg[k])));
                    let x = (k as f64 / (t - 1) as f64 / ROOT_FADE).clamp(0.0, 1.0);
                    scale(d, x * x * (3.0 - 2.0 * x))
                })
                .collect()
        })
        .collect();
    // The clump's amplitude: the one bringing its strands' curl closest to
    // what was asked.
    let moved = |i: usize, sc: f64| -> Vec<V3> {
        pts[i]
            .iter()
            .zip(&disp[i])
            .map(|(p, d)| add(*p, scale(*d, sc)))
            .collect()
    };
    let mut err = vec![vec![0.0f64; n_cl]; SCALES];
    for (si, e) in err.iter_mut().enumerate() {
        let sc = MAX_SCALE * si as f64 / (SCALES - 1) as f64;
        for i in 0..n {
            e[clump[i]] += (curl(&moved(i, sc)) - target[i]).abs();
        }
    }
    let best: Vec<f64> = (0..n_cl)
        .map(|j| {
            let si = (0..SCALES)
                .min_by(|&a, &b| err[a][j].total_cmp(&err[b][j]))
                .unwrap();
            MAX_SCALE * si as f64 / (SCALES - 1) as f64
        })
        .collect();
    (0..n)
        .map(|i| {
            let sc = best[clump[i]] * (1.0 + JITTER * rng.normal());
            let mut out = moved(i, sc);
            for p in out.iter_mut().skip(1) {
                *p = outside(*p);
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transported_frames_stay_orthonormal_along_a_helix() {
        let c: Vec<V3> = (0..40)
            .map(|i| {
                let a = i as f64 * 0.3;
                [a.cos(), a.sin(), 0.2 * i as f64]
            })
            .collect();
        let (n, b) = frames(&c);
        let t = tangents(&c);
        for i in 0..c.len() {
            assert!(dot(n[i], t[i]).abs() < 1e-9 && (norm(n[i]) - 1.0).abs() < 1e-9);
            assert!(dot(b[i], n[i]).abs() < 1e-9);
        }
    }

    #[test]
    fn straight_strands_have_no_curl() {
        let p: Vec<V3> = (0..32).map(|i| [0.0, -(i as f64), 0.0]).collect();
        assert!(curl(&p) < 1e-9);
    }
}
