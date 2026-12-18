//! SAFE-Hair's test-time refinement (`safe_hair/refine.py`): the strands
//! are cut or grown to the length the photo shows, then a smooth
//! displacement field and a per-root length factor (two coarse grids over
//! the head) are fitted so the strands' projection covers the photo's hair,
//! stays off the face and body, and runs along the hair's orientation, the
//! strands keeping their segment lengths and off the head and torso.
//!
//! The reference fits with autograd; here every term's gradient is written
//! out. Its coverage term takes the nearest strand point to each sampled
//! hair pixel by brute force; here a pixel grid of the points finds the
//! same nearest point.

use crate::anny::geom::{V3, add, dot, norm, scale, sub};

use super::groom::{GroomPhoto, PhotoPx};
use super::safehair::Camera;

/// Every image cue at this side (`Target(res=256)`).
pub const RES: usize = 256;
/// The displacement grid (x, y, z cells) and the length grid, over this box
/// (mm, template frame).
const D_GRID: [usize; 3] = [14, 24, 14];
const L_GRID: [usize; 3] = [8, 10, 8];
const BOX_LO: V3 = [-230.0, -700.0, -270.0];
const BOX_HI: V3 = [230.0, 260.0, 270.0];
/// The length factor's log bounds.
const LOG_LAM: (f64, f64) = (-1.6, 0.12);
/// The displacement ramps in over this arc length (mm) from the root.
const RAMP: f64 = 30.0;
/// Adam: iterations, strands per step, learning rates (field, length),
/// the step after which both drop, and by how much.
pub const ITERS: usize = 500;
const BATCH: usize = 4000;
const LR: (f64, f64) = (0.5, 0.01);
const LR_DROP: f64 = 0.3;
/// Loss weights (`DEFAULT_WEIGHTS`).
const W_OUT: f64 = 1.0;
const W_COV: f64 = 1.0;
const W_ORI: f64 = 2.0;
const W_SMOOTH: f64 = 0.05;
const W_LSMOOTH: f64 = 0.5;
const W_MAG: f64 = 1e-5;
const W_COL: f64 = 5.0;
const W_SEG: f64 = 0.5;
/// Coverage: hair pixels sampled per step, front points kept at most,
/// Huber's delta (px).
const N_COVER: usize = 3000;
const MAX_FRONT: usize = 60000;
const HUBER: f64 = 2.0;
/// A point is seen when no nearer than the head's depth plus this (mm), and
/// in front when within this of its pixel's nearest point.
const DEPTH_SLACK: f64 = 1.0;
const FRONT_SLACK: f64 = 12.0;
/// Clearances (mm) kept from the head and the torso.
const HEAD_CLEAR: f64 = 2.0;
const TORSO_CLEAR: f64 = 3.0;
/// Points per strand while fitting (grown strands get more).
pub const T: usize = 48;
pub const T_LONG: usize = 64;

/// The photo's cues at `RES`: hair, face, body (not hair) masks, and the
/// hair's orientation (doubled-angle cos, sin, confidence).
pub struct Cues {
    pub hair: Vec<bool>,
    pub face: Vec<bool>,
    pub body: Vec<bool>,
    /// The body seen (as `body`, without where the parse never looked).
    pub bare: Vec<bool>,
    /// The background seen (parsed as neither hair nor body).
    pub empty: Vec<bool>,
    /// `[3][RES * RES]`.
    pub ori: Vec<f32>,
}

/// A signed distance: value and (unit) gradient.
pub trait Sdf: Sync {
    fn value(&self, p: V3) -> f64;

    /// Value and unit gradient (central differences, half a millimetre).
    fn eval(&self, p: V3) -> (f64, V3) {
        let e = 0.5;
        let g: V3 = std::array::from_fn(|i| {
            let (mut a, mut b) = (p, p);
            a[i] += e;
            b[i] -= e;
            self.value(a) - self.value(b)
        });
        (self.value(p), scale(g, 1.0 / (norm(g) + 1e-9)))
    }
}

/// The target: cues, the cost map (distance to hair; nothing on the body;
/// the face thrice), the hair pixels, the camera at `RES`, the head and
/// torso depth per pixel.
pub struct Target<'a> {
    cues: &'a Cues,
    cost: Vec<f32>,
    hair_px: Vec<[f64; 2]>,
    cam: Camera,
    depth: Vec<f64>,
}

impl<'a> Target<'a> {
    /// `cam` at its own size, `depth` the bust's depth per `RES` pixel
    /// (infinity where nothing).
    pub fn new(cues: &'a Cues, cam: &Camera, depth: Vec<f64>) -> Self {
        let c = cam.resized(RES);
        let dt = distance_to(&cues.hair);
        let cost = (0..RES * RES)
            .map(|i| {
                if cues.face[i] {
                    3.0 * dt[i]
                } else if cues.body[i] {
                    0.0
                } else {
                    dt[i]
                }
            })
            .collect();
        let hair_px = (0..RES * RES)
            .filter(|&i| cues.hair[i])
            .map(|i| [(i % RES) as f64 + 0.5, (i / RES) as f64 + 0.5])
            .collect();
        Self {
            cues,
            cost,
            hair_px,
            cam: c,
            depth,
        }
    }
}

/// Euclidean distance (px) from every pixel to the nearest `set` pixel
/// (zero on it): two-pass exact transform (Felzenszwalb-Huttenlocher).
fn distance_to(set: &[bool]) -> Vec<f32> {
    let n = RES;
    let inf = 1e20f64;
    let mut g = vec![0.0f64; n * n];
    let edt1 = |f: &[f64]| -> Vec<f64> {
        let mut d = vec![0.0; n];
        let mut v = vec![0usize; n];
        let mut z = vec![0.0f64; n + 1];
        let mut k = 0usize;
        z[0] = -inf;
        z[1] = inf;
        for q in 1..n {
            loop {
                let p = v[k];
                let s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64))
                    / (2.0 * q as f64 - 2.0 * p as f64);
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[1] = inf;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = inf;
                    break;
                }
            }
        }
        k = 0;
        for (q, dq) in d.iter_mut().enumerate() {
            while z[k + 1] < q as f64 {
                k += 1;
            }
            let p = v[k];
            *dq = ((q as f64 - p as f64).powi(2)) + f[p];
        }
        d
    };
    for x in 0..n {
        let col: Vec<f64> = (0..n)
            .map(|y| if set[y * n + x] { 0.0 } else { inf })
            .collect();
        let d = edt1(&col);
        for y in 0..n {
            g[y * n + x] = d[y];
        }
    }
    let mut out = vec![0.0f32; n * n];
    for y in 0..n {
        let d = edt1(&g[y * n..(y + 1) * n]);
        for x in 0..n {
            out[y * n + x] = d[x].sqrt() as f32;
        }
    }
    out
}

/// A field on a grid over the box: values `[ch][z][y][x]`, sampled
/// trilinearly (`align_corners=True`, border).
struct Field {
    dims: [usize; 3],
    ch: usize,
    v: Vec<f64>,
}

/// One sample: the 8 corner indices and weights, and each weight's
/// derivative along x, y, z (per mm).
struct Taps {
    idx: [usize; 8],
    w: [f64; 8],
    dw: [[f64; 3]; 8],
}

impl Field {
    fn new(dims: [usize; 3], ch: usize) -> Self {
        Self {
            dims,
            ch,
            v: vec![0.0; ch * dims[0] * dims[1] * dims[2]],
        }
    }

    fn cells(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    fn taps(&self, p: V3) -> Taps {
        let mut i0 = [0usize; 3];
        let mut f = [0.0f64; 3];
        let mut dc = [0.0f64; 3];
        for a in 0..3 {
            let n = self.dims[a];
            let scale = (n - 1) as f64 / (BOX_HI[a] - BOX_LO[a]);
            let c = (p[a] - BOX_LO[a]) * scale;
            let inside = c > 0.0 && c < (n - 1) as f64;
            let c = c.clamp(0.0, (n - 1) as f64);
            let b = (c.floor() as usize).min(n - 2);
            i0[a] = b;
            f[a] = c - b as f64;
            dc[a] = if inside { scale } else { 0.0 };
        }
        let [nx, ny, _] = self.dims;
        let mut t = Taps {
            idx: [0; 8],
            w: [0.0; 8],
            dw: [[0.0; 3]; 8],
        };
        for k in 0..8 {
            let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
            let wa: [f64; 3] = std::array::from_fn(|a| if o[a] == 1 { f[a] } else { 1.0 - f[a] });
            let da: [f64; 3] = std::array::from_fn(|a| if o[a] == 1 { dc[a] } else { -dc[a] });
            t.idx[k] = ((i0[2] + o[2]) * ny + (i0[1] + o[1])) * nx + (i0[0] + o[0]);
            t.w[k] = wa[0] * wa[1] * wa[2];
            t.dw[k] = [
                da[0] * wa[1] * wa[2],
                wa[0] * da[1] * wa[2],
                wa[0] * wa[1] * da[2],
            ];
        }
        t
    }

    fn at(&self, t: &Taps, c: usize) -> f64 {
        let base = c * self.cells();
        (0..8).map(|k| t.w[k] * self.v[base + t.idx[k]]).sum()
    }

    /// The spatial gradient of channel `c`.
    fn grad(&self, t: &Taps, c: usize) -> V3 {
        let base = c * self.cells();
        let mut g = [0.0; 3];
        for k in 0..8 {
            let v = self.v[base + t.idx[k]];
            for (ga, d) in g.iter_mut().zip(&t.dw[k]) {
                *ga += d * v;
            }
        }
        g
    }

    /// `tv`: the mean squared difference along each axis, summed; and its
    /// gradient added into `gv` times `w`.
    fn tv(&self, gv: &mut [f64], w: f64) -> f64 {
        let [nx, ny, nz] = self.dims;
        let mut total = 0.0;
        for (a, (step, count)) in [
            (1usize, (nx - 1) * ny * nz),
            (nx, nx * (ny - 1) * nz),
            (nx * ny, nx * ny * (nz - 1)),
        ]
        .into_iter()
        .enumerate()
        {
            let m = (count * self.ch) as f64;
            let mut s = 0.0;
            for c in 0..self.ch {
                let base = c * self.cells();
                for z in 0..nz {
                    for y in 0..ny {
                        for x in 0..nx {
                            let pos = [x, y, z];
                            if pos[a] + 1 >= self.dims[a] {
                                continue;
                            }
                            let i = base + (z * ny + y) * nx + x;
                            let d = self.v[i + step] - self.v[i];
                            s += d * d;
                            gv[i + step] += w * 2.0 * d / m;
                            gv[i] -= w * 2.0 * d / m;
                        }
                    }
                }
            }
            total += s / m;
        }
        total
    }
}

/// Adam over a flat parameter vector.
struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
    t: i32,
}

impl Adam {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }

    fn step(&mut self, p: &mut [f64], g: &[f64], lr: f64) {
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8);
        self.t += 1;
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        for i in 0..p.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            p[i] -= lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + eps);
        }
    }
}

/// SplitMix64 draws.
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

    fn below(&mut self, n: usize) -> usize {
        ((self.uniform() * n as f64) as usize).min(n - 1)
    }
}

/// The fitted deformation.
pub struct Deform {
    d: Field,
    lam: Field,
}

/// One strand through the deformation, with what its gradient needs.
struct Forward {
    q: Vec<V3>,
    /// Per output point: the input segment it lies on, its arc-length
    /// position, the undisplaced point (the field's taps there are
    /// recomputed going back: storing them cost 58 MB a step).
    seg: Vec<usize>,
    u: Vec<f64>,
    qp: Vec<V3>,
    lam: f64,
    lam_taps: Taps,
    /// Whether the length factor sits inside its bounds (else no gradient).
    lam_free: bool,
    len: f64,
}

fn smoothstep(x: f64) -> (f64, f64) {
    let x = x.clamp(0.0, 1.0);
    let inner = x > 0.0 && x < 1.0;
    (
        x * x * (3.0 - 2.0 * x),
        if inner { 6.0 * x * (1.0 - x) } else { 0.0 },
    )
}

impl Deform {
    pub fn new() -> Self {
        Self {
            d: Field::new(D_GRID, 3),
            lam: Field::new(L_GRID, 1),
        }
    }

    fn forward(&self, p: &[V3]) -> Forward {
        let len = p.windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
        self.forward_on(p, len, p.len())
    }

    /// [`Self::forward`] for a strand `len` long whose polyline `p` may run
    /// on past it, sampled at `t` points.
    fn forward_on(&self, p: &[V3], len: f64, t: usize) -> Forward {
        let np = p.len();
        let seg: Vec<f64> = p.windows(2).map(|w| norm(sub(w[1], w[0]))).collect();
        let lam_taps = self.lam.taps(p[0]);
        let raw = self.lam.at(&lam_taps, 0);
        let lam_free = raw > LOG_LAM.0 && raw < LOG_LAM.1;
        let lam = raw.clamp(LOG_LAM.0, LOG_LAM.1).exp();
        let mut cum = vec![0.0f64; np];
        for k in 1..np {
            cum[k] = cum[k - 1] + seg[k - 1];
        }
        let mut f = Forward {
            q: Vec::with_capacity(t),
            seg: Vec::with_capacity(t),
            u: Vec::with_capacity(t),
            qp: Vec::with_capacity(t),
            lam,
            lam_taps,
            lam_free,
            len,
        };
        for j in 0..t {
            let u = j as f64 / (t - 1) as f64 * lam * len;
            // searchsorted(cum, u) (left), clamped to a segment.
            let idx = cum.partition_point(|&c| c < u).clamp(1, np - 1) - 1;
            let sl = seg[idx].max(1e-6);
            let a = (u - cum[idx]) / sl;
            let qp = add(p[idx], scale(sub(p[idx + 1], p[idx]), a));
            let taps = self.d.taps(qp);
            let (w, _) = smoothstep(u / RAMP);
            let disp: V3 = std::array::from_fn(|c| self.d.at(&taps, c));
            f.q.push(add(qp, scale(disp, w)));
            f.seg.push(idx);
            f.u.push(u);
            f.qp.push(qp);
        }
        f
    }

    /// Back through one strand: `gq` (the loss's gradient at each output
    /// point) into the field's gradient `gd` and the length grid's `gl`;
    /// `glam` adds a direct gradient on the length factor.
    #[allow(clippy::too_many_arguments)]
    fn backward(
        &self,
        p: &[V3],
        f: &Forward,
        gq: &[V3],
        glam: f64,
        gd: &mut [f64],
        gl: &mut [f64],
    ) {
        let t = p.len();
        let cells = self.d.cells();
        let mut dlam = glam;
        for (j, &g) in gq.iter().enumerate().take(t) {
            if g == [0.0; 3] {
                continue;
            }
            let (w, dw) = smoothstep(f.u[j] / RAMP);
            let taps = self.d.taps(f.qp[j]);
            for c in 0..3 {
                for k in 0..8 {
                    gd[c * cells + taps.idx[k]] += g[c] * w * taps.w[k];
                }
            }
            // Through the arc-length position: the point slides along its
            // segment, the ramp and the field move with it.
            let i = f.seg[j];
            let dir = scale(
                sub(p[i + 1], p[i]),
                1.0 / norm(sub(p[i + 1], p[i])).max(1e-6),
            );
            let disp: V3 = std::array::from_fn(|c| self.d.at(&taps, c));
            let mut dq_du = add(dir, scale(disp, dw / RAMP));
            for (c, dq) in dq_du.iter_mut().enumerate() {
                *dq += w * dot(self.d.grad(&taps, c), dir);
            }
            let du_dlam = j as f64 / (t - 1) as f64 * f.len;
            dlam += dot(g, dq_du) * du_dlam;
        }
        if f.lam_free {
            for k in 0..8 {
                gl[f.lam_taps.idx[k]] += dlam * f.lam * f.lam_taps.w[k];
            }
        }
    }

    /// The strand deformed. Lengthened, it runs on along its own tail
    /// ([`Tail`]) rather than straight off its last segment.
    pub fn apply(&self, p: &[V3]) -> Vec<V3> {
        let len: f64 = p.windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
        let lam = self.lam.at(&self.lam.taps(p[0]), 0);
        let extra = (lam.clamp(LOG_LAM.0, LOG_LAM.1).exp() - 1.0) * len;
        match Tail::of(p) {
            Some(tail) if extra > 0.0 => {
                let mut ext = p.to_vec();
                let (mut x, mut run) = (p[p.len() - 1], 0.0);
                for k in 0.. {
                    // One segment past the end, so the last sample lands inside.
                    if run > extra + tail.adv {
                        break;
                    }
                    x = add(
                        add(x, scale(tail.m, tail.adv)),
                        tail.turn[k % tail.turn.len()],
                    );
                    run += tail.adv;
                    ext.push(x);
                }
                self.forward_on(&ext, len, p.len()).q
            }
            _ => self.forward(p).q,
        }
    }
}

impl Default for Deform {
    fn default() -> Self {
        Self::new()
    }
}

/// Fit the deformation to the target (`fit`): `strands` resampled to equal
/// point counts; `head` and `torso` the bodies they keep off.
pub fn fit(
    strands: &[Vec<V3>],
    tg: &Target,
    head: &dyn Sdf,
    torso: &dyn Sdf,
    iters: usize,
    seed: u64,
) -> Deform {
    let mut model = Deform::new();
    let nd = model.d.v.len();
    let nl = model.lam.v.len();
    let mut opt_d = Adam::new(nd);
    let mut opt_l = Adam::new(nl);
    let mut rng = Rng(seed);
    let seg0: Vec<f64> = strands
        .iter()
        .map(|s| s.windows(2).map(|w| norm(sub(w[1], w[0]))).sum::<f64>() / (s.len() - 1) as f64)
        .collect();
    let (mut lr_d, mut lr_l) = LR;
    // Time per phase (forward, image terms, the rest of the gradient).
    let mut phase = [0.0f64; 3];
    for it in 0..iters {
        let t0 = std::time::Instant::now();
        let b = BATCH.min(strands.len());
        let idx: Vec<usize> = (0..b).map(|_| rng.below(strands.len())).collect();
        let fw: Vec<Forward> = par(b, |r| {
            r.map(|s| model.forward(&strands[idx[s]]))
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();
        let mut gq: Vec<Vec<V3>> = fw.iter().map(|f| vec![[0.0; 3]; f.q.len()]).collect();
        let t1 = std::time::Instant::now();
        image_terms(&fw, tg, &mut gq, &mut rng);
        let t2 = std::time::Instant::now();
        // Collisions (points past the first two) and segment lengths, then
        // back through each strand: per thread, summed.
        let n_col: usize = fw.iter().map(|f| f.q.len().saturating_sub(2)).sum();
        let n_seg: usize = fw.iter().map(|f| f.q.len() - 1).sum();
        let parts = par(b, |r| {
            let mut gd = vec![0.0f64; nd];
            let mut gl = vec![0.0f64; nl];
            for s in r {
                let f = &fw[s];
                let mut g = gq[s].clone();
                let mut glam = 0.0;
                for (j, q) in f.q.iter().enumerate().skip(2) {
                    for (sdf, clear) in [(head, HEAD_CLEAR), (torso, TORSO_CLEAR)] {
                        // Nearly every point is clear: its gradient is never needed.
                        if sdf.value(*q) >= clear {
                            continue;
                        }
                        let (d, n) = sdf.eval(*q);
                        if d < clear {
                            let k = -2.0 * (clear - d) / n_col as f64 * W_COL;
                            g[j] = add(g[j], scale(n, k));
                        }
                    }
                }
                let want = seg0[idx[s]] * f.lam;
                for j in 0..f.q.len() - 1 {
                    let d = sub(f.q[j + 1], f.q[j]);
                    let l = norm(d).max(1e-12);
                    let ratio = l / (want + 1e-6) - 1.0;
                    let k = W_SEG * 2.0 * ratio / n_seg as f64;
                    let dl = scale(d, k / ((want + 1e-6) * l));
                    g[j + 1] = add(g[j + 1], dl);
                    g[j] = sub(g[j], dl);
                    glam += k * (-l / (want + 1e-6).powi(2)) * seg0[idx[s]];
                }
                model.backward(&strands[idx[s]], f, &g, glam, &mut gd, &mut gl);
            }
            (gd, gl)
        });
        let mut gd = vec![0.0f64; nd];
        let mut gl = vec![0.0f64; nl];
        for (pd, pl) in parts {
            gd.iter_mut().zip(&pd).for_each(|(a, b)| *a += b);
            gl.iter_mut().zip(&pl).for_each(|(a, b)| *a += b);
        }
        phase[0] += (t1 - t0).as_secs_f64();
        phase[1] += (t2 - t1).as_secs_f64();
        phase[2] += t2.elapsed().as_secs_f64();
        model.d.tv(&mut gd, W_SMOOTH);
        model.lam.tv(&mut gl, W_LSMOOTH);
        for (g, v) in gd.iter_mut().zip(&model.d.v) {
            *g += W_MAG * 2.0 * v / nd as f64;
        }
        opt_d.step(&mut model.d.v, &gd, lr_d);
        opt_l.step(&mut model.lam.v, &gl, lr_l);
        if it == (iters as f64 * 0.6) as usize {
            lr_d *= LR_DROP;
            lr_l *= LR_DROP;
        }
    }
    tracing::info!(target: thinfer_core::trace::DIAG, forward = format!("{:.1}", phase[0]), image = format!("{:.1}", phase[1]), backward = format!("{:.1}", phase[2]), "safe-hair refine time");
    model
}

/// `f` over `0..n` in contiguous ranges on up to `MAX_THREADS` threads,
/// results in range order.
pub fn par<R: Send>(n: usize, f: impl Fn(std::ops::Range<usize>) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(1, |t| t.get())
        .min(MAX_THREADS);
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        let f = &f;
        let hs: Vec<_> = (0..n)
            .step_by(chunk)
            .map(|lo| sc.spawn(move || f(lo..(lo + chunk).min(n))))
            .collect();
        hs.into_iter().map(|h| h.join().expect("worker")).collect()
    })
}

/// Threads the refinement's CPU work uses at most (the machine is shared:
/// leave room).
const MAX_THREADS: usize = 8;

/// The projection's Jacobian: pixel `[u, v]` per point, `d[u,v]/dX`.
fn project(cam: &Camera, x: V3) -> ([f64; 2], f64, [V3; 2]) {
    let c: V3 = std::array::from_fn(|i| dot(cam.r[i], x) + cam.t[i]);
    let z = c[2].max(1e-6);
    let (fx, fy) = (cam.k[0][0], cam.k[1][1]);
    let px = [c[0] / z * fx + cam.k[0][2], c[1] / z * fy + cam.k[1][2]];
    // d(c0/z)/dc = (1/z, 0, -c0/z^2); through R.
    let du: V3 = std::array::from_fn(|j| fx * (cam.r[0][j] / z - c[0] * cam.r[2][j] / (z * z)));
    let dv: V3 = std::array::from_fn(|j| fy * (cam.r[1][j] / z - c[1] * cam.r[2][j] / (z * z)));
    (px, c[2], [du, dv])
}

/// Bilinear sample of a `RES x RES` map (border), value and pixel gradient.
fn bilinear(map: &[f32], px: [f64; 2]) -> (f64, [f64; 2]) {
    let n = RES as f64;
    let cx = (px[0] - 0.5).clamp(0.0, n - 1.0);
    let cy = (px[1] - 0.5).clamp(0.0, n - 1.0);
    let (inx, iny) = (
        px[0] - 0.5 > 0.0 && px[0] - 0.5 < n - 1.0,
        px[1] - 0.5 > 0.0 && px[1] - 0.5 < n - 1.0,
    );
    let (x0, y0) = (
        (cx.floor() as usize).min(RES - 2),
        (cy.floor() as usize).min(RES - 2),
    );
    let (ax, ay) = (cx - x0 as f64, cy - y0 as f64);
    let at = |x: usize, y: usize| map[y * RES + x] as f64;
    let (a, b, c, d) = (
        at(x0, y0),
        at(x0 + 1, y0),
        at(x0, y0 + 1),
        at(x0 + 1, y0 + 1),
    );
    let v = (a * (1.0 - ax) + b * ax) * (1.0 - ay) + (c * (1.0 - ax) + d * ax) * ay;
    let gx = if inx {
        (b - a) * (1.0 - ay) + (d - c) * ay
    } else {
        0.0
    };
    let gy = if iny {
        (c - a) * (1.0 - ax) + (d - b) * ax
    } else {
        0.0
    };
    (v, [gx, gy])
}

/// A strand point seen by the camera: strand, point, pixel, depth, the
/// pixel's gradient in the point.
type Seen = (usize, usize, [f64; 2], f64, [V3; 2]);

/// The image terms' gradients (`image_terms`): the points' cost outside the
/// hair, the hair's coverage by the front points, the front points'
/// directions along the hair's orientation.
fn image_terms(fw: &[Forward], tg: &Target, gq: &mut [Vec<V3>], rng: &mut Rng) {
    let n = RES;
    // Every seen point (past the root, in front of the bust), projected per
    // thread; then each inside pixel's nearest depth.
    let pts: Vec<Seen> = par(fw.len(), |r| {
        let mut out = Vec::new();
        for s in r {
            for (j, q) in fw[s].q.iter().enumerate().skip(1) {
                let (px, z, jac) = project(&tg.cam, *q);
                if z <= 1.0 {
                    continue;
                }
                let x = px[0].floor().clamp(0.0, (n - 1) as f64) as usize;
                let y = px[1].floor().clamp(0.0, (n - 1) as f64) as usize;
                if z <= tg.depth[y * n + x] + DEPTH_SLACK {
                    out.push((s, j, px, z, jac));
                }
            }
        }
        out
    })
    .concat();
    let mut zbuf = vec![f64::INFINITY; n * n];
    for &(_, _, px, z, _) in &pts {
        if px[0] >= 0.0 && px[0] < n as f64 && px[1] >= 0.0 && px[1] < n as f64 {
            let k = px[1] as usize * n + px[0] as usize;
            zbuf[k] = zbuf[k].min(z);
        }
    }
    if pts.is_empty() {
        return;
    }
    // Outside the hair: the mean cost at the seen points.
    let nv = pts.len() as f64;
    let out: Vec<V3> = par(pts.len(), |r| {
        r.map(|i| {
            let (_, _, px, _, jac) = pts[i];
            let (_, g) = bilinear(&tg.cost, px);
            let k = W_OUT / nv;
            add(scale(jac[0], k * g[0]), scale(jac[1], k * g[1]))
        })
        .collect::<Vec<_>>()
    })
    .concat();
    for (&(s, j, ..), g) in pts.iter().zip(out) {
        gq[s][j] = add(gq[s][j], g);
    }
    // The front points: within the slack of their pixel's nearest.
    let mut front: Vec<usize> = (0..pts.len())
        .filter(|&i| {
            let px = pts[i].2;
            if !(px[0] >= 0.0 && px[0] < n as f64 && px[1] >= 0.0 && px[1] < n as f64) {
                return false;
            }
            let k = (px[1] as usize) * n + px[0] as usize;
            pts[i].3 <= zbuf[k] + FRONT_SLACK
        })
        .collect();
    if front.is_empty() || tg.hair_px.is_empty() {
        return;
    }
    // Coverage: each sampled hair pixel pulls its nearest front point.
    let mut cov_set = front.clone();
    if cov_set.len() > MAX_FRONT {
        cov_set = (0..MAX_FRONT)
            .map(|_| cov_set[rng.below(cov_set.len())])
            .collect();
    }
    // The points by pixel (counting sort: one flat index), then each
    // sampled hair pixel's nearest found ring by ring (only the ring's
    // perimeter: a box scan per ring cost the cube of the distance), the
    // samples drawn first and searched on threads.
    let pix = |i: usize| {
        let p = pts[i].2;
        (p[1] as usize) * n + p[0] as usize
    };
    let mut start = vec![0usize; n * n + 1];
    for &i in &cov_set {
        start[pix(i) + 1] += 1;
    }
    for c in 0..n * n {
        start[c + 1] += start[c];
    }
    let mut fill = start.clone();
    let mut cell = vec![0usize; cov_set.len()];
    for &i in &cov_set {
        let c = pix(i);
        cell[fill[c]] = i;
        fill[c] += 1;
    }
    let draws: Vec<[f64; 2]> = (0..N_COVER)
        .map(|_| tg.hair_px[rng.below(tg.hair_px.len())])
        .collect();
    let found: Vec<Option<(f64, usize)>> = par(draws.len(), |r| {
        r.map(|di| {
            let h = draws[di];
            let (hx, hy) = (h[0] as i64, h[1] as i64);
            let mut best: Option<(f64, usize)> = None;
            let visit = |x: i64, y: i64, best: &mut Option<(f64, usize)>| {
                if x < 0 || y < 0 || x >= n as i64 || y >= n as i64 {
                    return;
                }
                let c = y as usize * n + x as usize;
                for &i in &cell[start[c]..start[c + 1]] {
                    let p = pts[i].2;
                    let d = ((p[0] - h[0]).powi(2) + (p[1] - h[1]).powi(2)).sqrt();
                    if best.is_none_or(|b| d < b.0) {
                        *best = Some((d, i));
                    }
                }
            };
            let mut r = 0i64;
            while r < n as i64 {
                if r == 0 {
                    visit(hx, hy, &mut best);
                } else {
                    for x in hx - r..=hx + r {
                        visit(x, hy - r, &mut best);
                        visit(x, hy + r, &mut best);
                    }
                    for y in hy - r + 1..hy + r {
                        visit(hx - r, y, &mut best);
                        visit(hx + r, y, &mut best);
                    }
                }
                // Past this ring, every unseen point is farther than `r`.
                if best.is_some_and(|b| b.0 <= r as f64) {
                    break;
                }
                r += 1;
            }
            best
        })
        .collect::<Vec<_>>()
    })
    .concat();
    for (h, f) in draws.iter().zip(found) {
        let Some((d, i)) = f else { break };
        let dh = if d <= HUBER { d } else { HUBER };
        let k = W_COV * dh / (N_COVER as f64 * d.max(1e-9));
        let (s, j, p, _, jac) = pts[i];
        let g = [k * (p[0] - h[0]), k * (p[1] - h[1])];
        gq[s][j] = add(gq[s][j], add(scale(jac[0], g[0]), scale(jac[1], g[1])));
    }
    // Orientation: each front point's segment direction (doubled angle)
    // against the hair's.
    front.sort_unstable();
    let nf = front.len() as f64;
    // Per front point, its contributions (strand, point, gradient), on
    // threads; then added in.
    let adds: Vec<(usize, usize, V3)> = par(front.len(), |r| {
        let mut out = Vec::with_capacity(3 * r.len());
        for &i in &front[r] {
            let (s, j, p, _, jac) = pts[i];
            let f = &fw[s];
            let jn = if j + 1 < f.q.len() { j + 1 } else { j };
            let jp = if j + 1 < f.q.len() { j } else { j - 1 };
            let (pa, _, _) = project(&tg.cam, f.q[jp]);
            let (pb, _, jb) = project(&tg.cam, f.q[jn]);
            let sx = pb[0] - pa[0];
            let sy = pb[1] - pa[1];
            let l = (sx * sx + sy * sy).sqrt() + 1e-6;
            let (tx, ty) = (sx / l, sy / l);
            let o2 = [tx * tx - ty * ty, 2.0 * tx * ty];
            let (o_c, gc) = bilinear(&tg.cues.ori[0..RES * RES], p);
            let (o_s, gs) = bilinear(&tg.cues.ori[RES * RES..2 * RES * RES], p);
            let (_, gf) = bilinear(&tg.cues.ori[2 * RES * RES..], p);
            // l = conf - (o2 . [cos, sin]): through the sample position...
            let k = W_ORI / nf;
            let gpos = [
                k * (gf[0] - (o2[0] * gc[0] + o2[1] * gs[0])),
                k * (gf[1] - (o2[0] * gc[1] + o2[1] * gs[1])),
            ];
            out.push((s, j, add(scale(jac[0], gpos[0]), scale(jac[1], gpos[1]))));
            // ...and through the segment's direction.
            let d_o2 = [-k * o_c, -k * o_s];
            let d_tx = d_o2[0] * 2.0 * tx + d_o2[1] * 2.0 * ty;
            let d_ty = -d_o2[0] * 2.0 * ty + d_o2[1] * 2.0 * tx;
            // t = s / |s|: d t / d s = (I - t t^T) / |s|.
            let d_sx = (d_tx * (1.0 - tx * tx) - d_ty * tx * ty) / l;
            let d_sy = (d_ty * (1.0 - ty * ty) - d_tx * tx * ty) / l;
            let gb = add(scale(jb[0], d_sx), scale(jb[1], d_sy));
            out.push((s, jn, gb));
            out.push((s, jp, scale(gb, -1.0)));
        }
        out
    })
    .concat();
    for (s, j, g) in adds {
        gq[s][j] = add(gq[s][j], g);
    }
}

/// `resample`: each strand to `t` points evenly by arc length.
pub fn resample(strands: &[Vec<V3>], t: usize) -> Vec<Vec<V3>> {
    strands
        .iter()
        .map(|s| super::groom::resample(s, t))
        .collect()
}

/// The share of strands that may end below [`hemline`].
const HEM_SHARE: f64 = 0.1;

/// The height (mm) that all but [`HEM_SHARE`] of the strands end above.
fn hemline(strands: &[Vec<V3>]) -> Option<f64> {
    let mut low: Vec<f64> = strands
        .iter()
        .filter_map(|s| s.iter().map(|p| p[1]).min_by(f64::total_cmp))
        .collect();
    if low.len() < 10 {
        return None;
    }
    low.sort_by(f64::total_cmp);
    Some(low[(low.len() as f64 * HEM_SHARE) as usize])
}

/// `trim`: strands cut where they fall below `floor` (plus a random up to
/// `TRIM_JITTER`, never closer than `BELOW_ROOT` under their root).
pub fn trim(strands: &[Vec<V3>], floor: f64, seed: u64) -> Vec<Vec<V3>> {
    const BELOW_ROOT: f64 = 20.0;
    const TRIM_JITTER: f64 = 35.0;
    let mut rng = Rng(seed);
    strands
        .iter()
        .map(|s| {
            let lim = (floor + rng.uniform() * TRIM_JITTER).min(s[0][1] - BELOW_ROOT);
            match s.iter().position(|p| p[1] < lim) {
                None | Some(0) => s.clone(),
                Some(i) => {
                    let (a, b) = (s[i - 1], s[i]);
                    let f = (a[1] - lim) / (a[1] - b[1]).max(1e-6);
                    let mut out = s[..i].to_vec();
                    out.push(add(a, scale(sub(b, a), f)));
                    out
                }
            }
        })
        .collect()
}

/// `grow`: back strands ending above `grow_to` and heading down are
/// extended downward (bending toward gravity, kept off the head and torso)
/// until they pass their limit.
///
/// The reference steps a straight line from the tip. Here the extension
/// repeats the strand's own last half: its segments split into the half's
/// mean advance (which follows the reference's path: bent toward gravity,
/// pushed off the bodies) and what each turns away from it (its curl,
/// turned with the path), so a curly strand grows on curling. A straight
/// strand's segments are all advance: the reference's line.
pub fn grow(
    strands: &[Vec<V3>],
    grow_to: f64,
    head: &dyn Sdf,
    torso: &dyn Sdf,
    seed: u64,
) -> Vec<Vec<V3>> {
    const ROOT_Z_MAX: f64 = 10.0;
    // Front strands hanging beside the face (past its half width, mm) fall
    // as the back's do: a side lock over the shoulder ends with the rest
    // (only the back's grew, the sides stopped at the collarbones).
    const SIDE_X: f64 = 70.0;
    const STEP: f64 = 4.0;
    const MAX_LEN: f64 = 300.0;
    const JITTER: f64 = 30.0;
    const BEND: f64 = 0.15;
    let mut rng = Rng(seed);
    strands
        .iter()
        .map(|s| {
            let lim = grow_to - rng.uniform() * JITTER;
            let tip = s[s.len() - 1];
            let Some(Tail { m, adv, turn }) = Tail::of(s) else {
                return s.clone();
            };
            if !((s[0][2] < ROOT_Z_MAX || tip[0].abs() > SIDE_X) && tip[1] > lim && m[1] < -0.3) {
                return s.clone();
            }
            // The reference bends by BEND per STEP of advance.
            let bend = 1.0 - (1.0 - BEND).powf(adv / STEP);
            let mut out = s.clone();
            let (mut x, mut d) = (tip, m);
            let mut grown = 0.0;
            // The advance alone bounds the steps (pushes off a body could
            // otherwise hold the strand in place).
            for k in 0..(MAX_LEN / adv).ceil() as usize {
                d = add(scale(d, 1.0 - bend), [0.0, -bend, 0.0]);
                d = scale(d, 1.0 / (norm(d) + 1e-9));
                let r = rotate_onto(m, d, turn[k % turn.len()]);
                let mut xn = add(add(x, scale(d, adv)), r);
                for _ in 0..2 {
                    for (sdf, clear) in [(head, 2.0), (torso, 3.0)] {
                        let (v, g) = sdf.eval(xn);
                        if v < clear {
                            xn = add(xn, scale(g, clear - v));
                        }
                    }
                }
                let dd = sub(sub(xn, x), r);
                d = scale(dd, 1.0 / (norm(dd) + 1e-9));
                grown += norm(sub(xn, x));
                x = xn;
                out.push(x);
                if x[1] <= lim || grown >= MAX_LEN {
                    break;
                }
            }
            out
        })
        .collect()
}

/// A strand's last half as a mean advance and turns: the unit direction
/// `m` from its start to the tip, the advance `adv` each segment makes
/// along it, and each segment less that advance (they sum to zero).
struct Tail {
    m: V3,
    adv: f64,
    turn: Vec<V3>,
}

impl Tail {
    fn of(s: &[V3]) -> Option<Self> {
        let n = s.len();
        if n < 3 {
            return None;
        }
        let w0 = (n - 1) / 2;
        let chord = sub(s[n - 1], s[w0]);
        let adv = norm(chord) / (n - 1 - w0) as f64;
        if adv < 1e-6 {
            return None;
        }
        let m = scale(chord, 1.0 / norm(chord));
        let turn = s[w0..]
            .windows(2)
            .map(|w| sub(sub(w[1], w[0]), scale(m, adv)))
            .collect();
        Some(Self { m, adv, turn })
    }
}

/// `v` turned by the rotation taking unit `a` onto unit `b` (about their
/// common normal).
fn rotate_onto(a: V3, b: V3, v: V3) -> V3 {
    let c = dot(a, b);
    let k = crate::anny::geom::cross(a, b);
    if c <= -1.0 + 1e-9 {
        return scale(v, -1.0);
    }
    // Rodrigues with sin folded in: v c + (k x v) + k (k.v) / (1 + c).
    add(
        add(scale(v, c), crate::anny::geom::cross(k, v)),
        scale(k, dot(k, v) / (1.0 + c)),
    )
}

/// The torso SAFE-Hair keeps strands off (`Torso`): a neck cylinder, a
/// shoulder ellipsoid and a chest cylinder blended smoothly (mm, template
/// frame).
pub struct Torso;

impl Torso {
    fn cylinder(x: V3, cx: f64, cz: f64, rx: f64, rz: f64, y0: f64, y1: f64) -> f64 {
        let q = [(x[0] - cx) / rx, (x[2] - cz) / rz];
        let dr = ((q[0] * q[0] + q[1] * q[1]).sqrt() - 1.0) * rx.min(rz);
        let dy = (y0 - x[1]).max(x[1] - y1);
        let o = [dr.max(0.0), dy.max(0.0)];
        (o[0] * o[0] + o[1] * o[1]).sqrt() + dr.max(dy).min(0.0)
    }

    fn ellipsoid(x: V3, c: V3, r: V3) -> f64 {
        let p = sub(x, c);
        let k0 = norm([p[0] / r[0], p[1] / r[1], p[2] / r[2]]);
        let k1 = norm([
            p[0] / (r[0] * r[0]),
            p[1] / (r[1] * r[1]),
            p[2] / (r[2] * r[2]),
        ]);
        k0 * (k0 - 1.0) / k1.max(1e-9)
    }

    fn smin(a: f64, b: f64, k: f64) -> f64 {
        let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
        b * (1.0 - h) + a * h - k * h * (1.0 - h)
    }

    fn distance(x: V3) -> f64 {
        const K: f64 = 30.0;
        let a = Self::cylinder(x, 0.0, -18.0, 58.0, 58.0, -290.0, -95.0);
        let b = Self::ellipsoid(x, [0.0, -305.0, -15.0], [190.0, 80.0, 105.0]);
        let c = Self::cylinder(x, 0.0, -15.0, 175.0, 105.0, -700.0, -305.0);
        Self::smin(Self::smin(a, b, K), c, K)
    }
}

impl Sdf for Torso {
    fn value(&self, p: V3) -> f64 {
        Self::distance(p)
    }
}

/// A mesh's signed distance sampled on a voxel grid (trilinear; outside the
/// grid, plus the distance to it), as SAFE-Hair keeps its head's.
pub struct VoxelSdf {
    lo: V3,
    step: f64,
    dims: [usize; 3],
    v: Vec<f64>,
}

impl VoxelSdf {
    /// `sdf` sampled every `step` mm over the box `lo..hi`.
    pub fn new(lo: V3, hi: V3, step: f64, sdf: impl Fn(V3) -> f64 + Sync) -> Self {
        let dims: [usize; 3] =
            std::array::from_fn(|a| ((hi[a] - lo[a]) / step).ceil() as usize + 1);
        let v = par(dims[2], |zs| {
            let mut out = Vec::with_capacity(zs.len() * dims[0] * dims[1]);
            for z in zs {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        out.push(sdf([
                            lo[0] + x as f64 * step,
                            lo[1] + y as f64 * step,
                            lo[2] + z as f64 * step,
                        ]));
                    }
                }
            }
            out
        })
        .concat();
        Self { lo, step, dims, v }
    }

    fn distance(&self, p: V3) -> f64 {
        let mut i0 = [0usize; 3];
        let mut f = [0.0; 3];
        let mut out = 0.0f64;
        for a in 0..3 {
            let c = (p[a] - self.lo[a]) / self.step;
            let n = (self.dims[a] - 1) as f64;
            out += (-c).max(c - n).max(0.0).powi(2);
            let c = c.clamp(0.0, n);
            let b = (c.floor() as usize).min(self.dims[a] - 2);
            i0[a] = b;
            f[a] = c - b as f64;
        }
        let [nx, ny, _] = self.dims;
        let mut v = 0.0;
        for k in 0..8 {
            let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
            let w: f64 = (0..3)
                .map(|a| if o[a] == 1 { f[a] } else { 1.0 - f[a] })
                .product();
            v += w * self.v[((i0[2] + o[2]) * ny + i0[1] + o[1]) * nx + i0[0] + o[0]];
        }
        v + out.sqrt() * self.step
    }
}

impl Sdf for VoxelSdf {
    fn value(&self, p: V3) -> f64 {
        self.distance(p)
    }
}

/// Gabor orientation (`gabor_orientation`): 32 orientations of a 17 px
/// kernel (sigma 1.8, wavelength 4, aspect 0.75), the strongest per pixel
/// (perpendicular to the stripes), its confidence over the median response,
/// both smoothed as a doubled angle (sigma 2), confidence kept on `mask`.
/// Returns (theta, confidence) per pixel.
pub fn gabor(gray: &[f32], w: usize, h: usize, mask: &[bool]) -> (Vec<f32>, Vec<f32>) {
    const N: usize = 32;
    const K: i64 = 8;
    let (sigma, lambda, gamma) = (1.8f64, 4.0f64, 0.75f64);
    let resp: Vec<f32> = par(N, |os| {
        let mut out = Vec::with_capacity(os.len() * w * h);
        for o in os {
            let th = std::f64::consts::PI * o as f64 / N as f64;
            let (s, c) = th.sin_cos();
            // cv2.getGaborKernel: x' = x cos + y sin, y' = -x sin + y cos.
            let mut k = vec![0.0f64; (2 * K + 1).pow(2) as usize];
            for y in -K..=K {
                for x in -K..=K {
                    let (xr, yr) = (x as f64 * c + y as f64 * s, -(x as f64) * s + y as f64 * c);
                    let v = (-(xr * xr + gamma * gamma * yr * yr) / (2.0 * sigma * sigma)).exp()
                        * (std::f64::consts::TAU * xr / lambda).cos();
                    // OpenCV stores the kernel flipped in both axes.
                    k[((K - y) * (2 * K + 1) + (K - x)) as usize] = v;
                }
            }
            let mean = k.iter().sum::<f64>() / k.len() as f64;
            k.iter_mut().for_each(|v| *v -= mean);
            let reflect = |i: i64, n: usize| -> usize {
                let n = n as i64;
                let mut i = i;
                if i < 0 {
                    i = -i;
                }
                if i >= n {
                    i = 2 * n - 2 - i;
                }
                i.clamp(0, n - 1) as usize
            };
            for y in 0..h {
                for x in 0..w {
                    let mut acc = 0.0f64;
                    for ky in -K..=K {
                        let yy = reflect(y as i64 + ky, h);
                        for kx in -K..=K {
                            let xx = reflect(x as i64 + kx, w);
                            acc += k[((ky + K) * (2 * K + 1) + kx + K) as usize]
                                * gray[yy * w + xx] as f64;
                        }
                    }
                    out.push(acc.abs() as f32);
                }
            }
        }
        out
    })
    .concat();
    let n = w * h;
    let mut c2 = vec![0.0f32; n];
    let mut s2 = vec![0.0f32; n];
    let mut col = [0.0f32; N];
    for i in 0..n {
        for o in 0..N {
            col[o] = resp[o * n + i];
        }
        let (arg, mx) = col
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |b, (o, &v)| if v > b.1 { (o, v) } else { b });
        let mut sorted = col;
        sorted.sort_by(f32::total_cmp);
        let med = (sorted[N / 2 - 1] + sorted[N / 2]) / 2.0;
        let conf = (mx - med) / (mx + 1e-6);
        let th = std::f32::consts::PI * arg as f32 / N as f32 + std::f32::consts::FRAC_PI_2;
        c2[i] = (2.0 * th).cos() * conf;
        s2[i] = (2.0 * th).sin() * conf;
    }
    let c2 = gaussian_blur(&c2, w, h, 2.0);
    let s2 = gaussian_blur(&s2, w, h, 2.0);
    let theta = (0..n).map(|i| 0.5 * s2[i].atan2(c2[i])).collect();
    let conf = (0..n)
        .map(|i| {
            if mask[i] {
                (c2[i] * c2[i] + s2[i] * s2[i]).sqrt()
            } else {
                0.0
            }
        })
        .collect();
    (theta, conf)
}

/// OpenCV's `GaussianBlur` with the kernel size from sigma (`2 ceil(3
/// sigma) + 1`), reflecting at the borders.
fn gaussian_blur(img: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as i64;
    let k: Vec<f64> = (-r..=r)
        .map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp())
        .collect();
    let ks: f64 = k.iter().sum();
    let reflect = |i: i64, n: usize| -> usize {
        let n = n as i64;
        let i = if i < 0 {
            -i
        } else if i >= n {
            2 * n - 2 - i
        } else {
            i
        };
        i.clamp(0, n - 1) as usize
    };
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let s: f64 = (-r..=r)
                .map(|d| k[(d + r) as usize] * img[y * w + reflect(x as i64 + d, w)] as f64)
                .sum();
            tmp[y * w + x] = (s / ks) as f32;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let s: f64 = (-r..=r)
                .map(|d| k[(d + r) as usize] * tmp[reflect(y as i64 + d, h) * w + x] as f64)
                .sum();
            out[y * w + x] = (s / ks) as f32;
        }
    }
    out
}

/// A `side x side` map shrunk to `RES` by area averaging.
fn shrink(m: &[f32], side: usize) -> Vec<f32> {
    let f = side as f64 / RES as f64;
    (0..RES * RES)
        .map(|i| {
            let (oy, ox) = (i / RES, i % RES);
            let (y0, y1) = (
                (oy as f64 * f) as usize,
                (((oy + 1) as f64 * f).ceil() as usize).min(side),
            );
            let (x0, x1) = (
                (ox as f64 * f) as usize,
                (((ox + 1) as f64 * f).ceil() as usize).min(side),
            );
            let mut s = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    s += m[y * side + x];
                }
            }
            s / ((y1 - y0) * (x1 - x0)).max(1) as f32
        })
        .collect()
}

/// The cues at `RES` from masks and the orientation at `side` (`Target`):
/// masks by area and threshold (body not hair), orientation by nearest,
/// confidence by area over its 90th percentile on the hair.
pub fn cues(
    side: usize,
    hair: &[bool],
    face: &[bool],
    body: &[bool],
    bare: &[bool],
    empty: &[bool],
    theta: &[f32],
    conf: &[f32],
) -> Cues {
    let fl = |m: &[bool]| m.iter().map(|&b| b as u8 as f32).collect::<Vec<_>>();
    let hair_r: Vec<bool> = shrink(&fl(hair), side).iter().map(|&v| v > 0.5).collect();
    let face_r: Vec<bool> = shrink(&fl(face), side).iter().map(|&v| v > 0.5).collect();
    let not_hair = |m: &[bool]| -> Vec<bool> {
        shrink(&fl(m), side)
            .iter()
            .zip(&hair_r)
            .map(|(&v, &h)| v > 0.3 && !h)
            .collect()
    };
    let body_r = not_hair(body);
    let bare_r = not_hair(bare);
    let empty_r: Vec<bool> = shrink(&fl(empty), side)
        .iter()
        .zip(hair_r.iter().zip(&bare_r))
        .map(|(&v, (&h, &b))| v > 0.5 && !h && !b)
        .collect();
    let f = side as f64 / RES as f64;
    let th: Vec<f32> = (0..RES * RES)
        .map(|i| {
            let (y, x) = (
                ((i / RES) as f64 * f) as usize,
                ((i % RES) as f64 * f) as usize,
            );
            theta[y.min(side - 1) * side + x.min(side - 1)]
        })
        .collect();
    let cf = shrink(conf, side);
    let mut on_hair: Vec<f32> = cf
        .iter()
        .zip(&hair_r)
        .filter(|(_, h)| **h)
        .map(|(c, _)| *c)
        .collect();
    let p90 = if on_hair.is_empty() {
        1.0
    } else {
        on_hair.sort_by(f32::total_cmp);
        on_hair[((on_hair.len() - 1) as f64 * 0.9).round() as usize]
    };
    let cf: Vec<f32> = cf
        .iter()
        .zip(&hair_r)
        .map(|(c, h)| {
            if *h {
                (c / (p90 + 1e-6)).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let mut ori = Vec::with_capacity(3 * RES * RES);
    ori.extend(th.iter().zip(&cf).map(|(t, c)| (2.0 * t).cos() * c));
    ori.extend(th.iter().zip(&cf).map(|(t, c)| (2.0 * t).sin() * c));
    ori.extend_from_slice(&cf);
    Cues {
        hair: hair_r,
        face: face_r,
        body: body_r,
        bare: bare_r,
        empty: empty_r,
        ori,
    }
}

/// The hair's lowest extent (`hair_extent`): the height (mm) on the head's
/// mid line, 60 mm in front of the centre, that projects to just below the
/// lowest hair row; and whether the hair runs off the image's bottom.
pub fn hair_extent(tg: &Target) -> Option<(f64, bool)> {
    let last = (0..RES)
        .rev()
        .find(|&y| (0..RES).any(|x| tg.cues.hair[y * RES + x]))?;
    let row = last as f64 + 1.0;
    let y = (0..=1200)
        .map(|i| -900.0 + i as f64)
        .find(|&y| project(&tg.cam, [0.0, y, 60.0]).0[1] <= row)
        .unwrap_or(300.0);
    Some((y, last >= RES - 3))
}

/// `length_rule`: short hair (ending above the chin, inside the image) is cut
/// to a floor; longer hair is grown to where the photo shows it end.
/// Returns (floor, grow_to).
pub fn length_rule(tg: &Target, chin_y: f64) -> (Option<f64>, Option<f64>) {
    const SHORT_MARGIN: f64 = 20.0;
    const FLOOR_MARGIN: f64 = 50.0;
    const GROW_MARGIN: f64 = 30.0;
    let Some((y, leaves)) = hair_extent(tg) else {
        return (None, None);
    };
    if !leaves && y > chin_y - SHORT_MARGIN {
        return (Some(y - FLOOR_MARGIN), None);
    }
    (None, Some(y - if leaves { GROW_MARGIN } else { 0.0 }))
}

/// The bust's depth per `RES` pixel (camera z of the first surface: the head
/// mesh by ray, the torso by sphere tracing; infinity where nothing).
pub fn depth(cam: &Camera, head: &crate::anny::geom::TriBvh) -> Vec<f64> {
    let c = cam.resized(RES);
    let eye = c.position();
    (0..RES * RES)
        .map(|i| {
            let d = c.ray([(i % RES) as f64 + 0.5, (i / RES) as f64 + 0.5]);
            let mut best = head.ray(eye, d, f64::INFINITY);
            let mut t = 0.0;
            for _ in 0..128 {
                let s = Torso::distance(add(eye, scale(d, t)));
                if s < 0.5 {
                    best = Some(best.map_or(t, |b: f64| b.min(t)));
                    break;
                }
                t += s;
                if t > 5000.0 {
                    break;
                }
            }
            // The camera's z, as `project` measures it.
            best.map_or(f64::INFINITY, |t| c.project(add(eye, scale(d, t))).1)
        })
        .collect()
}

/// `silhouette_iou`: the strands' (points and segment midpoints) seen
/// pixels, grown by one, against the photo's hair (the body not counting
/// against them).
pub fn silhouette_iou(strands: &[Vec<V3>], tg: &Target) -> f64 {
    let grown = silhouette(strands, tg);
    let (mut inter, mut fp, mut fn_) = (0usize, 0usize, 0usize);
    for (i, &g) in grown.iter().enumerate() {
        let t = tg.cues.hair[i];
        inter += (g && t) as usize;
        fp += (g && !t && !tg.cues.body[i]) as usize;
        fn_ += (t && !g) as usize;
    }
    inter as f64 / (inter + fp + fn_).max(1) as f64
}

/// The strands' seen pixels (points and segment midpoints), grown by one.
fn silhouette(strands: &[Vec<V3>], tg: &Target) -> Vec<bool> {
    let n = RES;
    let mut m = vec![false; n * n];
    for s in strands {
        let mids = s.windows(2).map(|w| scale(add(w[0], w[1]), 0.5));
        for x in s.iter().copied().chain(mids) {
            let (px, z, _) = project(&tg.cam, x);
            let (xi, yi) = (px[0].round(), px[1].round());
            if xi < 0.0 || yi < 0.0 || xi >= n as f64 || yi >= n as f64 {
                continue;
            }
            let k = yi as usize * n + xi as usize;
            if z <= tg.depth[k] + DEPTH_SLACK {
                m[k] = true;
            }
        }
    }
    (0..n * n)
        .map(|i| {
            let (y, x) = ((i / n) as i64, (i % n) as i64);
            (-1..=1).any(|dy| {
                (-1..=1).any(|dx| {
                    let (yy, xx) = (y + dy, x + dx);
                    yy >= 0
                        && xx >= 0
                        && yy < n as i64
                        && xx < n as i64
                        && m[yy as usize * n + xx as usize]
                })
            })
        })
        .collect()
}

/// The whole refinement (`refine`): to length, fitted, applied, cut again.
pub fn refine(
    strands: &[Vec<V3>],
    tg: &Target,
    head: &dyn Sdf,
    torso: &dyn Sdf,
    chin_y: f64,
    seed: u64,
) -> Refined {
    if strands.is_empty() {
        return Refined {
            strands: Vec::new(),
            iou: 0.0,
            photo: None,
        };
    }
    let (floor, grow_to) = length_rule(tg, chin_y);
    let mut p = match floor {
        Some(f) => trim(strands, f, seed),
        None => strands.to_vec(),
    };
    if let Some(g) = grow_to {
        p = grow(&p, g, head, torso, seed);
        // Past the image the photo cannot say where the hair ends, but the
        // groom's own ends can: most end together (a cut), and the strands
        // its model drew far longer than the rest (sD: 1% past the hip, to
        // the knee) are cut at that hemline.
        // Never above where the photo shows the hair still falling.
        if let Some(hem) = hemline(&p) {
            p = trim(&p, hem.min(g), seed.wrapping_add(2));
        }
    }
    // The fit sees the strands at its own resolution (as the reference);
    // the field and length factor it finds then move the strands at theirs,
    // so their curls survive.
    let coarse = resample(&p, if grow_to.is_some() { T_LONG } else { T });
    let before = silhouette_iou(&coarse, tg);
    let model = fit(&coarse, tg, head, torso, ITERS, seed);
    let q: Vec<Vec<V3>> = p.iter().map(|s| model.apply(s)).collect();
    let iou = silhouette_iou(&q, tg);
    tracing::info!(target: thinfer_core::trace::DIAG, iou_before = format!("{before:.3}"), iou_after = format!("{iou:.3}"), floor = ?floor, grow_to = ?grow_to, "safe-hair refine fit");
    let strands = match floor {
        Some(f) => trim(&q, f, seed.wrapping_add(1)),
        None => q,
    };
    Refined {
        strands,
        iou,
        photo: Some(tg.photo()),
    }
}

impl Target<'_> {
    /// What the photo shows, for the groom (template frame).
    fn photo(&self) -> GroomPhoto {
        GroomPhoto {
            cam: self.cam,
            eye: self.cam.position(),
            res: RES,
            px: (0..RES * RES)
                .map(|i| {
                    let c = self.cues;
                    if c.hair[i] {
                        PhotoPx::Hair
                    } else if c.bare[i] {
                        PhotoPx::Body
                    } else if c.empty[i] {
                        PhotoPx::Empty
                    } else {
                        PhotoPx::Unknown
                    }
                })
                .collect(),
            depth: self.depth.clone(),
        }
    }
}

/// [`refine`]'s strands, how well their silhouette matches the photo's
/// hair (intersection over union), and the photo (template frame).
pub struct Refined {
    pub strands: Vec<Vec<V3>>,
    pub iou: f64,
    pub photo: Option<GroomPhoto>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A few strands drawn far longer than the rest do not move the
    /// hemline, and trimming there cuts them back to it.
    #[test]
    fn runaway_strands_are_cut_at_the_hemline() {
        let strand = |end: f64| -> Vec<V3> {
            (0..=10)
                .map(|i| [0.0, end * i as f64 / 10.0, 0.0])
                .collect()
        };
        let mut strands: Vec<Vec<V3>> = (0..95).map(|i| strand(-300.0 - i as f64 * 0.2)).collect();
        strands.extend((0..5).map(|_| strand(-900.0)));
        let hem = hemline(&strands).expect("a hemline");
        assert!((-320.0..=-300.0).contains(&hem), "hemline {hem}");
        let cut = trim(&strands, hem, 1);
        let lowest = cut
            .iter()
            .flat_map(|s| s.iter().map(|p| p[1]))
            .fold(f64::INFINITY, f64::min);
        assert!(lowest > -340.0, "a strand still reaches {lowest}");
    }

    /// A fitted camera's rotation carries the head's (uneven) scale: its
    /// position and pixel rays still invert `project` (the transpose put the
    /// eye ~9 cm off and hid the hair over the forehead behind the head).
    #[test]
    fn scaled_camera_rays_project_back() {
        let cam = Camera {
            r: [
                [0.984, -0.001, 0.022],
                [-0.003, -1.021, 0.057],
                [0.022, -0.060, -0.972],
            ],
            t: [4.5, 4.9, 1691.8],
            k: [[1883.7, 0.0, 256.0], [0.0, 1883.7, 256.0], [0.0, 0.0, 1.0]],
            size: 512,
        };
        let eye = cam.position();
        for px in [[256.0, 256.0], [40.0, 300.0], [480.0, 20.0]] {
            let x = add(eye, scale(cam.ray(px), 1600.0));
            let (back, z) = cam.project(x);
            assert!(z > 0.0);
            assert!(
                (back[0] - px[0]).abs() < 1e-6 && (back[1] - px[1]).abs() < 1e-6,
                "{px:?} -> {back:?}"
            );
        }
    }
}
