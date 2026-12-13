//! Dense decoder layers on the CPU (used natively; builds everywhere, a
//! zero-worker [`Pool`] spawning no threads).
//!
//! A stack larger than the VRAM budget otherwise streams every layer that
//! does not stay resident over the bus on every decode step: several GB per
//! token for a few KB of activations. Layers placed here instead run where
//! their weights already are (host RAM, read once from the source), and only
//! the hidden rows cross the bus. Decode is memory-bound, so a layer costs
//! its bytes over RAM bandwidth.
//!
//! The numerics follow the device kernels: RMSNorm, per-head q/k RMSNorm,
//! NeoX rope from the same `[cos, sin]` table, K/V rounded through f16 as the
//! device cache stores them, causal GQA attention, SiLU GLU.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use thinfer_core::mem::{MemAccount, RamCategory, RamCharge};
use thinfer_core::ops::llm::LlmWeight;
use thinfer_core::quant::{QuantKind, dequantize_row};

use zeroize::Zeroizing;

use super::dense::StackDims;

/// A fixed set of worker threads for data-parallel loops: [`Pool::run`]
/// hands out task indices until all are done, the caller working too.
pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

struct Shared {
    state: Mutex<PoolState>,
    wake: Condvar,
}

#[derive(Default)]
struct PoolState {
    /// The current job; a new one replaces it (`generation` + 1).
    job: Option<Arc<Job>>,
    generation: u64,
    stop: bool,
}

/// One `run`: its own counters, so a worker still holding a finished job
/// finds its tasks all taken and never calls its function again.
struct Job {
    /// Lifetime-erased `&(dyn Fn(usize) + Sync)`; valid until `done == tasks`
    /// (`run` waits for that before returning).
    f: *const (dyn Fn(usize) + Sync),
    tasks: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    finished: (Mutex<bool>, Condvar),
}

// SAFETY: `f` points at a `Sync` closure that outlives every call through it
// (see `Job::f`).
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    /// Take and run tasks until none are left.
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::AcqRel);
            if i >= self.tasks {
                return;
            }
            // SAFETY: `i < tasks`, so `run` has not returned (it waits for
            // this task's `done`), and the closure is alive.
            unsafe { (*self.f)(i) };
            if self.done.fetch_add(1, Ordering::AcqRel) + 1 == self.tasks {
                let (m, cv) = &self.finished;
                *m.lock().unwrap() = true;
                cv.notify_all();
            }
        }
    }
}

impl Pool {
    /// `threads` workers besides the caller (0: the caller does it all).
    pub fn new(threads: usize) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(PoolState::default()),
            wake: Condvar::new(),
        });
        let workers = (0..threads)
            .map(|_| {
                let shared = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let mut seen = 0u64;
                    loop {
                        let job = {
                            let mut s = shared.state.lock().unwrap();
                            while !s.stop && s.generation == seen {
                                s = shared.wake.wait(s).unwrap();
                            }
                            if s.stop {
                                return;
                            }
                            seen = s.generation;
                            s.job.clone()
                        };
                        if let Some(job) = job {
                            job.work();
                        }
                    }
                })
            })
            .collect();
        Self { shared, workers }
    }

    /// A pool sized to the machine: one worker per core but one (the caller
    /// is the last).
    pub fn for_machine() -> Self {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        Self::new(n.saturating_sub(1))
    }

    /// Threads working a `run` (workers and the caller).
    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// Call `f(i)` for every `i < tasks`, spread over the pool; returns when
    /// all are done.
    pub fn run(&self, tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if tasks == 0 {
            return;
        }
        // SAFETY: lifetime erasure only; `Job::f` documents the contract,
        // upheld by waiting for every task below.
        let f: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f) };
        let job = Arc::new(Job {
            f,
            tasks,
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            finished: (Mutex::new(false), Condvar::new()),
        });
        {
            let mut s = self.shared.state.lock().unwrap();
            s.job = Some(Arc::clone(&job));
            s.generation += 1;
        }
        self.shared.wake.notify_all();
        job.work();
        let (m, cv) = &job.finished;
        let mut finished = m.lock().unwrap();
        while !*finished {
            finished = cv.wait(finished).unwrap();
        }
        // The job's function must not outlive this call through the pool's
        // slot either.
        self.shared.state.lock().unwrap().job = None;
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().stop = true;
        self.shared.wake.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Shared mutable output for disjoint writes from pool tasks.
#[derive(Clone, Copy)]
struct Out(*mut f32);
// SAFETY: every task writes a disjoint range.
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// The base pointer (a method, so closures capture the `Sync` wrapper,
    /// not its raw field).
    fn ptr(self) -> *mut f32 {
        self.0
    }
}

/// One weight matrix `[n, k]` in its stored encoding (host bytes).
pub struct CpuMat {
    pub fmt: LlmWeight,
    pub bytes: Vec<u8>,
    pub n: usize,
    pub k: usize,
}

/// Output rows per pool task.
const ROWS_PER_TASK: usize = 32;

impl CpuMat {
    fn row_bytes(&self) -> usize {
        match self.fmt {
            LlmWeight::F32 => self.k * 4,
            LlmWeight::Bf16 => self.k * 2,
            LlmWeight::Quant(q) => q.bytes_for_elements(self.k as u64) as usize,
        }
    }

    /// `y[r, i] = W[i, :] . x[r, :]` (`+ y[r, i]` when `accumulate`) for
    /// `rows` rows of `x` (`[rows, k]`), `y` `[rows, n]`.
    pub fn gemv(&self, pool: &Pool, x: &[f32], y: &mut [f32], rows: usize, accumulate: bool) {
        let (n, k) = (self.n, self.k);
        debug_assert!(x.len() >= rows * k && y.len() >= rows * n);
        let out = Out(y.as_mut_ptr());
        let rb = self.row_bytes();
        let tasks = n.div_ceil(ROWS_PER_TASK);
        pool.run(tasks, &|t| {
            let mut scratch = Vec::new();
            let mut d = [0f32; 2];
            for i in t * ROWS_PER_TASK..((t + 1) * ROWS_PER_TASK).min(n) {
                let w = &self.bytes[i * rb..(i + 1) * rb];
                // Rows in pairs: one pass over the weight row for both.
                for r0 in (0..rows).step_by(2) {
                    let m = (rows - r0).min(2);
                    let xs = [&x[r0 * k..(r0 + 1) * k], &x[(r0 + m - 1) * k..(r0 + m) * k]];
                    self.dot2(w, xs, &mut d, &mut scratch);
                    for (j, &v) in d[..m].iter().enumerate() {
                        // SAFETY: row `i` belongs to this task alone.
                        unsafe {
                            let p = out.ptr().add((r0 + j) * n + i);
                            *p = if accumulate { *p + v } else { v };
                        }
                    }
                }
            }
        });
    }

    /// One weight row against two activation rows.
    fn dot2(&self, w: &[u8], x: [&[f32]; 2], out: &mut [f32; 2], scratch: &mut Vec<f32>) {
        if self.fmt == LlmWeight::Quant(QuantKind::Q8_0) {
            *out = dot2_q8_0(w, x);
        } else {
            *out = [self.dot(w, x[0], scratch), self.dot(w, x[1], scratch)];
        }
    }

    fn dot(&self, w: &[u8], x: &[f32], scratch: &mut Vec<f32>) -> f32 {
        match self.fmt {
            LlmWeight::Quant(QuantKind::Q8_0) => dot2_q8_0(w, [x, x])[0],
            LlmWeight::F32 => bytemuck::cast_slice::<u8, f32>(w)
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum(),
            LlmWeight::Bf16 => w
                .chunks_exact(2)
                .zip(x)
                .map(|(b, x)| half::bf16::from_le_bytes([b[0], b[1]]).to_f32() * x)
                .sum(),
            LlmWeight::Quant(q) => {
                scratch.resize(self.k, 0.0);
                dequantize_row(q, w, scratch);
                scratch.iter().zip(x).map(|(a, b)| a * b).sum()
            }
        }
    }
}

/// One Q8_0 row (`[f16 d, 32 x i8]` blocks) against two rows of `x`, each
/// weight converted once.
fn dot2_q8_0(w: &[u8], x: [&[f32]; 2]) -> [f32; 2] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the features are present.
        return unsafe { dot2_q8_0_avx2(w, x) };
    }
    let mut acc = [0.0f32; 2];
    for (bi, b) in w.chunks_exact(34).enumerate() {
        let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        for (a, xr) in acc.iter_mut().zip(x) {
            let s: f32 = b[2..]
                .iter()
                .zip(&xr[bi * 32..bi * 32 + 32])
                .map(|(&q, &v)| q as i8 as f32 * v)
                .sum();
            *a += d * s;
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot2_q8_0_avx2(w: &[u8], x: [&[f32]; 2]) -> [f32; 2] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 2];
    for (bi, b) in w.chunks_exact(34).enumerate() {
        let d = _mm256_set1_ps(half::f16::from_le_bytes([b[0], b[1]]).to_f32());
        let q = b[2..].as_ptr();
        let mut s = [_mm256_setzero_ps(); 2];
        for j in 0..4 {
            // SAFETY: 8 bytes of the block's 32 and 8 of each row's block.
            let qi = unsafe { _mm_loadl_epi64(q.add(8 * j) as *const __m128i) };
            let qf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qi));
            for (sr, xr) in s.iter_mut().zip(x) {
                let xv = unsafe { _mm256_loadu_ps(xr.as_ptr().add(bi * 32 + 8 * j)) };
                *sr = _mm256_fmadd_ps(qf, xv, *sr);
            }
        }
        for (a, sr) in acc.iter_mut().zip(s) {
            *a = _mm256_fmadd_ps(d, sr, *a);
        }
    }
    acc.map(|a| {
        let s = _mm_add_ps(_mm256_extractf128_ps(a, 1), _mm256_castps256_ps128(a));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
    })
}

/// One layer's weights on the host, in [`super::dense`]'s matrix order
/// (q, k, v, o, gate, up, down).
pub struct CpuLayer {
    pub mats: [CpuMat; 7],
    pub in_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub qk_norm: Option<(Vec<f32>, Vec<f32>)>,
}

/// One sequence's K and V for one layer, `[ctx, kv_width]` each, values
/// rounded through f16 as the device cache keeps them.
struct Kv {
    k: Zeroizing<Vec<f32>>,
    v: Zeroizing<Vec<f32>>,
}

/// Layers `first..first + layers.len()` of a dense stack on the CPU, with
/// their own caches for `seqs` sequences.
pub struct CpuStack {
    dims: StackDims,
    pub first: usize,
    layers: Vec<CpuLayer>,
    /// `[seq][layer]`.
    kv: Vec<Vec<Kv>>,
    ctx: usize,
    pool: Pool,
    _charge: RamCharge,
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
}

/// NeoX rope over each `dh` head of `x` (`heads` heads) from one row's
/// `[cos, sin]` pairs.
fn rope(x: &mut [f32], heads: usize, dh: usize, cs: &[f32]) {
    let half = dh / 2;
    for h in 0..heads {
        let b = h * dh;
        for i in 0..half {
            let (c, s) = (cs[2 * i], cs[2 * i + 1]);
            let (x0, x1) = (x[b + i], x[b + i + half]);
            x[b + i] = x0 * c - x1 * s;
            x[b + i + half] = x1 * c + x0 * s;
        }
    }
}

fn f16_round(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

impl CpuStack {
    /// `layers` placed from `first`, caches of `ctx` positions for `seqs`
    /// sequences, charged to `account` (weights and caches).
    pub fn new(
        dims: StackDims,
        first: usize,
        layers: Vec<CpuLayer>,
        seqs: usize,
        ctx: usize,
        account: Arc<MemAccount>,
    ) -> Self {
        let kvw = dims.kv_width() as usize;
        let kv: Vec<Vec<Kv>> = (0..seqs)
            .map(|_| {
                (0..layers.len())
                    .map(|_| Kv {
                        k: Zeroizing::new(vec![0.0; ctx * kvw]),
                        v: Zeroizing::new(vec![0.0; ctx * kvw]),
                    })
                    .collect()
            })
            .collect();
        let weights: usize = layers
            .iter()
            .flat_map(|l| l.mats.iter())
            .map(|m| m.bytes.len())
            .sum();
        let charge = RamCharge::new(
            account,
            RamCategory::Other,
            (weights + seqs * layers.len() * 2 * ctx * kvw * 4) as u64,
        );
        Self {
            dims,
            first,
            layers,
            kv,
            ctx,
            pool: Pool::for_machine(),
            _charge: charge,
        }
    }

    /// Layers this stack runs.
    pub fn range(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.layers.len()
    }

    /// Store one sequence's cache rows `pos0..pos0 + rows` of layer `li`
    /// (absolute index) from device-layout f16 bytes (`[rows, kv_width]`
    /// each): a prefill that ran on the device.
    pub fn load_kv(&mut self, seq: usize, li: usize, pos0: usize, k: &[u8], v: &[u8]) {
        let kvw = self.dims.kv_width() as usize;
        let c = &mut self.kv[seq][li - self.first];
        let rows = k.len() / 2 / kvw;
        for (dst, src) in [(&mut c.k, k), (&mut c.v, v)] {
            for (o, b) in dst[pos0 * kvw..(pos0 + rows) * kvw]
                .iter_mut()
                .zip(src.chunks_exact(2))
            {
                *o = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
            }
        }
    }

    /// One decode row per sequence at `pos` through every layer: `x` is
    /// `[seqs, hidden]` in and out; `cs` the position's rope pairs.
    pub fn step(&mut self, x: &mut [f32], pos: usize, cs: &[f32]) {
        assert!(pos < self.ctx, "cpu cache full");
        let d = self.dims;
        let (hd, nh, nkv, dh, ff) = (
            d.hidden as usize,
            d.heads as usize,
            d.kv_heads as usize,
            d.head_dim as usize,
            d.ffn as usize,
        );
        let (qw, kvw) = (nh * dh, nkv * dh);
        let seqs = self.kv.len();
        // Activations are job data: wiped when the step ends.
        let z = |n: usize| Zeroizing::new(vec![0f32; n]);
        let (mut h, mut q, mut k, mut v) =
            (z(seqs * hd), z(seqs * qw), z(seqs * kvw), z(seqs * kvw));
        let (mut ao, mut g, mut u, mut scratch) = (z(seqs * qw), z(seqs * ff), z(seqs * ff), z(dh));
        for li in 0..self.layers.len() {
            let l = &self.layers[li];
            for s in 0..seqs {
                rmsnorm(
                    &x[s * hd..(s + 1) * hd],
                    &l.in_norm,
                    d.eps,
                    &mut h[s * hd..(s + 1) * hd],
                );
            }
            l.mats[0].gemv(&self.pool, &h, &mut q, seqs, false);
            l.mats[1].gemv(&self.pool, &h, &mut k, seqs, false);
            l.mats[2].gemv(&self.pool, &h, &mut v, seqs, false);
            for s in 0..seqs {
                let (qs, ks) = (&mut q[s * qw..(s + 1) * qw], &mut k[s * kvw..(s + 1) * kvw]);
                if let Some((qn, kn)) = &l.qk_norm {
                    for hh in qs.chunks_exact_mut(dh) {
                        scratch.copy_from_slice(hh);
                        rmsnorm(&scratch, qn, d.eps, hh);
                    }
                    for hh in ks.chunks_exact_mut(dh) {
                        scratch.copy_from_slice(hh);
                        rmsnorm(&scratch, kn, d.eps, hh);
                    }
                }
                if d.rope_theta > 0.0 {
                    rope(qs, nh, dh, cs);
                    rope(ks, nkv, dh, cs);
                }
                let c = &mut self.kv[s][li];
                for (o, &val) in c.k[pos * kvw..(pos + 1) * kvw].iter_mut().zip(ks.iter()) {
                    *o = f16_round(val);
                }
                for (o, &val) in c.v[pos * kvw..(pos + 1) * kvw]
                    .iter_mut()
                    .zip(&v[s * kvw..(s + 1) * kvw])
                {
                    *o = f16_round(val);
                }
            }
            self.attention(&q, &mut ao, li, pos);
            let l = &self.layers[li];
            l.mats[3].gemv(&self.pool, &ao, x, seqs, true);
            for s in 0..seqs {
                rmsnorm(
                    &x[s * hd..(s + 1) * hd],
                    &l.post_norm,
                    d.eps,
                    &mut h[s * hd..(s + 1) * hd],
                );
            }
            l.mats[4].gemv(&self.pool, &h, &mut g, seqs, false);
            l.mats[5].gemv(&self.pool, &h, &mut u, seqs, false);
            for (a, b) in g.iter_mut().zip(u.iter()) {
                *a = *a / (1.0 + (-*a).exp()) * b;
            }
            l.mats[6].gemv(&self.pool, &g, x, seqs, true);
        }
    }

    /// The final norm (`norm`) of each sequence's row of `x` into `hid`,
    /// then `head` over those rows into `logits` (`[seqs, head.n]`).
    pub fn head(
        &self,
        x: &[f32],
        norm: &[f32],
        head: &CpuMat,
        hid: &mut [f32],
        logits: &mut [f32],
    ) {
        let hd = self.dims.hidden as usize;
        for (xr, hr) in x.chunks_exact(hd).zip(hid.chunks_exact_mut(hd)) {
            rmsnorm(xr, norm, self.dims.eps, hr);
        }
        head.gemv(&self.pool, hid, logits, x.len() / hd, false);
    }

    /// Causal GQA attention of each sequence's `q` row over its cache
    /// `0..=pos` of layer `li` (local index), into `ao`.
    fn attention(&self, q: &[f32], ao: &mut [f32], li: usize, pos: usize) {
        let d = self.dims;
        let (nh, nkv, dh) = (d.heads as usize, d.kv_heads as usize, d.head_dim as usize);
        let (qw, kvw) = (nh * dh, nkv * dh);
        let seqs = self.kv.len();
        let scale = 1.0 / (dh as f32).sqrt();
        let out = Out(ao.as_mut_ptr());
        let kv = &self.kv;
        self.pool.run(seqs * nh, &|t| {
            let (s, h) = (t / nh, t % nh);
            let c = &kv[s][li];
            let kh = h / (nh / nkv);
            let qh = &q[s * qw + h * dh..s * qw + (h + 1) * dh];
            let mut w: Zeroizing<Vec<f32>> = Zeroizing::new(
                (0..=pos)
                    .map(|p| {
                        let kr = &c.k[p * kvw + kh * dh..p * kvw + (kh + 1) * dh];
                        qh.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect(),
            );
            let m = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut z = 0.0;
            for v in w.iter_mut() {
                *v = (*v - m).exp();
                z += *v;
            }
            // SAFETY: head `h` of sequence `s` belongs to this task alone.
            let o = unsafe { std::slice::from_raw_parts_mut(out.ptr().add(s * qw + h * dh), dh) };
            o.fill(0.0);
            for (p, &a) in w.iter().enumerate() {
                let vr = &c.v[p * kvw + kh * dh..p * kvw + (kh + 1) * dh];
                for (oi, vi) in o.iter_mut().zip(vr) {
                    *oi += a / z * vi;
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_runs_every_task_once() {
        let pool = Pool::new(3);
        for tasks in [1usize, 7, 64, 1000] {
            let hits: Vec<AtomicUsize> = (0..tasks).map(|_| AtomicUsize::new(0)).collect();
            pool.run(tasks, &|i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn q8_0_gemv_matches_dequantized_f32() {
        let (n, k) = (70usize, 96usize);
        let mut bytes = Vec::new();
        let mut dense = vec![0f32; n * k];
        for i in 0..n {
            for b in 0..k / 32 {
                let d = 0.01 + 0.001 * (i + b) as f32;
                bytes.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                let d = half::f16::from_f32(d).to_f32();
                for j in 0..32 {
                    let q = ((i * 7 + b * 13 + j * 5) % 255) as i32 - 127;
                    bytes.push(q as i8 as u8);
                    dense[i * k + b * 32 + j] = d * q as f32;
                }
            }
        }
        let m = CpuMat {
            fmt: LlmWeight::Quant(QuantKind::Q8_0),
            bytes,
            n,
            k,
        };
        let x: Vec<f32> = (0..2 * k)
            .map(|i| ((i * 37) % 19) as f32 / 9.0 - 1.0)
            .collect();
        let mut y = vec![0f32; 2 * n];
        m.gemv(&Pool::new(2), &x, &mut y, 2, false);
        for r in 0..2 {
            for i in 0..n {
                let want: f32 = (0..k).map(|j| dense[i * k + j] * x[r * k + j]).sum();
                assert!(
                    (y[r * n + i] - want).abs() < 1e-3 * want.abs().max(1.0),
                    "{r} {i}"
                );
            }
        }
    }
}
