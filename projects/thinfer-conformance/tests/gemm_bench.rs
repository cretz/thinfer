//! The executor's MatMul at the shapes that dominate the character models'
//! denoisers (DiffLocks' token projections and feed-forwards, the head
//! views' attention): GFLOP/s, and a sample of outputs against the CPU.
//! Needs the GPU; `--nocapture` for the numbers.

use std::collections::HashMap;
use std::sync::Arc;

use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
use thinfer_core::onnx::proto::TensorData;
use thinfer_core::onnx::{LoadOptions, OnnxError, OnnxModel};
use thinfer_models::character::graph::{Builder, Tensors, int};

/// No checkpoint: every weight is an explicit initializer.
struct NoWeights;

impl Tensors for NoWeights {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn shape(&self, k: &str) -> Result<Vec<usize>, OnnxError> {
        Err(OnnxError::Io(format!("no weight {k}")))
    }
    fn f32s(&self, k: &str) -> Result<Vec<f32>, OnnxError> {
        Err(OnnxError::Io(format!("no weight {k}")))
    }
}

fn pseudo(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s % 2000) as f32 / 1000.0 - 1.0
        })
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn gemm_bench() {
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    // (m, k, n): DiffLocks level 0 qkv, GEGLU up, down; level 1 qkv; the
    // head views' attention scores.
    // (m, k, n, B stored [N, K] through `Gemm transB`); odd sizes check
    // the tiles' edges.
    for (m, k, n, trans) in [
        (16384usize, 1024usize, 3072usize, false),
        (16384, 1024, 2048, false),
        (16384, 1024, 1024, false),
        (4096, 2048, 6144, false),
        (6144, 40, 6144, false),
        (4096, 1024, 1024, true),
        (1001, 75, 333, true),
        (1001, 75, 333, false),
    ] {
        let a = pseudo(m * k, 1);
        let b = pseudo(k * n, 2);
        // A and B stay on the GPU (initializers); a scalar input feeds A
        // and only each row's mean comes back, so the time is the product's.
        let mut g = Builder::new(&NoWeights, &[("s", &[1, 1])]);
        let an = g.init(vec![m as i64, k as i64], TensorData::F32(a.clone()));
        let x = g.bin("Add", &an, "s");
        let y = if trans {
            let bt: Vec<f32> = (0..n * k).map(|i| b[(i % k) * n + i / k]).collect();
            let bn = g.init(vec![n as i64, k as i64], TensorData::F32(bt));
            g.node("Gemm", vec![x, bn], vec![int("transB", 1)])
        } else {
            let bn = g.init(vec![k as i64, n as i64], TensorData::F32(b.clone()));
            g.bin("MatMul", &x, &bn)
        };
        let z = g.reduce("ReduceMean", &y);
        let graph = g.output(&z, "z", &[m as i64, 1]);
        let shapes = HashMap::from([("s".to_string(), vec![1, 1])]);
        let model =
            OnnxModel::load_graph(Arc::clone(&backend), graph, &shapes, LoadOptions::default())
                .await
                .unwrap();
        let inputs = HashMap::from([("s".to_string(), vec![0.0f32])]);
        let out = model.run(&inputs).await.unwrap();
        let runs = 5;
        let t0 = std::time::Instant::now();
        for _ in 0..runs {
            let _ = model.run(&inputs).await.unwrap();
        }
        let secs = t0.elapsed().as_secs_f64() / runs as f64;
        let z = &out["z"].1;
        let mut max_err = 0.0f32;
        for s in 0..16 {
            let r = (s * 7919) % m;
            let mut row = vec![0.0f64; n];
            for i in 0..k {
                let av = a[r * k + i] as f64;
                for (c, v) in row.iter_mut().enumerate() {
                    *v += av * b[i * n + c] as f64;
                }
            }
            let want = (row.iter().sum::<f64>() / n as f64) as f32;
            max_err = max_err.max((z[r] - want).abs());
        }
        eprintln!(
            "[gemm {m}x{k}x{n}{}] {:.1} ms  {:.0} GFLOP/s  row-mean max err {max_err:.2e}",
            if trans { " transB" } else { "" },
            1e3 * secs,
            2.0 * (m * k * n) as f64 / secs / 1e9
        );
        assert!(max_err < 1e-3, "max err {max_err}");
    }
}

/// Conv2d (one group) at the head views' UNet shapes: time and sampled
/// outputs against the CPU.
#[tokio::test(flavor = "current_thread")]
async fn conv_bench() {
    use thinfer_models::character::graph::ints;
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    // (n, cin, h, cout, k, stride, pad)
    for (n, cin, h, cout, k, st, pad) in [
        (12usize, 320usize, 32usize, 320usize, 3usize, 1usize, 1usize),
        (12, 640, 16, 640, 3, 1, 1),
        (12, 320, 32, 640, 1, 1, 0),
        (12, 320, 32, 320, 3, 2, 1),
        (2, 48, 20, 64, 3, 1, 1),
        (1, 7, 13, 5, 3, 1, 1),
    ] {
        let ho = (h + 2 * pad - k) / st + 1;
        let x = pseudo(n * cin * h * h, 3);
        let w = pseudo(cout * cin * k * k, 4);
        let bias = pseudo(cout, 5);
        // Two graphs over the same conv: the whole output (checked) and its
        // rows' means (timed: reading back the output cost more than the conv).
        let build = |timed: bool| {
            let mut g = Builder::new(&NoWeights, &[("s", &[1, 1, 1, 1])]);
            let xn = g.init(
                vec![n as i64, cin as i64, h as i64, h as i64],
                TensorData::F32(x.clone()),
            );
            let wn = g.init(
                vec![cout as i64, cin as i64, k as i64, k as i64],
                TensorData::F32(w.clone()),
            );
            let bn = g.init(vec![cout as i64], TensorData::F32(bias.clone()));
            let xi = g.bin("Add", &xn, "s");
            let y = g.node(
                "Conv",
                vec![xi, wn, bn],
                vec![
                    ints("kernel_shape", vec![k as i64, k as i64]),
                    ints("pads", vec![pad as i64; 4]),
                    ints("strides", vec![st as i64, st as i64]),
                ],
            );
            if timed {
                let z = g.reduce("ReduceMean", &y);
                g.output(&z, "y", &[n as i64, cout as i64, ho as i64, 1])
            } else {
                g.output(&y, "y", &[n as i64, cout as i64, ho as i64, ho as i64])
            }
        };
        let shapes = HashMap::from([("s".to_string(), vec![1, 1, 1, 1])]);
        let inputs = HashMap::from([("s".to_string(), vec![0.0f32])]);
        let full = OnnxModel::load_graph(
            Arc::clone(&backend),
            build(false),
            &shapes,
            LoadOptions::default(),
        )
        .await
        .unwrap();
        let out = full.run(&inputs).await.unwrap();
        drop(full);
        let timed = OnnxModel::load_graph(
            Arc::clone(&backend),
            build(true),
            &shapes,
            LoadOptions::default(),
        )
        .await
        .unwrap();
        let _ = timed.run(&inputs).await.unwrap();
        let runs = 5;
        let t0 = std::time::Instant::now();
        for _ in 0..runs {
            let _ = timed.run(&inputs).await.unwrap();
        }
        let secs = t0.elapsed().as_secs_f64() / runs as f64;
        let y = &out["y"].1;
        let mut max_err = 0.0f32;
        for s in 0..64 {
            let (b, co, oy, ox) = (
                (s * 31) % n,
                (s * 7919) % cout,
                (s * 13) % ho,
                (s * 29) % ho,
            );
            let mut want = bias[co] as f64;
            for ci in 0..cin {
                for r in 0..k {
                    for c in 0..k {
                        let (iy, ix) = (
                            (oy * st + r) as i64 - pad as i64,
                            (ox * st + c) as i64 - pad as i64,
                        );
                        if iy < 0 || ix < 0 || iy >= h as i64 || ix >= h as i64 {
                            continue;
                        }
                        want += x[((b * cin + ci) * h + iy as usize) * h + ix as usize] as f64
                            * w[((co * cin + ci) * k + r) * k + c] as f64;
                    }
                }
            }
            max_err = max_err.max((y[((b * cout + co) * ho + oy) * ho + ox] - want as f32).abs());
        }
        let flops = 2.0 * (n * cout * ho * ho * cin * k * k) as f64;
        eprintln!(
            "[conv {n}x{cin}x{h}x{h} -> {cout} k{k} s{st}] {:.1} ms  {:.0} GFLOP/s  max err {max_err:.2e}",
            1e3 * secs,
            flops / secs / 1e9
        );
        assert!(max_err < 1e-3, "max err {max_err}");
    }
}

/// The fused `Attention` at the head views' (6144 joint-view tokens, heads of
/// 40; 1536 of 80) and DiffLocks' shapes (global level, cross-attention to
/// the image tokens): time and TFLOP/s of its two products, against the
/// spelled-out MatMul / Softmax / MatMul. Correctness is `onnx_ops`'s.
#[tokio::test(flavor = "current_thread")]
async fn attention_bench() {
    let backend = Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    );
    // (tq, tk, heads, d)
    for (tq, tk, heads, d) in [
        (6144usize, 6144usize, 8usize, 40usize),
        (1536, 1536, 8, 80),
        (384, 384, 8, 160),
        (1024, 1024, 16, 64),
        (16384, 1370, 16, 64),
    ] {
        for fused in [true, false] {
            let hd = (heads * d) as i64;
            let mut g = Builder::new(&NoWeights, &[("s", &[1, 1, 1])]);
            let q = g.init(
                vec![1, tq as i64, hd],
                TensorData::F32(pseudo(tq * heads * d, 1)),
            );
            let k = g.init(
                vec![1, tk as i64, hd],
                TensorData::F32(pseudo(tk * heads * d, 2)),
            );
            let v = g.init(
                vec![1, tk as i64, hd],
                TensorData::F32(pseudo(tk * heads * d, 3)),
            );
            let q = g.bin("Add", &q, "s");
            let (tq_, tk_, h_, d_) = (tq as i64, tk as i64, heads as i64, d as i64);
            let y = if fused {
                g.sdpa(&q, &k, &v, 1, tq_, tk_, h_, d_)
            } else {
                g.sdpa_tiled(&q, &k, &v, 1, tq_, tk_, h_, d_)
            };
            let z = g.reduce("ReduceMean", &y);
            let graph = g.output(&z, "z", &[1, tq as i64, 1]);
            let shapes = HashMap::from([("s".to_string(), vec![1, 1, 1])]);
            let model =
                OnnxModel::load_graph(Arc::clone(&backend), graph, &shapes, LoadOptions::default())
                    .await
                    .unwrap();
            let inputs = HashMap::from([("s".to_string(), vec![0.0f32])]);
            let _ = model.run(&inputs).await.unwrap();
            let runs = 5;
            let t0 = std::time::Instant::now();
            for _ in 0..runs {
                let _ = model.run(&inputs).await.unwrap();
            }
            let secs = t0.elapsed().as_secs_f64() / runs as f64;
            eprintln!(
                "[attention {tq}x{tk} h{heads} d{d} {}] {:.1} ms  {:.2} TFLOP/s",
                if fused { "fused" } else { "spelled out" },
                1e3 * secs,
                4.0 * (tq * tk * heads * d) as f64 / secs / 1e12
            );
        }
    }
}
