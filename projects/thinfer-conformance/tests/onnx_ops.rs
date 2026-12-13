//! ONNX executor ops vs host references on small hand-built graphs: the
//! tiled GEMM behind Gemm (transB, bias) and MatMul (A's leading dims folded
//! over a shared B; batched A x B), Exp, Erf, ReduceMax, the fused
//! `Attention`, Layer / RMS normalization and `Rotary`. Sizes straddle
//! the 64 x 64 tiles and the 16-deep K steps. Needs a GPU.
#![cfg(not(target_os = "macos"))]

use std::collections::HashMap;
use std::sync::Arc;

use thinfer_core::backend::{PowerPreference, WgpuBackend, WgpuConfig};
use thinfer_core::onnx::proto::{Attr, AttrValue, Graph, Node, OnnxTensor, TensorData, ValueInfo};
use thinfer_core::onnx::{LoadOptions, OnnxModel};

struct Rng(u64);
impl Rng {
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((self.0 >> 33) as u32) as f32 / u32::MAX as f32 * 4.0 - 2.0
            })
            .collect()
    }
}

async fn backend() -> Arc<WgpuBackend> {
    Arc::new(
        WgpuBackend::new_with_config(WgpuConfig {
            power_preference: PowerPreference::HighPerformance,
            timestamps: false,
            disable_coopmat: false,
        })
        .await
        .expect("wgpu adapter"),
    )
}

fn dims(d: &[usize]) -> Vec<i64> {
    d.iter().map(|&x| x as i64).collect()
}

/// A one-node graph: `inputs` fed at run time, `inits` constant, output "y".
fn one_node(
    op: &str,
    inputs: &[(&str, &[usize])],
    inits: &[(&str, &[usize], Vec<f32>)],
    attrs: Vec<Attr>,
) -> (Graph, HashMap<String, Vec<i64>>) {
    let mut names: Vec<String> = inputs.iter().map(|(n, _)| n.to_string()).collect();
    names.extend(inits.iter().map(|(n, _, _)| n.to_string()));
    let g = Graph {
        nodes: vec![Node {
            op_type: op.into(),
            name: "n".into(),
            inputs: names,
            outputs: vec!["y".into()],
            attrs,
        }],
        initializers: inits
            .iter()
            .map(|(n, d, v)| OnnxTensor {
                name: n.to_string(),
                dims: dims(d),
                data: TensorData::F32(v.clone()),
            })
            .collect(),
        inputs: inputs
            .iter()
            .map(|(n, d)| ValueInfo {
                name: n.to_string(),
                dims: d.iter().map(|&x| Some(x as i64)).collect(),
            })
            .collect(),
        outputs: vec![ValueInfo {
            name: "y".into(),
            dims: Vec::new(),
        }],
    };
    let shapes = inputs
        .iter()
        .map(|(n, d)| (n.to_string(), dims(d)))
        .collect();
    (g, shapes)
}

async fn run(
    b: &Arc<WgpuBackend>,
    (g, shapes): (Graph, HashMap<String, Vec<i64>>),
    feeds: &[(&str, &[f32])],
) -> Vec<f32> {
    let m = OnnxModel::load_graph(Arc::clone(b), g, &shapes, LoadOptions::default())
        .await
        .unwrap();
    let feeds = feeds
        .iter()
        .map(|(n, v)| (n.to_string(), v.to_vec()))
        .collect();
    m.run(&feeds).await.unwrap().remove("y").unwrap().1
}

fn check(label: &str, exp: &[f64], got: &[f32]) {
    assert_eq!(exp.len(), got.len(), "{label}: length");
    let (mut se, mut ee) = (0f64, 0f64);
    for (e, g) in exp.iter().zip(got) {
        se += (*g as f64 - e).powi(2);
        ee += e * e;
    }
    let rel = (se / ee.max(1e-30)).sqrt();
    println!("[{label}] n={} rel={rel:.3e}", exp.len());
    assert!(rel < 1e-5, "{label}: rel {rel}");
}

/// `a [m, k] @ b` per batch; `b` is `[k, n]` or (`trans_b`) `[n, k]`.
fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize, trans_b: bool) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for r in 0..m {
        for c in 0..n {
            out[r * n + c] = (0..k)
                .map(|i| {
                    let bv = if trans_b { b[c * k + i] } else { b[i * n + c] };
                    a[r * k + i] as f64 * bv as f64
                })
                .sum();
        }
    }
    out
}

#[tokio::test(flavor = "current_thread")]
async fn gemm_and_matmul() {
    let b = backend().await;
    let mut rng = Rng(7);
    let (m, k, n) = (67, 45, 70);

    // Gemm, transB, bias.
    let a = rng.vec(m * k);
    let w = rng.vec(n * k);
    let bias = rng.vec(n);
    let attrs = vec![Attr {
        name: "transB".into(),
        value: AttrValue::I(1),
    }];
    let got = run(
        &b,
        one_node(
            "Gemm",
            &[("a", &[m, k])],
            &[("w", &[n, k], w.clone()), ("c", &[n], bias.clone())],
            attrs,
        ),
        &[("a", &a)],
    )
    .await;
    let mut exp = matmul(&a, &w, m, k, n, true);
    for (i, e) in exp.iter_mut().enumerate() {
        *e += bias[i % n] as f64;
    }
    check("gemm transB bias", &exp, &got);

    // MatMul: a rank-3 A over a shared 2-D B.
    let a = rng.vec(2 * m * k);
    let w = rng.vec(k * n);
    let got = run(
        &b,
        one_node(
            "MatMul",
            &[("a", &[2, m, k])],
            &[("w", &[k, n], w.clone())],
            Vec::new(),
        ),
        &[("a", &a)],
    )
    .await;
    check("matmul shared B", &matmul(&a, &w, 2 * m, k, n, false), &got);

    // Batched MatMul (attention's per-head products).
    let batch = 3;
    let a = rng.vec(batch * m * k);
    let w = rng.vec(batch * k * n);
    let got = run(
        &b,
        one_node(
            "MatMul",
            &[("a", &[batch, m, k]), ("w", &[batch, k, n])],
            &[],
            Vec::new(),
        ),
        &[("a", &a), ("w", &w)],
    )
    .await;
    let exp: Vec<f64> = (0..batch)
        .flat_map(|i| {
            matmul(
                &a[i * m * k..(i + 1) * m * k],
                &w[i * k * n..(i + 1) * k * n],
                m,
                k,
                n,
                false,
            )
        })
        .collect();
    check("matmul batched", &exp, &got);
}

/// erf by its Maclaurin series (exact to f64 rounding for |x| <= 2).
fn erf(x: f64) -> f64 {
    let (mut term, mut sum) = (x, x);
    for n in 1..80 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

#[tokio::test(flavor = "current_thread")]
async fn exp_erf_reduce_max() {
    let b = backend().await;
    let x = Rng(11).vec(5 * 37);
    let shape: &[usize] = &[5, 37];
    let got = run(
        &b,
        one_node("Exp", &[("x", shape)], &[], Vec::new()),
        &[("x", &x)],
    )
    .await;
    check(
        "exp",
        &x.iter().map(|&v| (v as f64).exp()).collect::<Vec<_>>(),
        &got,
    );
    let got = run(
        &b,
        one_node("Erf", &[("x", shape)], &[], Vec::new()),
        &[("x", &x)],
    )
    .await;
    check(
        "erf",
        &x.iter().map(|&v| erf(v as f64)).collect::<Vec<_>>(),
        &got,
    );
    let axes = vec![Attr {
        name: "axes".into(),
        value: AttrValue::Ints(vec![-1]),
    }];
    let got = run(
        &b,
        one_node("ReduceMax", &[("x", shape)], &[], axes),
        &[("x", &x)],
    )
    .await;
    let exp: Vec<f64> = x
        .chunks_exact(37)
        .map(|r| r.iter().fold(f64::MIN, |a, &v| a.max(v as f64)))
        .collect();
    check("reduce max", &exp, &got);
}

/// `q [b, tq, heads * d]` over `k, v [b, tk, heads * d]`, scale 1 / sqrt(d).
#[allow(clippy::too_many_arguments)]
fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    b: usize,
    tq: usize,
    tk: usize,
    heads: usize,
    d: usize,
) -> Vec<f64> {
    let hd = heads * d;
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0; b * tq * hd];
    for bi in 0..b {
        for h in 0..heads {
            for r in 0..tq {
                let qo = (bi * tq + r) * hd + h * d;
                let s: Vec<f64> = (0..tk)
                    .map(|c| {
                        let ko = (bi * tk + c) * hd + h * d;
                        (0..d)
                            .map(|e| q[qo + e] as f64 * k[ko + e] as f64)
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                let p: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                let z: f64 = p.iter().sum();
                for e in 0..d {
                    out[qo + e] = (0..tk)
                        .map(|c| p[c] * v[(bi * tk + c) * hd + h * d + e] as f64)
                        .sum::<f64>()
                        / z;
                }
            }
        }
    }
    out
}

#[tokio::test(flavor = "current_thread")]
async fn fused_attention() {
    let b = backend().await;
    let mut rng = Rng(5);
    // (batch, tq, tk, heads, d): partial row / key tiles, d off the 16-deep
    // score slices and the 32-column output slices, cross-attention.
    for (bs, tq, tk, heads, d) in [
        (2, 70, 130, 3, 40),
        (1, 64, 64, 2, 64),
        (1, 100, 77, 1, 160),
        (1, 5, 300, 4, 80),
    ] {
        let hd = heads * d;
        let (q, k, v) = (
            rng.vec(bs * tq * hd),
            rng.vec(bs * tk * hd),
            rng.vec(bs * tk * hd),
        );
        let heads_attr = |n: &str| Attr {
            name: n.into(),
            value: AttrValue::I(heads as i64),
        };
        let got = run(
            &b,
            one_node(
                "Attention",
                &[
                    ("q", &[bs, tq, hd]),
                    ("k", &[bs, tk, hd]),
                    ("v", &[bs, tk, hd]),
                ],
                &[],
                vec![heads_attr("q_num_heads"), heads_attr("kv_num_heads")],
            ),
            &[("q", &q), ("k", &k), ("v", &v)],
        )
        .await;
        check(
            &format!("attention b{bs} tq{tq} tk{tk} h{heads} d{d}"),
            &attention(&q, &k, &v, bs, tq, tk, heads, d),
            &got,
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn layer_and_rms_norm() {
    let b = backend().await;
    let mut rng = Rng(9);
    let eps = 1e-5f32;
    let eps_attr = || Attr {
        name: "epsilon".into(),
        value: AttrValue::F(eps),
    };
    // Rows packed several to a workgroup (n 20, 37, 64; row counts off the
    // packing) and spanning several 256-thread passes (700).
    for (rows, n) in [(5usize, 37usize), (3, 700), (37, 64), (11, 20)] {
        let x = rng.vec(rows * n);
        let (scale, bias) = (rng.vec(n), rng.vec(n));
        let shape: &[usize] = &[rows, n];
        let want = |rms: bool, affine: bool| -> Vec<f64> {
            let mut out = Vec::with_capacity(rows * n);
            for r in x.chunks_exact(n) {
                let mean = if rms {
                    0.0
                } else {
                    r.iter().map(|&v| v as f64).sum::<f64>() / n as f64
                };
                let var = r.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
                let sd = (var + eps as f64).sqrt();
                out.extend(r.iter().enumerate().map(|(i, &v)| {
                    let y = (v as f64 - mean) / sd;
                    if affine {
                        y * scale[i] as f64 + bias[i] as f64
                    } else {
                        y
                    }
                }));
            }
            out
        };
        let got = run(
            &b,
            one_node(
                "LayerNormalization",
                &[("x", shape)],
                &[("s", &[n], scale.clone()), ("b", &[n], bias.clone())],
                vec![eps_attr()],
            ),
            &[("x", &x)],
        )
        .await;
        check(&format!("layer norm {rows}x{n}"), &want(false, true), &got);
        let got = run(
            &b,
            one_node("LayerNormalization", &[("x", shape)], &[], vec![eps_attr()]),
            &[("x", &x)],
        )
        .await;
        check(&format!("normalize {rows}x{n}"), &want(false, false), &got);
        let got = run(
            &b,
            one_node("RMSNormalization", &[("x", shape)], &[], vec![eps_attr()]),
            &[("x", &x)],
        )
        .await;
        check(&format!("rms norm {rows}x{n}"), &want(true, false), &got);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn rotary() {
    let b = backend().await;
    let mut rng = Rng(13);
    // x [t, h, d] rotated over its first `r` dims by per-(token, head) tables.
    let (t, h, d, r) = (7usize, 3usize, 20usize, 12usize);
    let half = r / 2;
    let x = rng.vec(t * h * d);
    let (c, s) = (rng.vec(t * h * half), rng.vec(t * h * half));
    let got = run(
        &b,
        one_node(
            "Rotary",
            &[
                ("x", &[t, h, d]),
                ("c", &[t, h, half]),
                ("s", &[t, h, half]),
            ],
            &[],
            vec![Attr {
                name: "rotary_dim".into(),
                value: AttrValue::I(r as i64),
            }],
        ),
        &[("x", &x), ("c", &c), ("s", &s)],
    )
    .await;
    let mut want = Vec::with_capacity(x.len());
    for (row, xr) in x.chunks_exact(d).enumerate() {
        let tab = |v: &[f32], j: usize| v[row * half + j] as f64;
        for e in 0..d {
            let xe = xr[e] as f64;
            want.push(if e < half {
                xe * tab(&c, e) - xr[e + half] as f64 * tab(&s, e)
            } else if e < r {
                let j = e - half;
                xe * tab(&c, j) + xr[j] as f64 * tab(&s, j)
            } else {
                xe
            });
        }
    }
    check("rotary", &want, &got);
}
