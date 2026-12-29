//! The GPU path without the model (macOS: these need Metal). The in-kernel decoders against the
//! reference's own decoded fixtures, bit for bit; routing and argmax ties; the GEMV's tails; and the
//! whole forward pass of the seven-layer synthetic model (`reference::forward::tests`) against the
//! CPU reference, token by token: every kernel on its own inputs, and the stream after every visit
//! with the reference's experts forced.

use std::sync::Mutex;

use serde_json::Value;

use super::check::{check_token, diff};
use super::engine::{Engine, KvFormat, f16_to_f32};
use crate::formats::{f32_to_bf16, nvfp4_global_scale};
use crate::reference::forward::Reference;
use crate::reference::forward::tests::with_tiny;
use crate::reference::ops::route;
use crate::reference::weights::Weights;
use crate::routes::Routes;

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn bits(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

/// The GPU's decoders, compiled as the inference kernels are, give mx.dequantize's f32 bits.
#[test]
fn gpu_decoders_match_the_reference_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let fx: Value = serde_json::from_str(include_str!("../../fixtures/decoders.json")).unwrap();
        let mut n = 0;
        for c in fx["nvfp4"].as_array().unwrap() {
            let amax = f32::from_bits(c["amax_bits"].as_u64().unwrap() as u32);
            let den = f32::from_bits(c["denominator_bits"].as_u64().unwrap() as u32);
            let gs = nvfp4_global_scale(amax, den) / 2688.0;
            for b in c["blocks"].as_array().unwrap() {
                // One 16-element block, padded to the kernel's 32 by repeating it.
                let codes = hex(b["codes"].as_str().unwrap());
                let sc = hex(b["scale"].as_str().unwrap());
                let got = eng.decode_nvfp4_on_gpu(&[codes.clone(), codes].concat(), &[sc[0], sc[0]], gs).unwrap();
                let gb: Vec<u32> = got[..16].iter().map(|x| x.to_bits()).collect();
                assert_eq!(gb, bits(&b["expected_bits"]), "NVFP4 layer {} {} expert {} row {}", c["layer"], c["tensor"], c["expert"], c["row"]);
                n += 16;
            }
            if let Some(full) = c.get("full_row") {
                let got = eng.decode_nvfp4_on_gpu(&hex(full["codes"].as_str().unwrap()), &hex(full["scales"].as_str().unwrap()), gs).unwrap();
                assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), bits(&full["expected_bits"]));
                n += got.len();
            }
        }
        for c in fx["mxfp8"].as_array().unwrap() {
            for b in c["blocks"].as_array().unwrap() {
                let got = eng.decode_mxfp8_on_gpu(&hex(b["values"].as_str().unwrap()), &hex(b["scale"].as_str().unwrap())).unwrap();
                assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), bits(&b["expected_bits"]), "MXFP8 layer {} expert {} row {}", c["layer"], c["expert"], c["row"]);
                n += 32;
            }
            if let Some(full) = c.get("full_row") {
                let got = eng.decode_mxfp8_on_gpu(&hex(full["values"].as_str().unwrap()), &hex(full["scales"].as_str().unwrap())).unwrap();
                assert_eq!(got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), bits(&full["expected_bits"]));
                n += got.len();
            }
        }
        assert!(n > 8000, "{n}");
    });
}

#[test]
fn gpu_routing_ties_go_to_the_lower_index_and_weights_match() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        // 128 experts with ties: logits repeat every 16, so many score + bias values are equal.
        let logits: Vec<f32> = (0..128).map(|i| ((i % 16) as f32 - 8.0) * 0.37).collect();
        let bias: Vec<f32> = (0..128).map(|i| if i % 3 == 0 { 0.01 } else { 0.0 }).collect();
        // The experts exactly; the weights to f32 rounding (Metal's exp and the CPU's libm exp
        // can differ in the last bit, which reaches a score through 1 / (1 + e^|x|)).
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-6 * y.abs());
        let (ids, w) = eng.route_on_gpu(&logits, &bias, 8, None, 8.0).unwrap();
        let want = route(&logits, &bias, 8, 8.0);
        assert_eq!(ids, want.iter().map(|x| x.0).collect::<Vec<_>>());
        assert!(close(&w, &want.iter().map(|x| x.1).collect::<Vec<_>>()), "{w:?} {want:?}");
        // Forced experts: weights from their scores, the same formula.
        let forced = [5usize, 100, 3, 64, 7, 8, 9, 127];
        let (ids, w) = eng.route_on_gpu(&logits, &bias, 8, Some(&forced), 8.0).unwrap();
        assert_eq!(ids, forced);
        let want = crate::reference::ops::route_forced(&logits, &forced, 8.0);
        assert!(close(&w, &want.iter().map(|x| x.1).collect::<Vec<_>>()), "{w:?} {want:?}");
        // Fewer experts than lanes (the tiny model has 8, top 2).
        let (ids, _) = eng.route_on_gpu(&logits[..8], &bias[..8], 2, None, 8.0).unwrap();
        assert_eq!(ids, route(&logits[..8], &bias[..8], 2, 8.0).iter().map(|x| x.0).collect::<Vec<_>>());
    });
}

#[test]
fn gpu_argmax_takes_the_first_maximum() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let mut v: Vec<f32> = (0..200_058).map(|i| ((i * 7919) % 10007) as f32 * 1e-3).collect();
        v[150_000] = 99.0;
        v[50_001] = 99.0;
        v[199_999] = 99.0;
        assert_eq!(eng.argmax_on_gpu(&v).unwrap(), (50_001, 99.0));
        let v = vec![-1.0f32; 37];
        assert_eq!(eng.argmax_on_gpu(&v).unwrap(), (0, -1.0));
    });
}

#[test]
fn gpu_gemv_handles_short_rows_and_tails() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        for (rows, cols) in [(1usize, 8usize), (3, 64), (37, 2304), (1000, 72), (9, 4608)] {
            let w: Vec<f32> = (0..rows * cols).map(|i| (((i * 2654435761) % 1000) as f32 - 500.0) / 700.0).collect();
            let wb: Vec<u16> = w.iter().map(|&x| f32_to_bf16(x)).collect();
            let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) / 5.0).collect();
            let want: Vec<f32> = (0..rows).map(|r| (0..cols).map(|c| crate::formats::bf16_to_f32(wb[r * cols + c]) as f64 * x[c] as f64).sum::<f64>() as f32).collect();
            let got = eng.gemv_on_gpu(&wb, rows, cols, &x, 0.0).unwrap();
            let d = diff(&got, &want);
            assert!(d.rel_l2 < 1e-6, "{rows} × {cols}: {d:?}");
            let capped = eng.gemv_on_gpu(&wb, rows, cols, &x, 3.0).unwrap();
            for (c, g) in capped.iter().zip(&got) {
                assert!((c - (g / 3.0).tanh() * 3.0).abs() < 1e-6);
            }
        }
    });
}

const TOKENS: [u32; 20] = [3, 17, 5, 36, 0, 22, 9, 9, 14, 30, 1, 2, 27, 8, 33, 19, 4, 11, 25, 6];

/// The synthetic model on the GPU against the CPU reference, token by token: the reference's
/// routes forced, every kernel within f32 rounding of the reference's op on the same inputs at
/// every position (the sliding window of 6 wraps, τ grows from position 3, the full layers' bias
/// extent of 8 runs out), the stream after every visit and the logits close, and the same argmax.
#[test]
fn gpu_forward_matches_the_reference_on_the_tiny_model() {
    // Also with decode attention split across threadgroups every 3 keys (the merge kernel).
    for keys in [256, 3] {
        forward_matches_the_reference(keys);
    }
}

fn forward_matches_the_reference(attn_keys: usize) {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg.clone()).unwrap();
        let mut eng = Engine::new(st, &rw).unwrap();
        eng.attn_keys = attn_keys;
        let mut rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
        rf.route_log = Some(Mutex::new(Routes::default()));
        let mut cs = rf.session();
        let mut cpu = Vec::new();
        for &t in &TOKENS {
            let (hid, pr) = rf.forward(&mut cs, &[t], Some(0));
            cpu.push((pr.unwrap().stream, rf.logits(&hid)));
        }
        let routes = rf.route_log.take().unwrap().into_inner().unwrap();
        let checker = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
        for forced in [true, false] {
            let mut s = eng.session(TOKENS.len()).unwrap();
            if forced {
                s.forced = routes.to_map(None);
            }
            let mut agree = 0;
            for (p, &t) in TOKENS.iter().enumerate() {
                let stt = eng.step(&mut s, t, true, false).unwrap();
                assert_eq!(stt.command_buffers, 1);
                let ck = check_token(&eng, &checker, &s, t, true).unwrap();
                assert_eq!(ck.exact_failures(), 0, "position {p}: {}", ck.to_json()["exact"]);
                for (k, kind, ma, _, rl) in ck.summary() {
                    assert!(rl < 2e-6 || ma < 1e-6, "position {p}: {k} [{kind}] rel L2 {rl:e}, max |Δ| {ma:e}");
                }
                let (streams, logits) = &cpu[p];
                let same_routes = (0..15).all(|vi| eng.chosen(vi) == routes.by_pos[&p][vi]);
                if forced {
                    assert!(same_routes);
                    for (vi, vs) in eng.plan.visits.iter().enumerate() {
                        let d = diff(eng.read(vs.out, cfg.hidden), &streams[vi]);
                        assert!(d.rel_l2 < 1e-5, "position {p} visit {vi}: {d:?}");
                    }
                    let d = diff(eng.logits(), logits);
                    assert!(d.max_abs < 1e-4, "position {p} logits: {d:?}");
                }
                let am = crate::reference::cmd::top2(logits).0.0 as u32;
                agree += (stt.argmax.unwrap().0 == am) as usize;
            }
            if forced {
                assert_eq!(agree, TOKENS.len());
            }
        }
    });
}

#[test]
fn gpu_prefill_gemm_matches_f64() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        for (m, n, k) in [(1usize, 8usize, 8usize), (37, 70, 72), (64, 64, 2304), (130, 24, 2304), (5, 2304, 64), (200, 129, 8)] {
            let w: Vec<f32> = (0..n * k).map(|i| (((i * 2654435761) % 1000) as f32 - 500.0) / 700.0).collect();
            let wb: Vec<u16> = w.iter().map(|&x| f32_to_bf16(x)).collect();
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) / 5.0 + (i % 7) as f32 * 1e-3).collect();
            let want: Vec<f32> = (0..m * n)
                .map(|i| {
                    let (r, c) = (i / n, i % n);
                    (0..k).map(|j| crate::formats::bf16_to_f32(wb[c * k + j]) as f64 * x[r * k + j] as f64).sum::<f64>() as f32
                })
                .collect();
            let got = eng.pf_gemm_on_gpu(&wb, n, k, &x, m, 0.0).unwrap();
            // The 8×8 products accumulate along k in steps of 8: f32 summation order, about 1e-6 over
            // 2,304 terms against f64.
            let d = diff(&got, &want);
            assert!(d.rel_l2 < 4e-6, "{m} × {n} × {k}: {d:?}");
            let capped = eng.pf_gemm_on_gpu(&wb, n, k, &x, m, 3.0).unwrap();
            for (c, g) in capped.iter().zip(&got) {
                assert!((c - (g / 3.0).tanh() * 3.0).abs() < 1e-6);
            }
        }
    });
}

/// The batched prefill on the synthetic model against decoding token by token (the GPU's M1b path)
/// and against the CPU reference: in one chunk, in uneven chunks (each past the window of 6, and
/// starting where a block of keys straddles the chunk), and one row at a time. With the decode
/// path's experts forced, the logits at every position, the KV every visit holds and the
/// convolution states agree to f32 summation order, and the embedding (a per-row kernel) bit for bit;
/// free-running, the argmax agrees at every position.
#[test]
fn gpu_prefill_matches_decode_and_the_reference_on_the_tiny_model() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg.clone()).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let n = TOKENS.len();
        let nv = 15;
        // Decode steps: logits, embedding and routes at every position.
        let mut sd = eng.session(n).unwrap();
        let mut dec = Vec::new();
        let mut routes = Routes::default();
        for (p, &t) in TOKENS.iter().enumerate() {
            eng.step(&mut sd, t, true, false).unwrap();
            dec.push((eng.logits().to_vec(), eng.read(eng.plan.emb, cfg.hidden).to_vec()));
            for vi in 0..nv {
                routes.record(vi, p, &eng.chosen(vi));
            }
        }
        // The CPU reference's logits.
        let rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
        let mut cs = rf.session();
        let (hid, _) = rf.forward(&mut cs, &TOKENS, None);
        let cpu = rf.logits(&hid);
        let uv = cfg.unpadded_vocab;
        for (sizes, chunk) in [(vec![20], 20), (vec![7, 7, 6], 8), (vec![1; 20], 1), (vec![5, 15], 16), (vec![13, 7], 13)] {
            for forced in [true, false] {
                let pf = eng.prefiller(chunk, chunk).unwrap();
                let mut sb = eng.session(n).unwrap();
                if forced {
                    sb.forced = routes.to_map(None);
                }
                let mut at = 0;
                let mut agree = 0;
                for &sz in &sizes {
                    let stt = eng.prefill(&pf, &mut sb, &TOKENS[at..at + sz], Some(0..sz), false).unwrap();
                    for i in 0..sz {
                        let p = at + i;
                        let l = eng.pf_logits(&pf, i);
                        let am = crate::reference::cmd::top2(l).0.0;
                        agree += (am == crate::reference::cmd::top2(&dec[p].0).0.0) as usize;
                        assert_eq!(eng.pf_embedding(&pf, i), dec[p].1, "embedding at {p}");
                        if forced {
                            assert_eq!(eng.pf_chosen(&pf, 0, i), routes.by_pos[&p][0]);
                            let d = diff(l, &dec[p].0);
                            assert!(d.max_abs < 1e-4, "{sizes:?} position {p}: logits vs decode {d:?}");
                            let d = diff(l, &cpu[p * uv..(p + 1) * uv]);
                            assert!(d.max_abs < 1e-4, "{sizes:?} position {p}: logits vs the reference {d:?}");
                        }
                    }
                    assert_eq!(stt.argmax.unwrap().0 as usize, crate::reference::cmd::top2(eng.pf_logits(&pf, sz - 1)).0.0);
                    at += sz;
                }
                assert_eq!(sb.pos, n);
                if !forced {
                    assert_eq!(agree, n, "{sizes:?}: free-running argmax");
                    continue;
                }
                for vi in 0..nv {
                    let held = n.min(sb.kv_at[vi].cap);
                    for j in n - held..n {
                        let (kb, vb) = sb.kv_row(vi, j);
                        let (kd, vd) = sd.kv_row(vi, j);
                        let (dk, dv) = (diff(&kb, &kd), diff(&vb, &vd));
                        assert!((dk.rel_l2 < 1e-5 || dk.max_abs < 1e-6) && (dv.rel_l2 < 1e-5 || dv.max_abs < 1e-6), "{sizes:?} visit {vi} position {j}: KV {dk:?} {dv:?}");
                    }
                    for j in 0..4 {
                        let d = diff(sb.conv_state(vi, j, n % 2), sd.conv_state(vi, j, n % 2));
                        assert!(d.rel_l2 < 1e-5 || d.max_abs < 1e-6, "{sizes:?} visit {vi} conv {j}: {d:?}");
                    }
                }
                // And decoding goes on from the batched state as from the decoded one.
                let mut sd2 = eng.session(n + 3).unwrap();
                let mut sb2 = eng.session(n + 3).unwrap();
                sb2.forced = routes.to_map(None);
                for &t in &TOKENS {
                    eng.step(&mut sd2, t, false, false).unwrap();
                }
                let mut at = 0;
                for &sz in &sizes {
                    eng.prefill(&pf, &mut sb2, &TOKENS[at..at + sz], None, false).unwrap();
                    at += sz;
                }
                for t in [4u32, 9, 31] {
                    eng.step(&mut sd2, t, true, false).unwrap();
                    let ld = eng.logits().to_vec();
                    eng.step(&mut sb2, t, true, false).unwrap();
                    let d = diff(eng.logits(), &ld);
                    assert!(d.max_abs < 1e-4, "{sizes:?}: decoding after the prefill: {d:?}");
                }
            }
        }
    });
}

#[test]
fn half_bits_widen_exactly() {
    for (h, want) in [
        (0x0000u16, 0.0f32),
        (0x8000, -0.0),
        (0x3c00, 1.0),
        (0xc000, -2.0),
        (0x3555, 0.333_251_95),
        (0x7bff, 65504.0),
        (0x0400, 6.103_515_6e-5),
        (0x0001, 5.960_464_5e-8),
        (0x03ff, 6.097_555e-5),
        (0x0200, 3.051_757_8e-5),
        (0x7c00, f32::INFINITY),
        (0xfc00, f32::NEG_INFINITY),
    ] {
        assert_eq!(f16_to_f32(h).to_bits(), want.to_bits(), "{h:#06x}");
    }
    assert!(f16_to_f32(0x7e00).is_nan());
}

/// M5: the KV cache in f32 and in half, on the tiny model. In both, the batched prefill's logits do
/// not depend on how the prompt is cut into chunks, bit for bit (what makes a resumed request equal
/// a cold one: `serve::state`). With the decode path's experts forced, decode steps agree with the
/// batched path to f32 summation order (in half, up to a half step on some stored values); the logits
/// with a half cache stay near the f32 cache's; and a half session holds half the bytes.
#[test]
fn gpu_kv_formats_prefill_is_chunk_independent_and_matches_decode() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg.clone()).unwrap();
        let n = TOKENS.len();
        let nv = 15;
        let mut by_format: Vec<Vec<Vec<f32>>> = Vec::new();
        for kv in [KvFormat::F32, KvFormat::Half] {
            let eng = Engine::with_kv(st, &rw, kv).unwrap();
            assert_eq!(eng.kv_round, if kv == KvFormat::Half { 1 } else { 0 });
            let mut sd = eng.session(n).unwrap();
            let mut dec = Vec::new();
            let mut routes = Routes::default();
            for (p, &t) in TOKENS.iter().enumerate() {
                eng.step(&mut sd, t, true, false).unwrap();
                dec.push(eng.logits().to_vec());
                for vi in 0..nv {
                    routes.record(vi, p, &eng.chosen(vi));
                }
            }
            let mut first: Option<Vec<Vec<f32>>> = None;
            for (sizes, chunk) in [(vec![20], 20), (vec![7, 7, 6], 8), (vec![1; 20], 1), (vec![5, 15], 16), (vec![13, 7], 13), (vec![3, 17], 17)] {
                let pf = eng.prefiller(chunk, chunk).unwrap();
                let mut sb = eng.session(n).unwrap();
                sb.forced = routes.to_map(None);
                let mut at = 0;
                let mut logits = Vec::new();
                for &sz in &sizes {
                    eng.prefill(&pf, &mut sb, &TOKENS[at..at + sz], Some(0..sz), false).unwrap();
                    for i in 0..sz {
                        let l = eng.pf_logits(&pf, i).to_vec();
                        // In half, a row value that sits near a half rounding boundary can round
                        // apart on the two paths (measured: rel L2 4.6e-5, max 5.7e-4 of logits ~10).
                        let d = diff(&l, &dec[at + i]);
                        let ok = if kv == KvFormat::Half { d.rel_l2 < 5e-4 } else { d.max_abs < 1e-4 };
                        assert!(ok, "{kv:?} {sizes:?} position {}: logits vs decode {d:?}", at + i);
                        logits.push(l);
                    }
                    at += sz;
                }
                // The KV held: decode's and the batched path's rows agree (in half, both are rounded
                // from values that agree to f32 summation order, so a few may sit a half step apart).
                for vi in 0..nv {
                    let held = n.min(sb.kv_at[vi].cap);
                    for j in n - held..n {
                        let ((kb, vb), (kd, vd)) = (sb.kv_row(vi, j), sd.kv_row(vi, j));
                        let tol = if kv == KvFormat::Half { 2e-3 } else { 1e-5 };
                        let (dk, dv) = (diff(&kb, &kd), diff(&vb, &vd));
                        assert!((dk.rel_l2 < tol || dk.max_abs < 1e-6) && (dv.rel_l2 < tol || dv.max_abs < 1e-6), "{kv:?} {sizes:?} visit {vi} position {j}: KV {dk:?} {dv:?}");
                    }
                }
                match &first {
                    None => first = Some(logits),
                    Some(f) => {
                        for (p, (a, b)) in f.iter().zip(&logits).enumerate() {
                            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{kv:?} {sizes:?} position {p}: logits differ from one chunk of 20");
                        }
                    }
                }
            }
            let s = eng.session(n).unwrap();
            let (_, alloc) = s.kv_bytes();
            let want: usize = s.kv_at.iter().map(|k| 2 * k.cap * k.kvd * kv.bytes()).sum();
            assert_eq!(alloc, want);
            by_format.push(first.unwrap());
        }
        let (f, h) = (&by_format[0], &by_format[1]);
        let worst = (0..n).map(|p| diff(&h[p], &f[p]).rel_l2).fold(0f64, f64::max);
        eprintln!("half KV against f32 KV on the tiny model: worst logits rel L2 {worst:e}");
        assert!(worst < 1e-2, "half KV moves the logits by rel L2 {worst:e}");
    });
}

// ---------------------------------------------------------------------------------------------
// M3: the pack's kernels.

use crate::pack::codec::{self, Layout};

/// BF16 patterns shaped like a trained matrix (normal values, outliers) with every hard case mixed
/// in: signed zeros, subnormals, infinities and NaN payloads.
fn hard_bits(n: usize, seed: u64) -> Vec<u16> {
    let mut v = crate::pack::codec::tests::trained(n, seed);
    for i in (0..n).step_by(97) {
        v[i] = [0x0000, 0x8000, 0x0001, 0x807F, 0x7F80, 0xFF80, 0x7FC3, 0xFF81, 0x7F7F, 0x0080][i / 97 % 10];
    }
    v
}

fn region(bits: &[u16], rows: usize, cols: usize, seg: usize) -> Vec<u32> {
    let c = codec::encode(bits, Layout::new(rows, cols, seg).unwrap(), codec::SIP).unwrap();
    crate::pack::region_words(&c)
}

/// The in-kernel decoder (px_full, px_short) gives every block back bit for bit: all 65,536 BF16
/// patterns in full blocks and in short ones, and the real model's shapes and segments.
#[test]
fn gpu_pack_decoder_returns_every_bf16_pattern() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let mut shuffled = all.clone();
        let mut r = crate::pack::codec::tests::Rng(11);
        for i in (1..shuffled.len()).rev() {
            shuffled.swap(i, r.next() as usize % (i + 1));
        }
        let mut cases: Vec<(Vec<u16>, usize, usize, usize)> = vec![
            (all.clone(), 64, 1024, 1024),
            (shuffled.clone(), 64, 1024, 1024),
            (shuffled.clone(), 256, 256, 256),
            (shuffled.clone(), 32, 2048, 256),
        ];
        for (rows, cols, seg) in [(37usize, 2304usize, 2304usize), (9, 4608, 1152), (16, 3072, 3072), (40, 64, 64), (100, 72, 72), (8, 128, 32), (64, 8, 8)] {
            cases.push((hard_bits(rows * cols, (rows * cols) as u64), rows, cols, seg));
        }
        for (bits, rows, cols, seg) in &cases {
            let got = eng.px_decode_on_gpu(&region(bits, *rows, *cols, *seg), *rows, *cols, *seg).unwrap();
            let bad = got.iter().zip(bits.iter()).position(|(a, b)| a != b);
            assert!(bad.is_none(), "{rows} × {cols} / {seg}: element {:?}: {:#06x} for {:#06x}", bad, got[bad.unwrap()], bits[bad.unwrap()]);
        }
    });
}

/// gemv_px is gemv_bf16 bit for bit on the same weights: full blocks, the 256-weight tail of a
/// 2304-wide row, short rows, the head's cap.
#[test]
fn gpu_pack_gemv_is_its_twin_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        for (rows, cols) in [(37usize, 2304usize), (16, 3072), (1000, 72), (3, 64), (2, 8), (5, 1024), (9, 1280)] {
            let wb = hard_bits(rows * cols, 7 + rows as u64).iter().map(|&b| if (b & 0x7F80) == 0x7F80 { 0x3F80 } else { b }).collect::<Vec<u16>>();
            let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) / 5.0 + (i % 5) as f32 * 1e-3).collect();
            let reg = region(&wb, rows, cols, cols);
            for cap in [0.0f32, 30.0] {
                let want = eng.gemv_on_gpu(&wb, rows, cols, &x, cap).unwrap();
                let got = eng.gemv_px_on_gpu(&reg, rows, cols, &x, cap).unwrap();
                let wbits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
                let gbits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                assert_eq!(gbits, wbits, "{rows} × {cols} cap {cap}");
            }
        }
    });
}

/// ctl_down_px is ctl_down bit for bit: the real controller (rank 64 × 4608 in quarters of 1152: a
/// full block and a 16-chunk tail each) and the tiny one (rank 8 × 128, quarters of 32).
#[test]
fn gpu_pack_controller_down_is_its_twin_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        for (rank, d) in [(64usize, 2304usize), (8, 64)] {
            let wb = hard_bits(rank * 2 * d, 3).iter().map(|&b| if (b & 0x7F80) == 0x7F80 { 0x3F80 } else { b }).collect::<Vec<u16>>();
            let x: Vec<f32> = (0..d).map(|i| ((i % 13) as f32 - 6.0) / 5.0).collect();
            let m: Vec<f32> = (0..d).map(|i| ((i % 7) as f32 - 3.0) / 3.0).collect();
            let reg = region(&wb, rank, 2 * d, 2 * d / 4);
            let want = eng.ctl_down_on_gpu(Some(&wb), None, &x, &m, rank).unwrap();
            let got = eng.ctl_down_on_gpu(None, Some(&reg), &x, &m, rank).unwrap();
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "rank {rank} d {d}");
        }
    });
}

/// pf_gemm_px is pf_gemm_bf16 bit for bit: K over full blocks and a tail, segments of 1152, rows of
/// 64 and of 8, M and N past their tiles.
#[test]
fn gpu_pack_prefill_gemm_is_its_twin_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        for (m, n, k, seg) in [(37usize, 100usize, 2304usize, 2304usize), (64, 64, 4608, 1152), (5, 2304, 64, 64), (3, 50, 8, 8), (70, 130, 3072, 3072), (130, 24, 2304, 2304), (9, 64, 128, 32)] {
            let wb = hard_bits(n * k, (n + k) as u64).iter().map(|&b| if (b & 0x7F80) == 0x7F80 { 0x3F80 } else { b }).collect::<Vec<u16>>();
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) / 5.0 + (i % 7) as f32 * 1e-3).collect();
            let reg = region(&wb, n, k, seg);
            for cap in [0.0f32, 30.0] {
                let want = eng.pf_gemm_on_gpu(&wb, n, k, &x, m, cap).unwrap();
                let got = eng.pf_gemm_px_on_gpu(&reg, n, k, seg, &x, m, cap).unwrap();
                assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{m} × {n} × {k} / {seg} cap {cap}");
            }
        }
    });
}

/// A synthetic model through the engine with its pack and without: every logit of every position
/// bit for bit, decoding token by token and prefilling in chunks, and the same experts at every
/// visit. On the tiny model (rows of 64: short blocks) and the mid one (the real widths: full
/// blocks, tails, the controllers' quarters and rows of 64).
fn packed_forward_is_the_forward(image: &[u8], json: &str) {
    packed_forward_in_mode(image, json, "");
}

/// The same with the prefill's tensor-op mode `mode` (INKPOT_PF_TENSOR) in both engines.
fn packed_forward_in_mode(image: &[u8], json: &str, mode: &str) {
    crate::pack::tests::with_model_pack(image, |model, pack| {
        let st = crate::safetensors::SafeTensors::open(model).unwrap();
        let cfg = crate::reference::config::TextConfig::from_json(json).unwrap();
        let pk = crate::pack::Pack::open(pack).unwrap();
        assert!(pk.entries.iter().any(|e| e.coded));
        let rw = Weights::new(&st, cfg.clone()).unwrap();
        let src: &dyn crate::reference::weights::Bf16Source = &pk;
        let rwp = Weights::with_source(&st, cfg.clone(), Some(src)).unwrap();
        let raw = Engine::with_pf_tensor(&st, &rw, KvFormat::F32, None, mode).unwrap();
        let px = Engine::with_pf_tensor(&st, &rwp, KvFormat::F32, Some(&pk), mode).unwrap();
        assert!(px.w.pack_buf.is_some() && px.w.embed.px.is_some() && px.w.unembed.px.is_some());
        let n = TOKENS.len();
        let nv = cfg.visits().len();
        let (mut sr, mut sp) = (raw.session(n).unwrap(), px.session(n).unwrap());
        for (p, &t) in TOKENS.iter().enumerate() {
            raw.step(&mut sr, t, true, false).unwrap();
            px.step(&mut sp, t, true, false).unwrap();
            let (a, b): (Vec<u32>, Vec<u32>) = (raw.logits().iter().map(|x| x.to_bits()).collect(), px.logits().iter().map(|x| x.to_bits()).collect());
            assert_eq!(a, b, "decode position {p}");
            assert_eq!(raw.read(raw.plan.emb, cfg.hidden), px.read(px.plan.emb, cfg.hidden), "embedding at {p}");
            for vi in 0..nv {
                assert_eq!(raw.chosen(vi), px.chosen(vi), "position {p} visit {vi}");
            }
        }
        for sizes in [vec![20usize], vec![7, 7, 6]] {
            let chunk = *sizes.iter().max().unwrap();
            let (fr, fp) = (raw.prefiller(chunk, chunk).unwrap(), px.prefiller(chunk, chunk).unwrap());
            let (mut sr, mut sp) = (raw.session(n).unwrap(), px.session(n).unwrap());
            let mut at = 0;
            for &sz in &sizes {
                raw.prefill(&fr, &mut sr, &TOKENS[at..at + sz], Some(0..sz), false).unwrap();
                px.prefill(&fp, &mut sp, &TOKENS[at..at + sz], Some(0..sz), false).unwrap();
                for i in 0..sz {
                    let a: Vec<u32> = raw.pf_logits(&fr, i).iter().map(|x| x.to_bits()).collect();
                    let b: Vec<u32> = px.pf_logits(&fp, i).iter().map(|x| x.to_bits()).collect();
                    assert_eq!(a, b, "{sizes:?}: prefill position {}", at + i);
                    assert_eq!(raw.pf_embedding(&fr, i), px.pf_embedding(&fp, i));
                    for vi in 0..nv {
                        assert_eq!(raw.pf_chosen(&fr, vi, i), px.pf_chosen(&fp, vi, i));
                    }
                }
                at += sz;
            }
        }
    });
}

#[test]
fn gpu_pack_forward_is_the_forward_bit_for_bit_on_the_tiny_model() {
    packed_forward_is_the_forward(&crate::reference::forward::tests::tiny_model(), crate::reference::forward::tests::TINY);
}

#[test]
fn gpu_pack_forward_is_the_forward_bit_for_bit_on_the_mid_model() {
    let json = crate::reference::forward::tests::mid_config();
    packed_forward_is_the_forward(&crate::reference::forward::tests::tiny_model_of(&json), &json);
}

/// T2: px_stage gives a coded matrix's rows back as their BF16 patterns (every pattern; the model's shapes and
/// segments; from a row offset), and pf_gemm's staged path under --pack (px_stage, then pf_gemm_tmm on the staging
/// buffer, in slices of rows when W is larger than it, as the head is) is pf_gemm_tmm on the BF16 in place, bit for bit.
#[test]
fn gpu_t2_staged_tensor_gemm_is_the_tensor_gemm_in_place() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::with_pf_tensor(st, &rw, KvFormat::F32, None, "2").unwrap();
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let mut cases: Vec<(Vec<u16>, usize, usize, usize)> = vec![(all.clone(), 64, 1024, 1024), (all, 256, 256, 256)];
        for (rows, cols, seg) in [(37usize, 2304usize, 2304usize), (9, 4608, 1152), (16, 3072, 3072), (40, 64, 64), (100, 72, 72), (8, 128, 32), (64, 8, 8)] {
            cases.push((hard_bits(rows * cols, (rows * cols) as u64), rows, cols, seg));
        }
        for (bits, rows, cols, seg) in &cases {
            let reg = region(bits, *rows, *cols, *seg);
            for (row0, n) in [(0, *rows), (rows / 3, rows - rows / 3), (rows - 1, 1)] {
                let got = eng.px_stage_on_gpu(&reg, *cols, *seg, row0, n).unwrap();
                let want = &bits[row0 * cols..(row0 + n) * cols];
                let bad = got.iter().zip(want.iter()).position(|(a, b)| a != b);
                assert!(bad.is_none(), "{rows} × {cols} / {seg} rows {row0}+{n}: element {bad:?}");
            }
        }
        for (m, n, k, seg, stage_rows) in [(37usize, 100usize, 2304usize, 2304usize, 100usize), (64, 64, 4608, 1152, 64), (5, 2304, 64, 64, 2304), (70, 130, 3072, 3072, 128), (130, 24, 2304, 2304, 24), (20, 200, 2304, 2304, 64), (64, 37, 2304, 2304, 64), (100, 3072, 2304, 2304, 3072)] {
            let wb = hard_bits(n * k, (n + k) as u64).iter().map(|&b| if (b & 0x7F80) == 0x7F80 { 0x3F80 } else { b }).collect::<Vec<u16>>();
            let x: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) / 5.0 + (i % 7) as f32 * 1e-3).collect();
            let reg = region(&wb, n, k, seg);
            for cap in [0.0f32, 30.0] {
                let want = eng.pf_gemm_tmm_on_gpu(&wb, None, n, k, &x, m, cap).unwrap();
                let got = eng.pf_gemm_tmm_on_gpu(&wb, Some((&reg, seg, stage_rows)), n, k, &x, m, cap).unwrap();
                assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{m} × {n} × {k} / {seg}, stage {stage_rows} rows, cap {cap}");
            }
        }
    });
}

/// T2: INKPOT_PF_TENSOR=2 with the pack (the staged dense GEMMs) is INKPOT_PF_TENSOR=2 without it, bit for bit.
#[test]
fn gpu_t2_mode2_pack_forward_is_the_mode2_forward_on_the_tiny_model() {
    packed_forward_in_mode(&crate::reference::forward::tests::tiny_model(), crate::reference::forward::tests::TINY, "2");
}

#[test]
fn gpu_t2_mode2_pack_forward_is_the_mode2_forward_on_the_mid_model() {
    let json = crate::reference::forward::tests::mid_config();
    packed_forward_in_mode(&crate::reference::forward::tests::tiny_model_of(&json), &json, "2");
}

/// T2: modes 4 and 6 (the experts' 16-bit tiles; 6 also the half-X dense GEMMs) with the pack are the same modes
/// without it, bit for bit: the staged dense weights are the same BF16 bits.
#[test]
fn gpu_t2_modes_4_and_6_pack_forward_is_their_forward() {
    let json = crate::reference::forward::tests::mid_config();
    for mode in ["4", "6"] {
        packed_forward_in_mode(&crate::reference::forward::tests::tiny_model(), crate::reference::forward::tests::TINY, mode);
        packed_forward_in_mode(&crate::reference::forward::tests::tiny_model_of(&json), &json, mode);
    }
}
