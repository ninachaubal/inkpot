//! B1's B-row kernels against the one-row kernels they twin, bit for bit (`gpu::rows`): at B = 1, 2, 3,
//! 4 and 8, on coded matrices of the real model's shapes (full blocks and the 256-weight tail of a
//! 2304-wide row; short rows), rows with different inputs and the same row twice.

use super::engine::Engine;
use crate::pack::codec::{self, Layout};
use crate::reference::forward::tests::with_tiny;
use crate::reference::weights::Weights;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Finite BF16 patterns with the codec's hard cases (zeros, subnormals, both signs), as tests.rs.
fn weights(n: usize, seed: u64) -> Vec<u16> {
    let mut v = crate::pack::codec::tests::trained(n, seed);
    for i in (0..n).step_by(97) {
        v[i] = [0x0000, 0x8000, 0x0001, 0x807F, 0x3F80, 0xBF80, 0x0080, 0x7F7F][i / 97 % 8];
    }
    v.iter().map(|&b| if (b & 0x7F80) == 0x7F80 { 0x3F80 } else { b }).collect()
}

fn region(bits: &[u16], rows: usize, cols: usize) -> Vec<u32> {
    let c = codec::encode(bits, Layout::new(rows, cols, cols).unwrap(), codec::SIP).unwrap();
    crate::pack::region_words(&c)
}

/// Row k's input: distinct for every k but `dup` (the same as row 0's, so every weight is shared).
fn input(cols: usize, k: usize, dup: Option<usize>, salt: usize) -> Vec<f32> {
    let k = if dup == Some(k) { 0 } else { k };
    (0..cols).map(|i| (((i * 7 + k * 13 + salt) % 29) as f32 - 14.0) / 9.0 + ((i + k) % 5) as f32 * 1e-3 + k as f32 * 0.01).collect()
}

const BS: [usize; 5] = [1, 2, 3, 4, 8];

#[test]
fn gpu_b1_gemv_px_rows_is_gemv_px_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        for (rows, cols) in [(37usize, 2304usize), (300, 2304), (16, 3072), (5, 1024), (9, 1280), (3, 64), (1000, 72)] {
            let reg = region(&weights(rows * cols, 3 + rows as u64), rows, cols);
            for &b in &BS {
                for dup in [None, Some(b - 1)] {
                    let xs: Vec<Vec<f32>> = (0..b).map(|k| input(cols, k, dup.filter(|&d| d > 0), rows)).collect();
                    for cap in [0.0f32, 30.0] {
                        let one = eng.gemv_px_rows_on_gpu(&reg, rows, cols, &xs, cap, false).unwrap();
                        let many = eng.gemv_px_rows_on_gpu(&reg, rows, cols, &xs, cap, true).unwrap();
                        for k in 0..b {
                            assert_eq!(bits(&many[k]), bits(&one[k]), "{rows} × {cols}, B = {b} (dup {dup:?}), row {k}, cap {cap}");
                        }
                        // The harness's one-row dispatch is the engine's own gemv_px.
                        assert_eq!(bits(&one[0]), bits(&eng.gemv_px_on_gpu(&reg, rows, cols, &xs[0], cap).unwrap()), "{rows} × {cols}");
                    }
                }
            }
        }
    });
}

#[test]
fn gpu_b1_gemv_multi_px_rows_is_gemv_multi_px_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        // A full visit's job set at the real width (q, r, gate, sink, k, v, the two dynamic-conv taps; three
        // norm inputs and weights), and a narrow one.
        for (cols, shapes) in [
            (2304usize, vec![(256usize, 0usize, 0usize), (64, 0, 0), (256, 0, 0), (8, 0, 0), (128, 1, 1), (128, 2, 2), (16, 1, 1), (16, 2, 2)]),
            (72, vec![(40, 0, 0), (9, 1, 0), (3, 0, 0)]),
        ] {
            let regions: Vec<(Vec<u32>, usize)> = shapes.iter().enumerate().map(|(j, &(r, _, _))| (region(&weights(r * cols, 50 + j as u64), r, cols), r)).collect();
            let norms: Vec<Vec<u16>> = (0..3).map(|i| weights(cols, 90 + i)).collect();
            let src_of: Vec<usize> = shapes.iter().map(|s| s.1).collect();
            let wsel: Vec<usize> = shapes.iter().map(|s| s.2).collect();
            let nsrc = src_of.iter().max().unwrap() + 1;
            for &b in &BS {
                for dup in [None, Some(b - 1)] {
                    let srcs: Vec<Vec<Vec<f32>>> = (0..b).map(|k| (0..nsrc).map(|i| input(cols, k, dup.filter(|&d| d > 0), 17 * i)).collect()).collect();
                    let one = eng.gemv_multi_px_rows_on_gpu(&regions, cols, &norms, &src_of, &wsel, &srcs, false).unwrap();
                    let many = eng.gemv_multi_px_rows_on_gpu(&regions, cols, &norms, &src_of, &wsel, &srcs, true).unwrap();
                    for k in 0..b {
                        let n = one[k].iter().zip(&many[k]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                        assert_eq!(n, 0, "{cols} wide, B = {b} (dup {dup:?}), row {k}: {n} of {} values differ", one[k].len());
                    }
                    if let Some(d) = dup.filter(|&d| d > 0) {
                        assert_eq!(bits(&many[d]), bits(&many[0]), "the same row twice");
                    }
                }
            }
        }
    });
}

/// gemv_conv_px_rows: each row's GEMV, convolution (its own conv state, in its own buffer, at its own
/// parity) and residual are the one-row kernel's, bit for bit; the conv states after are too.
#[test]
fn gpu_b1_gemv_conv_px_rows_is_gemv_conv_px_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        for (rows, cols) in [(2304usize, 2304usize), (300, 1280), (37, 72)] {
            let reg = region(&weights(rows * cols, 11 + rows as u64), rows, cols);
            let taps = weights(rows * 4, 5 + rows as u64);
            for &b in &BS {
                for dup in [None, Some(b - 1)] {
                    let d = dup.filter(|&d| d > 0);
                    let xs: Vec<Vec<f32>> = (0..b).map(|k| input(cols, k, d, 1)).collect();
                    let resid: Vec<Vec<f32>> = (0..b).map(|k| input(rows, k, d, 2)).collect();
                    let states: Vec<Vec<f32>> = (0..b).map(|k| input(6 * rows, k, d, 3)).collect();
                    // Both parities among the rows (a duplicated row keeps row 0's).
                    let par: Vec<usize> = (0..b).map(|k| if d == Some(k) { 0 } else { k % 2 }).collect();
                    for has_resid in [true, false] {
                        let one = eng.gemv_conv_px_rows_on_gpu(&reg, &taps, rows, cols, &xs, &resid, &states, &par, has_resid, false).unwrap();
                        let many = eng.gemv_conv_px_rows_on_gpu(&reg, &taps, rows, cols, &xs, &resid, &states, &par, has_resid, true).unwrap();
                        for k in 0..b {
                            assert_eq!(bits(&many[k].0), bits(&one[k].0), "{rows} x {cols}, B = {b} (dup {dup:?}), row {k}, resid {has_resid}: y, yc, sum");
                            assert_eq!(bits(&many[k].1), bits(&one[k].1), "{rows} x {cols}, B = {b} (dup {dup:?}), row {k}: the conv state after");
                        }
                    }
                }
            }
        }
    });
}
