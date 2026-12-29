//! Staged grouped-expert kernel forms against the one-row kernels, bit for bit: E1a (w13 NVFP4
//! with the holders' x staged a pass window at a time), E2 (w2 NVFP4 regrouped, the holders' act staged) and E3
//! (their MXFP8 twins), each with the other's old and new form, then the combination, conv and residual; and N1d (gemv_conv_px's two-row
//! twin with its epilogues side by side) and the serial form beside it. The real widths and C1's narrow shape
//! (lane walks that end inside a pass, a last w2 block of half a threadgroup), B = 1, 2, 3, 4, 8, rows sharing
//! none, some, all, all at rotated ranks, and the same row twice, every run cap. C1's and B1's tests stay as they
//! are; the helpers below are copies of theirs.

use super::engine::Engine;
use super::grouped::{ExpertRow, ExpertSet};
use crate::pack::codec::{self, Layout};
use crate::reference::forward::tests::with_tiny;
use crate::reference::weights::Weights;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn bytes(&mut self, n: usize, f: impl Fn(u8) -> u8) -> Vec<u8> {
        (0..n).map(|_| f(self.next() as u8)).collect()
    }
    fn small(&mut self) -> f32 {
        (self.next() % 2001) as f32 / 1000.0 - 1.0
    }
}

/// E4M3 scale bytes of magnitude 2^-2..2^2, never NaN (tests_c1's).
fn e4m3_scale(b: u8) -> u8 {
    ((5 + b % 5) << 3) | (b >> 5)
}

/// E4M3 values of magnitude below 2 (tests_c1's).
fn e4m3_small(b: u8) -> u8 {
    b & 0xBF
}

/// Experts as tests_c1 makes them (NVFP4, or MXFP8 with E8M0 scales of 2^-7..2^-1).
fn experts(mx: bool, ne: usize, d: usize, inter: usize, seed: u64) -> ExpertSet {
    let mut r = Rng(seed | 1);
    let (w13, w2) = if mx {
        let w13 = (r.bytes(ne * 2 * inter * d, e4m3_small), r.bytes(ne * 2 * inter * d / 32, |b| 120 + b % 7));
        let w2 = (r.bytes(ne * d * inter, e4m3_small), r.bytes(ne * d * inter / 32, |b| 120 + b % 7));
        (w13, w2)
    } else {
        let w13 = (r.bytes(ne * 2 * inter * d / 2, |b| b), r.bytes(ne * 2 * inter * d / 16, e4m3_scale));
        let w2 = (r.bytes(ne * d * inter / 2, |b| b), r.bytes(ne * d * inter / 16, e4m3_scale));
        (w13, w2)
    };
    let gs13 = (0..ne).map(|e| 0.002 + 0.0005 * (e % 7) as f32).collect();
    let gs2 = (0..ne).map(|e| 0.003 + 0.0004 * (e % 5) as f32).collect();
    let taps = (0..4 * d).map(|i| crate::formats::f32_to_bf16(((i % 9) as f32 - 4.0) * 0.05)).collect();
    ExpertSet { mx, ne, d, inter, w13, w2, gs13, gs2, taps }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Share {
    None,
    Some,
    All,
    Ranks,
    Twice,
    /// C2: consecutive positions' routes, roughly: neighbouring rows share most of their other experts (at
    /// other ranks), and expert 1 is held by every row (at rank j % 8): runs of up to B holders.
    Steps,
}

fn rows(set: &ExpertSet, b: usize, share: Share, seed: u64) -> Vec<ExpertRow> {
    let (d, ne, k) = (set.d, set.ne, 8);
    let mut r = Rng(seed | 1);
    let mut v: Vec<ExpertRow> = (0..b)
        .map(|j| {
            let ids: Vec<u32> = (0..k)
                .map(|s| match share {
                    Share::None => (8 * j + s) % ne,
                    Share::Some => (3 * j + s) % ne,
                    Share::All | Share::Twice => (5 * s + 1) % ne,
                    Share::Ranks => (5 * ((s + j) % k) + 1) % ne,
                    Share::Steps => {
                        if s == j % k {
                            1
                        } else {
                            2 + (3 * j + s) % (ne - 2)
                        }
                    }
                } as u32)
                .collect();
            let wts: Vec<f32> = (0..k).map(|_| 0.5 + r.small().abs()).collect();
            ExpertRow {
                x: (0..d).map(|_| r.small()).collect(),
                ids,
                wts,
                state: (0..6 * d).map(|_| r.small()).collect(),
                par: j % 2,
                resid: (0..d).map(|_| r.small()).collect(),
            }
        })
        .collect();
    if share == Share::Twice && b > 1 {
        v[b - 1] = v[0].clone();
    }
    v
}

fn shares(ne: usize, b: usize) -> Vec<Share> {
    let mut s = vec![Share::Some, Share::All, Share::Ranks, Share::Twice];
    if 8 * b <= ne {
        s.insert(0, Share::None);
    }
    if b > 1 {
        s.push(Share::Steps);
    }
    s
}

#[test]
fn gpu_c2_staged_experts_are_the_one_row_kernels_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let mut n = 0;
        // The real widths (2304 in, 1152 between; 16 experts) and C1's narrow shape (288, 96; 64 experts), NVFP4
        // (E1a, E2) and MXFP8 (E3: q 3 is its staged w13).
        for set in [experts(false, 16, 2304, 1152, 21), experts(false, 64, 288, 96, 22), experts(true, 16, 2304, 1152, 23), experts(true, 64, 288, 96, 24)] {
            for b in [1usize, 2, 3, 4, 8] {
                for share in shares(set.ne, b) {
                    let rws = rows(&set, b, share, 31 + b as u64);
                    // Every row's ids hold 8 distinct experts.
                    for r in &rws {
                        let mut ids = r.ids.clone();
                        ids.sort_unstable();
                        ids.dedup();
                        assert_eq!(ids.len(), 8, "{share:?}: a row repeats an expert");
                    }
                    let one = eng.experts_rows_on_gpu_as(&set, &rws, false, 8, 1, 1).unwrap();
                    // (w13 form q: 2 C1's attempt 2, 3 E1a, 4 E1e, 5 E1c; w2 form: 1 C1's, 2 E2, 3 E2 light; MXFP8 takes 3 as
                    // E3's w13 and w2 form 3 as 2)
                    for cap in [2usize, 4, 8] {
                        for (q, w2) in [(3usize, 1u8), (3, 2), (2, 2), (4, 1), (5, 1), (5, 2), (4, 3)] {
                            let many = eng.experts_rows_on_gpu_as(&set, &rws, true, cap, q, w2).unwrap();
                            for j in 0..b {
                                let what = format!("{} d {} inter {}, B = {b}, {share:?}, cap {cap}, w13 q {q}, w2 form {w2}, row {j}", if set.mx { "MXFP8" } else { "NVFP4" }, set.d, set.inter);
                                let differ = one[j].0.iter().zip(&many[j].0).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                                assert_eq!(differ, 0, "{what}: {differ} of {} of gu, act, down, moe, y, sum differ", one[j].0.len());
                                assert_eq!(bits(&many[j].1), bits(&one[j].1), "{what}: the conv state after");
                                let bad = one[j].0.iter().position(|x| !x.is_finite());
                                assert!(bad.is_none(), "{what}: a non-finite output at {bad:?}");
                            }
                            if share == Share::Twice && b > 1 {
                                assert_eq!(bits(&many[b - 1].0), bits(&many[0].0), "the same row twice, B = {b}");
                            }
                            n += 1;
                        }
                    }
                }
            }
        }
        assert!(n >= 1000, "{n} cases");
    });
}

/// Finite BF16 patterns with the codec's hard cases (tests_b1's).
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

fn input(cols: usize, k: usize, dup: Option<usize>, salt: usize) -> Vec<f32> {
    let k = if dup == Some(k) { 0 } else { k };
    (0..cols).map(|i| (((i * 7 + k * 13 + salt) % 29) as f32 - 14.0) / 9.0 + ((i + k) % 5) as f32 * 1e-3 + k as f32 * 0.01).collect()
}

/// gemv_conv_px's B-row twin with the epilogues side by side (N1d) and serial, against the one-row kernel: each
/// row's y, yc, sum and its conv state after (tests_b1's shapes, odd row counts included).
#[test]
fn gpu_c2_conv_px_rows_epilogues_side_by_side_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let mut n = 0;
        for (rows, cols) in [(2304usize, 2304usize), (300, 1280), (37, 72)] {
            let reg = region(&weights(rows * cols, 11 + rows as u64), rows, cols);
            let taps = weights(rows * 4, 5 + rows as u64);
            for b in [1usize, 2, 3, 4, 8] {
                for dup in [None, Some(b - 1)] {
                    let d = dup.filter(|&d| d > 0);
                    let xs: Vec<Vec<f32>> = (0..b).map(|k| input(cols, k, d, 1)).collect();
                    let resid: Vec<Vec<f32>> = (0..b).map(|k| input(rows, k, d, 2)).collect();
                    let states: Vec<Vec<f32>> = (0..b).map(|k| input(6 * rows, k, d, 3)).collect();
                    let par: Vec<usize> = (0..b).map(|k| if d == Some(k) { 0 } else { k % 2 }).collect();
                    for has_resid in [true, false] {
                        let one = eng.gemv_conv_px_rows_on_gpu_as(&reg, &taps, rows, cols, &xs, &resid, &states, &par, has_resid, false, false).unwrap();
                        for epi_par in [true, false] {
                            let many = eng.gemv_conv_px_rows_on_gpu_as(&reg, &taps, rows, cols, &xs, &resid, &states, &par, has_resid, true, epi_par).unwrap();
                            for k in 0..b {
                                let what = format!("{rows} x {cols}, B = {b} (dup {dup:?}), row {k}, resid {has_resid}, epilogues side by side {epi_par}");
                                assert_eq!(bits(&many[k].0), bits(&one[k].0), "{what}: y, yc, sum");
                                assert_eq!(bits(&many[k].1), bits(&one[k].1), "{what}: the conv state after");
                            }
                            n += 1;
                        }
                    }
                }
            }
        }
        assert!(n >= 100, "{n} cases");
    });
}

fn bf16s(n: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut r = Rng(seed | 1);
    (0..n).map(|_| crate::formats::f32_to_bf16(r.small() * scale)).collect()
}

/// Item 3: bias_table's row grid and attn_rows' twin (rows of separate sessions) against the one-row kernels, bit for
/// bit: every value of every row's arena block, and attn_rows' conv states and KV caches after; B = 1, 2, 3, 4, 8,
/// rows distinct and the same row twice; static and dynamic convolutions, both parities and other τ and KV slots
/// among the rows.
#[test]
fn gpu_c2_small_kernels_rows_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let mut cases = 0;
        let le = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_ne_bytes()).collect() };
        // bias_table: heads × R outputs from heads × d_rel inputs and a d_rel × R projection.
        for (heads, drel, rl) in [(8usize, 16usize, 300usize), (4, 16, 64), (16, 8, 1031)] {
            let proj = bf16s(drel * rl, 3 + rl as u64, 1.0);
            let pb = eng.gpu.buffer(2 * proj.len()).unwrap();
            crate::metal::buffer_slice_mut::<u16>(&pb, proj.len()).copy_from_slice(&proj);
            let n = heads * drel + heads * rl;
            let p = le(&[heads as u32, drel as u32, rl as u32, 0, (heads * drel) as u32]);
            let groups = (heads * rl).div_ceil(256);
            for b in [1usize, 2, 3, 4, 8] {
                for dup in [false, true] {
                    let mut r = Rng(11 + b as u64);
                    let mut bl: Vec<Vec<f32>> = (0..b).map(|_| (0..n).map(|_| r.small()).collect()).collect();
                    if dup && b > 1 {
                        bl[b - 1] = bl[0].clone();
                    }
                    let one = eng.grid_rows_on_gpu("bias_table", &p, &[(2, &pb, 0)], &bl, groups, 0).unwrap();
                    let many = eng.grid_rows_on_gpu("bias_table", &p, &[(2, &pb, 0)], &bl, groups, 1).unwrap();
                    for k in 0..b {
                        assert_eq!(bits(&many[k]), bits(&one[k]), "bias_table {heads} x {drel} x {rl}, B = {b}, dup {dup}, row {k}");
                    }
                    assert_ne!(bits(&one[0]), bits(&bl[0]), "bias_table wrote nothing");
                    cases += 1;
                }
            }
        }
        // attn_rows: k and v convolutions into the cache, the q and r clips.
        for (hq, hkv, hd, drel, dynamic) in [(8usize, 2usize, 64usize, 16usize, false), (8, 2, 64, 16, true), (4, 1, 128, 16, false), (6, 3, 96, 8, true)] {
            let c = hkv * hd;
            let (k, v, kconv, vconv, dynk, dynv) = (0, c, 2 * c, 3 * c, 4 * c, 4 * c + 4 * hkv);
            let q = 4 * c + 8 * hkv;
            let (qc, r_, rc) = (q + hq * hd, q + 2 * hq * hd, q + 2 * hq * hd + hq * drel);
            let n = rc + hq * drel;
            let taps = (bf16s(4 * c, 21 + c as u64, 0.5), bf16s(4 * c, 22 + c as u64, 0.5));
            let scales = (bf16s(hq * hd, 23, 2.0), bf16s(hq * drel, 24, 2.0));
            let div: f32 = if dynamic { 7f32.sqrt() } else { 2.0 };
            for b in [1usize, 2, 3, 4, 8] {
                for dup in [false, true] {
                    let mut r = Rng(31 + b as u64 + hd as u64);
                    let mut words = Vec::new();
                    let mut blocks = Vec::new();
                    let mut states = Vec::new();
                    let mut kvs = Vec::new();
                    for j in 0..b {
                        let src = if dup && b > 1 && j == b - 1 { 0 } else { j };
                        let par = src % 2;
                        let slot = (3 + 5 * src) % 7;
                        let tau = 1.0 + 0.125 * src as f32;
                        words.push(vec![hq as u32, hkv as u32, hd as u32, drel as u32, 64, dynamic as u32, k as u32, v as u32, kconv as u32, vconv as u32, dynk as u32, dynv as u32,
                            (par * 3 * c) as u32, ((1 - par) * 3 * c) as u32, (6 * c + par * 3 * c) as u32, (6 * c + (1 - par) * 3 * c) as u32,
                            (slot * c) as u32, (8 * c + slot * c) as u32, q as u32, qc as u32, r_ as u32, rc as u32, 0,
                            5.0f32.to_bits(), 3.0f32.to_bits(), tau.to_bits(), 1e-6f32.to_bits(), div.to_bits()]);
                        if src == j {
                            blocks.push((0..n).map(|_| r.small() * 2.0).collect::<Vec<f32>>());
                            states.push((0..12 * c).map(|_| r.small()).collect::<Vec<f32>>());
                            kvs.push((0..16 * c).map(|_| r.small()).collect::<Vec<f32>>());
                        } else {
                            blocks.push(blocks[0].clone());
                            states.push(states[0].clone());
                            kvs.push(kvs[0].clone());
                        }
                    }
                    let one = eng.attn_rows_on_gpu(&words, &blocks, &states, &kvs, (&taps.0, &taps.1), (&scales.0, &scales.1), false).unwrap();
                    let many = eng.attn_rows_on_gpu(&words, &blocks, &states, &kvs, (&taps.0, &taps.1), (&scales.0, &scales.1), true).unwrap();
                    for j in 0..b {
                        let what = format!("attn_rows hq {hq} hkv {hkv} hd {hd} drel {drel} dynamic {dynamic}, B = {b}, dup {dup}, row {j}");
                        assert_eq!(bits(&many[j].0), bits(&one[j].0), "{what}: the arena block");
                        assert_eq!(bits(&many[j].1), bits(&one[j].1), "{what}: the conv state");
                        assert_eq!(bits(&many[j].2), bits(&one[j].2), "{what}: the KV cache");
                        assert!(one[j].0.iter().all(|x| x.is_finite()), "{what}: a non-finite value");
                    }
                    assert_ne!(bits(&one[0].2), bits(&kvs[0]), "attn_rows wrote no KV");
                    cases += 1;
                }
            }
        }
        assert!(cases >= 70, "{cases} cases");
    });
}

/// The head's two-row twin with its capped epilogues side by side, and serial, against the one-row gemv_px (tests_b1's
/// shapes: odd row counts, short rows, the 256-weight tail), with and without the cap.
#[test]
fn gpu_c2_head_rows_epilogues_side_by_side_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let mut n = 0;
        for (rows, cols) in [(37usize, 2304usize), (300, 2304), (16, 3072), (5, 1024), (9, 1280), (3, 64), (1000, 72)] {
            let reg = region(&weights(rows * cols, 3 + rows as u64), rows, cols);
            for b in [1usize, 2, 3, 4, 8] {
                for dup in [None, Some(b - 1)] {
                    let xs: Vec<Vec<f32>> = (0..b).map(|k| input(cols, k, dup.filter(|&d| d > 0), rows)).collect();
                    for cap in [0.0f32, 30.0] {
                        let one = eng.gemv_px_rows_on_gpu_as(&reg, rows, cols, &xs, cap, false, false).unwrap();
                        for par in [true, false] {
                            let many = eng.gemv_px_rows_on_gpu_as(&reg, rows, cols, &xs, cap, true, par).unwrap();
                            for k in 0..b {
                                assert_eq!(bits(&many[k]), bits(&one[k]), "{rows} x {cols}, B = {b} (dup {dup:?}), row {k}, cap {cap}, side by side {par}");
                            }
                            n += 1;
                        }
                    }
                }
            }
        }
        assert!(n >= 200, "{n} cases");
    });
}
