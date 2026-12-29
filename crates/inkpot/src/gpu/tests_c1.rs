//! C1's grouped twins against the one-row kernels, bit for bit (`gpu::grouped`): the experts' w13 and w2 with
//! the combination, conv and residual (NVFP4 and MXFP8; the real widths and a narrow shape with partial lane
//! walks), route_topk for several rows, and the router's two passes. At B = 1, 2, 3, 4 and 8, with rows that
//! share no expert, some (at other ranks), all (in the same order and at rotated ranks), and the same row
//! twice, at every run cap.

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

/// E4M3 scale bytes of magnitude 2^-2..2^2, never NaN.
fn e4m3_scale(b: u8) -> u8 {
    ((5 + b % 5) << 3) | (b >> 5)
}

/// E4M3 values of magnitude below 2 (exponent field ≤ 7), both signs and the subnormals: with E8M0 scales of
/// 2^-7..2^-1 they are as large as the file's (a test's sums stay finite through the caps).
fn e4m3_small(b: u8) -> u8 {
    b & 0xBF
}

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

/// How the rows' experts relate.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Share {
    /// No two rows share an expert.
    None,
    /// Neighbouring rows share five, each at another rank.
    Some,
    /// Every row the same eight in the same order.
    All,
    /// Every row the same eight, rotated to other ranks.
    Ranks,
    /// The last row is the first again (the same inputs, state and experts).
    Twice,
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

/// Every share pattern a shape of `ne` experts can hold at B rows.
fn shares(ne: usize, b: usize) -> Vec<Share> {
    let mut s = vec![Share::Some, Share::All, Share::Ranks, Share::Twice];
    if 8 * b <= ne {
        s.insert(0, Share::None);
    }
    s
}

fn check(eng: &Engine, set: &ExpertSet, bs: &[usize]) -> usize {
    let mut n = 0;
    for &b in bs {
        for share in shares(set.ne, b) {
            let rws = rows(set, b, share, 7 + b as u64);
            let one = eng.experts_rows_on_gpu(set, &rws, false, 8, 1).unwrap();
            for (cap, q) in [(2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (8, 2)] {
                let many = eng.experts_rows_on_gpu(set, &rws, true, cap, q).unwrap();
                for j in 0..b {
                    let what = format!("{} d {} inter {}, B = {b}, {share:?}, cap {cap}, q {q}, row {j}", if set.mx { "MXFP8" } else { "NVFP4" }, set.d, set.inter);
                    let differ = one[j].0.iter().zip(&many[j].0).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                    assert_eq!(differ, 0, "{what}: {differ} of {} of gu, act, down, moe, y, sum differ", one[j].0.len());
                    assert_eq!(bits(&many[j].1), bits(&one[j].1), "{what}: the conv state after");
                    let bad = one[j].0.iter().position(|x| !x.is_finite());
                    assert!(bad.is_none(), "{what}: a non-finite output at {bad:?} of {}", one[j].0.len());
                }
                if share == Share::Twice && b > 1 {
                    assert_eq!(bits(&many[b - 1].0), bits(&many[0].0), "the same row twice, B = {b}");
                }
                n += 1;
            }
        }
    }
    n
}

#[test]
fn gpu_c1_grouped_experts_are_the_one_row_kernels_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let mut n = 0;
        for mx in [false, true] {
            // The real widths (2304 in, 1152 between; 16 experts, so rows share none only at B ≤ 2), and a narrow
            // shape whose lane walks end inside a pass (64 experts: none shared up to B = 8).
            n += check(&eng, &experts(mx, 16, 2304, 1152, 11), &[1, 2, 3, 4, 8]);
            n += check(&eng, &experts(mx, 64, 288, 96, 12), &[1, 2, 3, 4, 8]);
        }
        assert!(n >= 400, "{n} cases");
    });
}

#[test]
fn gpu_c1_route_topk_rows_is_route_topk_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let mut r = Rng(99);
        for &b in &[1usize, 2, 3, 4, 8] {
            for force_one in [false, true] {
                for dup in [false, true] {
                    // Logits with ties (they repeat every 16) and a bias, distinct per row.
                    let mut logits: Vec<Vec<f32>> = (0..b).map(|j| (0..128).map(|i| ((i % 16) as f32 - 8.0) * 0.37 + if (i + j) % 5 == 0 { r.small() } else { 0.0 }).collect()).collect();
                    if dup && b > 1 {
                        logits[b - 1] = logits[0].clone();
                    }
                    let bias: Vec<f32> = (0..128).map(|i| if i % 3 == 0 { 0.01 } else { 0.0 }).collect();
                    // Forced routes on one row only.
                    let forced: Vec<Option<Vec<u32>>> = (0..b).map(|j| if force_one && j == b / 2 { Some(vec![7, 3, 120, 64, 1, 0, 99, 42]) } else { None }).collect();
                    let one = eng.route_rows_on_gpu(&logits, &bias, 8, &forced, 8.0, false).unwrap();
                    let many = eng.route_rows_on_gpu(&logits, &bias, 8, &forced, 8.0, true).unwrap();
                    assert_eq!(many, one, "B = {b}, forced on one row {force_one}, dup {dup}");
                    if force_one {
                        assert_eq!(many[b / 2].0, vec![7, 3, 120, 64, 1, 0, 99, 42]);
                    }
                }
            }
        }
    });
}

/// The router (norm_gemv_px: the MLP norm and the router's dot) against its two-pass twin: the x it writes
/// for the experts and the logits.
#[test]
fn gpu_c1_router_rows_is_norm_gemv_px_bit_for_bit() {
    with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let mut r = Rng(5);
        for (nrow, d) in [(128usize, 2304usize), (37, 72)] {
            let w: Vec<u16> = crate::pack::codec::tests::trained(nrow * d, 3 + nrow as u64);
            let w: Vec<u16> = w.iter().map(|&b| if (b & 0x7F80) == 0x7F80 { 0x3F80 } else { b }).collect();
            let c = codec::encode(&w, Layout::new(nrow, d, d).unwrap(), codec::SIP).unwrap();
            let region = crate::pack::region_words(&c);
            let norm: Vec<u16> = (0..d).map(|i| crate::formats::f32_to_bf16(0.5 + (i % 11) as f32 * 0.07)).collect();
            for &b in &[1usize, 2, 3, 4, 8] {
                for dup in [false, true] {
                    let mut srcs: Vec<Vec<f32>> = (0..b).map(|_| (0..d).map(|_| r.small() * 3.0).collect()).collect();
                    if dup && b > 1 {
                        srcs[b - 1] = srcs[0].clone();
                    }
                    let one = eng.router_rows_on_gpu(&region, d, nrow, &norm, &srcs, false).unwrap();
                    let many = eng.router_rows_on_gpu(&region, d, nrow, &norm, &srcs, true).unwrap();
                    for j in 0..b {
                        assert_eq!(bits(&many[j]), bits(&one[j]), "{nrow} × {d}, B = {b}, dup {dup}, row {j}");
                    }
                }
            }
        }
    });
}

fn le(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// Every row's arena block: distinct values per row, the last row the first again when `dup`.
fn blocks(n: usize, b: usize, dup: bool, seed: u64) -> Vec<Vec<f32>> {
    let mut r = Rng(seed | 1);
    let mut v: Vec<Vec<f32>> = (0..b).map(|_| (0..n).map(|_| r.small() * 2.0).collect()).collect();
    if dup && b > 1 {
        v[b - 1] = v[0].clone();
    }
    v
}

fn coded(rows: usize, cols: usize, seg: usize, seed: u64) -> Vec<u32> {
    let w: Vec<u16> = crate::pack::codec::tests::trained(rows * cols, seed).iter().map(|&b| if (b & 0x7F80) == 0x7F80 { 0x3F80 } else { b }).collect();
    let c = codec::encode(&w, Layout::new(rows, cols, seg).unwrap(), codec::SIP).unwrap();
    crate::pack::region_words(&c)
}

/// The row grids (depth_mix_n, depth_mix, ctl_down_px, ctl_out_px) against their one-row kernels,
/// bit for bit: every value of every row's arena block after, at B = 1, 2, 3, 4, 8, rows distinct and the same
/// row twice; every job count; the controllers' weights coded and raw.
#[test]
fn gpu_c1_row_grids_are_the_one_row_kernels_bit_for_bit() {
    with_tiny(|st, cfg| {
        let eps = cfg.eps;
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        let buf_f32 = |v: &[f32]| {
            let b = eng.gpu.buffer(4 * v.len()).unwrap();
            crate::metal::buffer_slice_mut::<f32>(&b, v.len()).copy_from_slice(v);
            b
        };
        let buf_u32 = |v: &[u32]| {
            let b = eng.gpu.buffer(4 * v.len()).unwrap();
            crate::metal::buffer_slice_mut::<u32>(&b, v.len()).copy_from_slice(v);
            b
        };
        let buf_u16 = |v: &[u16]| {
            let b = eng.gpu.buffer(2 * v.len()).unwrap();
            crate::metal::buffer_slice_mut::<u16>(&b, v.len()).copy_from_slice(v);
            b
        };
        let mut r = Rng(17);
        let mut cases = 0;
        let mut run = |name: &str, p: &[u8], wb: &[(usize, &crate::metal::Buffer, usize)], n: usize, groups: usize| {
            // The row grid, and the controllers' weight-sharing twin (ctl_down in one pass and in two).
            let ways: &[u8] = if name.starts_with("ctl_") { &[1, 2, 3] } else { &[1] };
            for &b in &[1usize, 2, 3, 4, 8] {
                for dup in [false, true] {
                    let bl = blocks(n, b, dup, 3 + b as u64 + cases as u64);
                    let one = eng.grid_rows_on_gpu(name, p, wb, &bl, groups, 0).unwrap();
                    for &way in ways {
                        let many = eng.grid_rows_on_gpu(name, p, wb, &bl, groups, way).unwrap();
                        for k in 0..b {
                            let differ = one[k].iter().zip(&many[k]).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                            assert_eq!(differ, 0, "{name} (twin {way}), B = {b}, dup {dup}, row {k}: {differ} of {n} values differ");
                        }
                        cases += 1;
                    }
                    assert_ne!(bits(&one[0]), bits(&bl[0]), "{name}: the kernel wrote nothing");
                }
            }
        };
        let d = 2304usize;
        let scale = (d as f32).powf(-0.5);
        let qs: Vec<crate::metal::Buffer> = (0..4).map(|_| buf_f32(&(0..d).map(|_| r.small()).collect::<Vec<_>>())).collect();
        let qb: Vec<(usize, &crate::metal::Buffer, usize)> = (0..4).map(|j| (2 + j, &qs[j], 0)).collect();
        // depth_mix_n: n − 1 blocks and rms(h) (n ≤ 8), 1 or 4 queries.
        for (n, nq) in [(2usize, 1usize), (5, 4), (8, 1), (8, 4)] {
            let (h, nout, out) = ((n - 1) * d, n * d, (n + 1) * d);
            let mut w = vec![n as u32, d as u32, out as u32, h as u32, nout as u32, scale.to_bits(), eps.to_bits()];
            w.extend((0..8).map(|i| if i + 1 < n { (i * d) as u32 } else { 0 }));
            run("depth_mix_n", &le(&w), &qb, out + nq * d, nq);
        }
        // depth_mix: n sources, 1 to 4 queries.
        for (n, nq) in [(1usize, 1usize), (3, 4), (8, 2)] {
            let out = n * d;
            let mut w = vec![n as u32, d as u32, out as u32, scale.to_bits()];
            w.extend((0..8).map(|i| if i < n { (i * d) as u32 } else { 0 }));
            run("depth_mix", &le(&w), &qb, out + nq * d, nq);
        }
        // The controllers: rank 64; per job x, m (d), cat (2d), s (rank), f, g, out (d).
        let rank = 64usize;
        let per_job = 7 * d + rank;
        let (xo, mo, co, so, fo, go, oo) = (0, d, 2 * d, 4 * d, 4 * d + rank, 5 * d + rank, 6 * d + rank);
        let downs: Vec<Vec<u32>> = (0..3).map(|j| coded(rank, 2 * d, 2 * d / 4, 40 + j)).collect();
        let downs_raw: Vec<Vec<u16>> = (0..3).map(|j| crate::pack::codec::tests::trained(rank * 2 * d, 50 + j).iter().map(|&b| if (b & 0x7F80) == 0x7F80 { 0x3F80 } else { b }).collect()).collect();
        let fgs: Vec<Vec<u32>> = (0..6).map(|j| coded(d, rank, rank, 60 + j)).collect();
        let fgs_raw: Vec<Vec<u16>> = (0..6).map(|j| crate::pack::codec::tests::trained(d * rank, 70 + j).iter().map(|&b| if (b & 0x7F80) == 0x7F80 { 0x3F80 } else { b }).collect()).collect();
        let db: Vec<crate::metal::Buffer> = downs.iter().map(|v| buf_u32(v)).collect();
        let dbr: Vec<crate::metal::Buffer> = downs_raw.iter().map(|v| buf_u16(v)).collect();
        let fb: Vec<crate::metal::Buffer> = fgs.iter().map(|v| buf_u32(v)).collect();
        let fbr: Vec<crate::metal::Buffer> = fgs_raw.iter().map(|v| buf_u16(v)).collect();
        for jobs in 1..=3usize {
            for packed in [true, false] {
                let job = |j: usize| (j.min(jobs - 1) * per_job) as u32;
                let mut w = vec![d as u32, rank as u32, jobs as u32];
                for off in [xo, mo, co, so] {
                    w.extend((0..3).map(|j| job(j) + off as u32));
                }
                w.push(eps.to_bits());
                w.push(if packed { 7 } else { 0 });
                let wb: Vec<(usize, &crate::metal::Buffer, usize)> = (0..3).map(|j| (2 + j, if packed { &db[j] } else { &dbr[j] }, 0)).collect();
                run("ctl_down_px", &le(&w), &wb, 3 * per_job, jobs * rank / 2);
                let tgs = d.div_ceil((32 / (rank / 8)) * 8);
                let mut w = vec![d as u32, rank as u32, jobs as u32, tgs as u32];
                for off in [so, fo, go, xo, mo, oo] {
                    w.extend((0..3).map(|j| job(j) + off as u32));
                }
                w.push(if packed { 0x3F } else { 0 });
                let wb: Vec<(usize, &crate::metal::Buffer, usize)> = (0..6).map(|j| (2 + j, if packed { &fb[j] } else { &fbr[j] }, 0)).collect();
                run("ctl_out_px", &le(&w), &wb, 3 * per_job, jobs * tgs);
            }
        }
        assert!(cases >= 400, "{cases} cases");
    });
}
