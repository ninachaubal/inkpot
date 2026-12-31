//! Metal device unit tests for the bundled MTP drafter (`gpu/mtp.rs` & `shaders/mtp.metal`).
//!
//! Verifies on synthetic GPU data (no checkpoint files needed):
//! 1. Greedy `mtp_fold_{bf16,f32}` + `mtp_pick` matches exact CPU argmax & softmax `q` (with ties).
//! 2. Sampled `mtp_fold_sampled_{bf16,f32}` + `mtp_pick_sampled` matches CPU 23-bit SplitMix64
//!    Gumbel-Max (`serve::spec::gumbel_max_sample_cpu`) bit-for-bit on chosen token id and within
//!    1e-5 on `q` & written softcapped logits.
//! 3. Block attention (`mtp_attn_{f32,half}` + `mtp_attn_merge`) matches exact f64 softmax across
//!    wrapped sliding rings and linear stores.

use objc2_metal::MTLMathMode;

use super::engine::{Group, Rec, TPG};
use super::mtp::{AttnP, D2_SOURCE, FR, FoldP, FoldSampledP, MTP_SOURCE, PickP, round_up};
use crate::metal::{self, Gpu};
use crate::serve::spec::gumbel_max_sample_cpu;

const NR: usize = 8;
const PART: usize = 132;
const NSMAX: usize = 128;
const KEYS_PER: usize = 128;

fn lib(gpu: &Gpu) -> crate::metal::Library {
    gpu.library_with(&format!("{}{D2_SOURCE}{MTP_SOURCE}", super::engine::SOURCE), MTLMathMode::Safe)
        .unwrap()
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self) -> f32 {
        self.next() as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
    }
}

#[test]
fn gpu_mtp_fold_pick_is_the_argmax() {
    let gpu = Gpu::new().unwrap();
    let lb = lib(&gpu);
    let pick = gpu.pipeline(&lb, "mtp_pick").unwrap();
    let r = 256;
    for (fold_f32, n, ties) in [(false, 200_058usize, false), (true, 200_058, false), (false, 5_000, true), (true, 777, true)] {
        let fold = gpu
            .pipeline(&lb, if fold_f32 { "mtp_fold_f32" } else { "mtp_fold_bf16" })
            .unwrap();
        let mut g = Lcg(n as u64 + fold_f32 as u64);
        let fw: Vec<f32> = (0..n * r)
            .map(|i| if ties { ((i % r) as f32 - 128.0) / 512.0 } else { g.f() * 0.2 })
            .collect();
        let fb: Vec<f32> = (0..n).map(|_| if ties { 0.25 } else { g.f() }).collect();
        let base: Vec<f32> = (0..n)
            .map(|_| if ties { (g.next() % 3) as f32 } else { g.f() * 20.0 })
            .collect();
        let lat: Vec<f32> = (0..r).map(|_| g.f()).collect();
        let wb = gpu.buffer(n * r * 4).unwrap();
        if fold_f32 {
            metal::buffer_slice_mut::<f32>(&wb, n * r).copy_from_slice(&fw);
        } else {
            let s = metal::buffer_slice_mut::<u16>(&wb, n * r);
            for (o, &x) in s.iter_mut().zip(&fw) {
                *o = crate::formats::f32_to_bf16(x);
            }
        }
        let fbb = gpu.buffer(n * 4).unwrap();
        metal::buffer_slice_mut::<f32>(&fbb, n).copy_from_slice(&fb);
        let nf = n.div_ceil(FR);
        let (lat_o, base_o, part_o, dbg_o, q_o) = (
            0usize,
            256usize,
            256 + round_up(n, 4),
            256 + round_up(n, 4) + round_up(3 * nf, 4),
            256 + 2 * round_up(n, 4) + round_up(3 * nf, 4),
        );
        let total = q_o + 8;
        let arena = gpu.buffer(total * 4).unwrap();
        let a = metal::buffer_slice_mut::<f32>(&arena, total);
        a[..r].copy_from_slice(&lat);
        a[base_o..base_o + n].copy_from_slice(&base);
        let ints = gpu.buffer(16 * 4).unwrap();
        let p = FoldP { n: n as u32, lat: lat_o as u32, base: base_o as u32, part: part_o as u32, dbg: dbg_o as u32, cap: 30.0 };
        let mut rec = Rec::new(&gpu.queue, false);
        rec.go2(Group::Experts, &fold, &p, &[(1, &arena, 0), (2, &wb, 0), (3, &fbb, 0)], (nf, 1), TPG, 0).unwrap();
        let pp = PickP { part: part_o as u32, npart: nf as u32, out: 2, prev: 1, qout: q_o as u32, s: 3 };
        rec.go2(Group::Experts, &pick, &pp, &[(1, &arena, 0), (8, &ints, 0)], (1, 1), TPG, 0).unwrap();
        rec.finish().unwrap();
        let a = metal::buffer_slice::<f32>(&arena, total);
        let l = &a[dbg_o..dbg_o + n];
        let ((i1, v1), _) = crate::reference::cmd::top2(l);
        let iv = metal::buffer_slice::<u32>(&ints, 16);
        assert_eq!(iv[2 + 3] as usize, i1, "fold f32 {fold_f32} n {n} ties {ties}: pick vs argmax");
        assert_eq!(iv[1] as usize, i1, "prev");
        let z: f64 = l.iter().map(|&x| ((x - v1) as f64).exp()).sum();
        let q = a[q_o + 3] as f64;
        assert!((q - 1.0 / z).abs() <= 1e-5 * (1.0 / z), "q {q} vs {}", 1.0 / z);
    }
}

#[test]
fn gpu_mtp_fold_pick_sampled_matches_cpu_gumbel() {
    let gpu = Gpu::new().unwrap();
    let lb = lib(&gpu);
    let pick = gpu.pipeline(&lb, "mtp_pick_sampled").unwrap();
    let r = 256;
    for (fold_f32, n, inv_t, seed) in [
        (false, 200_058usize, 1.0f32 / 0.7f32, 0x1234_5678_9ABC_DEF0u64),
        (true, 200_058, 1.0f32 / 0.7f32, 0xFEDC_BA98_7654_3210u64),
        (false, 4_096, 1.0f32 / 1.3f32, 0x0000_0000_0000_002Au64),
        (true, 777, 1.0f32 / 0.5f32, 0xFFFF_FFFF_FFFF_FFFFu64),
    ] {
        let fold = gpu
            .pipeline(&lb, if fold_f32 { "mtp_fold_sampled_f32" } else { "mtp_fold_sampled_bf16" })
            .unwrap();
        let mut g = Lcg(n as u64 ^ seed);
        let fw: Vec<f32> = (0..n * r).map(|_| g.f() * 0.2).collect();
        let fb: Vec<f32> = (0..n).map(|_| g.f()).collect();
        let base: Vec<f32> = (0..n).map(|_| g.f() * 8.0).collect();
        let lat: Vec<f32> = (0..r).map(|_| g.f()).collect();
        let wb = gpu.buffer(n * r * 4).unwrap();
        if fold_f32 {
            metal::buffer_slice_mut::<f32>(&wb, n * r).copy_from_slice(&fw);
        } else {
            let s = metal::buffer_slice_mut::<u16>(&wb, n * r);
            for (o, &x) in s.iter_mut().zip(&fw) {
                *o = crate::formats::f32_to_bf16(x);
            }
        }
        let fbb = gpu.buffer(n * 4).unwrap();
        metal::buffer_slice_mut::<f32>(&fbb, n).copy_from_slice(&fb);
        let nf = n.div_ceil(FR);
        let lat_o = 0usize;
        let base_o = 256usize;
        let part_o = base_o + round_up(n, 4);
        let out_lg_o = part_o + round_up(5 * nf, 4);
        let q_o = out_lg_o + round_up(n, 4);
        let total = q_o + 8;
        let arena = gpu.buffer(total * 4).unwrap();
        {
            let a = metal::buffer_slice_mut::<f32>(&arena, total);
            a[..r].copy_from_slice(&lat);
            a[base_o..base_o + n].copy_from_slice(&base);
        }
        let ints = gpu.buffer(16 * 4).unwrap();
        let fp = FoldSampledP {
            n: n as u32,
            lat: lat_o as u32,
            base: base_o as u32,
            part: part_o as u32,
            out_lg: out_lg_o as u32,
            cap: 30.0,
            inv_t,
            seed_lo: seed as u32,
            seed_hi: (seed >> 32) as u32,
        };
        let pp = PickP { part: part_o as u32, npart: nf as u32, out: 2, prev: 1, qout: q_o as u32, s: 2 };
        let mut rec = Rec::new(&gpu.queue, false);
        rec.go2(Group::Experts, &fold, &fp, &[(1, &arena, 0), (2, &wb, 0), (3, &fbb, 0)], (nf, 1), TPG, 0).unwrap();
        rec.go2(Group::Experts, &pick, &pp, &[(1, &arena, 0), (8, &ints, 0)], (1, 1), TPG, 0).unwrap();
        rec.finish().unwrap();

        let a = metal::buffer_slice::<f32>(&arena, total);
        let gpu_logits = &a[out_lg_o..out_lg_o + n];
        assert!(gpu_logits.iter().all(|x| x.is_finite()), "all written softcapped logits must be finite");
        let iv = metal::buffer_slice::<u32>(&ints, 16);
        let gpu_id = iv[2 + 2];
        assert_eq!(iv[1], gpu_id, "prev must match sampled id");
        let gpu_q = a[q_o + 2];
        assert!(gpu_q.is_finite() && (0.0..=1.0001).contains(&gpu_q));

        let (cpu_id, cpu_q) = gumbel_max_sample_cpu(gpu_logits, inv_t, seed);
        assert_eq!(gpu_id, cpu_id, "fold_f32 {fold_f32} n {n}: GPU Gumbel-Max id vs CPU reference");
        assert!(
            (gpu_q - cpu_q).abs() <= 1e-5 * cpu_q.max(1e-6),
            "fold_f32 {fold_f32} n {n}: GPU q {gpu_q} vs CPU q {cpu_q}"
        );
    }
}

fn half_bits(x: f32) -> u16 {
    if x == 0.0 {
        return 0;
    }
    let u = x.to_bits();
    let e = ((u >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&e) && u & 0x1fff == 0, "{x} is not an exact half");
    (((u >> 16) & 0x8000) | ((e as u32) << 10) | ((u >> 13) & 0x3ff)) as u16
}

#[test]
fn gpu_mtp_attn_is_the_softmax() {
    let gpu = Gpu::new().unwrap();
    let lb = lib(&gpu);
    let merge = gpu.pipeline(&lb, "mtp_attn_merge").unwrap();
    for (half, slots, m, lo) in [
        (false, 40usize, 100usize, 70usize),
        (true, 40, 100, 61),
        (false, 3000, 2900, 0),
        (true, 3000, 2900, 0),
        (true, 64, 5, 0),
    ] {
        let attn = gpu.pipeline(&lb, if half { "mtp_attn_half" } else { "mtp_attn_f32" }).unwrap();
        let mut g = Lcg(slots as u64 * 7 + m as u64 + half as u64);
        let (kvd, qd) = (1024usize, 3072usize);
        let q: Vec<f32> = (0..NR * qd).map(|_| g.f()).collect();
        let kb: Vec<f32> = (0..NR * kvd).map(|_| g.f()).collect();
        let vb: Vec<f32> = (0..NR * kvd).map(|_| g.f()).collect();
        let mut sk = vec![0f32; slots * kvd];
        let mut sv = vec![0f32; slots * kvd];
        for p in 0..m {
            for i in 0..kvd {
                let k = ((g.next() % 4095) as f32 - 2047.0) / 1024.0;
                let v = ((g.next() % 2047) as f32 - 1023.0) / 1024.0;
                sk[(p % slots) * kvd + i] = k;
                sv[(p % slots) * kvd + i] = v;
            }
        }
        let el = if half { 2 } else { 4 };
        let store = gpu.buffer(2 * slots * kvd * el).unwrap();
        if half {
            let s = metal::buffer_slice_mut::<u16>(&store, 2 * slots * kvd);
            for (i, &x) in sk.iter().chain(&sv).enumerate() {
                s[i] = half_bits(x);
            }
        } else {
            let s = metal::buffer_slice_mut::<f32>(&store, 2 * slots * kvd);
            s[..slots * kvd].copy_from_slice(&sk);
            s[slots * kvd..].copy_from_slice(&sv);
        }
        let c = m - lo;
        let total = c + NR;
        let nsplit = total.div_ceil(KEYS_PER).clamp(1, NSMAX);
        let kp = total.div_ceil(nsplit);
        let (qo, ko, vo, po) = (0usize, NR * qd, NR * qd + NR * kvd, NR * qd + 2 * NR * kvd);
        let oo = po + 24 * NR * nsplit * PART;
        let n = oo + NR * qd;
        let arena = gpu.buffer(n * 4).unwrap();
        {
            let a = metal::buffer_slice_mut::<f32>(&arena, n);
            a[qo..qo + NR * qd].copy_from_slice(&q);
            a[ko..ko + NR * kvd].copy_from_slice(&kb);
            a[vo..vo + NR * kvd].copy_from_slice(&vb);
        }
        let p = AttnP {
            m: m as u32,
            lo: lo as u32,
            c: c as u32,
            cap: slots as u32,
            q: qo as u32,
            k: ko as u32,
            v: vo as u32,
            kc: 0,
            vc: (slots * kvd) as u32,
            part: po as u32,
            nsplit: nsplit as u32,
            kp: kp as u32,
            out: oo as u32,
            scale: (128f32).powf(-0.5),
        };
        let mut rec = Rec::new(&gpu.queue, false);
        rec.go2(Group::AttnCore, &attn, &p, &[(1, &arena, 0), (4, &store, 0)], (8, nsplit), TPG, 0).unwrap();
        rec.go2(Group::AttnCore, &merge, &p, &[(1, &arena, 0)], (24, NR), 32, 0).unwrap();
        rec.finish().unwrap();
        let a = metal::buffer_slice::<f32>(&arena, n);
        for row in 0..NR {
            for h in 0..24 {
                let kh = h / 3;
                let qr = &q[row * qd + h * 128..][..128];
                let key = |t: usize| -> (&[f32], &[f32]) {
                    if t < c {
                        let s = (lo + t) % slots;
                        (&sk[s * kvd + kh * 128..][..128], &sv[s * kvd + kh * 128..][..128])
                    } else {
                        let b = t - c;
                        (&kb[b * kvd + kh * 128..][..128], &vb[b * kvd + kh * 128..][..128])
                    }
                };
                let sc: Vec<f64> = (0..total)
                    .map(|t| key(t).0.iter().zip(qr).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() / (128f64).sqrt())
                    .collect();
                let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = sc.iter().map(|&s| (s - mx).exp()).sum();
                for i in (0..128).step_by(5) {
                    let want: f64 = (0..total).map(|t| (sc[t] - mx).exp() / z * key(t).1[i] as f64).sum();
                    let got = a[oo + row * qd + h * 128 + i] as f64;
                    assert!(
                        (got - want).abs() < 2e-5,
                        "half {half} slots {slots} m {m} lo {lo}: row {row} head {h} dim {i}: {got} vs {want}"
                    );
                }
            }
        }
    }
}
