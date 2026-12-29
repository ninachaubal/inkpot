//! Device tests for speculative verification (`gpu::verify`) against plain decode steps, bit
//! for bit, on the mid model (hidden 2304, the tiny model's layers; window 6, so a verify session's ring is 13 slots at
//! 8 rows; τ leaves 1 at position 3), packed, so every twin `step_rows` takes runs. Each cycle verifies N rows
//! teacher-forced on the true tokens up to row a and on wrong ones after it, commits a, and checks: rows 0 ..= a's
//! logits and experts against the plain step's at that position; the conv state, both parities, against plain decode's
//! after position p + a; the KV a later query can see. Every (N, a) with N = 1 ..= 8 occurs, from p = 0 (so p < 3) past
//! the window and many ring wraps, in both orders, from a prefilled session too, with A1's and A2's attention, f32 and
//! half KV.

use super::engine::{Engine, KvFormat, Session};
use crate::reference::weights::Weights;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn conv_bits(s: &Session, nv: usize) -> Vec<u32> {
    let mut v = Vec::new();
    for vi in 0..nv {
        for j in 0..4 {
            for q in 0..2 {
                v.extend(bits(s.conv_state(vi, j, q)));
            }
        }
    }
    v
}

/// Plain decode over `toks` (after a batched prefill of the first `pf` positions in chunks of `chunk`, if any): the
/// logits and experts at every stepped position, the conv state after every position, every position's KV row.
struct Plain {
    logits: Vec<Option<Vec<u32>>>,
    routes: Vec<Option<Vec<Vec<usize>>>>,
    conv: Vec<Vec<u32>>,
    kv: Vec<Vec<(Vec<u32>, Vec<u32>)>>,
}

fn plain(eng: &Engine, toks: &[u32], pf: Option<(usize, usize)>) -> Plain {
    let nv = eng.plan.visits.len();
    let n = toks.len();
    let mut s = eng.session(n).unwrap();
    let mut out = Plain { logits: vec![None; n], routes: vec![None; n], conv: Vec::new(), kv: Vec::new() };
    let mut at = 0;
    if let Some((len, chunk)) = pf {
        let f = eng.prefiller(chunk, chunk).unwrap();
        while at < len {
            let end = (at + chunk).min(len);
            eng.prefill(&f, &mut s, &toks[at..end], None, false).unwrap();
            for p in at..end {
                // The conv state is only known after the chunk; the cycles start after the prefill.
                out.conv.push(Vec::new());
                out.kv.push((0..nv).map(|vi| s.kv_row(vi, p)).map(|(k, v)| (bits(&k), bits(&v))).collect());
            }
            at = end;
        }
        *out.conv.last_mut().unwrap() = conv_bits(&s, nv);
    }
    for p in at..n {
        eng.step(&mut s, toks[p], true, false).unwrap();
        out.logits[p] = Some(bits(eng.logits()));
        out.routes[p] = Some((0..nv).map(|vi| eng.chosen(vi)).collect());
        out.conv.push(conv_bits(&s, nv));
        out.kv.push((0..nv).map(|vi| s.kv_row(vi, p)).map(|(k, v)| (bits(&k), bits(&v))).collect());
    }
    out
}

/// The cycles (N, a) from the session at `p0` (prefilled as `pf`), each checked against `r`. Returns the cycles run.
fn cycles(eng: &Engine, attn: &str, toks: &[u32], pf: Option<(usize, usize)>, pairs: &[(usize, usize)], r: &Plain, what: &str) -> usize {
    let nv = eng.plan.visits.len();
    let n = toks.len();
    let v = eng.verifier(8, attn).unwrap();
    let mut s = eng.session_verify(n, 8).unwrap();
    assert!(s.kv_at.iter().all(|k| k.window.is_none_or(|w| k.cap == w + 7)), "the verify session's rings");
    let mut p = 0;
    if let Some((len, chunk)) = pf {
        let f = eng.prefiller(chunk, chunk).unwrap();
        while p < len {
            let end = (p + chunk).min(len);
            eng.prefill(&f, &mut s, &toks[p..end], None, false).unwrap();
            p = end;
        }
        assert_eq!(conv_bits(&s, nv), r.conv[p - 1], "{what}: the conv state after the prefill");
    }
    let mut done = 0;
    for &(rows, a) in pairs {
        if p + rows > n {
            break;
        }
        // The true tokens up to row a, then wrong ones (the rows a verify rejects).
        let feed: Vec<u32> = (0..rows).map(|j| if j <= a { toks[p + j] } else { (toks[p + j] + 1 + j as u32) % 37 }).collect();
        let (_, outs) = eng.verify_rows(&v, &mut s, &feed, true, false).unwrap();
        assert_eq!(s.pos, p, "{what}: verify_rows moved pos");
        for j in 0..=a {
            let q = p + j;
            let want = r.logits[q].as_ref().unwrap();
            assert_eq!(&bits(v.rows.logits(eng, j)), want, "{what}: N = {rows}, a = {a}, row {j} (position {q}): logits");
            let t = outs[j].top2.unwrap()[0];
            assert_eq!((outs[j].argmax.0, outs[j].argmax.1.to_bits()), (t.0, t.1.to_bits()), "{what}: row {j}: the GPU's argmax and the host's top 1");
            for vi in 0..nv {
                assert_eq!(&v.rows.chosen(eng, j, vi), &r.routes[q].as_ref().unwrap()[vi], "{what}: N = {rows}, a = {a}, row {j} (position {q}), visit {vi}: experts");
            }
        }
        eng.commit_rows(&v, &mut s, a).unwrap();
        let q = p + a;
        assert_eq!(s.pos, q + 1);
        assert_eq!(conv_bits(&s, nv), r.conv[q], "{what}: N = {rows}, a = {a} at p = {p}: the conv state after position {q}, both parities");
        for (vi, k) in s.kv_at.iter().enumerate() {
            let lo = k.window.map_or(0, |w| (q + 1).saturating_sub(w));
            for j in lo..=q {
                let (kk, vv) = s.kv_row(vi, j);
                assert_eq!((bits(&kk), bits(&vv)), r.kv[j][vi], "{what}: N = {rows}, a = {a} at p = {p}: visit {vi}'s KV at position {j}");
            }
        }
        p = q + 1;
        done += 1;
    }
    done
}

fn verify_is_plain_decode(kv: KvFormat, attn: &str) {
    let json = crate::reference::forward::tests::mid_config();
    crate::pack::tests::with_model_pack(&crate::reference::forward::tests::tiny_model_of(&json), |model, pack| {
        let st = crate::safetensors::SafeTensors::open(model).unwrap();
        let cfg = crate::reference::config::TextConfig::from_json(&json).unwrap();
        let pk = crate::pack::Pack::open(pack).unwrap();
        let src: &dyn crate::reference::weights::Bf16Source = &pk;
        let rw = Weights::with_source(&st, cfg.clone(), Some(src)).unwrap();
        let eng = Engine::with_pf_tensor(&st, &rw, kv, Some(&pk), "").unwrap();
        assert_eq!((cfg.window, cfg.log_n_floor), (6, 4.0));
        let pairs: Vec<(usize, usize)> = (1..=8).flat_map(|n| (0..n).map(move |a| (n, a))).collect();
        let rev: Vec<(usize, usize)> = pairs.iter().rev().copied().collect();
        let n = 2 * pairs.iter().map(|x| x.1 + 1).sum::<usize>() + 16;
        let toks: Vec<u32> = (0..n).map(|i| ((i * 7 + i * i * 3 + 5) % 37) as u32).collect();
        let r = plain(&eng, &toks, None);
        let both: Vec<(usize, usize)> = pairs.iter().chain(&rev).copied().collect();
        let tag = format!("{} KV, {attn}", kv.name());
        assert_eq!(cycles(&eng, attn, &toks, None, &both, &r, &format!("{tag}, from 0")), both.len());
        let rb: Vec<(usize, usize)> = rev.iter().chain(&pairs).copied().collect();
        assert_eq!(cycles(&eng, attn, &toks, None, &rb, &r, &format!("{tag}, from 0, N descending")), rb.len());
        // From a session prefilled in chunks (on its 13-slot rings), against plain decode after the same prefill.
        let rp = plain(&eng, &toks, Some((20, 7)));
        let k = cycles(&eng, attn, &toks, Some((20, 7)), &both, &rp, &format!("{tag}, prefilled"));
        assert!(k >= pairs.len(), "{k} cycles after the prefill");
    });
}

#[test]
fn gpu_s1a_verify_is_plain_decode_f32_a1() {
    verify_is_plain_decode(KvFormat::F32, "a1");
}

#[test]
fn gpu_s1a_verify_is_plain_decode_f32_a2() {
    verify_is_plain_decode(KvFormat::F32, "a2");
}

#[test]
fn gpu_s1a_verify_is_plain_decode_half_a1() {
    verify_is_plain_decode(KvFormat::Half, "a1");
}

#[test]
fn gpu_s1a_verify_is_plain_decode_half_a2() {
    verify_is_plain_decode(KvFormat::Half, "a2");
}

// ---------------------------------------------------------------------------------------------
// A-k's kernel tests: the verify's serial forms on ONE session's conv state against N one-row dispatches in row order.

/// Inputs as tests_b1's: distinct for every k.
fn input(n: usize, k: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| (((i * 7 + k * 13 + salt) % 29) as f32 - 14.0) / 9.0 + ((i + k) % 5) as f32 * 1e-3 + k as f32 * 0.01).collect()
}

fn coded(rows: usize, cols: usize, seed: u64) -> Vec<u32> {
    let mut v = crate::pack::codec::tests::trained(rows * cols, seed);
    for x in v.iter_mut() {
        if (*x & 0x7F80) == 0x7F80 {
            *x = 0x3F80;
        }
    }
    let c = crate::pack::codec::encode(&v, crate::pack::codec::Layout::new(rows, cols, cols).unwrap(), crate::pack::codec::SIP).unwrap();
    crate::pack::region_words(&c)
}

/// gemv_conv_px's serial twin (gemv_conv_px_rows / _rowsq with their epilogues in lane 0, row after row) on one
/// session's state, rows k at parity (p0 + k) % 2: each row's y, yc, sum and the state after equal N one-row dispatches'.
#[test]
fn gpu_s1a_serial_conv_twin_on_one_state_is_n_one_row_steps() {
    crate::reference::forward::tests::with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        for (rows, cols) in [(2304usize, 2304usize), (300, 1280), (37, 72)] {
            let reg = coded(rows, cols, 11 + rows as u64);
            let taps: Vec<u16> = (0..rows * 4).map(|i| crate::formats::f32_to_bf16(((i % 9) as f32 - 4.0) * 0.05)).collect();
            for b in 1..=8 {
                for p0 in [0usize, 1] {
                    let xs: Vec<Vec<f32>> = (0..b).map(|k| input(cols, k, 1)).collect();
                    let resid: Vec<Vec<f32>> = (0..b).map(|k| input(rows, k, 2)).collect();
                    let state = input(6 * rows, 0, 3);
                    let par: Vec<usize> = (0..b).map(|k| (p0 + k) % 2).collect();
                    for has_resid in [true, false] {
                        let one = eng.gemv_conv_px_one_session_on_gpu(&reg, &taps, rows, cols, &xs, &resid, &state, &par, has_resid, false).unwrap();
                        let many = eng.gemv_conv_px_one_session_on_gpu(&reg, &taps, rows, cols, &xs, &resid, &state, &par, has_resid, true).unwrap();
                        for k in 0..b {
                            assert_eq!(bits(&many[k].0), bits(&one[k].0), "{rows} x {cols}, N = {b}, p0 {p0}, row {k}, resid {has_resid}: y, yc, sum");
                        }
                        assert_eq!(bits(&many[0].1), bits(&one[0].1), "{rows} x {cols}, N = {b}, p0 {p0}: the state after");
                        assert_ne!(bits(&one[0].1), bits(&state), "the rows wrote the state");
                    }
                }
            }
        }
    });
}

struct XRng(u64);

impl XRng {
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

/// tests_c1's synthetic experts (E4M3 scales of 2^-2..2^2; MXFP8 values under 2 with scales 2^-7..2^-1).
fn expert_set(mx: bool, ne: usize, d: usize, inter: usize, seed: u64) -> super::grouped::ExpertSet {
    let mut r = XRng(seed | 1);
    let e4m3_scale = |b: u8| ((5 + b % 5) << 3) | (b >> 5);
    let (w13, w2) = if mx {
        ((r.bytes(ne * 2 * inter * d, |b| b & 0xBF), r.bytes(ne * 2 * inter * d / 32, |b| 120 + b % 7)), (r.bytes(ne * d * inter, |b| b & 0xBF), r.bytes(ne * d * inter / 32, |b| 120 + b % 7)))
    } else {
        ((r.bytes(ne * 2 * inter * d / 2, |b| b), r.bytes(ne * 2 * inter * d / 16, e4m3_scale)), (r.bytes(ne * d * inter / 2, |b| b), r.bytes(ne * d * inter / 16, e4m3_scale)))
    };
    let gs13 = (0..ne).map(|e| 0.002 + 0.0005 * (e % 7) as f32).collect();
    let gs2 = (0..ne).map(|e| 0.003 + 0.0004 * (e % 5) as f32).collect();
    let taps = (0..4 * d).map(|i| crate::formats::f32_to_bf16(((i % 9) as f32 - 4.0) * 0.05)).collect();
    super::grouped::ExpertSet { mx, ne, d, inter, w13, w2, gs13, gs2, taps }
}

/// The grouped w13 and w2 with experts_w2_combine_serial (one thread a channel walking the rows in order) on one
/// session's state, rows j at parity (p0 + j) % 2: every row's gu, act, down, moe, y, sum and the state after equal N
/// one-row dispatches' in row order. NVFP4 and MXFP8 at the real widths, rows sharing experts or not, every run cap.
#[test]
fn gpu_s1a_serial_w2_combine_on_one_state_is_n_one_row_steps() {
    crate::reference::forward::tests::with_tiny(|st, cfg| {
        let rw = Weights::new(st, cfg).unwrap();
        let eng = Engine::new(st, &rw).unwrap();
        for (mx, d, inter, ne) in [(false, 2304usize, 1152usize, 24usize), (true, 2304, 1152, 24), (false, 256, 64, 72)] {
            let set = expert_set(mx, ne, d, inter, 5 + d as u64 + mx as u64);
            for b in 1..=8 {
                for p0 in [0usize, 1] {
                    for shared in [false, true] {
                        let mut r = XRng(17 + b as u64);
                        let state: Vec<f32> = (0..6 * d).map(|_| r.small()).collect();
                        let rws: Vec<super::grouped::ExpertRow> = (0..b)
                            .map(|j| super::grouped::ExpertRow {
                                x: (0..d).map(|_| r.small()).collect(),
                                ids: (0..8).map(|s| if shared { (5 * s + 1) % ne } else { (3 * j + s) % ne } as u32).collect(),
                                wts: (0..8).map(|_| 0.5 + r.small().abs()).collect(),
                                state: state.clone(),
                                par: (p0 + j) % 2,
                                resid: (0..d).map(|_| r.small()).collect(),
                            })
                            .collect();
                        let one = eng.experts_one_session_on_gpu(&set, &rws, false, 4, 4).unwrap();
                        for cap in [2usize, 4, 8] {
                            let many = eng.experts_one_session_on_gpu(&set, &rws, true, cap, 4).unwrap();
                            for j in 0..b {
                                let n = one[j].0.iter().zip(&many[j].0).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                                assert_eq!(n, 0, "mx {mx}, d {d}, N = {b}, p0 {p0}, shared {shared}, cap {cap}, row {j}: {n} values differ");
                            }
                            assert_eq!(bits(&many[0].1), bits(&one[0].1), "mx {mx}, d {d}, N = {b}, p0 {p0}, cap {cap}: the state after");
                        }
                    }
                }
            }
        }
    });
}
