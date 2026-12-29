//! Probe of the decode attention core for N rows of ONE stream, positions p0 .. p0 + N − 1 over
//! one KV cache, on REAL state. The caller prefills the prompt up to p0 through the engine's ordinary path, calls
//! `z2_begin`, then steps positions p0 .. p0 + rows − 1 through the engine's own decode step (`Engine::step`),
//! calling `z2_take` after each: each row's q, bias table, sink and gate are what the engine built for that
//! position, and its out and gated are the engine's own bits. The full visits' KV is the session's (append-only,
//! it holds every row's keys); the sliding visits get a ring of the probe's own of capacity window + rows − 1 (the
//! verify's ring, S1-addendum.md), filled from the session's ring and from the slots the steps overwrote (saved in
//! `z2_begin`), so every row's window is present at once. Each row's AttnDP is the engine's for its position
//! (`encode_visit`, replicated as Z1's), with its own arena block (a copy of the arena after its step) for q, bias,
//! sinks, gate, out, gated and the partials.
//! Forms (shaders/z2_probe.metal): R0 one row (the engine's attention_gqa + attention_merge); R1 N of them back to
//! back; R2 / R3a / R3b one dispatch for the N rows in three grid orders, and the rows' merges in one dispatch;
//! R5 a pure read of one row's bytes (Z1's P6 and P5 w3); diagnostics without the merge, with every row given the
//! last row's inputs, and a pure read at the rows' grid. Timings as Z1's probe: GPUEndTime − GPUStartTime of command
//! buffers; one visit's core a buffer, the visits of a kind cycled; the core = 48 buffers, summed.

use objc2_metal::MTLMathMode;
use serde_json::{Value, json};

use super::engine::{Engine, Group, KvFormat, Rec, SOURCE, Session};
use super::z1::{Dp, dp_bytes};
use crate::metal::{self, Buffer, Pipeline};

const Z1PROBE: &str = include_str!("../shaders/z1_probe.metal");
const PROBE: &str = include_str!("../shaders/z2_probe.metal");
/// engine.rs ATTN_SPLITS (private there).
const SPLITS: usize = 64;
/// z2_probe.metal's Z2Rows holds this many rows' AttnDP.
pub const MAX_ROWS: usize = 8;
const NAMES: [&str; 34] = [
    "attention_gqa", "attention_merge", "z2p_one", "z2p_rows", "z2p_merge_rows", "z2p_read_rows", "z1p_p5_w2_nomod", "z1p_p5_w3", "z2p_r4_1", "z2p_r4_2", "z2p_r4_4",
    "z2p_r4_8", "z2p_r4q_1", "z2p_r4q_2", "z2p_rows_drop0", "z2p_rows_drop1", "z2p_rows_drop2", "z2p_rows_drop4", "z2p_rows_drop8", "z2p_rows_drop15", "z2p_rows_drop16",
    "z2p_rows_drop31", "z2p_r4m_2", "z2p_r4m_4", "z2p_r4m_8", "z2p_r4mq_1", "z2p_r4mq_2", "z2p_rows_m", "z2p_one_m", "z2p_r4s_4", "z2p_r4s_8",
    "z2p_r4sq_2", "z2p_one_d128", "z2p_rows_d128",
];

/// The rows' state as the engine's own decode steps left it.
pub struct Z2Capture {
    pub p0: usize,
    pub rows: usize,
    pub taken: usize,
    /// `rows` copies of the arena: row j's block is the arena after the engine's step at p0 + j.
    ab: Buffer,
    /// [row][visit]: the engine's out then gated, as bits.
    snap: Vec<Vec<Vec<u32>>>,
    /// Per sliding visit, before the steps: K and V (halves) of positions p0 − window .. p0 − window + rows − 1.
    saved: Vec<Option<Vec<(Vec<u16>, Vec<u16>)>>>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Form {
    /// One row alone: `kernel` at attention_gqa's grid (+ attention_merge if `merge`); `cached`: the row's AttnDP
    /// with cap 1, so every key reads ring slot 0 (one 2-KB row a head, from cache): the arithmetic without the read
    /// (a diagnostic: its bits are not the row's).
    One { kernel: &'static str, merge: bool, cached: bool },
    /// R1: the rows one after another, each One (attention_gqa + attention_merge).
    Seq { merge: bool },
    /// R2 / R3: z2p_rows in grid order `order` (+ z2p_merge_rows); `same`: every row given the last row's AttnDP
    /// but its own out, gated and partials (a diagnostic: its bits are not the rows').
    Rows { order: u32, merge: bool, same: bool, cached: bool },
    /// Round 6: z2p_rows_m (z2p_rows compiled for at most 768 threads a group) in grid order `order`, + z2p_merge_rows;
    /// round 10: `kernel` z2p_rows_d128 (the head size fixed at 128), `cached` as Rows.
    RowsM { order: u32, kernel: &'static str, cached: bool },
    /// Round 4: z2p_rows_drop<drop> in R3b's order (+ z2p_merge_rows), `cached` as Rows (a diagnostic).
    Drop { drop: u32, cached: bool },
    /// R4: z2p_r4_<N> on every visit whose rows share lo, nsplit and keys_per (the full visits here), R3b (order 2)
    /// on the others; the rows' merges in one dispatch (if `merge`). `group`: rows a threadgroup (0: all N; else
    /// z2p_r4_<group>, the N / group groups of a (g, sp) adjacent along y, "R4p").
    R4 { merge: bool, group: usize, qreg: bool, m768: bool, sel: bool },
    /// A pure read of the last row's bytes at attention_gqa's grid (Z1's kernels).
    ReadOne { kernel: &'static str },
    /// z2p_read_rows: the rows' pure reads in one dispatch, grid order `order`.
    ReadRows { order: u32, cached: bool },
}

impl Form {
    fn has_output(&self) -> bool {
        matches!(self, Form::One { merge: true, cached: false, .. } | Form::Seq { merge: true } | Form::Rows { merge: true, same: false, cached: false, .. } | Form::R4 { merge: true, .. } | Form::RowsM { cached: false, .. })
    }
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// A compile check without the model: the probe's library and each kernel's limit of threads a group.
pub fn z2_msl() -> Result<Vec<(String, usize)>, String> {
    let gpu = metal::Gpu::new()?;
    let lib = gpu.library_with(&format!("#define INKPOT_KV_HALF 1\n{SOURCE}{Z1PROBE}{PROBE}"), MTLMathMode::Safe)?;
    NAMES.iter().map(|n| Ok((n.to_string(), metal::pipeline_limits(&gpu.pipeline(&lib, n)?).0))).collect()
}

impl Engine<'_> {
    /// Before the steps (s.pos = p0): room for `rows` arena copies, and the sliding rings' slots the steps will
    /// overwrite (positions p0 − window .. p0 − window + rows − 1).
    pub fn z2_begin(&self, s: &Session, rows: usize) -> Result<Z2Capture, String> {
        if self.kv != KvFormat::Half {
            return Err("the Z2 probe is for --kv half".into());
        }
        if rows == 0 || rows > MAX_ROWS {
            return Err(format!("rows {rows}: 1 to {MAX_ROWS}"));
        }
        let p0 = s.pos;
        let w = self.cfg.window;
        if p0 < w + rows {
            return Err(format!("p0 {p0} is under window + rows ({})", w + rows));
        }
        let n = s.kv_at.iter().map(|k| k.k.max(k.v) as usize + k.cap * k.kvd).max().unwrap();
        let kvh = metal::buffer_slice::<u16>(&s.kv, n);
        let saved: Vec<Option<Vec<(Vec<u16>, Vec<u16>)>>> = s
            .kv_at
            .iter()
            .map(|k| {
                k.window.map(|_| {
                    (0..rows)
                        .map(|i| {
                            let slot = (p0 - w + i) % k.cap;
                            let (ko, vo) = (k.k as usize + slot * k.kvd, k.v as usize + slot * k.kvd);
                            (kvh[ko..ko + k.kvd].to_vec(), kvh[vo..vo + k.kvd].to_vec())
                        })
                        .collect()
                })
            })
            .collect();
        let ab = self.gpu.buffer(4 * rows * self.plan.arena_floats)?;
        Ok(Z2Capture { p0, rows, taken: 0, ab, snap: Vec::new(), saved })
    }

    /// After the engine's step at p0 + cap.taken: its arena into row cap.taken's block, its out and gated as bits.
    pub fn z2_take(&self, s: &Session, cap: &mut Z2Capture) -> Result<(), String> {
        let j = cap.taken;
        if j >= cap.rows || s.pos != cap.p0 + j + 1 {
            return Err(format!("z2_take: row {j} of {}, session at {}", cap.rows, s.pos));
        }
        let af = self.plan.arena_floats;
        metal::buffer_slice_mut::<f32>(&cap.ab, (j + 1) * af)[j * af..].copy_from_slice(metal::buffer_slice::<f32>(&self.arena, af));
        let c = &self.cfg;
        cap.snap.push(
            self.plan
                .visits
                .iter()
                .map(|vs| {
                    let (hq, _, hd) = c.attn_dims(vs.layer);
                    let mut b: Vec<u32> = self.read(vs.attn, hq * hd).iter().map(|x| x.to_bits()).collect();
                    b.extend(self.read(vs.gated, hq * hd).iter().map(|x| x.to_bits()));
                    b
                })
                .collect(),
        );
        cap.taken += 1;
        Ok(())
    }

    /// The probe (see the module) for N in `ns` (each ≤ cap.rows; N rows = the last N captured).
    pub fn z2_probe(&self, s: &Session, cap: &Z2Capture, ns: &[usize], reps: usize, rounds: usize, round: usize) -> Result<Value, String> {
        if cap.taken != cap.rows {
            return Err(format!("z2_probe: {} of {} rows taken", cap.taken, cap.rows));
        }
        let c = &self.cfg;
        let mode = if self.math_fast { MTLMathMode::Fast } else { MTLMathMode::Safe };
        let lib = self.gpu.library_with(&format!("#define INKPOT_KV_HALF 1\n{SOURCE}{Z1PROBE}{PROBE}"), mode)?;
        let mut pls: Vec<(&str, Pipeline)> = Vec::new();
        let mut limits = serde_json::Map::new();
        for n in NAMES {
            let p = self.gpu.pipeline(&lib, n)?;
            limits.insert(n.to_string(), json!(metal::pipeline_limits(&p).0));
            pls.push((n, p));
        }
        let pl = |n: &str| pls.iter().find(|x| x.0 == n).map(|x| &x.1).unwrap();
        let (p0, rows) = (cap.p0, cap.rows);
        let rows_n = rows;
        let af = self.plan.arena_floats;
        let w = c.window;
        let rcap = w + rows - 1;
        // The probe's sliding ring: visit vi's K at ring_at[vi], V after it, rcap slots, slot = position % rcap.
        let mut ring_at = vec![None; s.kv_at.len()];
        let mut nring = 0usize;
        for (vi, k) in s.kv_at.iter().enumerate() {
            if k.window.is_some() {
                if k.window != Some(w) || k.cap != w {
                    return Err(format!("visit {vi}: window {:?} cap {} (the probe expects {w})", k.window, k.cap));
                }
                ring_at[vi] = Some((nring, nring + rcap * k.kvd));
                nring += 2 * rcap * k.kvd;
            }
        }
        let ring = self.gpu.buffer(2 * nring.max(1))?;
        {
            let n = s.kv_at.iter().map(|k| k.k.max(k.v) as usize + k.cap * k.kvd).max().unwrap();
            let kvh = metal::buffer_slice::<u16>(&s.kv, n);
            let rh = metal::buffer_slice_mut::<u16>(&ring, nring);
            for (vi, k) in s.kv_at.iter().enumerate() {
                let Some((rk, rv)) = ring_at[vi] else { continue };
                let saved = cap.saved[vi].as_ref().unwrap();
                for pos in p0 + 1 - w..p0 + rows {
                    let dst = (pos % rcap) * k.kvd;
                    if pos >= p0 + rows - w {
                        let slot = (pos % k.cap) * k.kvd;
                        rh[rk + dst..rk + dst + k.kvd].copy_from_slice(&kvh[k.k as usize + slot..k.k as usize + slot + k.kvd]);
                        rh[rv + dst..rv + dst + k.kvd].copy_from_slice(&kvh[k.v as usize + slot..k.v as usize + slot + k.kvd]);
                    } else {
                        let (sk, sv) = &saved[pos - (p0 - w)];
                        rh[rk + dst..rk + dst + k.kvd].copy_from_slice(sk);
                        rh[rv + dst..rv + dst + k.kvd].copy_from_slice(sv);
                    }
                }
            }
        }
        // Row j's (position p0 + j) AttnDP at visit vi: the engine's (encode_visit), its arena block, the probe's ring.
        struct Vis {
            hq: usize,
            hkv: usize,
            hd: usize,
            sliding: bool,
            dp: Vec<Dp>,
            nkeys: Vec<usize>,
        }
        let vis: Vec<Vis> = self
            .plan
            .visits
            .iter()
            .enumerate()
            .map(|(vi, vs)| {
                let (hq, hkv, hd) = c.attn_dims(vs.layer);
                let kva = &s.kv_at[vi];
                let mut dp = Vec::new();
                let mut nk = Vec::new();
                for j in 0..rows {
                    let pos = p0 + j;
                    let lo = kva.window.map_or(0, |w| (pos + 1).saturating_sub(w));
                    let nkeys = pos + 1 - lo;
                    let nsplit = nkeys.div_ceil(self.attn_keys.max(1)).min(SPLITS);
                    let keys_per = nkeys.div_ceil(nsplit);
                    let o = (j * af) as u32;
                    let (cap_, kb, vb) = match ring_at[vi] {
                        Some((rk, rv)) => (rcap, rk as u32, rv as u32),
                        None => (kva.cap, kva.k, kva.v),
                    };
                    dp.push(Dp {
                        heads: hq as u32,
                        group: (hq / hkv) as u32,
                        d: hd as u32,
                        kvd: (hkv * hd) as u32,
                        r_len: c.rel_len(vs.layer) as u32,
                        pos: pos as u32,
                        lo: lo as u32,
                        cap: cap_ as u32,
                        q: vs.qc + o,
                        bias: vs.bias + o,
                        sinks: vs.sinks + o,
                        gate: vs.gate + o,
                        out: vs.attn + o,
                        gated: vs.gated + o,
                        kbase: kb,
                        vbase: vb,
                        nsplit: nsplit as u32,
                        keys_per: keys_per as u32,
                        part: self.plan.attn_part + o,
                        scale: (hd as f32).powf(-0.5),
                    });
                    nk.push(nkeys);
                }
                Vis { hq, hkv, hd, sliding: vs.sliding, dp, nkeys: nk }
            })
            .collect();
        for v in &vis {
            if v.hq / v.hkv > 3 || v.hq % v.hkv != 0 || v.hd != 128 {
                return Err(format!("the probe assumes attention_gqa's case and head size 128 (hq {} hkv {} hd {})", v.hq, v.hkv, v.hd));
            }
        }
        let full: Vec<usize> = (0..vis.len()).filter(|&i| !vis[i].sliding).collect();
        let slide: Vec<usize> = (0..vis.len()).filter(|&i| vis[i].sliding).collect();
        let ab = &cap.ab;
        let kvb = |vi: usize| if vis[vi].sliding { &ring } else { &s.kv };
        let rd = |off: u32, n: usize| -> Vec<u32> { metal::buffer_slice::<f32>(ab, off as usize + n)[off as usize..].iter().map(|x| x.to_bits()).collect() };
        // z2_probe.metal's Z2Rows: n, ns, order, hkv, then MAX_ROWS AttnDP (unused ones zero).
        let rows_bytes = |dps: &[Dp], ns: usize, order: u32, hkv: usize| -> Vec<u8> {
            let mut b: Vec<u8> = [dps.len() as u32, ns as u32, order, hkv as u32].iter().flat_map(|x| x.to_ne_bytes()).collect();
            for d in dps {
                b.extend(dp_bytes(d));
            }
            b.resize(16 + MAX_ROWS * std::mem::size_of::<Dp>(), 0);
            b
        };
        // The rows kernels' grid for an order (z2_probe.metal's ORDER).
        let grid = |order: u32, hkv: usize, nsm: usize, n: usize| -> (usize, usize) {
            match order {
                0 => (hkv, nsm * n),
                1 => (n * hkv, nsm),
                2 => (hkv, n * nsm),
                3 => (nsm, n * hkv),
                4 => (n * hkv * nsm, 1),
                6 => (n, hkv * nsm),
                7 => (hkv * nsm, n),
                _ => (hkv, n * nsm),
            }
        };
        // R4 is exact on a visit where the rows share lo, nsplit and keys_per (one key-to-lane map), and runs at
        // attention_gqa's threadgroup size only if its pipeline allows it.
        let r4_ok = |vi: usize, rs: &[usize], nr: usize, kname: &str| -> bool {
            let d0 = vis[vi].dp[rs[0]];
            let tpg = 256 * vis[vi].hq / vis[vi].hkv;
            rs.len() % nr == 0
                && rs.iter().all(|&j| vis[vi].dp[j].lo == d0.lo && vis[vi].dp[j].nsplit == d0.nsplit && vis[vi].dp[j].keys_per == d0.keys_per)
                && metal::pipeline_limits(pl(kname)).0 >= tpg
        };
        // Encode form `f` for visit vi on rows `rs` (indices into the captured rows, ascending).
        let enc = |rec: &mut Rec, f: Form, vi: usize, rs: &[usize]| -> Result<(), String> {
            let v = &vis[vi];
            let tpg = 256 * v.hq / v.hkv;
            let kv = kvb(vi);
            let last = *rs.last().unwrap();
            match f {
                Form::One { kernel, merge, cached } => {
                    for &j in rs {
                        let d = if cached { Dp { cap: 1, ..v.dp[j] } } else { v.dp[j] };
                        let b = dp_bytes(&d);
                        rec.go_raw(Group::AttnCore, pl(kernel), &b, &[(1, ab, 0), (10, kv, 0)], (v.hkv, d.nsplit as usize), tpg, 0)?;
                        if merge && d.nsplit > 1 {
                            rec.go_raw(Group::AttnCore, pl("attention_merge"), &b, &[(1, ab, 0)], (v.hq, 1), 32, 0)?;
                        }
                    }
                }
                Form::Seq { merge } => {
                    for &j in rs {
                        let d = v.dp[j];
                        let b = dp_bytes(&d);
                        rec.go_raw(Group::AttnCore, pl("attention_gqa"), &b, &[(1, ab, 0), (10, kv, 0)], (v.hkv, d.nsplit as usize), tpg, 0)?;
                        if merge && d.nsplit > 1 {
                            rec.go_raw(Group::AttnCore, pl("attention_merge"), &b, &[(1, ab, 0)], (v.hq, 1), 32, 0)?;
                        }
                    }
                }
                Form::Rows { order, merge, same, cached } => {
                    let dps: Vec<Dp> = rs
                        .iter()
                        .map(|&j| if same { Dp { out: v.dp[j].out, gated: v.dp[j].gated, part: v.dp[j].part, ..v.dp[last] } } else { v.dp[j] })
                        .map(|d| if cached { Dp { cap: 1, ..d } } else { d })
                        .collect();
                    let n = dps.len();
                    let nsm = dps.iter().map(|d| d.nsplit as usize).max().unwrap();
                    // Order 8 + B needs B to divide NS; elsewhere (the sliding visits' 4 splits) it runs R3b.
                    let order = if order >= 8 && nsm % (order as usize - 8) != 0 { 2 } else { order };
                    let b = rows_bytes(&dps, nsm, order, v.hkv);
                    rec.go_raw(Group::AttnCore, pl("z2p_rows"), &b, &[(1, ab, 0), (10, kv, 0)], grid(order, v.hkv, nsm, n), tpg, 0)?;
                    if merge && nsm > 1 {
                        rec.go_raw(Group::AttnCore, pl("z2p_merge_rows"), &b, &[(1, ab, 0)], (v.hq, n), 32, 0)?;
                    }
                }
                Form::RowsM { order, kernel, cached } => {
                    let dps: Vec<Dp> = rs.iter().map(|&j| if cached { Dp { cap: 1, ..v.dp[j] } } else { v.dp[j] }).collect();
                    let n = dps.len();
                    let nsm = dps.iter().map(|d| d.nsplit as usize).max().unwrap();
                    let b = rows_bytes(&dps, nsm, order, v.hkv);
                    rec.go_raw(Group::AttnCore, pl(kernel), &b, &[(1, ab, 0), (10, kv, 0)], grid(order, v.hkv, nsm, n), tpg, 0)?;
                    if nsm > 1 {
                        rec.go_raw(Group::AttnCore, pl("z2p_merge_rows"), &b, &[(1, ab, 0)], (v.hq, n), 32, 0)?;
                    }
                }
                Form::Drop { drop, cached } => {
                    let dps: Vec<Dp> = rs.iter().map(|&j| if cached { Dp { cap: 1, ..v.dp[j] } } else { v.dp[j] }).collect();
                    let n = dps.len();
                    let nsm = dps.iter().map(|d| d.nsplit as usize).max().unwrap();
                    let b = rows_bytes(&dps, nsm, 2, v.hkv);
                    rec.go_raw(Group::AttnCore, pl(&format!("z2p_rows_drop{drop}")), &b, &[(1, ab, 0), (10, kv, 0)], grid(2, v.hkv, nsm, n), tpg, 0)?;
                    if nsm > 1 {
                        rec.go_raw(Group::AttnCore, pl("z2p_merge_rows"), &b, &[(1, ab, 0)], (v.hq, n), 32, 0)?;
                    }
                }
                Form::R4 { merge, group, qreg, m768, sel } => {
                    let dps: Vec<Dp> = rs.iter().map(|&j| v.dp[j]).collect();
                    let n = dps.len();
                    let nr = if group == 0 { n } else { group };
                    let nsm = dps.iter().map(|d| d.nsplit as usize).max().unwrap();
                    let b = rows_bytes(&dps, nsm, 2, v.hkv);
                    let kname = format!("z2p_r4{}{}{}_{nr}", if m768 { "m" } else { "" }, if sel { "s" } else { "" }, if qreg { "q" } else { "" });
                    if r4_ok(vi, rs, nr, &kname) {
                        rec.go_raw(Group::AttnCore, pl(&kname), &b, &[(1, ab, 0), (10, kv, 0)], (v.hkv, nsm * (n / nr)), tpg, 0)?;
                    } else {
                        rec.go_raw(Group::AttnCore, pl("z2p_rows"), &b, &[(1, ab, 0), (10, kv, 0)], grid(2, v.hkv, nsm, n), tpg, 0)?;
                    }
                    if merge && nsm > 1 {
                        rec.go_raw(Group::AttnCore, pl("z2p_merge_rows"), &b, &[(1, ab, 0)], (v.hq, n), 32, 0)?;
                    }
                }
                Form::ReadOne { kernel } => {
                    let d = v.dp[last];
                    rec.go_raw(Group::AttnCore, pl(kernel), &dp_bytes(&d), &[(1, ab, 0), (10, kv, 0)], (v.hkv, d.nsplit as usize), tpg, 0)?;
                }
                Form::ReadRows { order, cached } => {
                    let dps: Vec<Dp> = rs.iter().map(|&j| if cached { Dp { cap: 1, ..v.dp[j] } } else { v.dp[j] }).collect();
                    let n = dps.len();
                    let nsm = dps.iter().map(|d| d.nsplit as usize).max().unwrap();
                    rec.go_raw(Group::AttnCore, pl("z2p_read_rows"), &rows_bytes(&dps, nsm, order, v.hkv), &[(1, ab, 0), (10, kv, 0)], grid(order, v.hkv, nsm, n), tpg, 0)?;
                }
            }
            Ok(())
        };
        let run1 = |f: Form, vi: usize, rs: &[usize]| -> Result<f64, String> {
            let mut rec = Rec::new(&self.gpu.queue, false);
            enc(&mut rec, f, vi, rs)?;
            Ok(rec.finish()?.0.iter().map(|x| x.1).sum::<f64>())
        };
        // Bits: run f once a visit on rows rs, every row's out and gated first set to a NaN pattern; got[row][visit].
        let outputs = |f: Form, rs: &[usize]| -> Result<Vec<Vec<Vec<u32>>>, String> {
            let mut got = vec![Vec::new(); rows];
            for vi in 0..vis.len() {
                let v = &vis[vi];
                let n = v.hq * v.hd;
                for &j in rs {
                    for off in [v.dp[j].out, v.dp[j].gated] {
                        let o = off as usize;
                        metal::buffer_slice_mut::<f32>(ab, o + n)[o..].fill(f32::from_bits(0x7fc0_dead));
                    }
                }
                run1(f, vi, rs)?;
                for &j in rs {
                    let mut g = rd(v.dp[j].out, n);
                    g.extend(rd(v.dp[j].gated, n));
                    got[j].push(g);
                }
            }
            Ok(got)
        };
        let compare = |got: &[Vec<Vec<u32>>], want: &[Vec<Vec<u32>>], rs: &[usize]| -> Value {
            let (mut differ, mut total, mut max_abs, mut vis_differ, mut rows_differ) = (0usize, 0usize, 0f64, 0usize, 0usize);
            for &j in rs {
                let mut rd_ = 0;
                for vi in 0..vis.len() {
                    let d = got[j][vi].iter().zip(&want[j][vi]).filter(|(a, b)| a != b).count();
                    for (a, b) in got[j][vi].iter().zip(&want[j][vi]) {
                        max_abs = max_abs.max((f32::from_bits(*a) as f64 - f32::from_bits(*b) as f64).abs());
                    }
                    differ += d;
                    total += got[j][vi].len();
                    vis_differ += (d > 0) as usize;
                    rd_ += d;
                }
                rows_differ += (rd_ > 0) as usize;
            }
            json!({"values": total, "differ": differ, "visits_differ": vis_differ, "rows_differ": rows_differ, "rows": rs.len(), "max_abs": max_abs})
        };
        // R0 alone on every captured row: the reference of every form, and itself against the engine's own step.
        let all: Vec<usize> = (0..rows).collect();
        let mut r0 = vec![Vec::new(); rows];
        for j in 0..rows {
            let g = outputs(Form::One { kernel: "attention_gqa", merge: true, cached: false }, &[j])?;
            r0[j] = g[j].clone();
        }
        let r0_vs_engine = compare(&r0, &cap.snap, &all);
        eprintln!("z2 probe: R0 against the engine's own steps: {r0_vs_engine}");
        let one_copy = outputs(Form::One { kernel: "z2p_one", merge: true, cached: false }, &all)?;
        let one_copy_bits = compare(&one_copy, &r0, &all);
        eprintln!("z2 probe: z2p_one against R0: {one_copy_bits}");

        type V = (String, Form, usize, &'static str);
        // (id, form, N, kind) with kind "unit", "form", "floor" or "diag".
        let r0f = Form::One { kernel: "attention_gqa", merge: true, cached: false };
        let rows = |order: u32| Form::Rows { order, merge: true, same: false, cached: false };
        let mut set: Vec<V> = vec![("R0: today's one-row core (attention_gqa + attention_merge), the last row".into(), r0f, 1, "unit")];
        if round == 10 {
            set.extend([
                ("R0 cached: one row's arithmetic, every key from ring slot 0 (cap 1)".into(), Form::One { kernel: "attention_gqa", merge: true, cached: true }, 1, "diag"),
                ("R0d: R0 with the head size fixed at 128 (Z1's P7)".into(), Form::One { kernel: "z2p_one_d128", merge: true, cached: false }, 1, "diag"),
                ("R0d cached: its arithmetic alone (cap 1)".into(), Form::One { kernel: "z2p_one_d128", merge: true, cached: true }, 1, "diag"),
            ]);
        } else if round == 9 {
            set.extend([]);
        } else if round == 8 {
            set.extend([
                ("R5: pure read of one row's bytes, 16-B loads (Z1's P6)".into(), Form::ReadOne { kernel: "z1p_p5_w2_nomod" }, 1, "floor"),
                ("R0 cached: one row's arithmetic, every key from ring slot 0 (cap 1)".into(), Form::One { kernel: "attention_gqa", merge: true, cached: true }, 1, "diag"),
            ]);
        } else if round == 7 {
            set.extend([]);
        } else if round == 6 {
            set.extend([
                ("R0 as z2p_one_m (the one-row body compiled for at most 768 threads a group)".into(), Form::One { kernel: "z2p_one_m", merge: true, cached: false }, 1, "diag"),
                ("R0 as z2p_r4q_1 (R4's code, q in registers, one row, every visit)".into(), Form::R4 { merge: true, group: 1, qreg: true, m768: false, sel: false }, 1, "diag"),
                ("R0 as z2p_r4mq_1 (the same, compiled for at most 768)".into(), Form::R4 { merge: true, group: 1, qreg: true, m768: true, sel: false }, 1, "diag"),
            ]);
        } else if round == 5 {
            set.extend([
                ("R0 cached: one row's arithmetic, every key from ring slot 0 (cap 1)".into(), Form::One { kernel: "attention_gqa", merge: true, cached: true }, 1, "diag"),
                ("R5: pure read of one row's bytes, 16-B loads (Z1's P6)".into(), Form::ReadOne { kernel: "z1p_p5_w2_nomod" }, 1, "floor"),
            ]);
        } else if round == 4 {
            set.extend([
                ("R0 cached: one row's arithmetic, every key from ring slot 0 (cap 1)".into(), Form::One { kernel: "attention_gqa", merge: true, cached: true }, 1, "diag"),
                ("R5: pure read of one row's bytes, 16-B loads (Z1's P6)".into(), Form::ReadOne { kernel: "z1p_p5_w2_nomod" }, 1, "floor"),
            ]);
        } else if round == 3 {
            set.extend([
                ("R0 cached: one row's arithmetic, every key from ring slot 0 (cap 1)".into(), Form::One { kernel: "attention_gqa", merge: true, cached: true }, 1, "diag"),
                ("R0 as z2p_r4_1 (R4's code for one row, every visit)".into(), Form::R4 { merge: true, group: 1, qreg: false, m768: false, sel: false }, 1, "diag"),
                ("R0 as z2p_r4q_1 (R4's code, q in registers, one row, every visit)".into(), Form::R4 { merge: true, group: 1, qreg: true, m768: false, sel: false }, 1, "diag"),
            ]);
        } else if round == 1 {
            set.extend([
                ("R0 kernel alone (no merge)".into(), Form::One { kernel: "attention_gqa", merge: false, cached: false }, 1, "diag"),
                ("R0 copy (z2p_one: the body as z2p_rows runs it)".into(), Form::One { kernel: "z2p_one", merge: true, cached: false }, 1, "diag"),
                ("R5: pure read of one row's bytes, 16-B loads (Z1's P6)".into(), Form::ReadOne { kernel: "z1p_p5_w2_nomod" }, 1, "floor"),
                ("R5: pure read of one row's bytes, 8-B loads together (Z1's P5 w3)".into(), Form::ReadOne { kernel: "z1p_p5_w3" }, 1, "floor"),
            ]);
        } else {
            set.extend([
                ("R5: pure read of one row's bytes, 16-B loads (Z1's P6)".into(), Form::ReadOne { kernel: "z1p_p5_w2_nomod" }, 1, "floor"),
                ("R0 cached: one row's arithmetic, every key from ring slot 0 (cap 1)".into(), Form::One { kernel: "attention_gqa", merge: true, cached: true }, 1, "diag"),
            ]);
        }
        for &n in ns {
            if n == 0 || n > rows_n {
                return Err(format!("N {n}: 1 to {rows_n}"));
            }
            if round == 1 {
                set.push((format!("R1 N={n}: {n} one-row cores back to back"), Form::Seq { merge: true }, n, "form"));
                set.push((format!("R2 N={n}: one dispatch, rows slowest (g, sp + NS*n)"), rows(0), n, "form"));
                set.push((format!("R3a N={n}: one dispatch, a (g, sp)'s rows adjacent (n + N*g, sp)"), rows(1), n, "form"));
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("R1 N={n} kernels alone (no merges)"), Form::Seq { merge: false }, n, "diag"));
                set.push((format!("R2 N={n} kernel alone (no merge)"), Form::Rows { order: 0, merge: false, same: false, cached: false }, n, "diag"));
                set.push((format!("R3a N={n} kernel alone (no merge)"), Form::Rows { order: 1, merge: false, same: false, cached: false }, n, "diag"));
                set.push((format!("R3a N={n}, every row the last row's inputs (q, bias, sink, keys)"), Form::Rows { order: 1, merge: true, same: true, cached: false }, n, "diag"));
                set.push((format!("read N={n}: pure reads of the rows, rows slowest (R2's grid)"), Form::ReadRows { order: 0, cached: false }, n, "diag"));
                set.push((format!("read N={n}: pure reads of the rows, a (g, sp)'s rows adjacent (R3a's grid)"), Form::ReadRows { order: 1, cached: false }, n, "diag"));
            } else if round == 10 {
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent along y (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("R3bd N={n}: R3b with the head size fixed at 128 (Z1's P7)"), Form::RowsM { order: 2, kernel: "z2p_rows_d128", cached: false }, n, "form"));
                set.push((format!("R3b N={n}, cached (cap 1)"), Form::Rows { order: 2, merge: true, same: false, cached: true }, n, "diag"));
                set.push((format!("R3bd N={n}, cached (cap 1)"), Form::RowsM { order: 2, kernel: "z2p_rows_d128", cached: true }, n, "diag"));
            } else if round == 9 {
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent along y (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("R3a N={n}: rows adjacent along x (n + N*g, sp)"), rows(1), n, "form"));
                set.push((format!("R3e N={n}: grid (N, hkv*NS), the rows along x alone"), rows(6), n, "form"));
                set.push((format!("R3f N={n}: grid (hkv*NS, N), the rows along y alone"), rows(7), n, "form"));
                let nsf = vis[full[0]].dp.iter().map(|d| d.nsplit as usize).max().unwrap();
                for b in [2usize, 4, 8, 16, 32] {
                    if nsf % b == 0 {
                        set.push((format!("R3b/B{b} N={n}: a (g, sp)'s rows {b} apart along y (blocks of {b} splits a row; R3b where NS % {b} != 0)"), rows(8 + b as u32), n, "form"));
                    }
                }
                set.push((format!("R2 N={n}: rows slowest (g, sp + NS*n)"), rows(0), n, "form"));
            } else if round == 8 {
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent along y (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("R3b N={n}, cached (cap 1)"), Form::Rows { order: 2, merge: true, same: false, cached: true }, n, "diag"));
                set.push((format!("read N={n}: pure reads of the rows, R3b's grid"), Form::ReadRows { order: 2, cached: false }, n, "diag"));
            } else if round == 7 {
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent along y (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("R3c N={n}: one dispatch, a (g, sp)'s rows adjacent along y (sp, n + N*g)"), rows(3), n, "form"));
                if n % 2 == 0 {
                    set.push((format!("R4q2 N={n}: rows in pairs, K/V once a pair, q in registers"), Form::R4 { merge: true, group: 2, qreg: true, m768: false, sel: false }, n, "form"));
                    set.push((format!("R4sq2 N={n}: the same with no per-row branch (selects)"), Form::R4 { merge: true, group: 2, qreg: true, m768: false, sel: true }, n, "form"));
                }
                if n >= 4 {
                    set.push((format!("R4 N={n}: all rows one threadgroup, q in threadgroup memory"), Form::R4 { merge: true, group: 0, qreg: false, m768: false, sel: false }, n, "form"));
                    set.push((format!("R4s N={n}: the same with no per-row branch (selects)"), Form::R4 { merge: true, group: 0, qreg: false, m768: false, sel: true }, n, "form"));
                }
                if n == 8 {
                    set.push((format!("R4p4 N={n}: rows in groups of 4, q in threadgroup memory"), Form::R4 { merge: true, group: 4, qreg: false, m768: false, sel: false }, n, "form"));
                    set.push((format!("R4sp4 N={n}: the same with no per-row branch (selects)"), Form::R4 { merge: true, group: 4, qreg: false, m768: false, sel: true }, n, "form"));
                }
            } else if round == 6 {
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent along y (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("R3b-m N={n}: R3b compiled for at most 768 threads a group"), Form::RowsM { order: 2, kernel: "z2p_rows_m", cached: false }, n, "form"));
                set.push((format!("R4q1 N={n}: R4's code one row a threadgroup, q in registers"), Form::R4 { merge: true, group: 1, qreg: true, m768: false, sel: false }, n, "form"));
                set.push((format!("R4mq1 N={n}: the same, compiled for at most 768"), Form::R4 { merge: true, group: 1, qreg: true, m768: true, sel: false }, n, "form"));
                if n % 2 == 0 {
                    set.push((format!("R4q2 N={n}: rows in pairs, K/V once a pair, q in registers"), Form::R4 { merge: true, group: 2, qreg: true, m768: false, sel: false }, n, "form"));
                    set.push((format!("R4mq2 N={n}: the same, compiled for at most 768"), Form::R4 { merge: true, group: 2, qreg: true, m768: true, sel: false }, n, "form"));
                }
                set.push((format!("R4 N={n}: all rows one threadgroup, q in threadgroup memory"), Form::R4 { merge: true, group: 0, qreg: false, m768: false, sel: false }, n, "form"));
                set.push((format!("R4m N={n}: the same, compiled for at most 768"), Form::R4 { merge: true, group: 0, qreg: false, m768: true, sel: false }, n, "form"));
            } else if round == 5 {
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent along y (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("R3b N={n}, cached (cap 1)"), Form::Rows { order: 2, merge: true, same: false, cached: true }, n, "diag"));
                set.push((format!("read N={n}: pure reads of the rows, R3b's grid"), Form::ReadRows { order: 2, cached: false }, n, "diag"));
                set.push((format!("read N={n}: pure reads of the rows, R3b's grid, cached (cap 1: the loads from cache)"), Form::ReadRows { order: 2, cached: true }, n, "diag"));
                set.push((format!("R3b N={n}, the K and V loads dropped (the words made from j)"), Form::Drop { drop: 16, cached: false }, n, "diag"));
                set.push((format!("R3b N={n}, the loads, exps, shuffles, acc update and bias dropped (the loop alone)"), Form::Drop { drop: 31, cached: false }, n, "diag"));
            } else if round == 4 {
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent along y (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("read N={n}: pure reads of the rows, R3b's grid"), Form::ReadRows { order: 2, cached: false }, n, "diag"));
                for cached in [false, true] {
                    let c = if cached { ", cached (cap 1)" } else { "" };
                    for (drop, what) in [(0, "nothing dropped (the diag body as compiled)"), (1, "the two exps dropped"), (2, "the score's shuffles dropped"), (4, "the acc update dropped"), (8, "the bias dropped"), (15, "all four dropped")] {
                        set.push((format!("R3b N={n}, {what}{c}"), Form::Drop { drop, cached }, n, "diag"));
                    }
                }
            } else if round == 3 {
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent along y (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("R3c N={n}: one dispatch, a (g, sp)'s rows adjacent along y (sp, n + N*g)"), rows(3), n, "form"));
                set.push((format!("R3b N={n}, every row the last row's inputs (q, bias, sink, keys)"), Form::Rows { order: 2, merge: true, same: true, cached: false }, n, "diag"));
                set.push((format!("R4p1 N={n}: z2p_r4 one row a threadgroup, rows adjacent along y (R4's code at R3b's grid)"), Form::R4 { merge: true, group: 1, qreg: false, m768: false, sel: false }, n, "form"));
                set.push((format!("R4q1 N={n}: z2p_r4q one row a threadgroup, q in registers, rows adjacent along y"), Form::R4 { merge: true, group: 1, qreg: true, m768: false, sel: false }, n, "form"));
                if n % 2 == 0 {
                    set.push((format!("R4q2 N={n}: rows in pairs, K/V once a pair in registers, q in registers (full; R3b on sliding)"), Form::R4 { merge: true, group: 2, qreg: true, m768: false, sel: false }, n, "form"));
                }
                for gsz in [2, 4] {
                    if gsz < n && n % gsz == 0 {
                        set.push((format!("R4p{gsz} N={n}: rows in groups of {gsz}, K/V once a group in registers (full; R3b on sliding)"), Form::R4 { merge: true, group: gsz, qreg: false, m768: false, sel: false }, n, "form"));
                    }
                }
            } else {
                set.push((format!("R1 N={n}: {n} one-row cores back to back"), Form::Seq { merge: true }, n, "form"));
                set.push((format!("R3b N={n}: one dispatch, a split's rows adjacent along y (g, n + N*sp)"), rows(2), n, "form"));
                set.push((format!("R3c N={n}: one dispatch, a (g, sp)'s rows adjacent along y (sp, n + N*g)"), rows(3), n, "form"));
                set.push((format!("R3d N={n}: one dispatch, 1-D, a (g, sp)'s rows adjacent (n + N*(g + hkv*sp))"), rows(4), n, "form"));
                set.push((format!("R4 N={n}: one threadgroup a (g, sp) for the rows, K/V once in registers (full visits; R3b on sliding)"), Form::R4 { merge: true, group: 0, qreg: false, m768: false, sel: false }, n, "form"));
                set.push((format!("R3b N={n} kernel alone (no merge)"), Form::Rows { order: 2, merge: false, same: false, cached: false }, n, "diag"));
                set.push((format!("R4 N={n} kernel alone (no merge)"), Form::R4 { merge: false, group: 0, qreg: false, m768: false, sel: false }, n, "diag"));
                set.push((format!("R3b N={n} cached: the rows' arithmetic, every key from ring slot 0 (cap 1)"), Form::Rows { order: 2, merge: true, same: false, cached: true }, n, "diag"));
                set.push((format!("read N={n}: pure reads of the rows, R3b's grid"), Form::ReadRows { order: 2, cached: false }, n, "diag"));
                set.push((format!("read N={n}: pure reads of the rows, R3c's grid"), Form::ReadRows { order: 3, cached: false }, n, "diag"));
                set.push((format!("read N={n}: pure reads of the rows, R3d's grid (1-D)"), Form::ReadRows { order: 4, cached: false }, n, "diag"));
            }
        }
        let rs_of = |n: usize| -> Vec<usize> { (rows_n - n..rows_n).collect() };
        let kv_bytes = |vi: usize, j: usize| (2 * vis[vi].nkeys[j] * vis[vi].hkv * vis[vi].hd * 2) as f64;
        let last = rows_n - 1;
        let fb = kv_bytes(full[0], last);
        let sb = kv_bytes(slide[0], last);
        let core_b: f64 = (0..vis.len()).map(|vi| kv_bytes(vi, last)).sum();
        let (df, ds) = (vis[full[0]].dp[last], vis[slide[0]].dp[last]);
        let mut out = json!({
            "round": round, "p0": p0, "rows": rows_n, "positions": [p0, p0 + rows_n - 1],
            "r4_visits": (0..vis.len()).filter(|&vi| r4_ok(vi, &rs_of(rows_n), rows_n, &format!("z2p_r4_{rows_n}"))).count(), "visits": vis.len(), "full": full.len(), "sliding": slide.len(),
            "reps": reps, "rounds": rounds, "arena_floats": af, "ring_cap": rcap,
            "full_visit": {"nkeys": vis[full[0]].nkeys[last], "nsplit": df.nsplit, "keys_per": df.keys_per, "cap": df.cap, "bytes": fb,
                "nsplit_rows": vis[full[0]].dp.iter().map(|d| d.nsplit).collect::<Vec<_>>(), "keys_per_rows": vis[full[0]].dp.iter().map(|d| d.keys_per).collect::<Vec<_>>()},
            "sliding_visit": {"nkeys": vis[slide[0]].nkeys[last], "nsplit": ds.nsplit, "keys_per": ds.keys_per, "cap": ds.cap, "bytes": sb,
                "lo_rows": vis[slide[0]].dp.iter().map(|d| d.lo).collect::<Vec<_>>()},
            "core_bytes_one_row": core_b,
            "r0_vs_engine": r0_vs_engine, "z2p_one_vs_r0": one_copy_bits, "variants": [],
        });
        let mut tf: Vec<Vec<f64>> = vec![Vec::new(); set.len()];
        let mut ts: Vec<Vec<f64>> = vec![Vec::new(); set.len()];
        let mut tc: Vec<Vec<f64>> = vec![Vec::new(); set.len()];
        for _ in 0..rounds {
            for (k, (_, f, n, _)) in set.iter().enumerate() {
                let rs = rs_of(*n);
                for (list, t) in [(&full, &mut tf[k]), (&slide, &mut ts[k])] {
                    for r in 0..reps + 1 {
                        let x = run1(*f, list[r % list.len()], &rs)?;
                        if r > 0 {
                            t.push(x * 1e6);
                        }
                    }
                }
                for r in 0..reps.div_ceil(2) + 1 {
                    let mut sum = 0.0;
                    for vi in 0..vis.len() {
                        sum += run1(*f, vi, &rs)?;
                    }
                    if r > 0 {
                        tc[k].push(sum * 1e3);
                    }
                }
            }
        }
        for (k, (id, f, n, kind)) in set.iter().enumerate() {
            let rs = rs_of(*n);
            let bits = if f.has_output() { compare(&outputs(*f, &rs)?, &r0, &rs) } else { Value::Null };
            let lo_hi = |v: &[f64]| json!([v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(0.0, f64::max)]);
            let (fu, su, co) = (median(&tf[k]), median(&ts[k]), median(&tc[k]));
            let e = json!({"id": id, "form": format!("{f:?}"), "n": n, "kind": kind,
                "full_us": fu, "full_us_range": lo_hi(&tf[k]), "full_gbps_one_row": fb / fu / 1e3,
                "sliding_us": su, "sliding_us_range": lo_hi(&ts[k]), "sliding_gbps_one_row": sb / su / 1e3,
                "core_ms": co, "core_ms_range": lo_hi(&tc[k]), "bits_vs_r0": bits});
            eprintln!("z2 probe: {e}");
            out["variants"].as_array_mut().unwrap().push(e);
        }
        out["max_threads"] = Value::Object(limits);
        Ok(out)
    }
}
