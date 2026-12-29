//! Probe of what binds the decode attention core at long context, on real
//! KV: the caller prefills a prompt through the engine's ordinary path (`--kv half`, the pack) and steps its last
//! positions, so the arena holds every visit's q, bias table, sink and gate at the last position and the
//! session holds every visit's K and V. Each variant of `shaders/z1_probe.metal` (compiled after the engine's
//! source in a library of the probe's own) is then dispatched with the AttnDP the engine built for that visit
//! (engine.rs `encode_visit`, replicated here), its outputs compared with the engine's own as bits.
//! Timings: GPUEndTime − GPUStartTime of command buffers, as the profile's method. "One dispatch": one command
//! buffer holding one visit's core (the kernel and, where it has one, attention_merge), the visits of the kind
//! cycled so no buffer reads the KV its predecessor just read; "the core": a token's 48 visits, one command
//! buffer each (the profile's own way), summed. Each is a median over `reps` buffers after a warm-up, in `rounds`
//! rounds interleaving every variant. Since Z1's E5, attention_merge is E5's; the rounds name attention_merge0 (the merge
//! they measured) so they read as they did.

use objc2_metal::MTLMathMode;
use serde_json::{Value, json};

use super::engine::{Engine, Group, KvFormat, Rec, SOURCE, Session};
use crate::metal::{self, Pipeline};

const PROBE: &str = include_str!("../shaders/z1_probe.metal");
/// engine.rs ATTN_SPLITS (private there).
const SPLITS: usize = 64;

/// engine.rs's AttnDP, field for field (#[repr(C)], the kernel's struct).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Dp {
    pub(crate) heads: u32,
    pub(crate) group: u32,
    pub(crate) d: u32,
    pub(crate) kvd: u32,
    pub(crate) r_len: u32,
    pub(crate) pos: u32,
    pub(crate) lo: u32,
    pub(crate) cap: u32,
    pub(crate) q: u32,
    pub(crate) bias: u32,
    pub(crate) sinks: u32,
    pub(crate) gate: u32,
    pub(crate) out: u32,
    pub(crate) gated: u32,
    pub(crate) kbase: u32,
    pub(crate) vbase: u32,
    pub(crate) nsplit: u32,
    pub(crate) keys_per: u32,
    pub(crate) part: u32,
    pub(crate) scale: f32,
}

pub(crate) fn dp_bytes(p: &Dp) -> Vec<u8> {
    // SAFETY: Dp is a plain #[repr(C)] struct of 4-byte fields.
    unsafe { std::slice::from_raw_parts(p as *const Dp as *const u8, std::mem::size_of::<Dp>()) }.to_vec()
}

/// One visit's dispatch shape: its parameters, query heads, KV heads, head size, keys, splits.
struct Vis {
    dp: Dp,
    hq: usize,
    hkv: usize,
    hd: usize,
    nkeys: usize,
    nsplit: usize,
    sliding: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// attention_gqa's grid with partials, then attention_merge.
    Core,
    /// As Core, reading P0's split maxima (P4).
    Fixed,
    /// A pure read: no merge, no outputs.
    Read,
    /// As Core without attention_merge: the kernel's own time (its outputs are not the core's).
    NoMerge,
}

/// The probe's kernels, by name.
const NAMES: [&str; 40] = [
    "attention_gqa", "attention_gqa0", "z1p_p0", "z1p_p1_d0", "z1p_p1_d1", "z1p_p1_d2", "z1p_p1_d3", "z1p_p3_b4", "z1p_p3_b8", "z1p_p4",
    "z1p_p5_w0", "z1p_p5_w1", "z1p_p5_w2", "z1p_p6_r0", "z1p_p6_r1", "z1p_p2_d0", "z1p_p2_d1", "z1p_p2_d2", "z1p_p2_d3", "z1p_p5_w0_nomod",
    "z1p_p5_w1_nomod", "z1p_p5_w2_nomod", "z1p_p6_r0_nomod", "z1p_p6_r1_nomod", "z1p_p7", "attention_split", "z1p_p4_nomod",
    "attention_merge", "attention_merge0", "z1p_p8", "z1p_p9", "z1p_m1", "z1p_m2_d1", "z1p_m2_d2", "z1p_m2_d4", "z1p_m3", "z1p_p5_w3", "z1p_p5f_w1", "z1p_p6f_r0", "z1p_p6f_r1",
];
/// Round 5: keys (sliding, full) at or above TRUNC mean keys_per = keys − TRUNC with the engine's split count (each split
/// takes only its first keys_per keys: a timing of fewer keys a lane group, not the visit's output).
const TRUNC: usize = 1 << 20;
/// Round 2's split counts go up to this many (the probe's own partials area).
const SPLITS2: usize = 128;

/// A compile check without the model: the probe's library (half KV, safe math) and each kernel's limit of threads a
/// group (below 768, attention_gqa's 3 · 256, a variant could not run at the engine's grid).
pub fn z1_msl() -> Result<Vec<(String, usize)>, String> {
    let gpu = metal::Gpu::new()?;
    let lib = gpu.library_with(&format!("#define INKPOT_KV_HALF 1\n{SOURCE}{PROBE}"), MTLMathMode::Safe)?;
    NAMES.iter().map(|n| Ok((n.to_string(), metal::pipeline_limits(&gpu.pipeline(&lib, n)?).0))).collect()
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

impl Engine<'_> {
    /// Attention probe on session `s`, whose last step was at position s.pos − 1. `round` 1: baseline
    /// variants P0–P6; 2: after pipelined loads (current attention_gqa against attention_gqa0),
    /// the merge's share, the head size fixed, the pure reads without the modulo, and other split counts (class B); 3: E1's
    /// gain taken apart (P8, P9), attention_merge with its loads first (M1, M2), and split counts with it; 4: E5's merge
    /// with its max taken across the lanes (M3); 5: the sliding visits' cost taken apart (a fair 8-B pure read, and E1
    /// with fewer keys a lane group); 6: the pure reads of other patterns with their loads issued together (round 1's
    /// P5 w1 and P6 had each load inside its `if`).
    pub fn z1_probe(&self, s: &Session, reps: usize, rounds: usize, round: usize) -> Result<Value, String> {
        if self.kv != KvFormat::Half {
            return Err("the Z1 probe is for --kv half (P2's permuted rows are half rows)".into());
        }
        let c = &self.cfg;
        let mode = if self.math_fast { MTLMathMode::Fast } else { MTLMathMode::Safe };
        let lib = self.gpu.library_with(&format!("#define INKPOT_KV_HALF 1\n{SOURCE}{PROBE}"), mode)?;
        let names = NAMES;
        let mut pls: Vec<(&str, Pipeline)> = Vec::new();
        let mut limits = serde_json::Map::new();
        for n in names {
            let p = self.gpu.pipeline(&lib, n)?;
            limits.insert(n.to_string(), json!(metal::pipeline_limits(&p).0));
            pls.push((n, p));
        }
        let pl = |n: &str| pls.iter().find(|x| x.0 == n).map(|x| &x.1).unwrap();
        let pos = s.pos - 1;
        let vis: Vec<Vis> = self
            .plan
            .visits
            .iter()
            .enumerate()
            .map(|(vi, vs)| {
                let (hq, hkv, hd) = c.attn_dims(vs.layer);
                let kvd = hkv * hd;
                let kva = &s.kv_at[vi];
                let lo = kva.window.map_or(0, |w| (pos + 1).saturating_sub(w));
                let nkeys = pos + 1 - lo;
                let nsplit = nkeys.div_ceil(self.attn_keys.max(1)).min(SPLITS);
                let keys_per = nkeys.div_ceil(nsplit);
                let dp = Dp {
                    heads: hq as u32,
                    group: (hq / hkv) as u32,
                    d: hd as u32,
                    kvd: kvd as u32,
                    r_len: c.rel_len(vs.layer) as u32,
                    pos: pos as u32,
                    lo: lo as u32,
                    cap: kva.cap as u32,
                    q: vs.qc,
                    bias: vs.bias,
                    sinks: vs.sinks,
                    gate: vs.gate,
                    out: vs.attn,
                    gated: vs.gated,
                    kbase: kva.k,
                    vbase: kva.v,
                    nsplit: nsplit as u32,
                    keys_per: keys_per as u32,
                    part: self.plan.attn_part,
                    scale: (hd as f32).powf(-0.5),
                };
                Vis { dp, hq, hkv, hd, nkeys, nsplit, sliding: vs.sliding }
            })
            .collect();
        for v in &vis {
            if v.hq / v.hkv > 3 || v.hq % v.hkv != 0 || v.hd != 128 {
                return Err(format!("the probe's variants assume attention_gqa's case and head size 128 (hq {} hkv {} hd {})", v.hq, v.hkv, v.hd));
            }
        }
        let full: Vec<usize> = (0..vis.len()).filter(|&i| !vis[i].sliding).collect();
        let slide: Vec<usize> = (0..vis.len()).filter(|&i| vis[i].sliding).collect();
        let kv_bytes = |v: &Vis| (2 * v.nkeys * v.hkv * v.hd * 2) as f64;
        // The engine's outputs (its last step), the reference every exact variant must equal.
        let snap: Vec<Vec<u32>> = vis
            .iter()
            .map(|v| {
                let n = v.hq * v.hd;
                let mut b: Vec<u32> = self.read(v.dp.out, n).iter().map(|x| x.to_bits()).collect();
                b.extend(self.read(v.dp.gated, n).iter().map(|x| x.to_bits()));
                b
            })
            .collect();
        let hq_max = vis.iter().map(|v| v.hq).max().unwrap();
        // Every variant binds `ab`, a copy of the arena with room after it for SPLITS2 splits' partials (round 2's
        // split counts); the engine's arena is not written.
        let af = self.plan.arena_floats;
        let part2 = af as u32;
        let ab = self.gpu.buffer(4 * (af + SPLITS2 * hq_max * (128 + 2)))?;
        metal::buffer_slice_mut::<f32>(&ab, af).copy_from_slice(metal::buffer_slice::<f32>(&self.arena, af));
        let rd = |off: u32, n: usize| -> Vec<u32> { metal::buffer_slice::<f32>(&ab, off as usize + n)[off as usize..].iter().map(|x| x.to_bits()).collect() };
        // A visit's parameters, the engine's (keys None) or with `keys` keys a split (at most SPLITS2 splits).
        let dp_for = |vi: usize, keys: Option<(usize, usize)>| -> Dp {
            let v = &vis[vi];
            match keys {
                None => v.dp,
                Some((ks, kf)) if ks >= TRUNC => {
                    let k = if v.sliding { ks } else { kf } - TRUNC;
                    Dp { keys_per: k.min(v.dp.keys_per as usize) as u32, ..v.dp }
                }
                Some((ks, kf)) => {
                    let k = if v.sliding { ks } else { kf };
                    let nsplit = v.nkeys.div_ceil(k).min(SPLITS2);
                    Dp { nsplit: nsplit as u32, keys_per: v.nkeys.div_ceil(nsplit) as u32, part: part2, ..v.dp }
                }
            }
        };
        let pm = self.gpu.buffer(4 * vis.len() * hq_max * SPLITS)?;
        let enc = |rec: &mut Rec, name: &str, merge: &str, kind: Kind, vi: usize, keys: Option<(usize, usize)>| -> Result<(), String> {
            let v = &vis[vi];
            let dp = dp_for(vi, keys);
            let b = dp_bytes(&dp);
            let (tpg, groups) = if name == "attention_split" { (256, (v.hq, dp.nsplit as usize)) } else { (256 * v.hq / v.hkv, (v.hkv, dp.nsplit as usize)) };
            let pmo = 4 * vi * hq_max * SPLITS;
            match kind {
                Kind::Fixed => rec.go_raw(Group::AttnCore, pl(name), &b, &[(1, &ab, 0), (10, &s.kv, 0), (11, &pm, pmo)], groups, tpg, 0)?,
                _ => rec.go_raw(Group::AttnCore, pl(name), &b, &[(1, &ab, 0), (10, &s.kv, 0)], groups, tpg, 0)?,
            }
            if (kind == Kind::Core || kind == Kind::Fixed) && dp.nsplit > 1 {
                rec.go_raw(Group::AttnCore, pl(merge), &b, &[(1, &ab, 0)], (v.hq, 1), 32, 0)?;
            }
            Ok(())
        };
        let run1 = |name: &str, merge: &str, kind: Kind, vi: usize, keys: Option<(usize, usize)>| -> Result<f64, String> {
            let mut rec = Rec::new(&self.gpu.queue, false);
            enc(&mut rec, name, merge, kind, vi, keys)?;
            Ok(rec.finish()?.0.iter().map(|x| x.1).sum::<f64>())
        };
        // P4's maxima: P0's partials, visit by visit.
        for vi in 0..vis.len() {
            let v = &vis[vi];
            if v.nsplit > 1 {
                run1("z1p_p0", "attention_merge0", Kind::NoMerge, vi, None)?;
                let part = rd(self.plan.attn_part, v.hq * v.nsplit * (v.hd + 2));
                let dst = metal::buffer_slice_mut::<f32>(&pm, vis.len() * hq_max * SPLITS);
                for i in 0..v.hq * v.nsplit {
                    dst[vi * hq_max * SPLITS + i] = f32::from_bits(part[i * (v.hd + 2)]);
                }
            }
        }
        // Bits: every visit run once, out and gated first set to a NaN pattern; against the engine's.
        let check = |name: &str, merge: &str, kind: Kind, keys: Option<(usize, usize)>| -> Result<Value, String> {
            if kind == Kind::Read || kind == Kind::NoMerge {
                return Ok(Value::Null);
            }
            let (mut differ, mut total, mut max_abs, mut vis_differ) = (0usize, 0usize, 0f64, 0usize);
            for vi in 0..vis.len() {
                let v = &vis[vi];
                let n = v.hq * v.hd;
                for off in [v.dp.out, v.dp.gated] {
                    let o = off as usize;
                    metal::buffer_slice_mut::<f32>(&ab, o + n)[o..].fill(f32::from_bits(0x7fc0_dead));
                }
                run1(name, merge, kind, vi, keys)?;
                let mut got = rd(v.dp.out, n);
                got.extend(rd(v.dp.gated, n));
                let d = got.iter().zip(&snap[vi]).filter(|(a, b)| a != b).count();
                for (a, b) in got.iter().zip(&snap[vi]) {
                    max_abs = max_abs.max((f32::from_bits(*a) as f64 - f32::from_bits(*b) as f64).abs());
                }
                differ += d;
                total += got.len();
                vis_differ += (d > 0) as usize;
            }
            Ok(json!({"values": total, "differ": differ, "visits_differ": vis_differ, "max_abs": max_abs}))
        };
        type V<'k> = (&'k str, &'k str, &'k str, Kind, Option<(usize, usize)>);
        // (id, kernel, merge, kind, keys a split (sliding, full) or the engine's)
        let native: Vec<V<'_>> = if round == 1 {
            vec![
                ("E attention_gqa (the engine's source)", "attention_gqa0", "attention_merge0", Kind::Core, None),
                ("P0 copy", "z1p_p0", "attention_merge0", Kind::Core, None),
                ("P1 D0 (slot only)", "z1p_p1_d0", "attention_merge0", Kind::Core, None),
                ("P1 D1", "z1p_p1_d1", "attention_merge0", Kind::Core, None),
                ("P1 D2", "z1p_p1_d2", "attention_merge0", Kind::Core, None),
                ("P1 D3", "z1p_p1_d3", "attention_merge0", Kind::Core, None),
                ("P3 B4", "z1p_p3_b4", "attention_merge0", Kind::Core, None),
                ("P3 B8", "z1p_p3_b8", "attention_merge0", Kind::Core, None),
                ("P4 fixed max", "z1p_p4", "attention_merge0", Kind::Fixed, None),
                ("P5 read, P0's pattern", "z1p_p5_w0", "attention_merge0", Kind::Read, None),
                ("P5 read, once a threadgroup", "z1p_p5_w1", "attention_merge0", Kind::Read, None),
                ("P6 read, P0's pattern, 16-B loads", "z1p_p5_w2", "attention_merge0", Kind::Read, None),
                ("P6 read, 4 lanes a key, once a threadgroup", "z1p_p6_r0", "attention_merge0", Kind::Read, None),
                ("P6 read, 4 lanes a key, P0's pattern", "z1p_p6_r1", "attention_merge0", Kind::Read, None),
            ]
        } else if round == 6 {
            vec![
                ("E1 + E5 (today)", "attention_gqa", "attention_merge", Kind::Core, None),
                ("E1 without a merge (the kernel alone)", "attention_gqa", "attention_merge", Kind::NoMerge, None),
                ("P5 w3: pure read, P0's pattern, 8-B, loads together", "z1p_p5_w3", "attention_merge", Kind::Read, None),
                ("P5F w1: pure read, once a threadgroup, 8-B, loads together", "z1p_p5f_w1", "attention_merge", Kind::Read, None),
                ("P6F r0: pure read, 4 lanes a key, once a threadgroup, loads together", "z1p_p6f_r0", "attention_merge", Kind::Read, None),
                ("P6F r1: pure read, 4 lanes a key, P0's pattern, loads together", "z1p_p6f_r1", "attention_merge", Kind::Read, None),
                ("P6: pure read, P0's pattern, 16-B loads, no modulo", "z1p_p5_w2_nomod", "attention_merge", Kind::Read, None),
            ]
        } else if round == 5 {
            let mut v: Vec<V<'_>> = vec![
                ("E1 + E5 (today)", "attention_gqa", "attention_merge", Kind::Core, None),
                ("E1 without a merge (the kernel alone)", "attention_gqa", "attention_merge", Kind::NoMerge, None),
                ("P5 w3: pure read, P0's pattern, 8-B loads issued together", "z1p_p5_w3", "attention_merge", Kind::Read, None),
                ("P6: pure read, P0's pattern, 16-B loads, no modulo", "z1p_p5_w2_nomod", "attention_merge", Kind::Read, None),
            ];
            for (n, kps, kpf) in [(1, 32, 32), (2, 64, 64), (4, 128, 128), (8, 256, 256), (16, 256, 512)] {
                v.push((Box::leak(format!("E1 alone, {n} key(s) a lane group (keys_per {kps} sliding / {kpf} full; not the output)").into_boxed_str()), "attention_gqa", "attention_merge", Kind::NoMerge, Some((TRUNC + kps, TRUNC + kpf))));
            }
            v
        } else if round == 4 {
            vec![
                ("E1 + merge0 (the merge before Z1)", "attention_gqa", "attention_merge0", Kind::Core, None),
                ("E1 + E5 (attention_merge today)", "attention_gqa", "attention_merge", Kind::Core, None),
                ("E1 + M3: E5 with the max across the lanes", "attention_gqa", "z1p_m3", Kind::Core, None),
                ("E1 without a merge (the kernel alone)", "attention_gqa", "attention_merge", Kind::NoMerge, None),
                ("B split: E1 + M3, full 32 splits", "attention_gqa", "z1p_m3", Kind::Core, Some((256, 1249))),
                ("B split: E1 + M3, sliding 8 splits", "attention_gqa", "z1p_m3", Kind::Core, Some((128, 625))),
            ]
        } else if round == 3 {
            let mut v = vec![
                ("gqa0: G2's attention_gqa before Z1", "attention_gqa0", "attention_merge0", Kind::Core, None),
                ("E1: attention_gqa today", "attention_gqa", "attention_merge0", Kind::Core, None),
                ("P8: P0 with the slot carried, loads inline (the modulo alone)", "z1p_p8", "attention_merge0", Kind::Core, None),
                ("P9: P0 with j % cap, a key's loads issued first (the loads alone)", "z1p_p9", "attention_merge0", Kind::Core, None),
                ("E1 + M1: the merge's loads before its arithmetic", "attention_gqa", "z1p_m1", Kind::Core, None),
                ("E1 + M2 D1: the merge prefetching 1 split", "attention_gqa", "z1p_m2_d1", Kind::Core, None),
                ("E1 + M2 D2: the merge prefetching 2 splits", "attention_gqa", "z1p_m2_d2", Kind::Core, None),
                ("E1 + M2 D4: the merge prefetching 4 splits", "attention_gqa", "z1p_m2_d4", Kind::Core, None),
                ("E1 without a merge (the kernel alone)", "attention_gqa", "attention_merge0", Kind::NoMerge, None),
            ];
            for (m, mn) in [("attention_merge0", "today's merge (merge0)"), ("z1p_m2_d2", "M2 D2")] {
                for (id, keys) in [
                    ("sliding 8 splits", (128, 625)),
                    ("sliding 16 splits", (64, 625)),
                    ("full 32 splits", (256, 1249)),
                    ("full 128 splits", (256, 313)),
                    ("sliding 16 and full 128 splits", (64, 313)),
                    ("sliding 8 and full 32 splits", (128, 1249)),
                ] {
                    v.push((Box::leak(format!("B split, {mn}: E1, {id}").into_boxed_str()), "attention_gqa", m, Kind::Core, Some(keys)));
                }
            }
            v
        } else {
            vec![
                ("gqa0: G2's attention_gqa before Z1", "attention_gqa0", "attention_merge0", Kind::Core, None),
                ("E1: attention_gqa today", "attention_gqa", "attention_merge0", Kind::Core, None),
                ("E1 without attention_merge (the kernel alone)", "attention_gqa", "attention_merge0", Kind::NoMerge, None),
                ("P7: E1, head size fixed at 128", "z1p_p7", "attention_merge0", Kind::Core, None),
                ("P3 B4 (class B, block rescale)", "z1p_p3_b4", "attention_merge0", Kind::Core, None),
                ("P4 on E1: fixed max, no rescale, no modulo (a bound)", "z1p_p4_nomod", "attention_merge0", Kind::Fixed, None),
                ("P5 read, P0's pattern, no modulo", "z1p_p5_w0_nomod", "attention_merge0", Kind::Read, None),
                ("P5 read, once a threadgroup, no modulo", "z1p_p5_w1_nomod", "attention_merge0", Kind::Read, None),
                ("P6 read, P0's pattern, 16-B loads, no modulo", "z1p_p5_w2_nomod", "attention_merge0", Kind::Read, None),
                ("P6 read, 4 lanes a key, once a threadgroup, no modulo", "z1p_p6_r0_nomod", "attention_merge0", Kind::Read, None),
                ("P6 read, 4 lanes a key, P0's pattern, no modulo", "z1p_p6_r1_nomod", "attention_merge0", Kind::Read, None),
                ("B split: E1, sliding 128 keys a split (8 splits)", "attention_gqa", "attention_merge0", Kind::Core, Some((128, 625))),
                ("B split: E1, sliding 64 keys a split (16 splits)", "attention_gqa", "attention_merge0", Kind::Core, Some((64, 625))),
                ("B split: E1, sliding 32 keys a split (32 splits)", "attention_gqa", "attention_merge0", Kind::Core, Some((32, 625))),
                ("B split: E1, full 32 splits (1,249 keys)", "attention_gqa", "attention_merge0", Kind::Core, Some((256, 1249))),
                ("B split: E1, full 128 splits (313 keys)", "attention_gqa", "attention_merge0", Kind::Core, Some((256, 313))),
                ("B split: E1, sliding 64 and full 128 splits", "attention_gqa", "attention_merge0", Kind::Core, Some((64, 313))),
            ]
        };
        let permuted: Vec<V<'_>> = if round == 1 {
            vec![
                ("P2 D0 (permuted rows)", "z1p_p2_d0", "attention_merge0", Kind::Core, None),
                ("P2 D1 (permuted rows)", "z1p_p2_d1", "attention_merge0", Kind::Core, None),
                ("P2 D2 (permuted rows)", "z1p_p2_d2", "attention_merge0", Kind::Core, None),
                ("P2 D3 (permuted rows)", "z1p_p2_d3", "attention_merge0", Kind::Core, None),
                ("P6 read, P0's pattern, 16-B loads (permuted rows)", "z1p_p5_w2", "attention_merge0", Kind::Read, None),
            ]
        } else {
            vec![]
        };
        let fb = kv_bytes(&vis[full[0]]);
        let sb = kv_bytes(&vis[slide[0]]);
        let core_b: f64 = vis.iter().map(kv_bytes).sum();
        let mut out = json!({
            "round": round, "pos": pos, "visits": vis.len(), "full": full.len(), "sliding": slide.len(), "reps": reps, "rounds": rounds,
            "full_visit": {"nkeys": vis[full[0]].nkeys, "nsplit": vis[full[0]].nsplit, "keys_per": vis[full[0]].dp.keys_per, "cap": vis[full[0]].dp.cap, "bytes": fb},
            "sliding_visit": {"nkeys": vis[slide[0]].nkeys, "nsplit": vis[slide[0]].nsplit, "keys_per": vis[slide[0]].dp.keys_per, "cap": vis[slide[0]].dp.cap, "bytes": sb},
            "core_bytes": core_b, "variants": [],
        });
        let mut measure = |set: &[V<'_>], layout: &str| -> Result<(), String> {
            let mut tf: Vec<Vec<f64>> = vec![Vec::new(); set.len()];
            let mut ts: Vec<Vec<f64>> = vec![Vec::new(); set.len()];
            let mut tc: Vec<Vec<f64>> = vec![Vec::new(); set.len()];
            for _ in 0..rounds {
                for (k, &(_, name, merge, kind, keys)) in set.iter().enumerate() {
                    for (list, t) in [(&full, &mut tf[k]), (&slide, &mut ts[k])] {
                        for r in 0..reps + 1 {
                            let x = run1(name, merge, kind, list[r % list.len()], keys)?;
                            if r > 0 {
                                t.push(x * 1e6);
                            }
                        }
                    }
                    for r in 0..reps.div_ceil(2) + 1 {
                        let mut sum = 0.0;
                        for vi in 0..vis.len() {
                            sum += run1(name, merge, kind, vi, keys)?;
                        }
                        if r > 0 {
                            tc[k].push(sum * 1e3);
                        }
                    }
                }
            }
            for (k, &(id, name, merge, kind, keys)) in set.iter().enumerate() {
                let bits = check(name, merge, kind, keys)?;
                let (f, sl, co) = (median(&tf[k]), median(&ts[k]), median(&tc[k]));
                let lo_hi = |v: &[f64]| json!([v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(0.0, f64::max)]);
                let (dsf, dss) = (dp_for(full[0], keys), dp_for(slide[0], keys));
                let e = json!({"id": id, "kernel": name, "merge": merge, "layout": layout,
                    "nsplit_full": dsf.nsplit, "keys_per_full": dsf.keys_per, "nsplit_sliding": dss.nsplit, "keys_per_sliding": dss.keys_per,
                    "full_us": f, "full_us_range": lo_hi(&tf[k]), "full_gbps": fb / f / 1e3,
                    "sliding_us": sl, "sliding_us_range": lo_hi(&ts[k]), "sliding_gbps": sb / sl / 1e3,
                    "core_ms": co, "core_ms_range": lo_hi(&tc[k]), "core_gbps": core_b / co / 1e6, "bits": bits});
                eprintln!("z1 probe: {e}");
                out["variants"].as_array_mut().unwrap().push(e);
            }
            Ok(())
        };
        measure(&native, "today's")?;
        if !permuted.is_empty() {
            // P2: every visit's K and V rows permuted IN THE PROBE'S OWN SESSION (a copy of the engine's layout the
            // engine never reads again): chunk c of each head's 32 chunks of 4 halves moved to (c % 8) · 4 + c / 8.
            let n = s.kv_at.iter().map(|k| k.k.max(k.v) as usize + k.cap * k.kvd).max().unwrap();
            let kvh = metal::buffer_slice_mut::<u16>(&s.kv, n);
            let mut row = [0u16; 128];
            for (vi, k) in s.kv_at.iter().enumerate() {
                let hd = vis[vi].hd;
                for base in [k.k as usize, k.v as usize] {
                    for slot in 0..k.cap {
                        for g in 0..k.kvd / hd {
                            let o = base + slot * k.kvd + g * hd;
                            row[..hd].copy_from_slice(&kvh[o..o + hd]);
                            for cidx in 0..hd / 4 {
                                let to = (cidx % 8) * 4 + cidx / 8;
                                kvh[o + 4 * to..o + 4 * to + 4].copy_from_slice(&row[4 * cidx..4 * cidx + 4]);
                            }
                        }
                    }
                }
            }
            measure(&permuted, "permuted")?;
        }
        out["max_threads"] = Value::Object(limits);
        Ok(out)
    }
}
