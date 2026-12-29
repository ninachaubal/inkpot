//! Probe of the grouped experts' per-holder cost on the real weights,
//! with the staged forms (E1a for w13, E2 for w2) timed beside today's kernels. Every NVFP4 visit's w13 (or
//! w2) for B rows in one command buffer, median GPU µs a visit over `reps` command buffers after a warm-up;
//! the rows' routes all the same (R sharers of every expert), all distinct, or real ones read from a dump
//! (`scripts/c2/routes.py`). Each variant's outputs are checked bit for bit: w13's gu and act against every
//! row's one-row dispatch; w2's down rows against today's grouped w2 (C1's, itself the one-row kernel's bits).
//! E0's diagnostic variants are probe-only kernels (`shaders/c2_probe.metal`, compiled after the engine's
//! source in a library of the probe's own); they are never landed, and their bits are reported all the same.

use objc2_metal::MTLMathMode;
use serde_json::{Value, json};

use super::engine::{Engine, Group, Rec, SOURCE};
use crate::metal::{self, Pipeline};
use crate::reference::weights::ExpertFormat;

const PROBE: &str = include_str!("../shaders/c2_probe.metal");

/// The kernel instance (NR 2, 4, 8) that holds runs of min(b, cap).
fn nr_of(b: usize, cap: usize) -> usize {
    match b.min(cap) {
        0..=2 => 2,
        3..=4 => 4,
        _ => 8,
    }
}

fn bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// A route set: every row the same 8 experts (`Shared`), none shared (`Distinct`), or a dumped step's.
#[derive(Clone)]
enum Routes {
    Shared,
    Distinct,
    Real(usize),
}

impl Engine<'_> {
    /// E0's probe (see the module). `real`: scripts/c2/routes.py's JSON ({"b", "steps": [{"step", "visits":
    /// [visit][row][slot]}]}); `what`: "w13", "w2" or "all".
    pub fn c2_probe(&self, reps: usize, real: Option<&Value>, what: &str) -> Result<Value, String> {
        let c = &self.cfg;
        let (d, k, inter) = (c.hidden, c.top_k, c.intermediate);
        let mode = if self.math_fast { MTLMathMode::Fast } else { MTLMathMode::Safe };
        // The `rowsb` kernels this probe loads are compiled only under INKPOT_PROBES (`flops.rs` defines it likewise).
        let lib = self.gpu.library_with(&format!("#define INKPOT_PROBES 1\n{SOURCE}{PROBE}"), mode)?;
        let mut limits = serde_json::Map::new();
        let mut pl = |n: &str| -> Result<Pipeline, String> {
            let p = self.gpu.pipeline(&lib, n)?;
            limits.insert(n.to_string(), json!(metal::pipeline_limits(&p).0));
            Ok(p)
        };
        let three = |pl: &mut dyn FnMut(&str) -> Result<Pipeline, String>, stem: &str| -> Result<Vec<Pipeline>, String> {
            [2, 4, 8].iter().map(|nr| pl(&format!("{stem}{nr}"))).collect()
        };
        let one13 = pl("experts_w13_nvfp4")?;
        let today13 = three(&mut pl, "experts_w13_nvfp4_rowsq")?;
        let staged13 = three(&mut pl, "experts_w13_nvfp4_rowss")?;
        let single13 = three(&mut pl, "experts_w13_nvfp4_rowsb")?;
        let light13 = three(&mut pl, "experts_w13_nvfp4_rowsl")?;
        let four13 = three(&mut pl, "experts_w13_nvfp4_rowsh")?;
        let mut modes: Vec<Vec<Pipeline>> = Vec::new();
        for m in 0..4 {
            modes.push(three(&mut pl, &format!("c2p_w13_m{m}_r"))?);
        }
        let today2 = three(&mut pl, "experts_w2_nvfp4_rows")?;
        let staged2 = vec![pl("experts_w2_nvfp4_rowsg2")?, pl("experts_w2_nvfp4_rowsg4")?];
        drop(pl);
        let real_steps: Vec<&Value> = real.map(|r| r["steps"].as_array().map(|a| a.iter().collect()).unwrap_or_default()).unwrap_or_default();
        let real_b = real.and_then(|r| r["b"].as_u64()).unwrap_or(0) as usize;
        let bmax = 8usize;
        let rows = self.rows(bmax)?;
        let pm = self.gpu.buffer(16)?;
        let vis: Vec<usize> = (0..self.plan.visits.len()).filter(|&vi| self.w.layers[self.plan.visits[vi].layer].w13.format == ExpertFormat::Nvfp4).collect();
        let fill = |seed: u32| {
            let a = metal::buffer_slice_mut::<f32>(&rows.arena, rows.block * rows.bmax);
            let mut z = seed.wrapping_mul(2654435761) | 1;
            for v in a.iter_mut() {
                z ^= z << 13;
                z ^= z >> 17;
                z ^= z << 5;
                *v = ((z >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.25;
            }
        };
        let route = |b: usize, r: &Routes| -> Result<(), String> {
            let ia = metal::buffer_slice_mut::<u32>(&rows.ints, rows.ints_block * rows.bmax);
            for (vi, vs) in self.plan.visits.iter().enumerate() {
                for j in 0..b {
                    for s in 0..k {
                        let e = match r {
                            Routes::Shared => ((vi * 37 + s * 13) % c.n_experts) as u32,
                            Routes::Distinct => ((vi * 37 + 8 * j + s) % c.n_experts) as u32,
                            Routes::Real(si) => real_steps[*si]["visits"][vi][j][s].as_u64().ok_or("routes: a missing expert")? as u32,
                        };
                        ia[j * rows.ints_block + vs.ids as usize + s] = e;
                    }
                }
            }
            Ok(())
        };
        let pmset = |cap: usize| {
            let v = metal::buffer_slice_mut::<u32>(&pm, 4);
            v[0] = cap as u32;
            v[1] = 0;
        };
        let bases = |b: usize| -> (Vec<u32>, Vec<u32>) { ((0..b).map(|j| (j * rows.block) as u32).collect(), (0..b).map(|j| (j * rows.ints_block) as u32).collect()) };
        let rows_params = |one: &[u32], b: usize, extra: usize| -> Vec<u8> {
            let (bs, ibs) = bases(b);
            let mut w = one.to_vec();
            w.push(b as u32);
            for v in [&bs, &ibs] {
                for j in 0..8 {
                    w.push(v.get(j).copied().unwrap_or(0));
                }
            }
            w.extend(std::iter::repeat(0).take(8 * extra));
            bytes(&w)
        };
        // One visit's w13 for b rows: `pl` None the b one-row dispatches; else a grouped kernel at `threads`, `per`
        // quads a simdgroup (2, or 4 for E1c).
        let enc13 = |rec: &mut Rec, vi: usize, b: usize, pl: Option<&Pipeline>, threads: usize, per: usize| -> Result<(), String> {
            let vs = &self.plan.visits[vi];
            let l = &self.w.layers[vs.layer];
            let one = [(2 * inter) as u32, d as u32, inter as u32, k as u32, vs.x, vs.gu, vs.act, vs.ids, c.gate_softcap.to_bits(), c.up_softcap.to_bits()];
            let (db, dof) = self.wb(&l.w13.data);
            let (sb, sof) = self.wb(&l.w13.scales);
            let gs = (4, &self.w.gs, l.w13.gs as usize * 4);
            match pl {
                None => {
                    for j in 0..b {
                        let binds = [(1, &rows.arena, 4 * j * rows.block), (2, db, dof), (3, sb, sof), gs, (8, &rows.ints, 4 * j * rows.ints_block)];
                        rec.go_raw(Group::Experts, &one13, &bytes(&one), &binds, ((k * inter / 2).div_ceil(8), 1), 256, 0)?;
                    }
                    Ok(())
                }
                Some(p) => {
                    let binds = [(1, &rows.arena, 0), (2, db, dof), (3, sb, sof), gs, (6, &pm, 0), (8, &rows.ints, 0)];
                    let sg = threads / 32;
                    rec.go_raw(Group::Experts, p, &rows_params(&one, b, 0), &binds, ((b * k * inter / 2 / per).div_ceil(sg), 1), threads, 0)
                }
            }
        };
        // One visit's w2 down rows for b rows: today's grouped kernel (`staged` false: a threadgroup per (row,
        // 8 output rows)) or E2's (a threadgroup per (pair, 8 · threads / 32 output rows)).
        let enc2 = |rec: &mut Rec, vi: usize, b: usize, pl: &Pipeline, staged: bool, threads: usize| -> Result<(), String> {
            let vs = &self.plan.visits[vi];
            let l = &self.w.layers[vs.layer];
            let one = [d as u32, inter as u32, k as u32, vs.act, vs.down, vs.moe, vs.ids, vs.wts, 0, vs.y, 0, (3 * d) as u32, vs.resid, vs.out, 1f32.to_bits()];
            let (db, dof) = self.wb(&l.w2.data);
            let (sb, sof) = self.wb(&l.w2.scales);
            let binds = [(1, &rows.arena, 0), (2, db, dof), (3, sb, sof), (4, &self.w.gs, l.w2.gs as usize * 4), (8, &rows.ints, 0)];
            let groups = if staged { b * k * d.div_ceil(8 * threads / 32) } else { b * d.div_ceil(8) };
            rec.go_raw(Group::Experts, pl, &rows_params(&one, b, 2), &binds, (groups, 1), if staged { threads } else { 32 * k }, 0)
        };
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let time = |f: &dyn Fn(&mut Rec) -> Result<(), String>| -> Result<f64, String> {
            let mut t = Vec::new();
            for r in 0..reps + 1 {
                let mut rec = Rec::new(&self.gpu.queue, false);
                f(&mut rec)?;
                let s: f64 = rec.finish()?.0.iter().map(|x| x.1).sum();
                if r > 0 {
                    t.push(s / vis.len() as f64 * 1e6);
                }
            }
            Ok(median(t))
        };
        // The outputs a check compares: w13's gu and act, or w2's down rows, of every row and NVFP4 visit.
        let outs = |b: usize, w2: bool| -> Vec<u32> {
            let a = metal::buffer_slice::<f32>(&rows.arena, rows.block * rows.bmax);
            let mut v = Vec::new();
            for &vi in &vis {
                let vs = &self.plan.visits[vi];
                for j in 0..b {
                    let o = j * rows.block;
                    let regions: Vec<(u32, usize)> = if w2 { vec![(vs.down, k * d)] } else { vec![(vs.gu, k * 2 * inter), (vs.act, k * inter)] };
                    for (off, n) in regions {
                        v.extend(a[o + off as usize..o + off as usize + n].iter().map(|x| x.to_bits()));
                    }
                }
            }
            v
        };
        let mut sets: Vec<(String, usize, Routes)> = Vec::new();
        for b in [1, 2, 4, 8] {
            sets.push(("shared".into(), b, Routes::Shared));
        }
        for b in [2, 4, 8] {
            sets.push(("distinct".into(), b, Routes::Distinct));
        }
        for si in 0..real_steps.len() {
            sets.push((format!("real-step{}", real_steps[si]["step"]), real_b, Routes::Real(si)));
        }
        // (name, kernel family, cap, forced NR, threads)
        let mut v13: Vec<(&str, usize, usize, usize, usize)> = Vec::new();
        for cap in [2, 4, 8] {
            v13.push(("today", 0, cap, 0, 256));
        }
        v13.push(("today", 0, 4, 0, 512));
        v13.push(("today", 0, 4, 0, 1024));
        v13.push(("cap (probe copy)", 10, 4, 4, 256));
        v13.push(("cap (probe copy)", 10, 4, 8, 256));
        for cap in [4, 8] {
            v13.push(("one x", 11, cap, 0, 256));
            v13.push(("no x", 12, cap, 0, 256));
        }
        for cap in [2, 4] {
            v13.push(("E1e register-light", 13, cap, 0, 256));
        }
        for cap in [2, 4, 8] {
            v13.push(("E1a staged", 1, cap, 0, 256));
        }
        v13.push(("E1a staged", 1, 4, 0, 512));
        v13.push(("E1a staged", 1, 4, 0, 1024));
        for cap in [2, 4] {
            v13.push(("E1a staged, one buffer", 2, cap, 0, 256));
        }
        v13.push(("E1a staged, one buffer", 2, 4, 0, 512));
        for cap in [2, 4, 8] {
            v13.push(("E1e landed (rowsl)", 3, cap, 0, 256));
        }
        for cap in [2, 4, 8] {
            v13.push(("E1c four quads, light", 4, cap, 0, 256));
        }
        let mut out = json!({"reps": reps, "visits": vis.len(), "timings": [], "bit_for_bit": []});
        if what == "w13" || what == "all" {
            for (rname, b, r) in &sets {
                route(*b, r)?;
                let one = time(&|rec| {
                    for &vi in &vis {
                        enc13(rec, vi, *b, None, 256, 2)?;
                    }
                    Ok(())
                })?;
                fill(*b as u32 + 7);
                route(*b, r)?;
                let mut rec = Rec::new(&self.gpu.queue, false);
                for &vi in &vis {
                    enc13(&mut rec, vi, *b, None, 256, 2)?;
                }
                rec.finish()?;
                let want = outs(*b, false);
                let e = json!({"kernel": "w13_nvfp4", "variant": "one-row x B", "routes": rname, "b": b, "us": one});
                eprintln!("c2 probe: {e}");
                out["timings"].as_array_mut().unwrap().push(e);
                for &(name, fam, cap, nr_force, threads) in &v13 {
                    if cap > 2 && cap / 2 >= *b {
                        continue;
                    }
                    let nr = if nr_force > 0 { nr_force } else { nr_of(*b, cap) };
                    let ix = match nr {
                        2 => 0,
                        4 => 1,
                        _ => 2,
                    };
                    let p = match fam {
                        0 => &today13[ix],
                        1 => &staged13[ix],
                        2 => &single13[ix],
                        3 => &light13[ix],
                        4 => &four13[ix],
                        m => &modes[m - 10][ix],
                    };
                    let lim = metal::pipeline_limits(p).0;
                    if threads > lim {
                        eprintln!("c2 probe: {name} NR {nr} at {threads} threads: the pipeline takes at most {lim}");
                        continue;
                    }
                    if (fam == 1 || fam == 2) && (inter / 4) % (threads / 32) != 0 {
                        continue;
                    }
                    let per = if fam == 4 { 4 } else { 2 };
                    pmset(cap);
                    let us = time(&|rec| {
                        for &vi in &vis {
                            enc13(rec, vi, *b, Some(p), threads, per)?;
                        }
                        Ok(())
                    })?;
                    fill(*b as u32 + 7);
                    route(*b, r)?;
                    pmset(cap);
                    let mut rec = Rec::new(&self.gpu.queue, false);
                    for &vi in &vis {
                        enc13(&mut rec, vi, *b, Some(p), threads, per)?;
                    }
                    rec.finish()?;
                    let got = outs(*b, false);
                    let differ = got.iter().zip(&want).filter(|(x, y)| x != y).count();
                    let e = json!({"kernel": "w13_nvfp4", "variant": name, "routes": rname, "b": b, "cap": cap, "nr": nr, "threads": threads,
                        "us": us, "over_one_row_x_b": us / one, "values": got.len(), "differ": differ});
                    eprintln!("c2 probe: {e}");
                    out["timings"].as_array_mut().unwrap().push(e);
                }
            }
        }
        if what == "w2" || what == "all" {
            for (rname, b, r) in &sets {
                fill(*b as u32 + 11);
                route(*b, r)?;
                let mut rec = Rec::new(&self.gpu.queue, false);
                for &vi in &vis {
                    enc2(&mut rec, vi, *b, &today2[0], false, 256)?;
                }
                rec.finish()?;
                let want = outs(*b, true);
                let mut base_us = None;
                let mut v2: Vec<(&str, bool, usize, usize)> = vec![("today", false, 2, 256), ("today", false, 4, 256), ("today", false, 8, 256)];
                v2.extend([("E2 staged", true, 2, 256), ("E2 staged", true, 4, 256), ("E2 staged", true, 2, 512), ("E2 staged", true, 4, 512)]);
                for (name, staged, cap, threads) in v2 {
                    if cap > 2 && cap / 2 >= *b {
                        continue;
                    }
                    let nr = nr_of(*b, cap);
                    let p = if staged {
                        if nr > 4 {
                            continue;
                        }
                        &staged2[if nr == 2 { 0 } else { 1 }]
                    } else {
                        &today2[if nr == 2 { 0 } else if nr == 4 { 1 } else { 2 }]
                    };
                    let lim = metal::pipeline_limits(p).0;
                    if threads > lim {
                        eprintln!("c2 probe: {name} NR {nr} at {threads} threads: the pipeline takes at most {lim}");
                        continue;
                    }
                    let us = time(&|rec| {
                        for &vi in &vis {
                            enc2(rec, vi, *b, p, staged, threads)?;
                        }
                        Ok(())
                    })?;
                    if name == "today" && cap == 2 {
                        base_us = Some(us);
                    }
                    fill(*b as u32 + 11);
                    route(*b, r)?;
                    let mut rec = Rec::new(&self.gpu.queue, false);
                    for &vi in &vis {
                        enc2(&mut rec, vi, *b, p, staged, threads)?;
                    }
                    rec.finish()?;
                    let got = outs(*b, true);
                    let differ = got.iter().zip(&want).filter(|(x, y)| x != y).count();
                    let e = json!({"kernel": "w2_nvfp4", "variant": name, "routes": rname, "b": b, "cap": cap, "nr": nr, "threads": threads,
                        "us": us, "over_today_cap2": base_us.map(|t| us / t), "values": got.len(), "differ": differ});
                    eprintln!("c2 probe: {e}");
                    out["timings"].as_array_mut().unwrap().push(e);
                }
            }
        }
        out["max_threads"] = Value::Object(limits);
        Ok(out)
    }
}
