//! `inkpot run --spec <proposer>`: greedy decode through exact verification, after the run's own
//! prefill. A cycle: the proposer's drafts, `verify_rows` on [anchor, drafts], accept the longest prefix that equals the
//! rows' argmaxes, emit it and the bonus, `commit_rows`, `Proposer::commit`, `Proposer::propose`. The ids are plain
//! decode's whatever the proposer says; `--spec-top2` records every emitted position's top-2 (the plain arm's
//! `--gen-top2`), `--dump-routes` its experts, `--state-digest` the session's state at the end (`Engine::state_digest`),
//! so the proofs compare the two arms position by position (scripts/s1a/check.py).
//!
//! `--spec-cost N[,N..]` (Number A): instead of generating, rounds of one plain step and, for each N and each attention
//! form, one N-row verify (teacher-forced on the record's text, committing a = 0), every one its own command buffer with
//! its GPU time: c(N) = the median verify / the median plain step, interleaved in one process.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{Value, json};

use super::{NoProposer, OracleProposer, Proposer, TapsRows, WrongProposer, accepted};
use crate::gpu::engine::{Engine, Session};
use crate::gpu::verify::Verifier;
use crate::routes::Routes;

#[derive(Clone)]
pub struct SpecArgs {
    /// oracle, none, wrong[:seed], wrong-at:<k,..|mid|last|alternate>, wrong-mixed[:seed].
    pub proposer: String,
    /// The arms of one process (`--spec a+b+..` x `--spec-rows N,..`): (proposer, rows) each, from one prefill. One arm:
    /// the run as before; several: every output path takes `{arm}`.
    pub arms: Vec<(String, usize)>,
    /// The oracle's record (`{id}`: the prompt's id): a run's --json (generate.ids) or an oracle record (gen_ids).
    pub from: Option<String>,
    /// N, the rows of a cycle (1..=8).
    pub rows: usize,
    /// The verify's attention: a1, a2 or a2-d128.
    pub attn: String,
    /// Record every emitted position's top-2.
    pub top2: bool,
    /// Number A: the row counts to time (`--spec-cost`), and the rounds.
    pub cost: Option<Vec<usize>>,
    pub cost_reps: usize,
}

/// The record's text, position-indexed: the prompt, then its continuation (`generate.ids`, else `gen_ids`).
pub fn record_text(path: &str, prompt: &[u32]) -> Result<Vec<u32>, String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?;
    let cont = v["generate"]["ids"].as_array().or_else(|| v["gen_ids"].as_array()).ok_or_else(|| format!("{path}: no generate.ids or gen_ids"))?;
    if let Some(pi) = v["prompt_ids"].as_array() {
        let pp: Vec<u32> = pi.iter().map(|x| x.as_u64().unwrap_or(u64::MAX) as u32).collect();
        if pp != prompt {
            return Err(format!("{path}: its prompt_ids are not this run's prompt"));
        }
    }
    let mut t = prompt.to_vec();
    for x in cont {
        t.push(x.as_u64().ok_or_else(|| format!("{path}: a bad id"))? as u32);
    }
    Ok(t)
}

pub fn proposer(sp: &SpecArgs, text: Option<Vec<u32>>, vocab: u32) -> Result<Box<dyn Proposer>, String> {
    let name = sp.proposer.as_str();
    Ok(match name {
        "none" => Box::new(NoProposer),
        "oracle" => Box::new(OracleProposer::new(text.ok_or("--spec oracle needs --spec-from <record>")?)),
        _ if name.starts_with("wrong") => Box::new(WrongProposer::parse(name, text.unwrap_or_default(), vocab)?),
        _ => return Err(format!("--spec takes oracle, none, wrong[:seed], wrong-at:<rows>, wrong-mixed[:seed], not {name:?} (dflash2 is S1c's)")),
    })
}

/// An arm's name in file paths: v-<attn>-n<rows>-<proposer, ':' as '_'> (scripts/s1a/remote/arms.sh's).
pub fn arm_name(attn: &str, proposer: &str, rows: usize) -> String {
    format!("v-{attn}-n{rows}-{}", proposer.replace(':', "_"))
}

fn median(xs: &[f64]) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return f64::NAN;
    }
    v[v.len() / 2]
}

/// The taps of positions first .. first + n, when the proposer reads them.
fn taps_of(s: &Session, want: bool, first: usize, n: usize) -> Result<Option<Vec<f32>>, String> {
    if !want {
        return Ok(None);
    }
    s.taps_rows(first, n).map(Some)
}

/// Greedy decode of `n` tokens through the verify from the session after the prompt's prefill (`s.pos` = the prompt's
/// length; `g0` the argmax at its last position). `routes`: every emitted position's experts are recorded there.
#[allow(clippy::too_many_arguments)]
pub fn generate(eng: &Engine, s: &mut Session, sp: &SpecArgs, prop: &mut dyn Proposer, prompt: &[u32], g0: u32, n: usize, mut routes: Option<&mut Routes>) -> Result<Value, String> {
    let v = eng.verifier(sp.rows, &sp.attn)?;
    let nv = eng.plan.visits.len();
    let plen = prompt.len();
    if s.pos != plen {
        return Err(format!("--spec: the session is at {}, the prompt has {plen} positions", s.pos));
    }
    let wants = prop.wants_taps();
    if wants && s.taps.is_none() {
        return Err("--spec: the proposer reads taps; turn them on before the prefill (INKPOT_TAPS=1)".into());
    }
    let t_all = Instant::now();
    // The prompt: the last positions the taps ring still holds (all of them when it is short enough).
    let first = if wants { plen.saturating_sub(s.taps.as_ref().map_or(0, |t| t.rows) - sp.rows) } else { 0 };
    let tp = taps_of(s, wants, first, plen - first)?;
    prop.commit(first, &prompt[first..], tp.as_ref().map(|d| TapsRows { rows: plen - first, data: d }))?;
    let mut generated = vec![g0];
    let mut anchor = g0;
    let mut p = plen;
    let mut top2s: Vec<Value> = Vec::new();
    let mut hist: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let (mut verify_gpu, mut verify_wall, mut commit_gpu, mut commit_wall, mut propose_wall): (BTreeMap<usize, Vec<f64>>, BTreeMap<usize, Vec<f64>>, Vec<f64>, Vec<f64>, Vec<f64>) = Default::default();
    let mut disagreements = 0usize;
    let mut cycles = 0usize;
    let t_dec = Instant::now();
    while generated.len() < n {
        // At most n tokens in all: the last cycles take fewer rows, so the run ends where plain decode's does.
        let max = (sp.rows - 1).min(n - generated.len() - 1);
        let tq = Instant::now();
        let prp = prop.propose(anchor, p, max)?;
        propose_wall.push(tq.elapsed().as_secs_f64());
        let drafts: Vec<u32> = prp.ids.iter().take(max).copied().collect();
        let mut toks = vec![anchor];
        toks.extend_from_slice(&drafts);
        let rows = toks.len();
        let (st, outs) = eng.verify_rows(&v, s, &toks, sp.top2, false)?;
        verify_gpu.entry(rows).or_default().push(st.gpu_s);
        verify_wall.entry(rows).or_default().push(st.wall_s);
        let g: Vec<u32> = outs.iter().map(|o| o.argmax.0).collect();
        let a = accepted(&drafts, &g);
        for (j, o) in outs.iter().enumerate().take(a + 1) {
            if let Some(t) = o.top2 {
                if t[0].0 != o.argmax.0 {
                    disagreements += 1;
                }
                top2s.push(json!({"position": p + j, "top2": [[t[0].0, t[0].1], [t[1].0, t[1].1]]}));
            }
            if let Some(r) = routes.as_deref_mut() {
                for vi in 0..nv {
                    r.record(vi, p + j, &v.rows.chosen(eng, j, vi));
                }
            }
        }
        let cst = eng.commit_rows(&v, s, a)?;
        if cst.command_buffers > 0 {
            commit_gpu.push(cst.gpu_s);
            commit_wall.push(cst.wall_s);
        }
        let tp = taps_of(s, wants, p, a + 1)?;
        prop.commit(p, &toks[..=a], tp.as_ref().map(|d| TapsRows { rows: a + 1, data: d }))?;
        generated.extend_from_slice(&drafts[..a]);
        generated.push(g[a]);
        hist.entry(rows).or_insert_with(|| vec![0; rows])[a] += 1;
        anchor = g[a];
        p += a + 1;
        cycles += 1;
    }
    let decode_s = t_dec.elapsed().as_secs_f64();
    let emitted = generated.len() - 1;
    let ns: Vec<Value> = hist
        .iter()
        .map(|(rows, h)| {
            json!({"rows": rows, "cycles": h.iter().sum::<usize>(), "a_histogram": h,
                "verify_gpu_s_median": median(&verify_gpu[rows]), "verify_wall_s_median": median(&verify_wall[rows])})
        })
        .collect();
    let mut out = json!({"ids": generated, "decode_steps": cycles, "context_at_end": s.pos,
        "spec": {"proposer": sp.proposer, "rows": sp.rows, "attn": v.attn_name(), "cycles": cycles,
            "tokens_per_cycle": emitted as f64 / cycles.max(1) as f64, "by_rows": ns,
            "commit_cycles": commit_gpu.len(), "commit_gpu_s_median": median(&commit_gpu), "commit_gpu_s_max": commit_gpu.iter().copied().fold(0.0, f64::max),
            "commit_wall_s_median": median(&commit_wall), "propose_wall_s_median": median(&propose_wall),
            "argmax_top2_disagreements": disagreements},
        "decode_wall_s": decode_s, "decode_tok_s": emitted as f64 / decode_s, "spec_wall_s": t_all.elapsed().as_secs_f64()});
    if sp.top2 {
        out["top2"] = json!(top2s);
    }
    let hs: Vec<String> = hist.iter().map(|(r, h)| format!("N={r}: {h:?}")).collect();
    println!("spec: {} cycles, {:.3} tokens a cycle, a histogram {}; {:.2} tok/s over {emitted} tokens", cycles, emitted as f64 / cycles.max(1) as f64, hs.join(" "), emitted as f64 / decode_s);
    Ok(out)
}

/// Number A (§5): c(N) = (GPU time of one N-row verify) / (GPU time of one plain step), interleaved: `reps` rounds of a
/// plain step and, for each N of `ns` and each attention form of `forms`, one verify (teacher-forced on `text`, the
/// record's tokens; committing a = 0, so the context moves by one a step). From the session after the prefill.
pub fn cost(eng: &Engine, s: &mut Session, ns: &[usize], forms: &[&str], reps: usize, text: &[u32]) -> Result<Value, String> {
    let nmax = ns.iter().copied().max().unwrap_or(1);
    let vs: Vec<Verifier> = forms.iter().map(|f| eng.verifier(nmax, f)).collect::<Result<_, _>>()?;
    let tok = |q: usize| -> u32 { text[q.min(text.len() - 1)] };
    let ctx0 = s.pos;
    let need = ctx0 + (reps + 1) * (1 + forms.len() * ns.len()) + nmax;
    if need > text.len() {
        println!("spec cost: the text ends at {}, the rounds reach {need}: its last id repeats past its end", text.len());
    }
    let mut plain: Vec<f64> = Vec::new();
    let mut ver: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
    let mut commit: Vec<f64> = Vec::new();
    for r in 0..reps + 1 {
        let st = eng.step(s, tok(s.pos), true, false)?;
        if r > 0 {
            plain.push(st.gpu_s);
        }
        for &n in ns {
            for (fi, v) in vs.iter().enumerate() {
                let toks: Vec<u32> = (0..n).map(|j| tok(s.pos + j)).collect();
                let (st, _) = eng.verify_rows(v, s, &toks, false, false)?;
                let c = eng.commit_rows(v, s, 0)?;
                if r > 0 {
                    ver.entry((n, fi)).or_default().push(st.gpu_s);
                    if c.command_buffers > 0 {
                        commit.push(c.gpu_s);
                    }
                }
            }
        }
    }
    let p = median(&plain);
    let mut rows = Vec::new();
    for (&(n, fi), t) in &ver {
        let m = median(t);
        rows.push(json!({"rows": n, "attn": forms[fi], "verify_gpu_s_median": m, "c": m / p, "n_plain_steps_over_verify": n as f64 * p / m,
            "verify_gpu_s_min": t.iter().copied().fold(f64::INFINITY, f64::min), "verify_gpu_s_max": t.iter().copied().fold(0.0, f64::max)}));
        println!("spec cost: N = {n} {}: {:.3} ms GPU, c = {:.4} (plain {:.3} ms)", forms[fi], m * 1e3, m / p, p * 1e3);
    }
    Ok(json!({"context": [ctx0, s.pos], "reps": reps, "plain_gpu_s_median": p, "plain_gpu_s_min": plain.iter().copied().fold(f64::INFINITY, f64::min),
        "plain_gpu_s_max": plain.iter().copied().fold(0.0, f64::max), "by_rows": rows, "commit_gpu_s_median": median(&commit)}))
}
