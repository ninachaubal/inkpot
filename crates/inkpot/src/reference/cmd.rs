//! `inkpot ref`: run the CPU reference over a prompt and check it against the oracle's saved outputs.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value, json};

use crate::meter::Meter;
use crate::npy;
use crate::safetensors::SafeTensors;

use super::config::TextConfig;
use super::edit::Edit;
use super::draft::{DraftConfig, Drafter};
use super::forward::{Probe, Reference};
use super::ops::route;
use super::taps::Taps;
use super::weights::Weights;

pub struct Args {
    pub model: PathBuf,
    pub config: Option<PathBuf>,
    /// Reference prompt records (`<id>.json`): their prompt
    /// ids, and their tokens and saved logits to compare against. Several run one after another in
    /// one process; `{id}` in `json` and `dump_routes` is then the record's id.
    pub prompts: Vec<PathBuf>,
    pub ids: Option<Vec<u32>>,
    pub round: bool,
    /// Diagnostics (`--round oracle`): BF16 rounding plus the oracle's prefill attention numerics,
    /// run in the oracle's chunks (the prompt but its last token in chunks of 2,048, then one token
    /// at a time), to tell its arithmetic from a bug.
    pub oracle: bool,
    pub threads: usize,
    pub chunk: usize,
    pub generate: Option<usize>,
    pub teacher_forced: bool,
    pub stream_at: Option<usize>,
    /// The oracle's `activations-<id>.json`, to compare the stream against.
    pub activations: Option<PathBuf>,
    pub logits_at: Vec<usize>,
    pub out_dir: Option<PathBuf>,
    pub json: Option<PathBuf>,
    pub abort_under: Option<i32>,
    /// Diagnostics: an oracle probe record (`scripts/m1a/oracle_probe.py`); use its experts at its
    /// position on every visit instead of the router's.
    pub force_routes: Option<PathBuf>,
    /// Diagnostics: an oracle probe directory; run the router and the MoE of each visit on the
    /// oracle's own MoE input and compare with its router logits, experts and MoE output.
    pub check_moe: Option<PathBuf>,
    /// Write the experts chosen at every (position, visit) to this file (`crate::routes`).
    pub dump_routes: Option<PathBuf>,
    /// Force the experts of a routes file (`--dump-routes` of `inkpot ref` or `inkpot run`) at the
    /// positions in `routes_at` (all of the file's positions when empty).
    pub load_routes: Option<PathBuf>,
    pub routes_at: Vec<usize>,
    /// L1-measure: write the full visits' attention records (`attn_diag`) for the sampled query
    /// positions to `<dir>/<id>.attn.jsonl`, and the run's counts to `<dir>/<id>.attn-meta.json`.
    pub attn_diag: Option<PathBuf>,
    pub attn_diag_every: usize,
    pub attn_diag_tail: usize,
    /// With `attn_diag`: the tiled attention loop (bit-identical, faster on long prompts).
    pub attn_tiled: bool,
    /// W1: with `teacher_forced`, write `<dir>/<id>.dist` (`crate::dist`, the format `inkpot run
    /// --dump-dist` writes) for every scored position.
    pub dump_dist: Option<PathBuf>,
    /// W1: an edit spec (`reference::edit`), applied at load in private memory.
    pub edit: Option<PathBuf>,
    /// P1: a low-rank character cartridge directory / manifest (`--cartridge`), and live knob overrides (`--knob k=v`).
    pub cartridge: Option<PathBuf>,
    pub knobs: Vec<String>,
    /// S0: the bundled drafter (`mtp.safetensors`, `reference::draft`). With `teacher_forced` over a
    /// record with gen_ids: the taps of every position, then the drafter's 7 free-running drafts at
    /// every generated anchor, written as `inkpot-draft-dump/1` (scripts/score/FORMAT.md) to
    /// `<draft_out>/<id>.jsonl`. Only reads the forward: the reference's own outputs are unchanged.
    pub draft: Option<PathBuf>,
    pub draft_out: Option<PathBuf>,
    /// The context windows to run, one dump each (`None`: every committed position); `{window}` in
    /// `draft_out` when there are several.
    pub draft_window: Vec<Option<usize>>,
    /// Anchors a block forward batches (each anchor's bits do not depend on it).
    pub draft_batch: usize,
    /// The dump header's `set` and `inkpot_commit`.
    pub draft_set: String,
    pub draft_commit: String,
    /// `<dir>/<id>.<window>.diag.json`: the top-2 margin of every Markov step, the reference's top-2 where
    /// the text is not its argmax, the drafter's CPU time.
    pub draft_diag: Option<PathBuf>,
    /// The oracle comparison's inputs and outputs (`<dir>/<id>.*.npy`, `<id>.oracle.json`): the taps of
    /// every position and, at the anchors `draft_oracle_at`, every intermediate (`draft::AnchorTrace`).
    pub draft_oracle: Option<PathBuf>,
    pub draft_oracle_at: Vec<usize>,
    /// K1: a paste plan (`reference::paste::load_plan`; `{id}` in the path is the record's id). With
    /// `teacher_forced` over a record: each span of the plan is not prefilled but seeded from a
    /// cartridge computed in a session of its own; the text between spans is prefilled as usual.
    pub paste: Option<PathBuf>,
    /// K2: with `teacher_forced` over a record (with or without `paste`): also the greedy ids from the
    /// end of the prompt, up to this many or `FREE_STOP`. Up to the first position where the teacher-forced
    /// argmax is not the record's id, greedy decoding gives the record's ids (the forward's bits do not
    /// depend on the chunk), so they are taken from there and decoding goes on one id at a time.
    pub free_gen: Option<usize>,
}

/// K2: the id that ends a model turn that calls a tool (`<|content_model_end_sampling|>`); `--free-gen` stops after it.
pub const FREE_STOP: u32 = 200006;

fn fill(p: &Path, id: &str) -> PathBuf {
    PathBuf::from(p.to_string_lossy().replace("{id}", id))
}

/// argmax, then the top two as (id, logit), and the margin between them.
pub(crate) fn top2(l: &[f32]) -> ((usize, f32), (usize, f32)) {
    let (mut a, mut b) = ((0usize, f32::NEG_INFINITY), (0usize, f32::NEG_INFINITY));
    for (i, &v) in l.iter().enumerate() {
        if v > a.1 {
            b = a;
            a = (i, v);
        } else if v > b.1 {
            b = (i, v);
        }
    }
    (a, b)
}

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

pub(crate) fn l2(a: &[f32]) -> f64 {
    a.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

pub(crate) fn compare(mine: &[f32], oracle: &[f32]) -> Value {
    let diff: Vec<f32> = mine.iter().zip(oracle).map(|(a, b)| a - b).collect();
    let max_o = oracle.iter().map(|x| x.abs()).fold(0f32, f32::max);
    json!({
        "max_abs_diff": max_abs_diff(mine, oracle),
        "rel_l2": l2(&diff) / l2(oracle).max(1e-30),
        "max_abs_diff_over_max_abs": max_abs_diff(mine, oracle) / max_o.max(1e-30),
        "l2_mine": l2(mine),
        "l2_oracle": l2(oracle),
    })
}

pub(crate) fn load_json(p: &Path) -> Result<Value, String> {
    serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?)
        .map_err(|e| format!("{}: {e}", p.display()))
}

pub(crate) fn ids_of(v: &Value, key: &str) -> Result<Vec<u32>, String> {
    v.get(key)
        .and_then(Value::as_array)
        .ok_or(format!("no {key}"))?
        .iter()
        .map(|x| x.as_u64().map(|u| u as u32).ok_or(format!("bad {key}")))
        .collect()
}

pub(crate) fn probe_json(cfg: &TextConfig, p: &Probe, pos: usize, act: Option<(&Value, &Path)>) -> Result<Value, String> {
    // The oracle's record: M0's activations file has two paths, oracle_probe.py's only the generate path.
    type Path3 = (Vec<f32>, Vec<f32>, Vec<f32>);
    let mut paths: Vec<(&str, Path3)> = Vec::new();
    if let Some((a, dir)) = act {
        for k in ["generate_path", "full_forward"] {
            if a["paths"].get(k).is_none() {
                continue;
            }
            let path = |w: &str| dir.join(a["paths"][k][w]["file"].as_str().unwrap_or(""));
            paths.push((k, (npy::read_f32(&path("residual_after_visit"))?.1, npy::read_f32(&path("embedding_input"))?.1, npy::read_f32(&path("final_hidden"))?.1)));
        }
    }
    let d = cfg.hidden;
    // oracle_probe.py also saves the attention output, the MoE input and output per visit.
    let mut taps: Vec<(&str, Vec<f32>)> = Vec::new();
    if let Some((a, dir)) = act {
        if let Some(f) = a["paths"]["generate_path"]["residual_after_visit"]["file"].as_str() {
            if let Some(prefix) = f.strip_suffix(".stream.npy") {
                for k in ["attn_out", "moe_in", "moe_out"] {
                    if let Ok((_, v)) = npy::read_f32(&dir.join(format!("{prefix}.{k}.npy"))) {
                        taps.push((k, v));
                    }
                }
            }
        }
    }
    let mut visits = Vec::new();
    for (i, (s, &(layer, pass, nb, msg))) in p.stream.iter().zip(&p.visits).enumerate() {
        let r = &p.routes[i];
        let k = cfg.top_k;
        let mut v = json!({"visit": i + 1, "layer": layer, "pass": pass + 1, "block_states": nb, "messages": msg, "l2": l2(s),
            "experts": r[..k].iter().map(|x| x.0).collect::<Vec<_>>(),
            "router_top10": r.iter().map(|x| json!([x.0, x.1, x.2])).collect::<Vec<_>>(),
            "router_gap_k_k1": r[k - 1].1 - r[k].1});
        if let Some((a, _)) = act {
            let ov = &a["paths"]["generate_path"]["visits"][i];
            if ov["layer"].as_u64() != Some(layer as u64) || ov["block_states"].as_u64() != Some(nb as u64) || ov["messages"].as_bool() != Some(msg) {
                return Err(format!("visit {} is layer {layer} with {nb} blocks, messages {msg}; the oracle's is {ov}", i + 1));
            }
            if let Some(e) = ov["experts"].as_array() {
                let mut o: Vec<u64> = e.iter().filter_map(Value::as_u64).collect();
                let mut m: Vec<u64> = r[..k].iter().map(|x| x.0 as u64).collect();
                o.sort();
                m.sort();
                v["oracle_experts_same"] = json!(o == m);
            }
            for (name, (g, _, _)) in &paths {
                v[format!("vs_{name}")] = compare(s, &g[i * d..(i + 1) * d]);
            }
            for (k, o) in &taps {
                let mine = match *k {
                    "attn_out" => &p.attn_out[i],
                    "moe_in" => &p.moe_in[i],
                    _ => &p.moe_out[i],
                };
                v[format!("{k}_vs_oracle")] = compare(mine, &o[i * d..(i + 1) * d]);
            }
            v["oracle_generate_vs_full_max_abs"] = a["generate_vs_full_max_abs_diff_per_visit"][i].clone();
        }
        visits.push(v);
    }
    let mut out = json!({"position": pos, "visits": visits});
    for (name, (_, e, f)) in &paths {
        out[format!("embed_vs_{name}")] = compare(&p.embed, e);
        out[format!("final_hidden_vs_{name}")] = compare(&p.final_hidden, f);
    }
    Ok(out)
}

/// Each visit's router and MoE on the oracle's MoE input, against the oracle's router logits,
/// experts and MoE output (no attention, no state: a component check).
fn check_moe(rf: &Reference, dir: &Path, id: &str) -> Result<Value, String> {
    let c = &rf.w.cfg;
    let (d, ne) = (c.hidden, c.n_experts);
    let ld = |k: &str| npy::read_f32(&dir.join(format!("{id}.{k}.npy"))).map(|x| x.1);
    let (x, rl, mo) = (ld("moe_in")?, ld("router_logits")?, ld("moe_out")?);
    let probe = load_json(&dir.join(format!("{id}.probe.json")))?;
    let mut rows = Vec::new();
    for (i, v) in c.visits().iter().enumerate() {
        let l = &rf.w.layers[v.layer];
        let xi = &x[i * d..(i + 1) * d];
        let (out, logits) = rf.moe(l, xi, usize::MAX, 0);
        let oe: Vec<usize> = probe["visits"][i]["experts"].as_array().ok_or("probe: no experts")?.iter().map(|e| e.as_u64().unwrap() as usize).collect();
        let mine = route(&logits, &l.router_bias, c.top_k, c.route_scale);
        let mut a: Vec<usize> = mine.iter().map(|x| x.0).collect();
        let mut b = oe.clone();
        a.sort();
        b.sort();
        let mut forced = Reference::new(Weights::new(rf.w.st, c.clone())?, rf.round);
        forced.force_routes.insert((usize::MAX, 0), oe.clone());
        let (fout, _) = forced.moe(l, xi, usize::MAX, 0);
        let row = json!({"visit": i + 1, "layer": v.layer, "router_logits_max_abs_diff": max_abs_diff(&logits, &rl[i * ne..(i + 1) * ne]),
            "experts_equal": a == b, "inkpot_experts": a, "oracle_experts": b,
            "moe_out_vs_oracle": compare(&out, &mo[i * d..(i + 1) * d]),
            "moe_out_with_oracle_experts_vs_oracle": compare(&fout, &mo[i * d..(i + 1) * d])});
        println!("visit {:2} layer {:2}: router logits max |Δ| {:.2e}; experts {}; MoE out rel {:.2e} (with the oracle's experts {:.2e})",
            i + 1, v.layer, row["router_logits_max_abs_diff"].as_f64().unwrap(), if a == b { "same" } else { "DIFFER" },
            row["moe_out_vs_oracle"]["rel_l2"].as_f64().unwrap(), row["moe_out_with_oracle_experts_vs_oracle"]["rel_l2"].as_f64().unwrap());
        rows.push(row);
    }
    Ok(Value::Array(rows))
}

pub fn run(a: &Args) -> Result<bool, String> {
    rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global().map_err(|e| e.to_string())?;
    let t_load = Instant::now();
    let st = SafeTensors::open(&a.model).map_err(|e| e.to_string())?;
    let mut meter = Some(Meter::start(st.map.as_ptr(), st.map.len(), a.abort_under));
    let cfg_path = a.config.clone().unwrap_or_else(|| a.model.parent().unwrap_or(Path::new(".")).join("config.json"));
    let mut cfg = TextConfig::load(&cfg_path)?;
    // W1: an edit, applied at load in private memory; none by default.
    let edit = a.edit.as_ref().map(|p| Edit::load(p)).transpose()?;
    if let Some(n) = edit.as_ref().and_then(|e| e.passes) {
        cfg.passes = n;
    }
    let w = match &edit {
        Some(e) => Weights::with_edit(&st, cfg.clone(), e)?,
        None => Weights::new(&st, cfg.clone())?,
    };
    let cartridge = match &a.cartridge {
        Some(p) => Some(crate::cartridge::Cartridge::load(p, &cfg)?),
        None => {
            if !a.knobs.is_empty() {
                return Err("--knob requires --cartridge <path>".into());
            }
            None
        }
    };
    let knob_overrides = crate::cartridge::parse_knob_flags(&a.knobs)?;
    let active_adapter = cartridge.as_ref().map(|c| c.activate(&knob_overrides)).transpose()?;
    let mut rf = Reference::new(w, a.round || a.oracle);
    if let Some(ad) = active_adapter {
        println!(
            "--cartridge {}: id {:?}, active_terms={}, variant_key={:#018x}, knobs={:?}",
            a.cartridge.as_ref().unwrap().display(),
            ad.character_id,
            ad.total_terms,
            ad.variant_key,
            ad.effective_knobs
        );
        rf.adapter = Some(ad);
    }
    rf.oracle_attention = a.oracle;
    // K1: --attn-tiled is also taken alone (before, refused without --attn-diag); bit-identical either way.
    if a.attn_tiled {
        if a.oracle {
            return Err("--attn-tiled has no --round oracle".into());
        }
        rf.attn_tiled = true;
    }
    let load_s = t_load.elapsed().as_secs_f64();
    if let Some(e) = &edit {
        println!("--edit {}: {} ({}), loaded in {load_s:.1} s: {}", e.spec.display(), e.label, e.kind, serde_json::to_string(&rf.w.edit_log).unwrap());
    }
    let several = a.prompts.len() > 1;
    if several && (a.force_routes.is_some() || a.load_routes.is_some() || a.check_moe.is_some() || a.activations.is_some()) {
        return Err("--force-routes, --load-routes, --check-moe and --activations take one --prompt".into());
    }
    if several && [&a.json, &a.dump_routes].iter().any(|p| p.as_ref().is_some_and(|p| !p.to_string_lossy().contains("{id}"))) {
        return Err("with several --prompt records, --json and --dump-routes need {id} in their paths".into());
    }
    if a.dump_dist.is_some() && !a.teacher_forced {
        return Err("--dump-dist needs --teacher-forced".into());
    }
    if let Some(p) = &a.force_routes {
        let probe = load_json(p)?;
        let pos = probe["position"].as_u64().ok_or("force-routes: no position")? as usize;
        for (i, v) in probe["visits"].as_array().ok_or("force-routes: no visits")?.iter().enumerate() {
            let e = v["experts"].as_array().ok_or("force-routes: no experts")?.iter().map(|x| x.as_u64().unwrap() as usize).collect();
            rf.force_routes.insert((i, pos), e);
        }
    }

    if let Some(p) = &a.load_routes {
        let r = crate::routes::Routes::load(p, cfg.visits().len(), cfg.top_k)?;
        let only = (!a.routes_at.is_empty()).then_some(a.routes_at.as_slice());
        rf.force_routes.extend(r.to_map(only));
    }
    if a.dump_routes.is_some() {
        rf.route_log = Some(std::sync::Mutex::new(crate::routes::Routes::default()));
    }
    // S0: the drafter, loaded once (its own file; the fold reads the target's head).
    let dst = a.draft.as_ref().map(|p| SafeTensors::open(p).map_err(|e| e.to_string())).transpose()?;
    let drafter = match (&dst, &a.draft) {
        (Some(dst), Some(p)) => {
            if a.round || a.oracle || !a.teacher_forced || a.ids.is_some() {
                return Err("--draft runs with --teacher-forced over --prompt records, unrounded (the taps are f32)".into());
            }
            let several_w = a.draft_window.len() > 1;
            if a.draft_out.as_ref().is_none_or(|o| several_w && !o.to_string_lossy().contains("{window}")) {
                return Err("--draft needs --draft-out <dir> ({window} in it with several --draft-window)".into());
            }
            let t = Instant::now();
            let text = std::fs::read_to_string(&cfg_path).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
            let dr = Drafter::load(dst, DraftConfig::from_json(&text)?, &rf, p)?;
            println!("--draft {}: sha256 {}, loaded and folded in {:.1} s; alpha {:?}", p.display(), dr.sha256, t.elapsed().as_secs_f64(), dr.alpha);
            Some(dr)
        }
        _ => None,
    };
    let jobs: Vec<Option<&PathBuf>> = if a.prompts.is_empty() { vec![None] } else { a.prompts.iter().map(Some).collect() };
    let mut ok = true;
    for prompt in jobs {
        let m = meter.take().unwrap_or_else(|| Meter::start(st.map.as_ptr(), st.map.len(), a.abort_under));
        ok &= run_one(a, &mut rf, &cfg, m, prompt, load_s, edit.as_ref(), drafter.as_ref())?;
    }
    Ok(ok)
}

fn window_name(w: Option<usize>) -> String {
    w.map_or("all".into(), |n| n.to_string())
}

/// Six significant digits (FORMAT.md §4).
fn sig6(x: f32) -> f64 {
    let v = x as f64;
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    let f = 10f64.powi(5 - v.abs().log10().floor() as i32);
    (v * f).round() / f
}

/// S0: the drafter over one teacher-forced record: the context from its taps, a block at every anchor
/// m = P − 1 + t (t = 0 … G − 1), one dump a window (FORMAT.md), the diagnostics and the oracle files.
#[allow(clippy::too_many_arguments)]
fn draft_record(a: &Args, rf: &Reference, dr: &Drafter, id: &str, rec: &Value, seq: &[u32], plen: usize, gids: &[u32], tf: &[Value], taps: &Taps, out: &mut Value) -> Result<(), String> {
    let g = gids.len();
    if tf.len() != g || tf.iter().enumerate().any(|(i, r)| r["position"].as_u64() != Some((plen - 1 + i) as u64)) {
        return Err(format!("{id}: --draft needs the {g} teacher-forced positions P-1 .. P+G-2"));
    }
    if taps.rows() != seq.len() {
        return Err(format!("{id}: {} tap rows for {} positions", taps.rows(), seq.len()));
    }
    let roles = rec["roles"].as_str().ok_or(format!("{id}: the record has no roles"))?;
    let group = rec["group"].as_str().unwrap_or("");
    let t0 = Instant::now();
    let cx = dr.context(taps);
    let ctx_s = t0.elapsed().as_secs_f64();
    let anchors: Vec<usize> = (0..g).map(|t| plen - 1 + t).collect();
    let refs: Vec<u64> = tf.iter().map(|r| r["argmax"].as_u64().unwrap()).collect();
    let mut runs: Vec<Value> = Vec::new();
    let mut done: Vec<(Option<usize>, Vec<super::draft::Proposal>)> = Vec::new();
    for (wi, &w) in a.draft_window.iter().enumerate() {
        let tw = Instant::now();
        // A window no anchor's context reaches gives the bits of every position: reuse that run.
        let max_ctx = *anchors.last().unwrap();
        let reuse = done.iter().find(|(o, _)| o.is_none_or(|n| n >= max_ctx) && w.is_none_or(|n| n >= max_ctx)).map(|x| x.1.clone());
        let mut batch_s = Vec::new();
        let props = match reuse {
            Some(p) => p,
            None => {
                let mut props = Vec::with_capacity(g);
                for chunk in anchors.chunks(a.draft_batch) {
                    let tb = Instant::now();
                    let trace: &[usize] = if wi == 0 && a.draft_oracle.is_some() { &a.draft_oracle_at } else { &[] };
                    let (p, traces) = dr.propose(rf, &cx, seq, chunk, w, trace);
                    batch_s.push(json!([chunk.len(), tb.elapsed().as_secs_f64()]));
                    props.extend(p);
                    if let Some(dir) = a.draft_oracle.as_ref().filter(|_| !traces.is_empty()) {
                        let (d, k, v, b) = (dr.cfg.hidden, dr.cfg.k(), dr.vocab, dr.cfg.block);
                        for tr in &traces {
                            let f = |s: &str| dir.join(format!("{id}.m{}.{s}.npy", tr.m));
                            npy::write_f32(&f("input"), &[b, d], &tr.input)?;
                            for (l, x) in tr.layers.iter().enumerate() {
                                npy::write_f32(&f(&format!("layer{l}")), &[b, d], x)?;
                            }
                            npy::write_f32(&f("hidden"), &[k, d], &tr.hidden)?;
                            npy::write_f32(&f("base"), &[k, v], &tr.base)?;
                            npy::write_f32(&f("steps"), &[k, v], &tr.steps)?;
                        }
                    }
                }
                props
            }
        };
        let wname = window_name(w);
        let dir = PathBuf::from(a.draft_out.as_ref().unwrap().to_string_lossy().replace("{window}", &wname));
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let header = json!({"format": "inkpot-draft-dump/1", "proposer": "mtp", "proposer_sha256": dr.sha256, "record": id, "set": a.draft_set,
            "group": group, "prompt_ids": &seq[..plen], "gen_ids": gids, "roles": roles, "k": dr.cfg.k(),
            "window": w.map_or(json!("all"), |n| json!(n)),
            "q_def": "softmax over the 200,058 unpadded ids of the Markov step's softcapped logits (base + fold bias, softcap 30), at the chosen (argmax) id",
            "inkpot_commit": a.draft_commit,
            "notes": format!("inkpot ref --teacher-forced --draft (S0, reference/draft.rs, f32; omlx's 8-bit layers off, fold in f32), threads {}, chunk {}, draft batch {}", a.threads, a.chunk, a.draft_batch)});
        let mut body = serde_json::to_string(&header).unwrap();
        body.push('\n');
        for (t, p) in props.iter().enumerate() {
            body.push_str(&serde_json::to_string(&json!({"t": t, "d": p.d, "q": p.q.iter().map(|&x| sig6(x)).collect::<Vec<_>>(), "ref": refs[t]})).unwrap());
            body.push('\n');
        }
        let path = dir.join(format!("{id}.jsonl"));
        std::fs::write(&path, body).map_err(|e| format!("{}: {e}", path.display()))?;
        let draft_s = tw.elapsed().as_secs_f64();
        let first = props.iter().enumerate().filter(|(t, p)| p.d[0] == gids[*t]).count();
        println!("{id}: --draft window {wname}: {g} anchors in {draft_s:.1} s (context {ctx_s:.1} s); first draft right at {first} of {g}; to {}", path.display());
        let disagree: Vec<Value> = tf.iter().enumerate().filter(|(t, r)| r["argmax"].as_u64() != Some(gids[*t] as u64))
            .map(|(t, r)| json!({"t": t, "position": plen - 1 + t, "text": gids[t], "ref": r["argmax"], "ref_top2": r["top2"], "margin": r["margin"], "logit_of_text": r["logit_of_target"]})).collect();
        let run = json!({"window": wname, "anchors": g, "context_s": ctx_s, "draft_s": draft_s, "reused": batch_s.is_empty(), "batch_s": batch_s,
            "first_draft_right": first, "ref_disagrees": disagree.len()});
        if let Some(dd) = &a.draft_diag {
            let dd = PathBuf::from(dd.to_string_lossy().replace("{window}", &wname));
            std::fs::create_dir_all(&dd).map_err(|e| format!("{}: {e}", dd.display()))?;
            let diag = json!({"record": id, "window": wname, "prompt_len": plen, "run": run, "ref_disagrees": disagree,
                "step_margin": props.iter().map(|p| p.margin.iter().map(|&x| sig6(x)).collect::<Vec<_>>()).collect::<Vec<_>>()});
            let p = dd.join(format!("{id}.diag.json"));
            std::fs::write(&p, serde_json::to_string(&diag).unwrap()).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        runs.push(run);
        done.push((w, props));
    }
    if let Some(dir) = &a.draft_oracle {
        npy::write_f32(&dir.join(format!("{id}.taps.npy")), &[taps.rows(), super::taps::SLOTS, taps.hidden], &taps.data)?;
        let at: Vec<Value> = a.draft_oracle_at.iter().filter_map(|&m| anchors.iter().position(|&x| x == m).map(|t| (m, t))).map(|(m, t)| {
            let p = &done[0].1[t];
            json!({"m": m, "t": t, "anchor": seq[m], "d": p.d, "q": p.q, "margin": p.margin, "text": &gids[t..(t + 7).min(g)]})
        }).collect();
        let o = json!({"record": id, "seq": seq, "prompt_len": plen, "window": window_name(a.draft_window[0]), "anchors": at, "drafter": dr.summary()});
        let p = dir.join(format!("{id}.oracle.json"));
        std::fs::write(&p, serde_json::to_string(&o).unwrap()).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    out["draft"] = json!({"file": a.draft.as_ref().map(|p| p.display().to_string()), "sha256": dr.sha256, "runs": runs});
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_one(a: &Args, rf: &mut Reference, cfg: &TextConfig, meter: Meter, prompt_file: Option<&PathBuf>, load_s: f64, edit: Option<&Edit>, draft: Option<&Drafter>) -> Result<bool, String> {
    let cfg = cfg.clone();
    if let Some(log) = &rf.route_log {
        *log.lock().unwrap() = crate::routes::Routes::default();
    }
    let oracle = prompt_file.map(|p| load_json(p)).transpose()?;
    let odir = prompt_file.and_then(|p| p.parent()).unwrap_or(Path::new(".")).to_path_buf();
    let id = oracle.as_ref().and_then(|o| o["id"].as_str()).unwrap_or("ids").to_string();
    let prompt: Vec<u32> = match (&a.ids, &oracle) {
        (Some(ids), _) => ids.clone(),
        (None, Some(o)) => ids_of(o, "prompt_ids")?,
        (None, None) => return Err("give --prompt <oracle record> or --ids".into()),
    };
    let ogen = oracle.as_ref().map(|o| ids_of(o, "gen_ids")).transpose()?;
    if prompt.is_empty() {
        return Err("empty prompt".into());
    }
    if let Some(&bad) = prompt.iter().find(|&&t| t as usize >= cfg.vocab) {
        return Err(format!("token {bad} is outside the vocabulary"));
    }
    if a.teacher_forced && a.generate.is_some() {
        return Err("--teacher-forced and --generate are separate runs".into());
    }
    // Teacher-forced: with an oracle record, over its prompt and its tokens, scoring the 64
    // predictions against them; with --ids, over the given ids, scoring every position against the
    // next given id.
    let mut seq = prompt.clone();
    let plen = prompt.len();
    let from_oracle = a.teacher_forced && a.ids.is_none();
    if from_oracle {
        let g = ogen.as_ref().ok_or("--teacher-forced needs --prompt with gen_ids, or --ids")?;
        seq.extend_from_slice(&g[..g.len() - 1]);
    }
    let tf_from = if from_oracle { plen - 1 } else { 0 };
    let target = |p: usize| -> Option<usize> {
        if from_oracle { Some(ogen.as_ref().unwrap()[p + 1 - plen] as usize) } else { seq.get(p + 1).map(|&t| t as usize) }
    };
    // Positions whose logits are needed: the teacher-forced predictions, --logits-at, the last for --generate.
    let need = |p: usize| (a.teacher_forced && p >= tf_from) || a.logits_at.contains(&p) || (a.generate.is_some() && p + 1 == seq.len());
    let saved: Vec<Value> = oracle.as_ref().and_then(|o| o["logits"].as_array().cloned()).unwrap_or_default();
    let saved_at = |p: usize| saved.iter().find(|s| s["seq_position"].as_u64() == Some(p as u64));
    let act = a.activations.as_ref().map(|p| load_json(p)).transpose()?;
    let act_dir = a.activations.as_ref().and_then(|p| p.parent()).unwrap_or(Path::new(".")).to_path_buf();
    let uv = cfg.unpadded_vocab;
    if let Some(dir) = &a.check_moe {
        let rows = check_moe(rf, dir, &id)?;
        let out = json!({"prompt": id, "round": a.round, "check_moe": rows, "memory": meter.finish()});
        if let Some(p) = &a.json {
            std::fs::write(p, serde_json::to_string_pretty(&out).unwrap()).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        return Ok(true);
    }

    if let Some(dir) = &a.attn_diag {
        if a.oracle {
            return Err("--attn-diag has no --round oracle".into());
        }
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let p = dir.join(format!("{id}.attn.jsonl"));
        let f = std::fs::File::create(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let full = cfg.visits().iter().position(|v| !cfg.local[v.layer]).ok_or("no full-attention layer")?;
        let l = &rf.w.layers[cfg.visits()[full].layer];
        rf.attn_diag = Some(super::attn_diag::AttnDiag::new(
            Box::new(std::io::BufWriter::with_capacity(1 << 20, f)),
            &id,
            cfg.visits().len(),
            plen,
            seq.len(),
            a.attn_diag_every,
            a.attn_diag_tail,
            1024,
            l.rel_len,
            l.heads,
            l.kv_heads,
            l.head_dim,
        ));
        rf.attn_tiled = a.attn_tiled;
    }
    let mut out = json!({
        "model": a.model.display().to_string(), "prompt": id, "round": if a.oracle { "oracle (bf16 + the oracle's prefill attention and chunks; diagnostic)" } else if a.round { "bf16" } else { "none (f32)" },
        "threads": a.threads, "chunk": a.chunk, "prompt_len": plen, "seq_len": seq.len(), "load_s": load_s,
        "forced_routes": a.force_routes.as_ref().map(|p| p.display().to_string()),
        "loaded_routes": a.load_routes.as_ref().map(|p| p.display().to_string()), "routes_at": a.routes_at,
    });
    if let Some(e) = edit {
        out["edit"] = e.summary();
        out["edit_log"] = json!(rf.w.edit_log);
        out["passes"] = json!(cfg.passes);
    }
    if let Some(ad) = &rf.adapter {
        out["cartridge"] = json!({
            "path": a.cartridge.as_ref().map(|p| p.display().to_string()),
            "id": ad.character_id,
            "active_terms": ad.total_terms,
            "variant_key": format!("{:#018x}", ad.variant_key),
            "knobs": ad.effective_knobs,
        });
    }
    // K1: the paste plan, if any.
    let plan = match &a.paste {
        None => None,
        Some(p) => {
            if !from_oracle || a.oracle || a.generate.is_some() || a.stream_at.is_some() || !a.logits_at.is_empty() || draft.is_some()
                || a.attn_diag.is_some() || !rf.force_routes.is_empty() || a.dump_routes.is_some()
            {
                return Err("--paste runs with --teacher-forced over a --prompt record, without --round oracle, --generate, --stream-at, \
                    --logits-at, --draft, --attn-diag and routes".into());
            }
            let pf = fill(p, &id);
            let v = load_json(&pf)?;
            let segs = super::paste::load_plan(&v, plen, cfg.vocab).map_err(|e| format!("{}: {e}", pf.display()))?;
            out["paste"] = json!({"plan": pf.display().to_string(), "label": v["label"], "segments": segs.len(),
                "pasted_positions": segs.iter().map(|g| g.end - g.paste_at()).sum::<usize>(), "runs": []});
            Some(segs)
        }
    };
    if a.free_gen.is_some() && (!from_oracle || a.oracle || draft.is_some()) {
        return Err("--free-gen runs with --teacher-forced over a --prompt record, without --round oracle and --draft".into());
    }
    let mut seg_next = 0;
    let mut free_from: Option<super::forward::Session> = None;
    let mut dist = a.dump_dist.as_ref().map(|_| crate::dist::DistDump::new(plen));
    let mut tf = Vec::new();
    let mut saved_cmp = Vec::new();
    let mut logits_out = Vec::new();
    let mut probe_out = Value::Null;
    let mut last_logits: Option<Vec<f32>> = None;

    let mut s = rf.session();
    if draft.is_some() {
        if !from_oracle {
            return Err("--draft needs a --prompt record with gen_ids".into());
        }
        s.taps = Some(Taps::inkling2(cfg.hidden));
    }
    let t0 = Instant::now();
    let mut at = 0;
    let mut chunk_s = Vec::new();
    while at < seq.len() {
        let tc = Instant::now();
        // K1: at a span's paste point, its cartridge (computed now, in a session of its own) is seeded
        // and the span skipped.
        if let Some(g) = plan.as_ref().and_then(|p| p.get(seg_next)).filter(|g| g.paste_at() == at) {
            let span = g.ids.clone().unwrap_or_else(|| seq[g.start..g.end].to_vec());
            let mut cart = super::paste::Cartridge::compute(rf, &g.prefix, &span, g.recompute, a.chunk, g.tau_offset);
            if g.half {
                cart.round_half();
            }
            cart.seed(&mut s);
            let (kvb, convb) = cart.half_bytes();
            let digest = cart.digest();
            out["paste"]["runs"].as_array_mut().unwrap().push(json!({"label": g.label, "start": g.start, "end": g.end, "n": g.end - g.start,
                "prefix": g.prefix.len(), "recompute": g.recompute, "half": g.half, "other_ids": g.ids.is_some(), "tau_offset": g.tau_offset,
                "digest": digest, "half_bytes_kv": kvb, "half_bytes_conv": convb, "s": tc.elapsed().as_secs_f64()}));
            println!("{id}: pasted [{}, {}) ({}, prefix {}, recompute {}, half {}, tau_offset {}, digest {digest}) in {:.1} s", g.start, g.end, g.label,
                g.prefix.len(), g.recompute, g.half, g.tau_offset, tc.elapsed().as_secs_f64());
            seg_next += 1;
            at = g.end;
            continue;
        }
        // The oracle's generate_step: the prompt but its last token in chunks of 2,048, then one at a time.
        let mut n = if a.oracle {
            if at + 1 < plen { 2048.min(plen - 1 - at) } else { 1 }
        } else {
            a.chunk.min(seq.len() - at)
        };
        if let Some(g) = plan.as_ref().and_then(|p| p.get(seg_next)) {
            n = n.min(g.paste_at() - at);
        }
        // K2: --free-gen starts from the session at the prompt's end: a chunk ends there, and the session is kept.
        if a.free_gen.is_some() {
            if at < plen {
                n = n.min(plen - at);
            } else if at == plen && free_from.is_none() {
                free_from = Some(s.clone());
            }
        }
        let probe = a.stream_at.filter(|&p| p >= at && p < at + n).map(|p| p - at);
        let (hid, pr) = rf.forward(&mut s, &seq[at..at + n], probe);
        if let Some(p) = pr {
            let pos = at + p.index;
            if let Some(dir) = &a.out_dir {
                let stream: Vec<f32> = p.stream.concat();
                npy::write_f32(&dir.join(format!("{id}.stream.p{pos}.npy")), &[p.stream.len(), cfg.hidden], &stream)?;
                npy::write_f32(&dir.join(format!("{id}.embed.p{pos}.npy")), &[cfg.hidden], &p.embed)?;
                npy::write_f32(&dir.join(format!("{id}.final_hidden.p{pos}.npy")), &[cfg.hidden], &p.final_hidden)?;
            }
            probe_out = probe_json(&cfg, &p, pos, act.as_ref().map(|v| (v, act_dir.as_path())))?;
        }
        let rows: Vec<usize> = (at..at + n).filter(|&p| need(p)).collect();
        if !rows.is_empty() {
            let d = cfg.hidden;
            let h: Vec<f32> = rows.iter().flat_map(|&p| hid[(p - at) * d..(p - at + 1) * d].iter().copied()).collect();
            let lg = rf.logits(&h);
            for (i, &p) in rows.iter().enumerate() {
                let l = &lg[i * uv..(i + 1) * uv];
                let ((i1, v1), (i2, v2)) = top2(l);
                if a.teacher_forced && p >= tf_from {
                    let want = target(p);
                    let mut r = json!({"position": p, "argmax": i1, "top2": [[i1, v1], [i2, v2]], "margin": v1 - v2,
                        "target": want, "match": want.map(|w| w == i1), "logit_of_target": want.map(|w| l[w])});
                    if from_oracle {
                        let w = want.unwrap();
                        r["gen_index"] = json!(p + 1 - plen);
                        r["oracle_token"] = json!(w);
                        r["logit_of_oracle_token"] = json!(l[w]);
                    }
                    if let (Some(dd), Some(w)) = (dist.as_mut(), want) {
                        dd.push(p, l, w)?;
                    }
                    tf.push(r);
                }
                if let Some(sv) = saved_at(p) {
                    let (_, o) = npy::read_f32(&odir.join(sv["file"].as_str().unwrap_or("")))?;
                    let ((o1, w1), (o2, w2)) = top2(&o);
                    saved_cmp.push(json!({"gen_index": sv["gen_index"], "position": p, "max_abs_diff": max_abs_diff(l, &o),
                        "oracle_top2": [[o1, w1], [o2, w2]], "oracle_margin": w1 - w2, "top2": [[i1, v1], [i2, v2]], "argmax_matches_oracle": i1 == o1}));
                }
                if a.logits_at.contains(&p) {
                    if let Some(dir) = &a.out_dir {
                        npy::write_f32(&dir.join(format!("{id}.logits.p{p}.npy")), &[uv], l)?;
                    }
                    logits_out.push(json!({"position": p, "top2": [[i1, v1], [i2, v2]]}));
                }
                if p + 1 == seq.len() {
                    last_logits = Some(l.to_vec());
                }
            }
        }
        chunk_s.push(tc.elapsed().as_secs_f64());
        at += n;
    }
    let prefill_s = t0.elapsed().as_secs_f64();
    if let (Some(dir), Some(dd)) = (&a.dump_dist, &dist) {
        dd.write(&dir.join(format!("{id}.dist")))?;
        println!("{id}: --dump-dist: {} positions to {}/{id}.dist", dd.len(), dir.display());
    }
    out["prefill"] = json!({"tokens": seq.len(), "s": prefill_s, "tok_s": seq.len() as f64 / prefill_s,
        "logit_rows": (0..seq.len()).filter(|&p| need(p)).count(), "chunk_s": chunk_s});
    if let (Some(dr), Some(taps)) = (draft, s.taps.take()) {
        draft_record(a, rf, dr, &id, oracle.as_ref().unwrap(), &seq, plen, ogen.as_ref().unwrap(), &tf, &taps, &mut out)?;
    }

    // K2: the greedy ids from the prompt's end (`Args::free_gen`).
    if let Some(n) = a.free_gen {
        let g = ogen.as_ref().unwrap();
        let tg = Instant::now();
        let d = tf.iter().find(|r| r["match"].as_bool() == Some(false)).map(|r| r["gen_index"].as_u64().unwrap() as usize);
        let mut forked;
        let (mut generated, gs) = match d {
            // The record's ids up to d, then the teacher-forced argmax there, from the session at the prompt's end.
            Some(d) => {
                forked = free_from.take().ok_or("--free-gen: no session at the prompt's end")?;
                if d > 0 {
                    rf.forward(&mut forked, &g[..d], None);
                }
                let mut ids = g[..d].to_vec();
                ids.push(tf[d]["argmax"].as_u64().unwrap() as u32);
                (ids, &mut forked)
            }
            // The record's ids throughout: `s` has run all but the last of them.
            None => (g.to_vec(), &mut s),
        };
        let from_record = generated.len() - d.map_or(0, |_| 1);
        while generated.len() < n && *generated.last().unwrap() != FREE_STOP {
            let (hid, _) = rf.forward(gs, &[*generated.last().unwrap()], None);
            generated.push(top2(&rf.logits(&hid)).0.0 as u32);
        }
        generated.truncate(n);
        if let Some(i) = generated.iter().position(|&t| t == FREE_STOP) {
            generated.truncate(i + 1);
        }
        let first_diff = g.iter().zip(&generated).position(|(x, y)| x != y);
        let secs = tg.elapsed().as_secs_f64();
        println!("{id}: --free-gen: {} ids ({} the record's; first difference from the record at {first_diff:?}{}) in {secs:.1} s", generated.len(),
            from_record.min(generated.len()), if generated.last() == Some(&FREE_STOP) { "; stopped at the end of sampling" } else { "" });
        out["free_gen"] = json!({"ids": generated, "max": n, "from_record": from_record.min(generated.len()), "record_len": g.len(),
            "first_difference": first_diff, "stopped": generated.last() == Some(&FREE_STOP), "s": secs});
    }

    if let Some(n) = a.generate {
        let mut generated = vec![top2(last_logits.as_ref().unwrap()).0.0 as u32];
        let mut times = Vec::new();
        while generated.len() < n {
            let td = Instant::now();
            let (hid, _) = rf.forward(&mut s, &[*generated.last().unwrap()], None);
            let l = rf.logits(&hid);
            generated.push(top2(&l).0.0 as u32);
            times.push(td.elapsed().as_secs_f64());
        }
        let mut sorted = times.clone();
        sorted.sort_by(f64::total_cmp);
        let med = sorted.get(sorted.len() / 2).copied().unwrap_or(f64::NAN);
        let total: f64 = times.iter().sum();
        let first_diff = ogen.as_ref().and_then(|g| g.iter().zip(&generated).position(|(x, y)| x != y));
        println!("{id}: generated {:?}", generated);
        out["generate"] = json!({"ids": generated, "oracle_ids_identical": ogen.as_ref().map(|g| g.len() >= generated.len() && first_diff.is_none()),
            "first_difference": first_diff, "decode_steps": times.len(), "decode_tok_s_median": 1.0 / med,
            "decode_tok_s_mean": times.len() as f64 / total, "step_s": times, "ttft_s": prefill_s,
            "prefill_tok_s": plen as f64 / prefill_s});
    }
    if a.teacher_forced {
        let matches = tf.iter().filter(|r| r["match"].as_bool() == Some(true)).count();
        let mism: Vec<Value> = tf
            .iter()
            .filter(|r| r["match"].as_bool() == Some(false))
            .map(|r| {
                let p = r["position"].as_u64().unwrap() as usize;
                let sv = saved_cmp.iter().find(|s| s["position"].as_u64() == Some(p as u64));
                let (margin, src) = match sv {
                    Some(s) => (s["oracle_margin"].as_f64().unwrap(), "oracle"),
                    None => (r["margin"].as_f64().unwrap(), "inkpot"),
                };
                json!({"position": p, "gen_index": r["gen_index"], "oracle_token": r["oracle_token"], "target": r["target"], "inkpot_token": r["argmax"],
                    "inkpot_top2": r["top2"], "inkpot_logit_of_oracle_token": r["logit_of_oracle_token"],
                    "margin": margin, "margin_from": src, "near_tie": margin < 0.05, "oracle_top2": sv.map(|s| s["oracle_top2"].clone())})
            })
            .collect();
        let scored = tf.iter().filter(|r| r["match"].is_boolean()).count();
        let what = if from_oracle { "the oracle" } else { "the next given id" };
        println!("{id}: teacher-forced argmax matches {what} at {matches} of {scored} positions");
        out["teacher_forced"] = json!({"positions": tf.len(), "scored": scored, "against": what, "matches": matches, "mismatches": mism, "per_position": tf});
    }
    if !saved_cmp.is_empty() {
        for s in &saved_cmp {
            println!("{id}: logits at gen {} (position {}): max |Δ| {:.4}", s["gen_index"], s["position"], s["max_abs_diff"].as_f64().unwrap());
        }
        out["saved_logits"] = Value::Array(saved_cmp);
    }
    if !logits_out.is_empty() {
        out["logits_at"] = Value::Array(logits_out);
    }
    if !probe_out.is_null() {
        if let Some(vs) = probe_out["visits"].as_array() {
            for v in vs {
                if let Some(g) = v.get("vs_generate_path") {
                    let same = match v["oracle_experts_same"].as_bool() {
                        Some(true) => "same experts",
                        Some(false) => "EXPERTS DIFFER",
                        None => "",
                    };
                    let tap = |k: &str| v.get(format!("{k}_vs_oracle")).and_then(|x| x["rel_l2"].as_f64());
                    let taps = match (tap("attn_out"), tap("moe_in"), tap("moe_out")) {
                        (Some(a), Some(b), Some(c)) => format!("  attn {a:.2e} moe_in {b:.2e} moe_out {c:.2e}"),
                        _ => String::new(),
                    };
                    println!("visit {:2} layer {:2} pass {}: max |Δ| {:.4}  rel {:.2e}  (oracle's own two paths {:.4})  router gap 8/9 {:.2e} {same}{taps}", v["visit"], v["layer"], v["pass"],
                        g["max_abs_diff"].as_f64().unwrap(), g["rel_l2"].as_f64().unwrap(), v["oracle_generate_vs_full_max_abs"].as_f64().unwrap_or(f64::NAN),
                        v["router_gap_k_k1"].as_f64().unwrap());
                }
            }
        }
        out["stream"] = probe_out;
    }
    if let (Some(p), Some(log)) = (&a.dump_routes, &rf.route_log) {
        let src = format!("inkpot ref ({}) {id}", if a.round { "bf16" } else { "f32" });
        log.lock().unwrap().save(&fill(p, &id), &src, cfg.visits().len(), cfg.top_k)?;
    }
    if let (Some(dir), Some(dg)) = (&a.attn_diag, &rf.attn_diag) {
        let mut meta = dg.finish()?;
        meta["attn_tiled"] = json!(a.attn_tiled);
        meta["chunk"] = json!(a.chunk);
        meta["threads"] = json!(a.threads);
        meta["prefill_s"] = json!(prefill_s);
        let p = dir.join(format!("{id}.attn-meta.json"));
        std::fs::write(&p, serde_json::to_string_pretty(&meta).unwrap()).map_err(|e| format!("{}: {e}", p.display()))?;
        println!("{id}: attention records: {} heads, {} groups; records with exact zeros {}; skipped over ε {}", meta["head_records"], meta["group_records"],
            meta["records_with_exact_zeros"], meta["skipped_over_eps_records"]);
    }
    let (kv_held, kv_alloc) = s.kv_bytes();
    out["kv_cache_bytes_held"] = json!(kv_held);
    out["kv_cache_bytes_allocated"] = json!(kv_alloc);
    out["memory"] = meter.finish();
    let m = &out["memory"];
    println!("{id}: prefill {} tok in {prefill_s:.2} s; memory: footprint peak {} GiB, weights resident {} GiB, lowest free {} %",
        seq.len(), m["phys_footprint_peak_gib"], m["weights_resident_gib_end"], m["memory_free_pct_lowest"]);
    if let Some(p) = &a.json {
        let p = fill(p, &id);
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        std::fs::write(&p, serde_json::to_string_pretty(&out).unwrap()).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(true)
}
