//! `inkpot draft2`: diagnostic proofs and benchmarks for the DFlash2 draft on the GPU:
//! - `taps` (C0): the engine's taps of one decode position, to compare with `inkpot run --stream-at`'s dump;
//! - `cmp` (C1): the port (`reference/dflash2.rs`, on the CPU) and the Metal draft on IDENTICAL taps (the engine's,
//!   from one teacher-forced pass), block by block: the first proposal, the chain, and the port's margin where they
//!   differ;
//! - `accept` (C2): records teacher-forced through the engine with the taps on and the Metal draft at every generated
//!   position, written as `scripts/score/FORMAT.md` dumps (`inkpot-draft-dump/1`, proposer `dflash2`), with each
//!   cycle's GPU time;
//! - `time` (C3): cycles on a real stream (plain greedy decode, the taps on): the push of k committed rows, the block,
//!   the head and the chain, GPU ms a cycle by k.
//!
//! Nothing here changes the engine's default path: the taps are on only in this command's sessions.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value, json};

use super::Dflash2;
use crate::gpu::engine::{Engine, KvFormat, Session};
use crate::gpu::prefill::Prefill;
use crate::reference::cmd::{ids_of, load_json, top2};
use crate::reference::config::TextConfig;
use crate::reference::dflash2::{Draft, DraftConfig, Proposal};
use crate::reference::forward::Reference;
use crate::reference::weights::Weights;
use crate::safetensors::SafeTensors;

pub const USAGE: &str = "\
usage:
  inkpot draft2 taps   <model.safetensors> --prompt <a.json> --at P --out-dir <dir> [common]
  inkpot draft2 gen    <model.safetensors> --prompt <a.json> --generate 64 --taps 0|1 --json <out> [common]
  inkpot draft2 cmp    <model.safetensors> --draft2 <DFlash2 model.safetensors> --prompt <a.json,…> --json <out>
                       [--every K] [--batch 32] [--threads 8] [common]
  inkpot draft2 accept <model.safetensors> --draft2 <file> --prompt <a.json,…> --out-dir <dir> [--json <out>]
                       [--prefill batched|decode] [--set screen] [--commit <sha>] [--draft2-sha256 <hex>] [common]
  inkpot draft2 time   <model.safetensors> --draft2 <file> --prompt <a.json> --cycles 60 --rows 1,4,8 [--profile 1] [--json <out>] [common]
  common: [--pack <f.inkpack>] [--kv f32|half] [--chunk 512] [--config <config.json>] [--draft2-config <config.json>]
      DFlash2 GPU diagnostic runner. taps: prefill 0..P with the taps on, decode position P, write
      <id>.taps.p<P>.npy [4, hidden] (and the prefill's own row P-1, <id>.taps_pf.p<P-1>.npy). cmp: the CPU port and
      the Metal draft on the same taps (the engine's, the record teacher-forced), every K-th generated position.
      accept: the Metal draft at every generated position of each record, the engine teacher-forced (the prompt by
      batched prefill, or decode steps; the generated positions by decode steps), <dir>/<id>.jsonl in FORMAT.md's
      format. time: the cycle's GPU time on a real greedy stream, the push of k rows for each k of --rows in turn.
      gen: greedy decode with the taps on or off (C0's on/off check): every step's id and top two (ids, f32 bits).
";

struct Opts {
    mode: String,
    model: PathBuf,
    named: Vec<(String, Option<String>)>,
}

impl Opts {
    fn get(&self, n: &str) -> Option<&str> {
        self.named.iter().rev().find(|x| x.0 == n).and_then(|x| x.1.as_deref())
    }
    fn usize(&self, n: &str, dflt: usize) -> Result<usize, String> {
        self.get(n).map_or(Ok(dflt), |v| v.parse().map_err(|_| format!("--{n} takes a number, not {v:?}")))
    }
    fn path(&self, n: &str) -> Option<PathBuf> {
        self.get(n).map(PathBuf::from)
    }
    fn need(&self, n: &str) -> Result<&str, String> {
        self.get(n).ok_or(format!("draft2 {}: --{n} is required\n{USAGE}", self.mode))
    }
}

pub fn cli(args: &[String]) -> Result<bool, String> {
    if args.is_empty() || args.iter().any(|x| x == "--help" || x == "-h") {
        print!("{USAGE}");
        return Ok(args.len() <= 1);
    }
    let (mut pos, mut named) = (Vec::new(), Vec::new());
    let mut it = args.iter();
    while let Some(x) = it.next() {
        match x.strip_prefix("--") {
            Some(n) => named.push((n.to_string(), Some(it.next().ok_or(format!("--{n} needs a value"))?.clone()))),
            None => pos.push(x.clone()),
        }
    }
    let [mode, model] = pos.as_slice() else { return Err(format!("draft2 takes a mode and the model file\n{USAGE}")) };
    let o = Opts { mode: mode.clone(), model: PathBuf::from(model), named };
    let threads = o.usize("threads", 8)?;
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().map_err(|e| e.to_string())?;
    let t_load = Instant::now();
    let st = SafeTensors::open(&o.model).map_err(|e| e.to_string())?;
    let cfg_path = o.path("config").unwrap_or_else(|| o.model.parent().unwrap_or(Path::new(".")).join("config.json"));
    let cfg = TextConfig::load(&cfg_path)?;
    let pack = o.get("pack").map(|p| crate::pack::Pack::open(Path::new(p))).transpose()?;
    let src = pack.as_ref().map(|p| p as &dyn crate::reference::weights::Bf16Source);
    let rw = Weights::with_source_edit(&st, cfg.clone(), src, None)?;
    let kv = KvFormat::parse(o.get("kv").unwrap_or("f32"))?;
    let eng = Engine::with_pack(&st, &rw, kv, pack.as_ref())?;
    let pf = eng.prefiller(o.usize("chunk", 512)?, 1)?;
    println!("draft2 {}: engine loaded in {:.1} s (kv {}, pack {}, MSL {:.2} s)", o.mode, t_load.elapsed().as_secs_f64(), kv.name(), pack.is_some(), eng.msl_compile_s);
    let prompts: Vec<PathBuf> = o.need("prompt")?.split(',').filter(|s| !s.is_empty()).map(PathBuf::from).collect();
    if o.mode == "taps" {
        return taps(&o, &eng, &pf, &prompts);
    }
    if o.mode == "gen" {
        return greedy(&o, &eng, &pf, &prompts);
    }
    let (dst, dcfg) = super::open(Path::new(o.need("draft2")?), o.path("draft2-config").as_deref())?;
    let t1 = Instant::now();
    let mut d2 = Dflash2::new(&eng, &dst, dcfg.clone())?;
    println!("draft2 {}: the draft on the GPU in {:.1} s (MSL {:.2} s), {:.1} MB of buffers", o.mode, t1.elapsed().as_secs_f64(), d2.msl_compile_s, d2.buffer_bytes() as f64 / 1e6);
    match o.mode.as_str() {
        "cmp" => cmp(&o, &st, &cfg, &eng, &pf, &mut d2, &dst, &dcfg, &prompts),
        "accept" => accept(&o, &eng, &pf, &mut d2, &dst, &prompts),
        "time" => time(&o, &eng, &pf, &mut d2, &prompts),
        m => Err(format!("draft2: no mode {m:?}\n{USAGE}")),
    }
}

/// A record: (id, prompt ids, generated ids, the record).
fn record(p: &Path) -> Result<(String, Vec<u32>, Vec<u32>, Value), String> {
    let r = load_json(p)?;
    let id = r["id"].as_str().unwrap_or("prompt").to_string();
    let prompt = ids_of(&r, "prompt_ids")?;
    let gen_ids = if r.get("gen_ids").is_some() { ids_of(&r, "gen_ids")? } else { Vec::new() };
    Ok((id, prompt, gen_ids, r))
}

fn write_json(p: &Path, v: &Value) -> Result<(), String> {
    std::fs::write(p, serde_json::to_string_pretty(v).unwrap()).map_err(|e| format!("{}: {e}", p.display()))
}

/// Positions `from..to` of `seq` through the engine with the taps on: batched prefill chunks.
fn prefill_to(eng: &Engine, pf: &Prefill, s: &mut Session, seq: &[u32], to: usize) -> Result<f64, String> {
    let mut wall = 0.0;
    while s.pos < to {
        let end = (s.pos + pf.plan.chunk).min(to);
        let st = eng.prefill(pf, s, &seq[s.pos..end], None, false)?;
        wall += st.wall_s;
    }
    Ok(wall)
}

fn median(v: &[f64]) -> f64 {
    let mut x = v.to_vec();
    x.sort_by(f64::total_cmp);
    if x.is_empty() { f64::NAN } else { x[x.len() / 2] }
}

// ---------------------------------------------------------------------------------------------
// C0: the taps of one decode position.

fn taps(o: &Opts, eng: &Engine, pf: &Prefill, prompts: &[PathBuf]) -> Result<bool, String> {
    let at = o.usize("at", usize::MAX)?;
    let dir = PathBuf::from(o.need("out-dir")?);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let d = eng.cfg.hidden;
    for p in prompts {
        let (id, prompt, gen_ids, _) = record(p)?;
        let mut seq = prompt.clone();
        seq.extend_from_slice(&gen_ids);
        let at = if at == usize::MAX { prompt.len() - 1 } else { at };
        if at >= seq.len() {
            return Err(format!("{id}: --at {at} is past its {} ids", seq.len()));
        }
        let mut s = eng.session(at + 2)?;
        eng.taps_on(&mut s, crate::gpu::engine::TAPS_RING)?;
        prefill_to(eng, pf, &mut s, &seq, at)?;
        let st = eng.step(&mut s, seq[at], true, false)?;
        let row = s.taps_rows(at, 1)?;
        crate::npy::write_f32(&dir.join(format!("{id}.taps.p{at}.npy")), &[4, d], &row)?;
        if at > 0 {
            crate::npy::write_f32(&dir.join(format!("{id}.taps_pf.p{}.npy", at - 1)), &[4, d], &s.taps_rows(at - 1, 1)?)?;
        }
        println!("{id}: taps of decode position {at} (argmax {:?}) to {}", st.argmax, dir.display());
    }
    Ok(true)
}

/// Greedy decode from each prompt (the prompt but its last id by batched prefill, then decode steps), the taps on or
/// off: every step's id and top two (id, f32 bits).
fn greedy(o: &Opts, eng: &Engine, pf: &Prefill, prompts: &[PathBuf]) -> Result<bool, String> {
    let n = o.usize("generate", 64)?;
    let on = o.usize("taps", 0)? == 1;
    let mut out = Vec::new();
    for p in prompts {
        let (id, prompt, _, _) = record(p)?;
        let plen = prompt.len();
        let mut s = eng.session(plen + n + 1)?;
        if on {
            eng.taps_on(&mut s, crate::gpu::engine::TAPS_RING)?;
        }
        prefill_to(eng, pf, &mut s, &prompt, plen - 1)?;
        let mut tok = prompt[plen - 1];
        let (mut ids, mut tops) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let st = eng.step(&mut s, tok, true, false)?;
            let ((i1, v1), (i2, v2)) = top2(eng.logits());
            tok = st.argmax.unwrap().0;
            if tok as usize != i1 {
                return Err(format!("{id}: the GPU argmax {tok} is not the logits' {i1}"));
            }
            ids.push(tok);
            tops.push(json!([[i1, v1.to_bits()], [i2, v2.to_bits()]]));
        }
        println!("{id}: taps {}: {n} generated, {:?}…", if on { "on" } else { "off" }, &ids[..ids.len().min(8)]);
        out.push(json!({"record": id, "taps": on, "ids": ids, "top2_bits": tops}));
    }
    write_json(Path::new(o.need("json")?), &json!({"runs": out}))?;
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// C1: the port and the Metal draft on identical taps.

/// The engine's taps of every position of `seq` (batched prefill, the taps on, a ring as long as the text).
fn all_taps(eng: &Engine, pf: &Prefill, seq: &[u32]) -> Result<Vec<f32>, String> {
    let mut s = eng.session(seq.len() + 1)?;
    eng.taps_on(&mut s, seq.len().max(1))?;
    prefill_to(eng, pf, &mut s, seq, seq.len())?;
    s.taps_rows(0, seq.len())
}

/// The port's blocks for anchors at `ms` (the loop of `reference/dflash2_cmd.rs` `propose`, our own code).
fn port_propose(rf: &Reference, draft: &Draft, mask: &[f32], seq: &[u32], ctx: &crate::reference::dflash2::Context, ms: &[usize]) -> Vec<Proposal> {
    let (d, b) = (draft.cfg.hidden, draft.cfg.block);
    let anchors: Vec<u32> = ms.iter().map(|&m| seq[m]).collect();
    let emb = rf.embed(&anchors);
    let mut x0 = Vec::with_capacity(ms.len() * b * d);
    for i in 0..ms.len() {
        x0.extend_from_slice(&emb[i * d..(i + 1) * d]);
        for _ in 1..b {
            x0.extend_from_slice(mask);
        }
    }
    let h = draft.block(&x0, ms, ctx, None);
    draft.propose(&rf.w.unembed, rf.w.cfg.unpadded_vocab, &h, &anchors, false)
}

/// The top-2 margin of the 16 capped scores of chain position p.
fn margin(path: &[f32], p: usize) -> f32 {
    let s = &path[p * 16..(p + 1) * 16];
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in s {
        if x > a {
            b = a;
            a = x;
        } else if x > b {
            b = x;
        }
    }
    a - b
}

#[allow(clippy::too_many_arguments)]
fn cmp(o: &Opts, st: &SafeTensors, cfg: &TextConfig, eng: &Engine, pf: &Prefill, d2: &mut Dflash2, dst: &SafeTensors, dcfg: &DraftConfig, prompts: &[PathBuf]) -> Result<bool, String> {
    let every = o.usize("every", 1)?.max(1);
    let batch = o.usize("batch", 32)?.max(1);
    let out = PathBuf::from(o.need("json")?);
    // The port reads the target's raw BF16 tensors (head, table) from the model file, as `inkpot ref-dflash2` does.
    let rf = Reference::new(Weights::new(st, cfg.clone())?, false);
    let draft = Draft::new(dst, dcfg.clone())?;
    let mask = rf.embed(&[dcfg.mask_token]);
    let (mut blocks, mut first_eq, mut chain_eq, mut wide_first, mut wide_chain) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut cand_eq = 0usize;
    let mut recs = Vec::new();
    let mut worst: Vec<Value> = Vec::new();
    for p in prompts {
        let (id, prompt, gen_ids, _) = record(p)?;
        let (plen, g) = (prompt.len(), gen_ids.len());
        if g == 0 {
            return Err(format!("{id}: no gen_ids"));
        }
        let mut seq = prompt.clone();
        seq.extend_from_slice(&gen_ids[..g - 1]);
        let t0 = Instant::now();
        let taps = all_taps(eng, pf, &seq)?;
        let taps_s = t0.elapsed().as_secs_f64();
        let w = 4 * cfg.hidden;
        let ts: Vec<usize> = (0..g).step_by(every).collect();
        // The port: the context of every position once, then the blocks batched.
        let t1 = Instant::now();
        let mut ctx = draft.context_new();
        for piece in taps.chunks(1024 * w) {
            draft.context_push(&mut ctx, piece);
        }
        let mut cpu: Vec<Proposal> = Vec::with_capacity(ts.len());
        for bt in ts.chunks(batch) {
            let ms: Vec<usize> = bt.iter().map(|&t| plen + t - 1).collect();
            cpu.extend(port_propose(&rf, &draft, &mask, &seq, &ctx, &ms));
        }
        let cpu_s = t1.elapsed().as_secs_f64();
        // The Metal draft: the context staged up to each anchor, in order.
        let t2 = Instant::now();
        d2.reset();
        let mut gpu_ms = Vec::new();
        let (mut fe, mut ce, mut wf, mut wc, mut ceq) = (0, 0, 0, 0, 0);
        let mut staged = 0usize;
        for (i, &t) in ts.iter().enumerate() {
            let m = plen + t - 1;
            if m > staged {
                d2.stage(staged, &taps[staged * w..m * w])?;
                staged = m;
            }
            let gp = d2.propose(seq[m], m)?;
            gpu_ms.push(1e3 * d2.last.gpu_s);
            let cp = &cpu[i];
            let first = gp.ids[0] == cp.ids[0];
            let diff = (0..cp.ids.len()).find(|&j| gp.ids[j] != cp.ids[j]);
            fe += first as usize;
            ce += diff.is_none() as usize;
            ceq += (gp.cand[..16] == cp.cand[..16]) as usize;
            if !first && margin(&cp.path, 0) >= 0.25 {
                wf += 1;
            }
            if let Some(j) = diff {
                let mj = margin(&cp.path, j);
                if mj >= 0.25 {
                    wc += 1;
                }
                if worst.len() < 400 {
                    worst.push(json!({"record": id, "t": t, "m": m, "pos": j, "cpu": cp.ids, "gpu": gp.ids, "cpu_margin": mj,
                        "cpu_top2": [cp.cand[j * 16], cp.cand[j * 16 + 1]], "gpu_top2": [gp.cand[j * 16], gp.cand[j * 16 + 1]],
                        "cpu_u0": cp.unary[j * 16], "gpu_u0": gp.unary[j * 16]}));
                }
            }
        }
        let gpu_s = t2.elapsed().as_secs_f64();
        let n = ts.len();
        blocks += n;
        first_eq += fe;
        chain_eq += ce;
        wide_first += wf;
        wide_chain += wc;
        cand_eq += ceq;
        println!("{id}: {plen} + {g}; {n} blocks: first proposal equal {fe}, chain equal {ce}, first-16 candidates equal {ceq}; \
                  disagreements at a port margin >= 0.25: first {wf}, chain {wc}; taps {taps_s:.1} s, port {cpu_s:.1} s, Metal {gpu_s:.1} s \
                  (median {:.2} ms GPU a cycle)", median(&gpu_ms));
        recs.push(json!({"record": id, "prompt": plen, "generated": g, "blocks": n, "first_equal": fe, "chain_equal": ce,
            "cand16_equal": ceq, "first_diff_margin_ge_0.25": wf, "chain_diff_margin_ge_0.25": wc, "taps_s": taps_s, "port_s": cpu_s,
            "metal_s": gpu_s, "metal_gpu_ms_median": median(&gpu_ms)}));
    }
    let pct = |x: usize| 100.0 * x as f64 / blocks.max(1) as f64;
    println!("cmp: {blocks} blocks; first proposal equal at {first_eq} ({:.2} %), the 7-token chain at {chain_eq} ({:.2} %); \
              disagreements at a port margin >= 0.25: {wide_first} first, {wide_chain} chain; the first top-16 equal at {cand_eq}",
        pct(first_eq), pct(chain_eq));
    let v = json!({"blocks": blocks, "first_equal": first_eq, "first_equal_pct": pct(first_eq), "chain_equal": chain_eq,
        "chain_equal_pct": pct(chain_eq), "first_diff_margin_ge_0.25": wide_first, "chain_diff_margin_ge_0.25": wide_chain,
        "cand16_equal": cand_eq, "every": every, "records": recs, "disagreements": worst,
        "notes": "taps: the Metal engine's (batched prefill of prompt ++ gen[..G-1], taps on), fed to both drafts; the port: reference/dflash2.rs on the CPU (f32, raw BF16 head of the model file); the Metal draft: gpu/dflash2.rs (packed head under --pack). margin: the port's top-2 margin of the 16 capped scores at the first differing chain position."});
    write_json(&out, &v)?;
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// C2: acceptance on the engine's own taps.

fn accept(o: &Opts, eng: &Engine, pf: &Prefill, d2: &mut Dflash2, dst: &SafeTensors, prompts: &[PathBuf]) -> Result<bool, String> {
    let dir = PathBuf::from(o.need("out-dir")?);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let decode_prompt = match o.get("prefill").unwrap_or("batched") {
        "batched" => false,
        "decode" => true,
        m => return Err(format!("--prefill takes batched or decode, not {m:?}")),
    };
    let sha = match o.get("draft2-sha256") {
        Some(s) => s.to_string(),
        None => {
            let mut h = crate::pack::sha256::Sha256::new();
            h.update(&dst.map[..]);
            crate::pack::sha256::hex(&h.finish())
        }
    };
    let set = o.get("set").unwrap_or("screen").to_string();
    let commit = o.get("commit").unwrap_or("").to_string();
    let notes = format!(
        "inkpot draft2 accept: the Metal engine teacher-forced (kv {}, pack {}, the prompt by {}, the generated positions by decode steps), taps on (S1c's taps: hook); the Metal draft (gpu/dflash2.rs: f32 activations, BF16 weights, the target's head {}) at every generated position; window [max(0, m+r-2047), m) + the block",
        eng.kv.name(), eng.pack.is_some(), if decode_prompt { "decode steps" } else { "batched prefill" }, if eng.w.unembed.px.is_some() { "packed" } else { "raw BF16" });
    let mut runs = Vec::new();
    let mut all_ms: Vec<f64> = Vec::new();
    for p in prompts {
        let (id, prompt, gen_ids, r) = record(p)?;
        let (plen, g) = (prompt.len(), gen_ids.len());
        let roles = r["roles"].as_str().unwrap_or("").to_string();
        let group = r["group"].as_str().unwrap_or("").to_string();
        if plen == 0 || g == 0 {
            return Err(format!("{id}: {plen} prompt ids, {g} generated"));
        }
        let mut seq = prompt.clone();
        seq.extend_from_slice(&gen_ids[..g - 1]);
        let t0 = Instant::now();
        let mut s = eng.session(seq.len() + 1)?;
        eng.taps_on(&mut s, crate::gpu::engine::TAPS_RING)?;
        // The context of t = 0: positions 0 .. P-2.
        if decode_prompt {
            while s.pos < plen - 1 {
                let tok = seq[s.pos];
                eng.step(&mut s, tok, false, false)?;
            }
        } else {
            prefill_to(eng, pf, &mut s, &seq, plen - 1)?;
        }
        d2.reset();
        let keep = (plen - 1).min(d2.cfg.window - 1);
        if keep > 0 {
            d2.stage(plen - 1 - keep, &s.taps_rows(plen - 1 - keep, keep)?)?;
        }
        let prompt_s = t0.elapsed().as_secs_f64();
        let mut lines = Vec::with_capacity(g);
        let mut ms = Vec::with_capacity(g);
        let mut steps = 0.0;
        for t in 0..g {
            let m = plen + t - 1;
            let pr = d2.propose(seq[m], m)?;
            ms.push(1e3 * d2.last.gpu_s);
            let ts = Instant::now();
            let st = eng.step(&mut s, seq[m], true, false)?;
            steps += ts.elapsed().as_secs_f64();
            let rf = top2(eng.logits()).0.0 as u32;
            if st.argmax.map(|x| x.0) != Some(rf) {
                return Err(format!("{id} t={t}: the GPU argmax {:?} is not the logits' {rf}", st.argmax));
            }
            if t + 1 < g {
                d2.stage(m, &s.taps_rows(m, 1)?)?;
            }
            let q: Vec<f64> = pr.q.iter().map(|&x| format!("{x:.6e}").parse::<f64>().unwrap()).collect();
            lines.push(json!({"t": t, "d": pr.ids, "q": q, "ref": rf}));
        }
        let header = json!({"format": "inkpot-draft-dump/1", "proposer": "dflash2", "proposer_sha256": sha, "record": id, "set": r["set"].as_str().unwrap_or(&set),
            "group": group, "prompt_ids": prompt, "gen_ids": gen_ids, "roles": roles, "k": d2.cfg.block - 1, "window": d2.cfg.window - 1,
            "q_def": "Splash's q: the temperature-1 softmax over the 16 candidates' capped scores S_p(d_p, .) = 30 tanh((U_p + edge)/30) given the chosen predecessor, at the chosen candidate (runtime/metal/kernels/decode/sampling.metal:1658-1671)",
            "inkpot_commit": commit, "notes": notes});
        let mut text = serde_json::to_string(&header).unwrap();
        text.push('\n');
        for l in &lines {
            text.push_str(&serde_json::to_string(l).unwrap());
            text.push('\n');
        }
        let f = dir.join(format!("{}.jsonl", id.replace('/', "__")));
        std::fs::write(&f, text).map_err(|e| format!("{}: {e}", f.display()))?;
        let refs_differ = lines.iter().enumerate().filter(|(t, l)| l["ref"].as_u64() != Some(gen_ids[*t] as u64)).count();
        println!("{id}: {plen} + {g}; prompt {prompt_s:.1} s, decode {steps:.1} s, draft median {:.2} ms GPU a cycle (push 1 row); argmax differs from the text at {refs_differ}", median(&ms));
        all_ms.extend_from_slice(&ms);
        runs.push(json!({"record": id, "prompt": plen, "generated": g, "prompt_s": prompt_s, "decode_s": steps, "draft_gpu_ms_median": median(&ms),
            "draft_gpu_ms": ms, "ref_differs": refs_differ}));
    }
    println!("accept: {} records, {} cycles, draft median {:.2} ms GPU a cycle", runs.len(), all_ms.len(), median(&all_ms));
    if let Some(j) = o.get("json") {
        write_json(Path::new(j), &json!({"records": runs, "notes": notes, "draft_sha256": sha, "draft_gpu_ms_median": median(&all_ms)}))?;
    }
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// C3: the cycle's time on a real stream.

fn time(o: &Opts, eng: &Engine, pf: &Prefill, d2: &mut Dflash2, prompts: &[PathBuf]) -> Result<bool, String> {
    let cycles = o.usize("cycles", 60)?;
    let rows: Vec<usize> = o.get("rows").unwrap_or("1,4,8").split(',').map(|x| x.parse().map_err(|_| format!("--rows: {x:?}"))).collect::<Result<_, _>>()?;
    if rows.iter().any(|&k| !(1..=8).contains(&k)) {
        return Err("--rows takes 1 to 8".into());
    }
    d2.profile = o.usize("profile", 0)? == 1;
    let mut out = Vec::new();
    for p in prompts {
        let (id, prompt, _, _) = record(p)?;
        let plen = prompt.len();
        let need = cycles * rows.iter().max().unwrap() + 2;
        let mut s = eng.session(plen + need + 1)?;
        eng.taps_on(&mut s, crate::gpu::engine::TAPS_RING)?;
        // The prompt but its last id by batched prefill, then plain greedy decode from the last prompt id.
        let pf_s = prefill_to(eng, pf, &mut s, &prompt, plen - 1)?;
        d2.reset();
        let keep = (plen - 1).min(d2.cfg.window - 1);
        let tf = Instant::now();
        if keep > 0 {
            d2.stage(plen - 1 - keep, &s.taps_rows(plen - 1 - keep, keep)?)?;
        }
        let push_s = d2.flush()?;
        let push_wall = tf.elapsed().as_secs_f64();
        let mut anchor = prompt[plen - 1];
        let mut by: std::collections::BTreeMap<usize, Vec<(f64, f64, f64, usize)>> = Default::default();
        let mut groups: std::collections::BTreeMap<&'static str, Vec<f64>> = Default::default();
        let mut kern: Vec<Value> = Vec::new();
        let mut step_ms = Vec::new();
        let mut k = 1;
        for c in 0..cycles + 1 {
            let m = s.pos;
            let _pr = d2.propose(anchor, m)?;
            if c > 0 {
                // (cycle 0 pushes nothing: the prompt's push ran alone above)
                by.entry(k).or_default().push((1e3 * d2.last.gpu_s, 1e3 * d2.last.wall_s, 1e3 * d2.last.chain_s, d2.last.bytes));
                if kern.is_empty() && !d2.last.kernels.is_empty() {
                    kern = d2.last.kernels.iter().map(|(n, t)| json!([n, 1e3 * t])).collect();
                }
                for (g, t) in &d2.last.groups {
                    let name = match g {
                        crate::gpu::engine::Group::AttnWeights => "GEMVs (layers, push, selector)",
                        crate::gpu::engine::Group::Head => "the head",
                        crate::gpu::engine::Group::Experts => "top-k",
                        crate::gpu::engine::Group::AttnCore => "attention",
                        crate::gpu::engine::Group::Other => "norms, convs, q/k, embed",
                    };
                    groups.entry(name).or_default().push(1e3 * t);
                }
            }
            k = rows[c % rows.len()];
            let first = s.pos;
            for _ in 0..k {
                let st = eng.step(&mut s, anchor, true, false)?;
                step_ms.push(1e3 * st.gpu_s);
                anchor = st.argmax.unwrap().0;
            }
            d2.stage(first, &s.taps_rows(first, k)?)?;
        }
        let mut per = serde_json::Map::new();
        for (k, v) in &by {
            let g: Vec<f64> = v.iter().map(|x| x.0).collect();
            let wl: Vec<f64> = v.iter().map(|x| x.1).collect();
            let ch: Vec<f64> = v.iter().map(|x| x.2).collect();
            println!("{id} (context {plen}..{}): push {k} rows + block + head + chain: median {:.3} ms GPU, {:.3} ms wall ({:.3} ms the chain), {} cycles, {:.1} MB read",
                s.pos, median(&g), median(&wl), median(&ch), v.len(), v[0].3 as f64 / 1e6);
            per.insert(k.to_string(), json!({"gpu_ms_median": median(&g), "wall_ms_median": median(&wl), "chain_ms_median": median(&ch), "cycles": v.len(),
                "gpu_ms": g, "bytes": v[0].3}));
        }
        let gm: serde_json::Map<String, Value> = groups.iter().map(|(g, v)| (g.to_string(), json!(median(v)))).collect();
        if d2.profile {
            println!("{id}: profile (a command buffer a group run), median ms: {}", groups.iter().map(|(g, v)| format!("{g} {:.3}", median(v))).collect::<Vec<_>>().join(", "));
        }
        println!("{id}: plain decode steps beside: median {:.3} ms GPU ({} steps); the prompt's push of {keep} rows: {:.1} ms GPU ({:.1} ms wall); prefill {pf_s:.1} s",
            median(&step_ms), step_ms.len(), 1e3 * push_s, 1e3 * push_wall);
        out.push(json!({"record": id, "prompt": plen, "end": s.pos, "by_rows": per, "plain_step_gpu_ms_median": median(&step_ms), "prompt_push_rows": keep, "prompt_push_gpu_ms": 1e3 * push_s, "profile_group_ms_median": gm, "profile_kernels_one_cycle_ms": kern}));
    }
    if let Some(j) = o.get("json") {
        write_json(Path::new(j), &json!({"runs": out}))?;
    }
    Ok(true)
}
