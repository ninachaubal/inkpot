//! S0b: `inkpot ref-dflash2`, the DFlash2 draft's chain of 7 at every generated position of records, on the CPU
//! reference's own teacher-forced taps (S0's `taps:` hook, `reference/taps.rs`), written as `scripts/score/FORMAT.md`
//! dumps (`inkpot-draft-dump/1`, proposer `dflash2`), one `<record id>.jsonl` a record. Read only: the target forward is
//! the default one (`Session::taps` copies, nothing else changes; control 3), the draft only reads it.
//!
//! Per record x = prompt ++ gen (P prompt ids, G generated): one forward over prompt ++ gen[..G−1] in `--chunk`s with the
//! taps on (the loop of `cmd.rs` `run_one`, copied here, our own code: `cmd.rs` is S0's to edit); `ref` at t is the
//! argmax of the softcapped logits at position P+t−1, the lower id on ties (`cmd::top2`); the context K/V of every
//! position once; then for every t = 0 … G−1 the block at m = P+t−1 (anchor x_m, context 0 … m−1), batched across
//! anchors as rows of one GEMM.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value, json};

use crate::meter::Meter;
use crate::npy;
use crate::safetensors::SafeTensors;

use crate::reference::cmd::{ids_of, load_json, top2};
use crate::reference::config::TextConfig;
use crate::reference::dflash2::{Context, Draft, DraftConfig, Proposal, Trace};
use crate::reference::forward::Reference;
use crate::reference::taps::{SLOTS, Taps};
use crate::reference::weights::Weights;

/// The block's mask rows (rows 1 … 7). `Normed` matches Splash `addDraftEmbedding` (the target's
/// table row of mask_token_id, then the embedding RMSNorm, `S/runtime/model/Inkling2LoopTarget.cpp:514-518`); the
/// others are alternate variants for acceptance-rate diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaskRow {
    Normed,
    Raw,
    Zero,
}

pub struct Args {
    pub model: PathBuf,
    pub config: Option<PathBuf>,
    pub draft2: PathBuf,
    pub draft2_config: Option<PathBuf>,
    pub prompts: Vec<PathBuf>,
    pub out_dir: PathBuf,
    /// Diagnostics beside the dumps (timings, the oracle's inputs); default `<out-dir>.meta`.
    pub meta_dir: Option<PathBuf>,
    pub threads: usize,
    pub chunk: usize,
    pub attn_tiled: bool,
    /// Anchors a batch (rows of one GEMM: batch × 8 block rows, batch × 7 head rows).
    pub batch: usize,
    /// The header's `set` when the record has none.
    pub set: String,
    pub commit: String,
    pub draft2_sha256: Option<String>,
    /// Generated indices t whose block is also run alone with every intermediate written (the oracle's inputs).
    pub diag_at: Vec<usize>,
    /// A diagnostic: random taps of these per-slot RMS values instead of the forward (no dump; with --diag-at).
    pub synthetic_taps: Option<[f32; SLOTS]>,
    pub mask_row: MaskRow,
    /// The visits whose input fills slots 0-2 (default: the draft's target_layer_ids 5, 23, 41).
    pub tap_visits: Option<[usize; 3]>,
    /// Also score the head's padding rows (201,024 − 200,058) and count proposal positions where one would enter a
    /// top 16 (padding-row logit diagnostic).
    pub pad_check: bool,
    /// FORMAT §8's writer check: the chain is the text itself (d = gen[t … t+6]); the draft does not run.
    pub chain_from_text: bool,
    /// The plausibility floor's wrong taps: context position p reads the taps of position (p + K) mod rows (the right
    /// statistics, the wrong rows). 0: off.
    pub taps_shift: usize,
    pub abort_under: Option<i32>,
}

/// A small LCG, uniform in [−a, a) (the synthetic taps).
struct Rng(u64);
impl Rng {
    fn f(&mut self, a: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as u32 as f32 / (1u64 << 31) as f32 * 2.0 - 1.0) * a
    }
}

pub const USAGE: &str = "\
usage:
  inkpot ref-dflash2 <model.safetensors> --draft2 <DFlash2 model.safetensors> --prompt <a.json,b.json,…> --out-dir <dir>
                     [--config <config.json>] [--draft2-config <config.json>] [--threads 8] [--chunk 256] [--attn-tiled]
                     [--batch 32] [--set screen] [--commit <sha>] [--draft2-sha256 <hex>] [--meta-dir <dir>]
                     [--diag-at T,T,…] [--synthetic-taps R5,R23,R41,R48] [--mask-row normed|raw|zero]
                     [--tap-visits A,B,C] [--taps-shift K] [--pad-check] [--chain-from-text] [--abort-under 15]
      S0b: the DFlash2 draft's chain of 7 at every generated position t of each record (screen/set/<id>.json shape:
      id, group, prompt_ids, gen_ids, roles), on the reference's teacher-forced taps (visits 5, 23, 41 and the final
      hidden), written to <out-dir>/<id>.jsonl in scripts/score/FORMAT.md's format (proposer dflash2); timings and
      diagnostics to <meta-dir> (default <out-dir>.meta). --diag-at: those blocks also alone, every intermediate to
      <meta-dir>/diag/<id>/ (scripts/s0b/oracle_dflash2.py's inputs). --synthetic-taps: random taps of those per-slot
      RMS values instead of the forward (with --diag-at; no dump). --mask-row, --tap-visits: variants of the block's
      mask rows and of the tapped visits (not THE number's reading); --taps-shift K: context position p reads position
      p + K's taps (the plausibility floor's wrong taps). --pad-check: count the first batch's proposal
      positions where one of the head's padding rows would enter a top 16. --chain-from-text: FORMAT section 8's
      writer check (the chain is the text). The reference's default path is unchanged; the draft only reads it.
";

/// The command line (main.rs's one dispatch arm calls this; S0 adds its own flags to `ref`, not here).
pub fn cli(args: &[String]) -> Result<bool, String> {
    if args.iter().any(|x| x == "--help" || x == "-h") {
        print!("{USAGE}");
        return Ok(true);
    }
    let switches = ["attn-tiled", "pad-check", "chain-from-text"];
    let (mut pos, mut named): (Vec<String>, Vec<(String, Option<String>)>) = (Vec::new(), Vec::new());
    let mut it = args.iter();
    while let Some(x) = it.next() {
        match x.strip_prefix("--") {
            Some(n) if switches.contains(&n) => named.push((n.to_string(), None)),
            Some(n) => named.push((n.to_string(), Some(it.next().ok_or(format!("--{n} needs a value"))?.clone()))),
            None => pos.push(x.clone()),
        }
    }
    let named = std::cell::RefCell::new(named);
    let take = |n: &str| -> Option<Option<String>> {
        let mut v = named.borrow_mut();
        v.iter().position(|x| x.0 == n).map(|i| v.remove(i).1)
    };
    let val = |n: &str| take(n).flatten();
    let num = |v: Option<String>, n: &str| -> Result<Option<usize>, String> { v.map(|s| s.parse().map_err(|_| format!("--{n}: bad number {s:?}"))).transpose() };
    let list = |v: Option<String>, n: &str| -> Result<Vec<usize>, String> {
        v.map(|s| s.split(',').map(|x| x.trim().parse().map_err(|_| format!("--{n}: bad number {x:?}"))).collect()).transpose().map(Option::unwrap_or_default)
    };
    let model = match pos.as_slice() {
        [p] => PathBuf::from(p),
        _ => return Err(format!("ref-dflash2 takes one target safetensors file\n{USAGE}")),
    };
    let synthetic_taps = match val("synthetic-taps") {
        None => None,
        Some(s) => {
            let v: Vec<f32> = s.split(',').map(|x| x.trim().parse().map_err(|_| format!("--synthetic-taps: bad number {x:?}"))).collect::<Result<_, String>>()?;
            Some(<[f32; SLOTS]>::try_from(v).map_err(|_| "--synthetic-taps takes four RMS values".to_string())?)
        }
    };
    let tap_visits = match list(val("tap-visits"), "tap-visits")?.as_slice() {
        [] => None,
        [x, y, z] => Some([*x, *y, *z]),
        _ => return Err("--tap-visits takes three visit indices".into()),
    };
    let mask_row = match val("mask-row").as_deref() {
        None | Some("normed") => MaskRow::Normed,
        Some("raw") => MaskRow::Raw,
        Some("zero") => MaskRow::Zero,
        Some(x) => return Err(format!("--mask-row takes normed, raw or zero, not {x:?}")),
    };
    let a = Args {
        model,
        config: val("config").map(PathBuf::from),
        draft2: val("draft2").map(PathBuf::from).ok_or("ref-dflash2 needs --draft2 <model.safetensors>")?,
        draft2_config: val("draft2-config").map(PathBuf::from),
        prompts: val("prompt").map(|s| s.split(',').map(PathBuf::from).collect()).unwrap_or_default(),
        out_dir: val("out-dir").map(PathBuf::from).ok_or("ref-dflash2 needs --out-dir <dir>")?,
        meta_dir: val("meta-dir").map(PathBuf::from),
        threads: num(val("threads"), "threads")?.unwrap_or(8),
        chunk: num(val("chunk"), "chunk")?.unwrap_or(256),
        attn_tiled: take("attn-tiled").is_some(),
        batch: num(val("batch"), "batch")?.unwrap_or(32),
        set: val("set").unwrap_or_else(|| "screen".into()),
        commit: val("commit").unwrap_or_default(),
        draft2_sha256: val("draft2-sha256"),
        diag_at: list(val("diag-at"), "diag-at")?,
        synthetic_taps,
        mask_row,
        tap_visits,
        pad_check: take("pad-check").is_some(),
        chain_from_text: take("chain-from-text").is_some(),
        taps_shift: num(val("taps-shift"), "taps-shift")?.unwrap_or(0),
        abort_under: Some(num(val("abort-under"), "abort-under")?.unwrap_or(15) as i32),
    };
    if let Some((n, _)) = named.borrow().first() {
        return Err(format!("ref-dflash2: unknown flag --{n}\n{USAGE}"));
    }
    if a.prompts.is_empty() || a.threads == 0 || a.chunk == 0 || a.batch == 0 {
        return Err("ref-dflash2 needs --prompt, and --threads, --chunk, --batch of at least 1".into());
    }
    if a.chain_from_text && (a.synthetic_taps.is_some() || !a.diag_at.is_empty()) {
        return Err("--chain-from-text runs no draft: no --diag-at or --synthetic-taps".into());
    }
    run(&a)
}

fn write_json(p: &Path, v: &Value) -> Result<(), String> {
    std::fs::write(p, serde_json::to_string_pretty(v).unwrap()).map_err(|e| format!("{}: {e}", p.display()))
}

fn mkdir(p: &Path) -> Result<(), String> {
    std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))
}

pub fn run(a: &Args) -> Result<bool, String> {
    rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global().map_err(|e| e.to_string())?;
    let t_load = Instant::now();
    let st = SafeTensors::open(&a.model).map_err(|e| e.to_string())?;
    let meter = Meter::start(st.map.as_ptr(), st.map.len(), a.abort_under);
    let cfg_path = a.config.clone().unwrap_or_else(|| a.model.parent().unwrap_or(Path::new(".")).join("config.json"));
    let cfg = TextConfig::load(&cfg_path)?;
    let mut rf = Reference::new(Weights::new(&st, cfg.clone())?, false);
    rf.attn_tiled = a.attn_tiled;

    let dst = SafeTensors::open(&a.draft2).map_err(|e| e.to_string())?;
    let dcfg_path = a.draft2_config.clone().unwrap_or_else(|| a.draft2.parent().unwrap_or(Path::new(".")).join("config.json"));
    let dcfg = DraftConfig::from_json(&std::fs::read_to_string(&dcfg_path).map_err(|e| format!("{}: {e}", dcfg_path.display()))?)?;
    let draft = Draft::new(&dst, dcfg.clone())?;
    let sha = match &a.draft2_sha256 {
        Some(s) => s.clone(),
        None => {
            let mut h = crate::pack::sha256::Sha256::new();
            h.update(&dst.map[..]);
            crate::pack::sha256::hex(&h.finish())
        }
    };
    // The draft reads the target's widths, head and table: they must be this target's.
    let ids = &dcfg.target_layer_ids;
    let nv = cfg.visits().len();
    if dcfg.hidden != cfg.hidden || ids.len() != SLOTS || ids[SLOTS - 1] != nv || ids[..SLOTS - 1].iter().any(|&v| v >= nv) {
        return Err(format!("draft target_layer_ids {ids:?} / hidden {} do not fit this target ({nv} visits, hidden {}): the last id is the final norm's", dcfg.hidden, cfg.hidden));
    }
    if dcfg.vocab != rf.w.unembed.rows || (dcfg.mask_token as usize) >= cfg.unpadded_vocab {
        return Err(format!("draft vocab {} / mask token {} against the head's {} rows ({} valid)", dcfg.vocab, dcfg.mask_token, rf.w.unembed.rows, cfg.unpadded_vocab));
    }
    let tap_visits = a.tap_visits.unwrap_or([ids[0], ids[1], ids[2]]);
    let d = cfg.hidden;
    let mask: Vec<f32> = match a.mask_row {
        MaskRow::Normed => rf.embed(&[dcfg.mask_token]),
        MaskRow::Raw => {
            let mut r = vec![0f32; d];
            rf.w.embed.row_to_f32(dcfg.mask_token as usize, &mut r);
            r
        }
        MaskRow::Zero => vec![0f32; d],
    };
    let load_s = t_load.elapsed().as_secs_f64();
    mkdir(&a.out_dir)?;
    let meta_dir = a.meta_dir.clone().unwrap_or_else(|| PathBuf::from(format!("{}.meta", a.out_dir.display())));
    mkdir(&meta_dir)?;
    println!("ref-dflash2: target {}, draft {} (sha256 {sha}), {} threads, chunk {}, batch {}, mask rows {:?}, taps of visits {tap_visits:?} + fin; loaded in {load_s:.1} s",
        a.model.display(), a.draft2.display(), a.threads, a.chunk, a.batch, a.mask_row);
    let notes = format!(
        "inkpot ref-dflash2: CPU reference f32 (BF16 weights widened), {} threads, chunk {}, attn_tiled {}, batch {}; taps of visits {tap_visits:?} + fin (S0's taps: hook){}; mask rows {:?}; window [max(0, m+r-{}), m) + the block; draft f32, no BF16 rounding, no af4g64{}",
        a.threads, a.chunk, a.attn_tiled, a.batch, if a.taps_shift > 0 { format!(", SHIFTED by {} positions (wrong taps)", a.taps_shift) } else { String::new() }, a.mask_row, dcfg.window - 1,
        if a.chain_from_text { "; CHAIN FROM TEXT (FORMAT section 8 writer check), not the draft" } else { "" });
    let mut runs = Vec::new();
    for p in &a.prompts {
        runs.push(run_one(a, &rf, &cfg, &draft, &mask, tap_visits, &sha, &notes, &meta_dir, p)?);
    }
    write_json(&meta_dir.join("run.json"), &json!({"load_s": load_s, "records": runs, "draft_sha256": sha, "notes": notes, "memory": meter.finish()}))?;
    Ok(true)
}

/// The blocks of `ts` (generated indices), batched: their proposals in order.
#[allow(clippy::too_many_arguments)]
fn propose(rf: &Reference, draft: &Draft, mask: &[f32], seq: &[u32], plen: usize, ctx: &Context, ts: &[usize], pad: bool) -> Vec<Proposal> {
    let (d, b) = (draft.cfg.hidden, draft.cfg.block);
    let ms: Vec<usize> = ts.iter().map(|&t| plen + t - 1).collect();
    let anchors: Vec<u32> = ms.iter().map(|&m| seq[m]).collect();
    let emb = rf.embed(&anchors);
    let mut x0 = Vec::with_capacity(ts.len() * b * d);
    for i in 0..ts.len() {
        x0.extend_from_slice(&emb[i * d..(i + 1) * d]);
        for _ in 1..b {
            x0.extend_from_slice(mask);
        }
    }
    let h = draft.block(&x0, &ms, ctx, None);
    draft.propose(&rf.w.unembed, rf.w.cfg.unpadded_vocab, &h, &anchors, pad)
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    a: &Args,
    rf: &Reference,
    cfg: &TextConfig,
    draft: &Draft,
    mask: &[f32],
    tap_visits: [usize; 3],
    sha: &str,
    notes: &str,
    meta_dir: &Path,
    prompt_file: &Path,
) -> Result<Value, String> {
    let rec = load_json(prompt_file)?;
    let id = rec["id"].as_str().ok_or("record: no id")?.to_string();
    let prompt = ids_of(&rec, "prompt_ids")?;
    let gen_ids = ids_of(&rec, "gen_ids")?;
    let roles = rec["roles"].as_str().ok_or("record: no roles")?.to_string();
    let group = rec["group"].as_str().unwrap_or("").to_string();
    let set = rec["set"].as_str().unwrap_or(&a.set).to_string();
    let (plen, g) = (prompt.len(), gen_ids.len());
    if plen == 0 || g == 0 || roles.chars().count() != g {
        return Err(format!("{id}: {plen} prompt ids, {g} generated, {} roles", roles.chars().count()));
    }
    if let Some(&bad) = prompt.iter().chain(&gen_ids).find(|&&t| t as usize >= cfg.vocab) {
        return Err(format!("{id}: token {bad} is outside the vocabulary"));
    }
    let mut seq = prompt.clone();
    seq.extend_from_slice(&gen_ids[..g - 1]);
    let (d, dc) = (cfg.hidden, &draft.cfg);
    let width = SLOTS * d;

    // 1-2. The teacher-forced forward with the taps on, and `ref` (the loop of cmd.rs run_one, copied: our own code).
    let t0 = Instant::now();
    let mut refs: Vec<Option<u32>> = vec![None; g];
    let mut chunk_s = Vec::new();
    let taps: Vec<f32> = match a.synthetic_taps {
        Some(rms) => {
            // A diagnostic: uniform taps of the given RMS a slot (a / √3 for [−a, a)), the oracle fed the same.
            let need = a.diag_at.iter().map(|&t| plen + t - 1).max().ok_or("--synthetic-taps needs --diag-at")?;
            let mut r = Rng(0x5eed_0b);
            let mut x = vec![0f32; need * width];
            for row in x.chunks_exact_mut(width) {
                for (s, v) in row.chunks_exact_mut(d).enumerate() {
                    for e in v.iter_mut() {
                        *e = r.f(rms[s] * 3f32.sqrt());
                    }
                }
            }
            x
        }
        None => {
            let mut s = rf.session();
            s.taps = Some(Taps::new(tap_visits, d));
            let mut at = 0;
            while at < seq.len() {
                let tc = Instant::now();
                let n = a.chunk.min(seq.len() - at);
                let (hid, _) = rf.forward(&mut s, &seq[at..at + n], None);
                let rows: Vec<usize> = (at..at + n).filter(|&p| p + 1 >= plen).collect();
                if !rows.is_empty() {
                    let h: Vec<f32> = rows.iter().flat_map(|&p| hid[(p - at) * d..(p - at + 1) * d].iter().copied()).collect();
                    let lg = rf.logits(&h);
                    for (i, &p) in rows.iter().enumerate() {
                        refs[p + 1 - plen] = Some(top2(&lg[i * cfg.unpadded_vocab..(i + 1) * cfg.unpadded_vocab]).0.0 as u32);
                    }
                }
                chunk_s.push(tc.elapsed().as_secs_f64());
                at += n;
            }
            let tp = s.taps.take().unwrap();
            assert_eq!(tp.rows(), seq.len());
            tp.data
        }
    };
    let forward_s = t0.elapsed().as_secs_f64();
    let taps = if a.taps_shift > 0 {
        let rows = taps.len() / width;
        (0..rows).flat_map(|p| taps[((p + a.taps_shift) % rows) * width..][..width].iter().copied()).collect()
    } else {
        taps
    };

    // 3. The context K/V of every position once (in pieces, to bound the products' buffers).
    let t1 = Instant::now();
    let mut ctx = draft.context_new();
    for piece in taps.chunks(1024 * width) {
        draft.context_push(&mut ctx, piece);
    }
    let context_s = t1.elapsed().as_secs_f64();

    // 4. Every anchor's block, batched; the --diag-at ones again alone, with every intermediate.
    let t2 = Instant::now();
    let ts: Vec<usize> = if a.synthetic_taps.is_some() { a.diag_at.clone() } else { (0..g).collect() };
    let mut props: Vec<Proposal> = Vec::with_capacity(ts.len());
    if !a.chain_from_text {
        for (bi, batch) in ts.chunks(a.batch.max(1)).enumerate() {
            props.extend(propose(rf, draft, mask, &seq, plen, &ctx, batch, a.pad_check && bi == 0));
        }
    }
    let draft_s = t2.elapsed().as_secs_f64();
    let pad_hits: usize = props.iter().map(|p| p.pad_hits).sum();
    let pad_positions = if a.pad_check { props.len().min(a.batch.max(1)) * (dc.block - 1) } else { 0 };

    let mut diag = Value::Null;
    if !a.diag_at.is_empty() && !a.chain_from_text {
        diag = write_diag(a, rf, draft, mask, &seq, plen, &ctx, &taps, &ts, &props, &meta_dir.join("diag").join(id.replace('/', "__")))?;
    }

    // 5. The dump (FORMAT §3, §4).
    if a.synthetic_taps.is_none() {
        let window = dc.window - 1;
        let header = json!({"format": "inkpot-draft-dump/1", "proposer": "dflash2", "proposer_sha256": sha, "record": id, "set": set,
            "group": group, "prompt_ids": prompt, "gen_ids": gen_ids, "roles": roles, "k": dc.block - 1, "window": window,
            "q_def": "Splash's q: the temperature-1 softmax over the 16 candidates' capped scores S_p(d_p, .) = 30 tanh((U_p + edge)/30) given the chosen predecessor, at the chosen candidate (runtime/metal/kernels/decode/sampling.metal:1658-1671)",
            "inkpot_commit": a.commit, "notes": notes});
        let mut out = serde_json::to_string(&header).unwrap();
        out.push('\n');
        for t in 0..g {
            let (dd, qq): (Vec<u32>, Vec<f64>) = if a.chain_from_text {
                let c: Vec<u32> = gen_ids[t..(t + dc.block - 1).min(g)].to_vec();
                let q = vec![1.0; c.len()];
                (c, q)
            } else {
                (props[t].ids.clone(), props[t].q.iter().map(|&x| format!("{x:.6e}").parse::<f64>().unwrap()).collect())
            };
            if let Some(&bad) = dd.iter().find(|&&x| x as usize >= cfg.unpadded_vocab) {
                return Err(format!("{id} t={t}: draft id {bad} is not under {}", cfg.unpadded_vocab));
            }
            out.push_str(&serde_json::to_string(&json!({"t": t, "d": dd, "q": qq, "ref": refs[t]})).unwrap());
            out.push('\n');
        }
        // The file is named by the id with '/' as "__" (the eval texts' ids are task/sample); the header keeps the id.
        let p = a.out_dir.join(format!("{}.jsonl", id.replace('/', "__")));
        std::fs::write(&p, out).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    let ndis = (0..g).filter(|&t| refs[t].is_some_and(|r| r != gen_ids[t])).count();
    println!("{id}: {plen} + {g} tokens; forward {forward_s:.1} s, context {context_s:.1} s, draft {draft_s:.1} s ({:.1} ms a block); reference argmax differs from the text at {ndis}{}",
        1e3 * draft_s / ts.len().max(1) as f64, if a.pad_check { format!("; padding rows entering a top 16 at {pad_hits} of {pad_positions} proposal positions") } else { String::new() });
    let v = json!({"record": id, "prompt": plen, "generated": g, "forward_s": forward_s, "context_s": context_s, "draft_s": draft_s,
        "blocks": ts.len(), "ms_a_block": 1e3 * draft_s / ts.len().max(1) as f64, "ref_differs": ndis, "chunk_s": chunk_s,
        "pad_check": a.pad_check.then(|| json!({"positions": pad_positions, "hits": pad_hits})), "diag": diag});
    write_json(&meta_dir.join(format!("{}.json", id.replace('/', "__"))), &v)?;
    Ok(v)
}

/// The oracle's inputs and the port's outputs for each --diag-at anchor (scripts/s0b/oracle_dflash2.py reads them):
/// the taps of the positions its context sees, the block rows, every intermediate of a one-anchor run (which must equal
/// the batched run's proposal bit for bit), and layer 0's context K/V at five positions.
#[allow(clippy::too_many_arguments)]
fn write_diag(a: &Args, rf: &Reference, draft: &Draft, mask: &[f32], seq: &[u32], plen: usize, ctx: &Context, taps: &[f32], ts: &[usize], props: &[Proposal], dir: &Path) -> Result<Value, String> {
    mkdir(dir)?;
    let dc = &draft.cfg;
    let (d, b) = (dc.hidden, dc.block);
    let width = SLOTS * d;
    let rows = taps.len() / width;
    let ms: Vec<usize> = a.diag_at.iter().map(|&t| plen + t - 1).collect();
    let lo = ms.iter().map(|&m| m.saturating_sub(dc.window - 1)).min().unwrap_or(0);
    let hi = ms.iter().copied().max().unwrap_or(0).min(rows);
    npy::write_f32(&dir.join("taps.npy"), &[hi - lo, width], &taps[lo * width..hi * width])?;
    // The per-slot RMS of the taps (the synthetic run's scale).
    let rms: Vec<f64> = (0..SLOTS)
        .map(|s| {
            let ss: f64 = (0..rows).map(|r| taps[r * width + s * d..r * width + (s + 1) * d].iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()).sum();
            (ss / (rows * d) as f64).sqrt()
        })
        .collect();
    // Layer 0's context K/V at five positions inside [lo, hi).
    let kvd = dc.kv_heads * dc.head_dim;
    let span = hi - lo;
    let cpos: Vec<usize> = [0, 1, span / 3, span / 2, span.saturating_sub(1)].iter().map(|&o| lo + o.min(span.saturating_sub(1))).collect();
    let pick = |x: &[f32]| -> Vec<f32> { cpos.iter().flat_map(|&p| x[p * kvd..(p + 1) * kvd].iter().copied()).collect() };
    npy::write_f32(&dir.join("ctx.l0.k.npy"), &[cpos.len(), kvd], &pick(&ctx.k[0]))?;
    npy::write_f32(&dir.join("ctx.l0.v.npy"), &[cpos.len(), kvd], &pick(&ctx.v[0]))?;
    let cproj: Vec<f32> = cpos.iter().flat_map(|&p| draft.project(&taps[p * width..(p + 1) * width])).collect();
    npy::write_f32(&dir.join("ctx.c.npy"), &[cpos.len(), d], &cproj)?;
    let mut anchors = Vec::new();
    for (i, &t) in a.diag_at.iter().enumerate() {
        let m = ms[i];
        let tok = seq[m];
        let mut x0 = rf.embed(&[tok]);
        for _ in 1..b {
            x0.extend_from_slice(mask);
        }
        let mut tr = Trace::new();
        let h = draft.block(&x0, &[m], ctx, Some(&mut tr));
        let p = draft.propose(&rf.w.unembed, rf.w.cfg.unpadded_vocab, &h, &[tok], false).remove(0);
        let k = ts.iter().position(|&x| x == t).ok_or(format!("--diag-at {t} is not a generated index here"))?;
        let mut batched = props[k].clone();
        batched.pad_hits = 0;
        let same = batched == p;
        npy::write_f32(&dir.join(format!("t{t}.x0.npy")), &[b, d], &x0)?;
        for (name, v) in &tr {
            npy::write_f32(&dir.join(format!("t{t}.{name}.npy")), &[b, v.len() / b], v)?;
        }
        let np = b - 1;
        let kk = dc.top_k;
        npy::write_f32(&dir.join(format!("t{t}.cand.npy")), &[np, kk], &p.cand.iter().map(|&x| x as f32).collect::<Vec<_>>())?;
        npy::write_f32(&dir.join(format!("t{t}.unary.npy")), &[np, kk], &p.unary)?;
        npy::write_f32(&dir.join(format!("t{t}.sel.npy")), &[np, dc.rank], &p.sel)?;
        npy::write_f32(&dir.join(format!("t{t}.path.npy")), &[np, kk], &p.path)?;
        println!("diag t={t} (m {m}, anchor {tok}): ids {:?} q {:?}; one-at-a-time = batched: {same}", p.ids, p.q);
        anchors.push(json!({"t": t, "m": m, "anchor": tok, "ids": p.ids, "q": p.q, "batched_equal": same,
            "trace": tr.iter().map(|x| x.0.clone()).collect::<Vec<_>>()}));
    }
    let v = json!({"record_P": plen, "tap_lo": lo, "tap_hi": hi, "tap_rms": rms, "ctx_positions": cpos, "mask_row": format!("{:?}", a.mask_row),
        "mask_token": dc.mask_token, "synthetic_taps": a.synthetic_taps, "anchors": anchors, "seq_len": seq.len()});
    write_json(&dir.join("diag.json"), &v)?;
    if anchors.iter().any(|x| x["batched_equal"] != true) {
        return Err("a one-anchor block differs from the batched one".into());
    }
    Ok(v)
}
