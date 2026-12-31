//! `inkpot serve <model> --backend ref`: the OpenAI-compatible endpoint answering from the CPU
//! reference (`reference::forward`), for Linux CPU hosts without Metal. Every request is cold (a
//! fresh session; no KV reuse, no checkpoint, no slots), one at a time, the rest wait in arrival
//! order. The request and response layers are the Metal server's own (`api`, `template`,
//! `tokenizer`, `chat`, `sample`, `http`), so a request body renders the same prompt ids and a list
//! of generated ids makes the same message.
//!
//! A request computes what `inkpot ref --ids <prompt> --generate N` computes, by the same calls in the
//! same order: the prompt through `Reference::forward` in chunks of `--chunk` (the last chunk ends at
//! the prompt's last token), `Reference::logits` of that last row, then one `forward` and one `logits`
//! per generated token. Greedy takes `cmd::top2`'s argmax (ref's), so the ids are the same bits; the
//! reference's chunk size and thread count change no bit. With `--edit <spec.json>` the weights are
//! `Weights::with_edit`'s, applied at load in private memory.
//!
//! Threads, as in `serve::server`: the main thread accepts on 127.0.0.1, each connection gets a thread
//! that checks, renders and tokenizes (a bad request is a 400 before it waits) and queues a job; one
//! worker owns the reference and runs one job at a time. A client that goes cancels its job, queued or
//! running (checked between chunks and between tokens). The worker's state is per request, so a failed
//! or panicking request leaves nothing behind for the next one.
//!
//! Compiled where the Metal server is not (`serve/mod.rs`), so the macOS build is unchanged.

use std::collections::BTreeMap;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use super::{Flags, Trunk};
use super::api::{self, ApiError, ChatRequest, ToolChoice, Usage};
use super::chat::{Event, Marks, Message, OutputDecoder, StopMatcher, ToolCall, base_stops};
use super::http::{self, HttpError};
use super::json::J;
use super::sample::{self, Params, Rng};
use super::template::ChatTemplate;
use super::tokenizer::Tokenizer;
use crate::reference::cmd::top2;
use crate::reference::config::TextConfig;
use crate::reference::edit::Edit;
use crate::reference::forward::Reference;
use crate::reference::weights::Weights;
use crate::safetensors::SafeTensors;

const USAGE: &str = "\
usage: inkpot serve [<model.safetensors>] --backend ref [--ckpt <dir>] [--port 18431] [--max-ctx 8192] [--threads 16]
                    [--chunk 64] [--trunk auto|instruct|base] [--experimental-use-inkling-base] [--edit <spec.json>] [--cartridge <dir>] [--characters <dir>]
                    [--model-id inkling-2-mini] [--max-lifetime <s>] [--pidfile <f>]
                    [--record <dir>] [--sampler f32|exact] [--keepalive <s>]
  OpenAI-compatible chat endpoint on 127.0.0.1:<port> (never another address), answering from the
  CPU reference (`inkpot ref`'s forward pass, f32 throughout): POST /v1/chat/completions (streamed or not),
  GET /v1/models, GET /health, POST /v1/characters/reload. Every request is cold, one at a time, the rest
  wait in arrival order. A greedy request generates the ids `inkpot ref --ids <prompt ids> --generate N
  --threads T --chunk C` generates. --ckpt: tokenizer.json, config.json, and (for Instruct)
  chat_template.jinja (default: the model's directory). --trunk: auto|instruct|base (default auto:
  instruct if chat_template.jinja is present, base otherwise). --experimental-use-inkling-base: opt in
  to experimental Inkling-2-Mini-Base (raw Base trunk) support (required for --trunk base or
  auto-detected Base checkpoints). --max-ctx: positions a request may hold (prompt + generated; a prompt of that
  many tokens is a 400). --threads: the reference's thread pool. --chunk: positions a prefill chunk takes
  (ref's default 64; no chunk size changes a bit). --edit: weight edit spec (replacement tensors, gate-row
  deletions, a pass count; reference/edit.rs), applied at load in private memory; /health names it.
  --record: each request's prompt and generated ids and each generated token's top-2 logits to
  <dir>/<id>.json. --sampler: as the Metal server's (default f32). --keepalive S (off by default): a
  non-streamed answer not ready after S seconds goes out as a 200 with chunked encoding and a space every S
  seconds until the JSON (for clients with a read timeout under a long request's time; an error after that
  point is a 200 whose body is the error). --max-lifetime: exit after that many seconds whatever happens.
  Accepted because they hold here: --no-reuse, --kv f32, --no-pack. The Metal server's other flags are
  refused, with the reason.
";

/// The Metal server's flags that mean nothing here, with why (`--kv half` and `--pack` are refused by value).
const REFUSED: [(&str, &str); 11] = [
    ("exact-resume", "every request here is cold: there is no resume to make exact"),
    ("idle-release", "nothing is wired here (no GPU buffers): the weights are a plain read-only mmap"),
    ("force-routes", "not built for this backend (a Metal debugging aid); `inkpot ref --load-routes` forces experts on the CPU"),
    ("abort-under", "macOS memory pressure guard (kern.memorystatus_level); not used on Linux"),
    ("start-min", "macOS memory pressure guard (kern.memorystatus_level); not used on Linux"),
    ("slots", "one request at a time here, every request cold: no slots"),
    ("batch", "one request at a time here: no batching"),
    ("mix-chunk", "one request at a time here: nothing is interleaved"),
    ("prefill-share", "one request at a time here: nothing is interleaved"),
    ("one-row-steps", "one request at a time here: there are no B-row steps"),
    ("pack", "the CPU reference reads the model file's BF16 tensors; a pack is decoded only by the Metal kernels"),
];

#[derive(Clone, Debug)]
pub struct Args {
    pub model: PathBuf,
    pub ckpt: PathBuf,
    pub port: u16,
    pub max_ctx: usize,
    pub threads: usize,
    pub chunk: usize,
    pub trunk: String,
    pub experimental_base: bool,
    pub edit: Option<PathBuf>,
    pub cartridge: Option<PathBuf>,
    pub characters: Option<PathBuf>,
    pub model_id: Option<String>,
    pub max_lifetime: Option<Duration>,
    pub pidfile: Option<PathBuf>,
    pub record: Option<PathBuf>,
    pub f32_sampler: bool,
    /// --keepalive S: a non-streamed answer not ready after S seconds is sent as a 200 with chunked encoding, a
    /// space every S seconds until the body (JSON allows leading whitespace). Off by default.
    pub keepalive: Option<Duration>,
    /// --profile <record.json>: a diagnostic, not a server (see `profile`).
    pub profile: Option<PathBuf>,
    /// --bandwidth <record.json>: R2's diagnostic, not a server (see `bandwidth`).
    pub bandwidth: Option<PathBuf>,
    pub max_body: usize,
    /// Suppress per-request stderr logs (used when hosted in-process by `inkpot studio`).
    pub quiet: bool,
}

impl Args {
    pub fn resolved_model_id(&self, trunk: Trunk) -> String {
        self.model_id.clone().unwrap_or_else(|| match trunk {
            Trunk::Instruct => "inkling-2-mini".into(),
            Trunk::Base => "inkling-2-mini-base".into(),
        })
    }
}

/// The command line (without `serve`) → Args, or why not. `--backend ref` must be there.
pub fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut f = Flags::parse(
        args,
        &[
            "no-reuse",
            "exact-resume",
            "no-pack",
            "one-row-steps",
            "experimental-use-inkling-base",
        ],
    )?;
    match f.take("backend").as_deref() {
        Some("ref") => {}
        Some("metal") | None => return Err("serve's Metal backend needs macOS; on Linux: inkpot serve <model.safetensors> --backend ref …".into()),
        Some(b) => return Err(format!("--backend takes ref (on Linux), not {b:?}")),
    }
    let model = match f.positional.as_slice() {
        [p] => PathBuf::from(p),
        [] => crate::init::resolve_default_model().ok_or_else(|| {
            format!(
                "serve takes one safetensors file — no model configured, run `inkpot init` (or pass <model.safetensors>)\n{USAGE}"
            )
        })?,
        _ => return Err(format!("serve takes one safetensors file\n{USAGE}")),
    };
    // Statements of what this server always does: accepted, and they change nothing.
    f.switch("no-reuse");
    f.switch("no-pack");
    match f.take("kv").as_deref() {
        None | Some("f32") => {}
        Some(k) => return Err(format!("--kv {k}: the CPU reference keeps its KV cache in f32 only (--kv f32, or no --kv)")),
    }
    for (name, why) in REFUSED {
        if f.switch(name) || f.take(name).is_some() {
            return Err(format!("--{name} is not a flag of --backend ref: {why}"));
        }
    }
    let secs = |v: Option<f64>| v.filter(|s| *s > 0.0).map(Duration::from_secs_f64);
    let cartridge = f.take("cartridge").map(PathBuf::from);
    let characters = f.take("characters").map(PathBuf::from).or_else(|| {
        if cartridge.is_none() {
            crate::init::resolve_default_characters_dir()
        } else {
            None
        }
    });
    let a = Args {
        ckpt: f.take("ckpt").map(PathBuf::from).unwrap_or_else(|| model.parent().unwrap_or(std::path::Path::new(".")).to_path_buf()),
        model,
        port: f.num("port")?.unwrap_or(18431),
        max_ctx: f.num("max-ctx")?.unwrap_or(8192),
        threads: f.num("threads")?.unwrap_or(16),
        chunk: f.num("chunk")?.unwrap_or(64),
        trunk: f.take("trunk").unwrap_or_else(|| "auto".into()),
        experimental_base: f.switch("experimental-use-inkling-base"),
        edit: f.take("edit").map(PathBuf::from),
        cartridge,
        characters,
        model_id: f.take("model-id"),
        max_lifetime: secs(f.num("max-lifetime")?),
        pidfile: f.take("pidfile").map(PathBuf::from),
        record: f.take("record").map(PathBuf::from),
        f32_sampler: match f.take("sampler").as_deref() {
            None | Some("f32") => true,
            Some("exact") => false,
            Some(s) => return Err(format!("--sampler takes f32 or exact, not {s:?}")),
        },
        keepalive: secs(f.num("keepalive")?),
        profile: f.take("profile").map(PathBuf::from),
        bandwidth: f.take("bandwidth").map(PathBuf::from),
        max_body: 64 << 20,
        quiet: false,
    };
    f.done()?;
    Trunk::validate_flag(&a.trunk)?;
    if a.trunk.trim().eq_ignore_ascii_case("base") {
        super::require_experimental_base(Trunk::Base, a.experimental_base)?;
    }
    if a.port < 1024 || a.max_ctx < 16 || a.chunk == 0 || a.threads == 0 {
        return Err("--port must be at least 1024, --max-ctx at least 16, --chunk and --threads at least 1".into());
    }
    Ok(a)
}

pub fn cli(args: &[String]) -> Result<bool, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") || args.is_empty() {
        print!("{USAGE}");
        return Ok(true);
    }
    let a = parse_args(args)?;
    match (&a.profile, &a.bandwidth) {
        (Some(p), _) => profile(&a, p),
        (None, Some(p)) => bandwidth(&a, p),
        (None, None) => run(a),
    }
}

/// `--profile <record.json>` (a diagnostic of this backend; it serves nothing): where the reference's time
/// goes in one prefill chunk of the record's first `--chunk` prompt ids, and in one decode step after it. It
/// times the real `forward` (chunk, then 8 decode steps), then, visit by visit on the real weights, the same
/// op classes on an input of the same shape: the attention projections (q, k, v, r, gate, sinks, the dynamic
/// convolutions' projections, o), the attention core over the chunk's keys, the MoE (router and experts), the
/// controllers' gates (passes 2 and 3 of the core) and the head. What the classes do not cover (norms, depth
/// mixes, short convolutions, clips) is the forward's time minus their sum. Nothing here is on a request's path.
fn profile(a: &Args, rec: &std::path::Path) -> Result<bool, String> {
    use crate::reference::ops::{KvCache, attention, bias_table, matmul};
    use crate::reference::weights::KvConv;
    rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global().map_err(|e| e.to_string())?;
    let r: Value = serde_json::from_str(&std::fs::read_to_string(rec).map_err(|e| format!("{}: {e}", rec.display()))?).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = r["prompt_ids"].as_array().ok_or("--profile: the record has no prompt_ids")?.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect();
    let t = a.chunk.min(ids.len());
    let st = SafeTensors::open(&a.model).map_err(|e| e.to_string())?;
    let cfg = TextConfig::load(&a.ckpt.join("config.json"))?;
    let rf = Reference::new(Weights::new(&st, cfg.clone())?, false);
    let (d, c) = (cfg.hidden, &cfg);
    let clock = |f: &mut dyn FnMut()| {
        let t0 = Instant::now();
        f();
        t0.elapsed().as_secs_f64()
    };
    // The real thing: one chunk from position 0, then 8 decode steps (each with its head).
    let mut s = rf.session();
    let mut last = Vec::new();
    let fwd = clock(&mut || last = rf.forward(&mut s, &ids[..t], None).0);
    let mut tok = top2(&rf.logits(&last[(t - 1) * d..])).0.0 as u32;
    let mut steps = Vec::new();
    for _ in 0..8 {
        let mut h = Vec::new();
        let ts = clock(&mut || h = rf.forward(&mut s, &[tok], None).0);
        let mut lg = Vec::new();
        let th = clock(&mut || lg = rf.logits(&h));
        steps.push((ts, th));
        tok = top2(&lg).0.0 as u32;
    }
    let dec = steps.iter().map(|x| x.0).sum::<f64>() / steps.len() as f64;
    let head1 = steps.iter().map(|x| x.1).sum::<f64>() / steps.len() as f64;
    // The classes, at t rows (the chunk) and at 1 row (a decode step), on each visit's own weights.
    let x = rf.embed(&ids[..t]);
    let x1 = x[(t - 1) * d..].to_vec();
    let mut tot = [[0f64; 5]; 2]; // [prefill, decode] × [projections, attention core, moe, controllers, -]
    for (vi, v) in c.visits().iter().enumerate() {
        let l = &rf.w.layers[v.layer];
        let (hq, hkv, hd, rl) = (l.heads, l.kv_heads, l.head_dim, l.rel_len);
        let mut kv = KvCache::new(hkv * hd, l.sliding.then_some(c.window));
        for (k, (xx, rows)) in [(&x, t), (&x1, 1usize)].into_iter().enumerate() {
            let mut q = Vec::new();
            let mut rr = Vec::new();
            let mut sinks = Vec::new();
            let mut kk = Vec::new();
            let mut vv = Vec::new();
            tot[k][0] += clock(&mut || {
                q = matmul(&l.wq, xx, rows);
                rr = matmul(&l.wr, xx, rows);
                let _g = matmul(&l.wgate, xx, rows);
                sinks = matmul(&l.wsink, xx, rows);
                kk = matmul(&l.wk, xx, rows);
                vv = matmul(&l.wv, xx, rows);
                for conv in [&l.k_conv, &l.v_conv] {
                    if let KvConv::Dynamic { proj, .. } = conv {
                        let _p = matmul(proj, xx, rows);
                    }
                }
                let _o = matmul(&l.wo, &q, rows);
            });
            // The core over this chunk's keys (the prefill chunk at position 0; the decode step after it).
            let pos0 = kv.next_pos();
            kv.append(&kk, &vv);
            let bias = bias_table(&rr, &l.rel_proj.to_f32(), c.d_rel, rl, false);
            tot[k][1] += clock(&mut || {
                let _a = attention(&q, &kv, &bias, &sinks, pos0, hq, hkv, hd, rl, l.sliding.then_some(c.window), false, None);
            });
            tot[k][2] += clock(&mut || {
                let _m = rf.moe(l, xx, usize::MAX, 0);
            });
            if let (true, Some(ctl)) = (v.pass > 0, l.controllers.as_ref()) {
                tot[k][3] += clock(&mut || {
                    for g in ctl {
                        let _y = rf.gate(g, xx, xx);
                    }
                });
            }
        }
        let _ = vi;
    }
    let head_t = clock(&mut || {
        let _l = rf.logits(&x1);
    });
    // A request's prefill is its chunks' forwards and the last row's head.
    let pre = fwd + head_t;
    let row = |name: &str, p: f64, dd: f64| println!("| {name} | {p:.3} | {:.1} % | {dd:.4} | {:.1} % |", 100.0 * p / pre, 100.0 * dd / (dec + head1));
    println!("profile: {} prompt ids of {}, a chunk of {t} at position 0, {} threads: forward {fwd:.3} s + head {head_t:.3} s ({:.1} tok/s); a decode step {dec:.4} s + head {head1:.4} s ({:.2} tok/s)",
        ids.len(), rec.display(), a.threads, t as f64 / pre, 1.0 / (dec + head1));
    println!("| class | prefill chunk s | share of the forward | decode step s | share of a token |");
    println!("|---|---:|---:|---:|---:|");
    let names = ["attention projections (q k v r gate sinks conv-proj o)", "attention core", "MoE (router + 8 experts a row)", "controllers (passes 2-3)"];
    for (i, n) in names.iter().enumerate() {
        row(n, tot[0][i], tot[1][i]);
    }
    row("head (one row)", if t > 0 { head_t } else { 0.0 }, head1);
    let covered = [tot[0].iter().sum::<f64>() + head_t, tot[1].iter().sum::<f64>() + head1];
    row("the rest (norms, depth mixes, convolutions, clips; the forward minus the above)", pre - covered[0], dec + head1 - covered[1]);
    Ok(true)
}

/// R2: `--bandwidth <record.json>` (a diagnostic of this backend; it serves nothing): the memory ceiling of a
/// decode step. The record's first `--chunk` prompt ids run through `forward`, then one decode step with the
/// route log on. The bytes that step reads are then streamed (summed as u64 words; nothing decoded, nothing
/// written) by 1, 4, 8 and 16 threads: (1) its experts' (each chosen expert's w13 and w2 codes and scales, 48
/// visits × 8, as contiguous ranges of the mapping, in visit order), (2) its BF16 matrices' (the attention
/// projections, the routers, the controllers of passes 2-3, the head's rows), (3) both, and (4) one contiguous
/// span of the experts' size (whole w13 tensors, layer after layer). Each: a warm-up pass, then five timed passes;
/// all of it without and with a software prefetch 1 KiB and 4 KiB ahead. A decode step cannot read its bytes
/// faster than the best of these.
fn bandwidth(a: &Args, rec: &std::path::Path) -> Result<bool, String> {
    use crate::reference::weights::{Bf16Mat, ExpertFormat, ExpertMat, KvConv};
    use rayon::prelude::*;
    rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global().map_err(|e| e.to_string())?;
    let r: Value = serde_json::from_str(&std::fs::read_to_string(rec).map_err(|e| format!("{}: {e}", rec.display()))?).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = r["prompt_ids"].as_array().ok_or("--bandwidth: the record has no prompt_ids")?.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect();
    let t = a.chunk.min(ids.len());
    let st = SafeTensors::open(&a.model).map_err(|e| e.to_string())?;
    let cfg = TextConfig::load(&a.ckpt.join("config.json"))?;
    let mut rf = Reference::new(Weights::new(&st, cfg.clone())?, false);
    let d = cfg.hidden;
    let mut s = rf.session();
    let last = rf.forward(&mut s, &ids[..t], None).0;
    let tok = top2(&rf.logits(&last[(t - 1) * d..])).0.0 as u32;
    rf.route_log = Some(Mutex::new(crate::routes::Routes::default()));
    let step0 = Instant::now();
    let _ = rf.forward(&mut s, &[tok], None);
    let step_s = step0.elapsed().as_secs_f64();
    let routes = rf.route_log.take().unwrap().into_inner().unwrap();
    let chosen = routes.by_pos.get(&t).ok_or("--bandwidth: no routes at the decode step")?;
    let expert_ranges = |m: &ExpertMat, e: usize| -> [(*const u8, usize); 2] {
        let (nb, ns) = match m.format {
            ExpertFormat::Nvfp4 => (m.cols / 2, m.cols / 16),
            ExpertFormat::Mxfp8 => (m.cols, m.cols / 32),
        };
        [(m.data[e * m.rows * nb..].as_ptr(), m.rows * nb), (m.scales[e * m.rows * ns..].as_ptr(), m.rows * ns)]
    };
    let bf = |m: &Bf16Mat, rows: usize| -> (*const u8, usize) { (m.data.as_ptr() as *const u8, rows * m.cols * 2) };
    let mut experts: Vec<(*const u8, usize)> = Vec::new();
    let mut dense: Vec<(*const u8, usize)> = Vec::new();
    for (vi, v) in cfg.visits().iter().enumerate() {
        let l = &rf.w.layers[v.layer];
        for &e in &chosen[vi] {
            experts.extend(expert_ranges(&l.w13, e));
            experts.extend(expert_ranges(&l.w2, e));
        }
        for m in [&l.wq, &l.wk, &l.wv, &l.wr, &l.wgate, &l.wsink, &l.wo, &l.router] {
            dense.push(bf(m, m.rows));
        }
        for conv in [&l.k_conv, &l.v_conv] {
            if let KvConv::Dynamic { proj, .. } = conv {
                dense.push(bf(proj, proj.rows));
            }
        }
        if let (true, Some(ctl)) = (v.pass > 0, l.controllers.as_ref()) {
            for g in ctl {
                dense.extend([bf(&g.down, g.down.rows), bf(&g.forget, g.forget.rows), bf(&g.gain, g.gain.rows)]);
            }
        }
    }
    dense.push(bf(&rf.w.unembed, cfg.unpadded_vocab));
    let total = |rs: &[(*const u8, usize)]| rs.iter().map(|x| x.1).sum::<usize>();
    let eb = total(&experts);
    let mut contiguous = Vec::new();
    let mut left = eb;
    for l in &rf.w.layers {
        if left == 0 {
            break;
        }
        let n = l.w13.data.len().min(left);
        contiguous.push((l.w13.data.as_ptr(), n));
        left -= n;
    }
    let both: Vec<(*const u8, usize)> = experts.iter().chain(&dense).copied().collect();
    // Pieces of at most 256 KiB, so every thread count has work to share.
    let pieces = |rs: &[(*const u8, usize)]| -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for &(p, n) in rs {
            let mut o = 0;
            while o < n {
                let k = (n - o).min(256 << 10);
                out.push((p as usize + o, k));
                o += k;
            }
        }
        out
    };
    fn sum_words(b: &[u8]) -> u64 {
        let pf = PF.load(Ordering::Relaxed);
        let mut acc = [0u64; 8];
        let mut ch = b.chunks_exact(64);
        let base = b.as_ptr();
        let mut off = 0usize;
        for c in &mut ch {
            #[cfg(target_arch = "x86_64")]
            if pf > 0 && off + pf < b.len() {
                // SAFETY: a prefetch hint inside the slice.
                unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(base.add(off + pf) as *const i8) };
            }
            off += 64;
            for (i, x) in acc.iter_mut().enumerate() {
                *x = x.wrapping_add(u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap()));
            }
        }
        ch.remainder().iter().fold(acc.iter().fold(0, |s, &x| s ^ x), |s, &x| s.wrapping_add(x as u64))
    }
    println!("bandwidth: decode step at position {t} of {} ({} threads: {step_s:.4} s); its experts {:.3} GB, its BF16 matrices {:.3} GB",
        rec.display(), a.threads, eb as f64 / 1e9, total(&dense) as f64 / 1e9);
    println!("| what | GB | threads | GB/s median of 5 (min, max) | ms a pass |");
    println!("|---|---:|---:|---:|---:|");
    let sets: [(&str, &[(*const u8, usize)]); 4] =
        [("a decode step's experts (48 visits × 8, w13 + w2, codes + scales)", &experts), ("its BF16 matrices (projections, routers, controllers, head)", &dense), ("both (the whole step's weights)", &both), ("one contiguous span of the experts' size (w13 tensors)", &contiguous)];
    static PF: AtomicUsize = AtomicUsize::new(0);
    let mut check = 0u64;
    // Without and with a software prefetch this far ahead of the loads: the hardware's own prefetch alone
    // leaves a thread at about 6 GB/s on these mapped pages (R2's first reading).
    for pf in [0usize, 1024, 4096] {
        PF.store(pf, Ordering::Relaxed);
        println!("bandwidth: software prefetch distance {pf} B (0: none)");
        for (name, rs) in sets {
            let ps = pieces(rs);
            let bytes = total(rs);
            for n in [1usize, 4, 8, 16] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().map_err(|e| e.to_string())?;
                let mut times = Vec::new();
                for pass in 0..6 {
                    let t0 = Instant::now();
                    // SAFETY: every piece lies inside a tensor of the read-only mapping `st`, which outlives this.
                    let x = pool.install(|| ps.par_iter().map(|&(p, k)| sum_words(unsafe { std::slice::from_raw_parts(p as *const u8, k) })).reduce(|| 0, |a, b| a ^ b));
                    check ^= std::hint::black_box(x);
                    if pass > 0 {
                        times.push(t0.elapsed().as_secs_f64());
                    }
                }
                times.sort_by(f64::total_cmp);
                let gbs = |s: f64| bytes as f64 / s / 1e9;
                println!("| {name} | {:.3} | {n} | {:.1} ({:.1}, {:.1}) | {:.1} |", bytes as f64 / 1e9, gbs(times[2]), gbs(times[4]), gbs(times[0]), times[2] * 1e3);
            }
        }
    }
    println!("bandwidth: checksum {check:016x}");
    Ok(true)
}

// ---------------------------------------------------------------------------------------------
// Jobs, status and what the worker sends back.

struct Job {
    id: String,
    req: ChatRequest,
    prompt: Vec<u32>,
    character_id: Option<String>,
    speaker_name: String,
    effective_knobs: BTreeMap<String, f32>,
    variant_key: u64,
    body: Option<String>,
    cancel: Arc<AtomicBool>,
    tx: Sender<Ev>,
    enqueued: Instant,
    admission: Value,
}

enum WorkerMsg {
    Chat(Job),
    Reload(Sender<Result<Value, String>>),
}

enum Ev {
    /// Prompt tokens processed so far (every few seconds during a long prefill).
    Progress(usize, usize),
    Reasoning(String),
    Content(String),
    Tool(usize, String, ToolCall),
    Done { finish: &'static str, usage: Usage, timings: Value },
    Error(ApiError),
}

#[derive(Default)]
struct Status {
    state: &'static str,
    error: Option<String>,
    busy: bool,
    requests: u64,
    load_s: f64,
    map: (usize, usize),
    passes: usize,
    edit: Option<Value>,
}

struct Shared {
    tok: Tokenizer,
    tpl: Option<ChatTemplate>,
    trunk: Trunk,
    model_id: String,
    marks: Option<Marks>,
    base_eos: u32,
    reg: RwLock<Arc<crate::cartridge::Registry>>,
    args: Args,
    status: Mutex<Status>,
    queued: AtomicUsize,
    active_conns: AtomicUsize,
    serial: AtomicUsize,
    started: u64,
}

impl Shared {
    #[inline]
    fn quiet(&self) -> bool {
        self.args.quiet || crate::is_tui_stderr_suppressed()
    }
}

const MAX_CONNS: usize = 64;

struct ConnGuard(Arc<Shared>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.active_conns.fetch_sub(1, Ordering::Relaxed);
    }
}

fn now_s() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn ms(d: Duration) -> f64 {
    (d.as_secs_f64() * 1e6).round() / 1e3
}

fn rate(n: usize, d: Duration) -> Option<f64> {
    (n > 0 && d.as_secs_f64() > 0.0).then(|| (n as f64 / d.as_secs_f64() * 100.0).round() / 100.0)
}

/// A `key: N kB` line of a /proc file, in bytes.
fn proc_kb(path: &str, key: &str) -> Option<u64> {
    let s = std::fs::read_to_string(path).ok()?;
    let l = s.lines().find(|l| l.starts_with(key) && l[key.len()..].starts_with(':'))?;
    l[key.len() + 1..].trim().trim_end_matches("kB").trim().parse::<u64>().ok().map(|k| k * 1024)
}

fn gib(b: u64) -> f64 {
    (b as f64 / (1u64 << 30) as f64 * 1000.0).round() / 1000.0
}

/// The effort a request named, as the template receives it ("unset" for none).
fn effort_name(r: &ChatRequest) -> String {
    match &r.reasoning_effort {
        None => "unset".into(),
        Some(J::Str(s)) => s.clone(),
        Some(j) => j.to_compact(),
    }
}

// ---------------------------------------------------------------------------------------------
// The engine side: one request, cold.

#[derive(Debug)]
enum GenError {
    Cancelled,
    Engine(String),
}

/// What a finished request hands to `end`.
struct Outcome {
    finish: &'static str,
    usage: Usage,
    timings: Value,
    msg: Message,
    generated: Vec<u32>,
    /// The top two logits before each generated token ([id, logit, id, logit]), for --record.
    margins: Vec<[f64; 4]>,
}

/// The message as it is built, and the events a stream sends (`server::Stream::emit`'s rules).
struct Emitter<'j> {
    job: &'j Job,
    msg: Message,
    stop: StopMatcher,
    stopped: bool,
}

impl Emitter<'_> {
    fn send(&self, e: Ev) {
        if self.job.tx.send(e).is_err() {
            self.job.cancel.store(true, Ordering::Relaxed);
        }
    }

    fn emit(&mut self, e: Event) {
        match e {
            Event::Reasoning(s) => {
                self.msg.reasoning.push_str(&s);
                self.send(Ev::Reasoning(s));
            }
            Event::Content(s) => {
                if self.stopped {
                    return;
                }
                let (out, hit) = self.stop.push(&s);
                if !out.is_empty() {
                    self.msg.content.push_str(&out);
                    self.send(Ev::Content(out));
                }
                self.stopped |= hit;
            }
            Event::Tool(c) => {
                if !self.stopped {
                    let held = self.stop.finish();
                    if !held.is_empty() {
                        self.msg.content.push_str(&held);
                        self.send(Ev::Content(held));
                    }
                }
                let i = self.msg.tool_calls.len();
                self.msg.tool_calls.push(c.clone());
                self.send(Ev::Tool(i, call_id(&self.job.id, i), c));
                if !self.job.req.parallel_tool_calls {
                    self.stopped = true;
                }
            }
        }
    }
}

fn call_id(job_id: &str, i: usize) -> String {
    format!("call_{}_{i}", &job_id[9..])
}

/// One request from position 0: `inkpot ref --generate`'s loop, with the server's sampling, parsing,
/// stop strings and limits (those of `server::Stream`).
fn generate(rf: &Reference, sh: &Shared, job: &Job) -> Result<Outcome, GenError> {
    let t0 = Instant::now();
    let a = &sh.args;
    let r = &job.req;
    let n = job.prompt.len();
    let max_new = r.max_tokens.unwrap_or(usize::MAX).min(a.max_ctx - n);
    let params = Params { temperature: r.temperature, top_p: r.top_p, top_k: r.top_k, f32_sampler: a.f32_sampler };
    // tool_choice "none" (the prompt declares no tools, see `chat`): right after a block header only the
    // thinking and text marks may follow, and the tool-call mark never comes. On Trunk::Base, tools are
    // never parsed and generation runs as plain dialogue until <|endoftext|> or a StopMatcher hit.
    let (no_tools, banned, eos_id, mut parser, stop_matcher) = match sh.trunk {
        Trunk::Instruct => {
            let m = sh.marks.expect("instruct marks");
            let allow_tools = r.tool_choice != ToolChoice::None && r.tools.as_ref().is_some_and(|t| !t.is_empty());
            let no_tools = !allow_tools;
            let banned = if no_tools { vec![m.tool_json, m.tool_text] } else { vec![] };
            (no_tools, banned, m.eos, OutputDecoder::instruct(m, allow_tools), StopMatcher::new(r.stop.clone()))
        }
        Trunk::Base => (
            false,
            vec![],
            sh.base_eos,
            OutputDecoder::base(),
            StopMatcher::for_base(base_stops(&job.speaker_name, &r.stop)),
        ),
    };
    let mut rng = r.seed.map(Rng::new).unwrap_or_else(Rng::from_clock);
    let mut em = Emitter { job, msg: Message::default(), stop: stop_matcher, stopped: false };
    let cancelled = || job.cancel.load(Ordering::Relaxed);

    // The prompt, in chunks of --chunk; the last chunk's last row gives the first token's logits.
    let d = rf.w.cfg.hidden;
    let mut s = rf.session();
    let (mut at, mut chunks, mut last_progress) = (0, 0, Instant::now());
    let mut last = Vec::new();
    while at < n {
        if cancelled() {
            return Err(GenError::Cancelled);
        }
        let k = a.chunk.min(n - at);
        let (hid, _) = rf.forward(&mut s, &job.prompt[at..at + k], None);
        at += k;
        chunks += 1;
        if at == n {
            last = hid[(k - 1) * d..k * d].to_vec();
        }
        if last_progress.elapsed() > Duration::from_secs(5) {
            last_progress = Instant::now();
            em.send(Ev::Progress(at, n));
        }
    }
    let mut logits = rf.logits(&last);
    let t_prefill = t0.elapsed();
    let t_decode = Instant::now();

    let mut generated: Vec<u32> = Vec::new();
    let mut margins = Vec::new();
    let (mut reasoning_tokens, mut finish, mut ttft) = (0usize, "length", None);
    loop {
        if generated.len() >= max_new {
            break;
        }
        let ((i1, v1), (i2, v2)) = top2(&logits);
        if a.record.is_some() {
            margins.push([i1 as f64, v1 as f64, i2 as f64, v2 as f64]);
        }
        if logits.iter().all(|x| x.is_nan()) {
            return Err(GenError::Engine("the model produced no valid token: its logits are not numbers".into()));
        }
        // Greedy is ref's argmax (the first maximum) unless that id is banned; then, as everything sampled,
        // `sample.rs` as the Metal server calls it.
        let tok = if no_tools && parser.after_header() {
            let m = sh.marks.expect("instruct marks");
            sample::sample_only(&logits, &[m.think, m.text], &params, &mut rng)
        } else if params.greedy() && !banned.contains(&(i1 as u32)) {
            i1 as u32
        } else {
            sample::sample(&logits, &banned, &params, &mut rng)
        };
        generated.push(tok);
        ttft.get_or_insert_with(|| t0.elapsed());
        if tok == eos_id {
            finish = "stop";
            break;
        }
        for e in parser.push(tok, &sh.tok) {
            em.emit(e);
        }
        if parser.in_reasoning() {
            reasoning_tokens += 1;
        }
        if em.stopped {
            finish = "stop";
            break;
        }
        if generated.len() == max_new || s.pos >= a.max_ctx {
            break;
        }
        if cancelled() {
            return Err(GenError::Cancelled);
        }
        let (hid, _) = rf.forward(&mut s, &[tok], None);
        logits = rf.logits(&hid);
    }
    for e in parser.finish(&sh.tok) {
        em.emit(e);
    }
    let tail = em.stop.finish();
    if !tail.is_empty() && !em.stopped {
        em.msg.content.push_str(&tail);
        em.send(Ev::Content(tail));
    }
    if finish == "stop" && !em.msg.tool_calls.is_empty() {
        finish = "tool_calls";
    }
    let t_dec = t_decode.elapsed();
    let steps = generated.len().saturating_sub(1);
    let mut timings = json!({
        "backend": "ref",
        "threads": a.threads,
        "queue_ms": ms(t0 - job.enqueued),
        "admission": job.admission,
        "resume": "cold",
        "cache_n": 0,
        "prefix_reused": 0,
        "prompt_n": n,
        "prompt_ms": ms(t_prefill),
        "prompt_per_second": rate(n, t_prefill),
        "prefill": json!({"chunk": a.chunk, "chunks": chunks, "batched_n": n, "batched_ms": ms(t_prefill), "batched_per_second": rate(n, t_prefill), "steps": 0}),
        "ttft_ms": ttft.map(ms),
        "predicted_n": generated.len(),
        "predicted_ms": ms(t_dec),
        "predicted_per_second": rate(steps, t_dec),
        "effort": effort_name(r),
    });
    if let Some(cid) = &job.character_id {
        timings["character"] = json!(cid);
        timings["knobs"] = crate::cartridge::rounded_knobs_json(&job.effective_knobs);
        timings["variant_key"] = json!(format!("{:#018x}", job.variant_key));
    }
    let usage = Usage { prompt: n, completion: generated.len(), reasoning: reasoning_tokens, reused: 0 };
    Ok(Outcome { finish, usage, timings, msg: em.msg, generated, margins })
}

/// [id, bytes, added] for each distinct id: enough to decode the output without the tokenizer.
fn pieces(t: &Tokenizer, ids: &[u32]) -> Value {
    let mut u: Vec<u32> = ids.to_vec();
    u.sort_unstable();
    u.dedup();
    Value::Array(u.iter().map(|&i| json!([i, t.token_bytes(i), t.is_added(i)])).collect())
}

/// A request that ended: its log line, its --record file, then its last event.
fn end(sh: &Shared, job: &Job, res: Result<Outcome, GenError>, wall: Duration) {
    match res {
        Ok(o) => {
            if !sh.quiet() {
                eprintln!(
                    "serve: {} prompt {}, effort {}, generated {}, {}; prefill {} tok/s ({} chunks of {}), decode {} tok/s; {:.2} s",
                    job.id,
                    job.prompt.len(),
                    effort_name(&job.req),
                    o.generated.len(),
                    o.finish,
                    o.timings["prompt_per_second"],
                    o.timings["prefill"]["chunks"],
                    sh.args.chunk,
                    o.timings["predicted_per_second"],
                    wall.as_secs_f64()
                );
            }
            if let Some(dir) = &sh.args.record {
                let ids: Vec<String> = (0..o.msg.tool_calls.len()).map(|i| call_id(&job.id, i)).collect();
                let rec = json!({
                    "id": job.id, "backend": "ref", "threads": sh.args.threads, "chunk": sh.args.chunk,
                    "request": job.body.as_deref().map(|b| J::parse(b).map(|j| j.to_value()).unwrap_or(Value::Null)),
                    "prompt_ids": job.prompt, "generated_ids": o.generated, "finish": o.finish,
                    "pieces": pieces(&sh.tok, &o.generated),
                    "top2": o.margins,
                    "message": api::message_json(&o.msg, &ids),
                    "timings": o.timings,
                });
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(dir.join(format!("{}.json", job.id)), serde_json::to_string_pretty(&rec).unwrap());
            }
            // After the --record file, so a client that has its answer finds it complete.
            let _ = job.tx.send(Ev::Done { finish: o.finish, usage: o.usage, timings: o.timings });
        }
        Err(GenError::Cancelled) => {
            if !sh.quiet() {
                eprintln!("serve: {} cancelled (client gone)", job.id);
            }
        }
        Err(GenError::Engine(e)) => {
            if !sh.quiet() {
                eprintln!("serve: {} failed: {e}", job.id);
            }
            let _ = job.tx.send(Ev::Error(ApiError::new(500, "server_error", e)));
        }
    }
}

/// /health's edit block: the spec, its sha256, what it replaces and how many bytes that changes
/// (`Edit::changed_bytes`), and the gate deletions' counts (`Weights::with_edit`'s log).
fn edit_block(e: &Edit, st: &SafeTensors, log: &[Value]) -> Value {
    let spec = std::fs::read(&e.spec).map(|b| crate::pack::sha256::digest(&b)).ok();
    let gates: Vec<&Value> = log.iter().filter(|l| l.get("bits_set").is_some()).collect();
    let sum = |k: &str| gates.iter().filter_map(|g| g[k].as_u64()).sum::<u64>();
    let mut v = e.summary();
    v["spec_sha256"] = json!(spec);
    v["replacement_bytes"] = e.changed_bytes(st);
    v["gate"] = json!({"layers": gates.len(), "bits_set": sum("bits_set"), "already_zero": sum("already_zero"), "bytes_changed": sum("bytes_changed")});
    v
}

fn worker(sh: Arc<Shared>, rx: Receiver<WorkerMsg>, ready: Sender<Result<(), String>>) {
    let fail = |e: String| {
        let mut s = sh.status.lock().unwrap();
        s.state = "error";
        s.error = Some(e.clone());
        e
    };
    let t_load = Instant::now();
    let a = &sh.args;
    let st = match SafeTensors::open(&a.model) {
        Ok(s) => s,
        Err(e) => return drop(ready.send(Err(fail(format!("{}: {e}", a.model.display()))))),
    };
    let mut cfg = match TextConfig::load(&a.ckpt.join("config.json")) {
        Ok(c) => c,
        Err(e) => return drop(ready.send(Err(fail(e)))),
    };
    if cfg.unpadded_vocab != sh.tok.vocab_size() {
        return drop(ready.send(Err(fail(format!("the tokenizer has {} ids, the model {}", sh.tok.vocab_size(), cfg.unpadded_vocab)))));
    }
    // W1: an edit, applied at load in private memory (as `inkpot ref --edit`); none by default.
    let edit = match a.edit.as_ref().map(|p| Edit::load(p)).transpose() {
        Ok(e) => e,
        Err(e) => return drop(ready.send(Err(fail(e)))),
    };
    if let Some(p) = edit.as_ref().and_then(|e| e.passes) {
        cfg.passes = p;
    }
    let make_rf = |cfg: &TextConfig| -> Result<Reference<'_>, String> {
        let w = match &edit {
            Some(e) => Weights::with_edit(&st, cfg.clone(), e),
            None => Weights::new(&st, cfg.clone()),
        }?;
        let mut rf = Reference::new(w, false);
        rf.attn_tiled = true;
        Ok(rf)
    };
    let mut first_rf = Some(match make_rf(&cfg) {
        Ok(rf) => rf,
        Err(e) => return drop(ready.send(Err(fail(e)))),
    });
    {
        let mut s = sh.status.lock().unwrap();
        s.state = "ok";
        s.load_s = t_load.elapsed().as_secs_f64();
        s.map = (st.map.as_ptr() as usize, st.map.len());
        s.passes = cfg.passes;
        s.edit = edit.as_ref().map(|e| edit_block(e, &st, &first_rf.as_ref().unwrap().w.edit_log));
    }
    if let Some(e) = &edit {
        if !sh.quiet() {
            eprintln!("serve: --edit {}: {} ({}): {}", e.spec.display(), e.label, e.kind, serde_json::to_string(&first_rf.as_ref().unwrap().w.edit_log).unwrap());
        }
    }
    let _ = ready.send(Ok(()));
    'outer: loop {
        let reg_snap = sh.reg.read().unwrap().clone();
        let mut rf = match first_rf.take() {
            Some(rf) => rf,
            None => match make_rf(&cfg) {
                Ok(rf) => rf,
                Err(e) => {
                    let _ = fail(e);
                    break 'outer;
                }
            },
        };
        while let Ok(msg) = rx.recv() {
            match msg {
                WorkerMsg::Reload(reply) => {
                    let quiet = sh.quiet();
                    let res = crate::cartridge::Registry::load_quiet(
                        &sh.model_id,
                        sh.args.cartridge.as_deref(),
                        sh.args.characters.as_deref(),
                        &cfg,
                        quiet,
                    )
                    .map(|new_reg| {
                        new_reg.warn_trunk_mismatches_quiet(sh.trunk.as_str(), quiet);
                        let order = new_reg.order.clone();
                        let count = order.len();
                        *sh.reg.write().unwrap() = Arc::new(new_reg);
                        if !quiet {
                            eprintln!("serve: reloaded {count} character(s): {order:?}");
                        }
                        json!({
                            "status": "ok",
                            "characters": order,
                            "characters_count": count,
                        })
                    });
                    let ok = res.is_ok();
                    let _ = reply.send(res);
                    if ok {
                        // Drop `rf` and `reg_snap`, then re-bind `rf` over the already-mmapped `st`
                        // with the newly loaded registry snapshot.
                        continue 'outer;
                    }
                }
                WorkerMsg::Chat(job) => {
                    sh.queued.fetch_sub(1, Ordering::Relaxed);
                    if job.cancel.load(Ordering::Relaxed) {
                        if !sh.quiet() {
                            eprintln!("serve: {} cancelled while queued", job.id);
                        }
                        continue;
                    }
                    sh.status.lock().unwrap().busy = true;
                    let t = Instant::now();
                    // Activate this request's character cartridge & live knobs (0 ms, no weight copy).
                    rf.adapter = match &job.character_id {
                        Some(cid) => match reg_snap.characters.get(cid) {
                            Some(c) => match c.activate(&job.effective_knobs) {
                                Ok(ad) => Some(ad),
                                Err(e) => {
                                    end(&sh, &job, Err(GenError::Engine(e)), t.elapsed());
                                    let mut s = sh.status.lock().unwrap();
                                    s.busy = false;
                                    s.requests += 1;
                                    continue;
                                }
                            },
                            None => None,
                        },
                        None => None,
                    };
                    // Nothing outlives a request (its session is its own), so a panic fails that request only.
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| generate(&rf, &sh, &job)))
                        .unwrap_or_else(|p| Err(GenError::Engine(format!("the reference panicked: {}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()))));
                    rf.adapter = None;
                    end(&sh, &job, res, t.elapsed());
                    let mut s = sh.status.lock().unwrap();
                    s.busy = false;
                    s.requests += 1;
                }
            }
        }
        break 'outer;
    }
}

// ---------------------------------------------------------------------------------------------
// The HTTP side (`server::chat` and `server::handle`, with this backend's job and health).

fn health(sh: &Shared) -> Value {
    let (state, error, busy, requests, load_s, map, passes, edit) = {
        let s = sh.status.lock().unwrap();
        (s.state, s.error.clone(), s.busy, s.requests, s.load_s, s.map, s.passes, s.edit.clone())
    };
    let resident = (map.1 > 0).then(|| crate::meter::resident_bytes(map.0 as *const u8, map.1)).flatten();
    let a = &sh.args;
    let reg = sh.reg.read().unwrap().clone();
    json!({
        "status": state,
        "error": error,
        "backend": "ref",
        "trunk": sh.trunk.as_str(),
        "model": sh.model_id,
        "file": a.model,
        "busy": busy,
        "queued": sh.queued.load(Ordering::Relaxed),
        "requests": requests,
        "threads": a.threads,
        "chunk": a.chunk,
        "max_ctx": a.max_ctx,
        "reuse": false,
        "kv": "f32",
        "sampler": if a.f32_sampler { "f32" } else { "exact" },
        "passes": passes,
        "edit": edit,
        "characters": reg.order,
        "characters_count": reg.order.len(),
        "load_s": (load_s * 1000.0).round() / 1000.0,
        "weights_resident_gib": resident.map(gib),
        "rss_gib": proc_kb("/proc/self/status", "VmRSS").map(gib),
        "rss_peak_gib": proc_kb("/proc/self/status", "VmHWM").map(gib),
        "mem_available_gib": proc_kb("/proc/meminfo", "MemAvailable").map(gib),
    })
}

/// The next event for a waiting handler; None when the client has gone (the job is then cancelled)
/// or the worker dropped the job.
fn next_event(rx: &Receiver<Ev>, s: &TcpStream, cancel: &AtomicBool) -> Option<Ev> {
    loop {
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(e) => return Some(e),
            Err(RecvTimeoutError::Timeout) => {
                if http::peer_closed(s) {
                    cancel.store(true, Ordering::Relaxed);
                    return None;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

/// As `next_event`, but returns Some(None) when `until` passes first (time for a keep-alive byte).
fn next_event_or(rx: &Receiver<Ev>, s: &TcpStream, cancel: &AtomicBool, until: Option<Instant>) -> Option<Option<Ev>> {
    loop {
        let wait = match until {
            Some(t) => {
                let now = Instant::now();
                if now >= t {
                    return Some(None);
                }
                (t - now).min(Duration::from_millis(200))
            }
            None => Duration::from_millis(200),
        };
        match rx.recv_timeout(wait) {
            Ok(e) => return Some(Some(e)),
            Err(RecvTimeoutError::Timeout) => {
                if http::peer_closed(s) {
                    cancel.store(true, Ordering::Relaxed);
                    return None;
                }
            }
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

/// --keepalive for a non-streamed answer: after `every` without one, the 200 head with chunked encoding goes
/// out, then a one-space chunk every `every`, then the JSON as the last chunk.
struct KeepAlive {
    every: Option<Duration>,
    last: Instant,
    started: bool,
}

impl KeepAlive {
    fn next(&self) -> Option<Instant> {
        self.every.map(|e| self.last + e)
    }

    fn beat(&mut self, s: &mut TcpStream) -> io::Result<()> {
        use std::io::Write;
        if !self.started {
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")?;
            self.started = true;
        }
        s.write_all(b"1\r\n \r\n")?;
        s.flush()?;
        self.last = Instant::now();
        Ok(())
    }

    fn respond(&self, s: &mut TcpStream, status: u16, v: &Value) -> io::Result<()> {
        use std::io::Write;
        if !self.started {
            return http::respond_json(s, status, v);
        }
        let b = serde_json::to_string(v).unwrap();
        s.write_all(format!("{:x}\r\n{b}\r\n0\r\n\r\n", b.len()).as_bytes())?;
        s.flush()
    }
}

fn chat(sh: &Arc<Shared>, jobs: &Sender<WorkerMsg>, s: &mut TcpStream, body: &[u8]) -> io::Result<()> {
    let t_recv = Instant::now();
    let r = match api::parse_request(body) {
        Ok(r) => r,
        Err(e) => return http::respond_json(s, e.status, &e.body()),
    };
    let t_parsed = Instant::now();
    let state = sh.status.lock().unwrap().state;
    if state != "ok" {
        let e = ApiError::new(503, "server_error", format!("the model is not ready ({state})"));
        return http::respond_json(s, 503, &e.body());
    }
    let reg = sh.reg.read().unwrap().clone();
    let route = match super::resolve_chat_route(&reg, &r) {
        Ok(rt) => rt,
        Err(e) => return http::respond_json(s, e.status, &e.body()),
    };
    let msgs = super::maybe_prepend_system(&r.messages, route.system_prompt.as_deref(), r.ignore_character_system);
    let text = match sh.trunk {
        Trunk::Instruct => {
            // tool_choice "none": the tools are not declared (as the Metal server does; `generate` also makes a
            // call impossible).
            let tools = if r.tool_choice == ToolChoice::None { None } else { r.tools.as_deref() };
            let tpl = sh.tpl.as_ref().expect("instruct template loaded");
            match tpl.render(&msgs, tools, r.reasoning_effort.as_ref()) {
                Ok(t) => t,
                Err(e) => {
                    let param = if e.contains("reasoning_effort") { "reasoning_effort" } else { "messages" };
                    return http::respond_json(s, 400, &ApiError::bad(param, format!("chat template: {e}")).body());
                }
            }
        }
        Trunk::Base => super::format_base_prompt(&msgs, &route.speaker_name),
    };
    let t_rendered = Instant::now();
    let prompt = sh.tok.encode(&text);
    let t_encoded = Instant::now();
    if prompt.len() >= sh.args.max_ctx {
        let e = ApiError {
            status: 400,
            message: format!("the prompt is {} tokens; this server holds {} (prompt + completion)", prompt.len(), sh.args.max_ctx),
            param: Some("messages".into()),
            kind: "invalid_request_error",
            code: None,
        };
        return http::respond_json(s, 400, &e.body());
    }
    let serial = sh.serial.fetch_add(1, Ordering::Relaxed);
    let id = format!("chatcmpl-{:x}{:04x}", sh.started, serial);
    let created = now_s();
    let model = route.response_model;
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let (stream, include_usage) = (r.stream, r.include_usage);
    let job = Job {
        id: id.clone(),
        req: r,
        prompt,
        character_id: route.character_id,
        speaker_name: route.speaker_name,
        effective_knobs: route.effective_knobs,
        variant_key: route.variant_key,
        body: sh.args.record.is_some().then(|| String::from_utf8_lossy(body).into_owned()),
        cancel: cancel.clone(),
        tx,
        enqueued: Instant::now(),
        admission: json!({
            "parse_ms": ms(t_parsed - t_recv), "render_ms": ms(t_rendered - t_parsed), "tokenize_ms": ms(t_encoded - t_rendered),
            "total_ms": ms(t_recv.elapsed()),
        }),
    };
    sh.queued.fetch_add(1, Ordering::Relaxed);
    if jobs.send(WorkerMsg::Chat(job)).is_err() {
        sh.queued.fetch_sub(1, Ordering::Relaxed);
        return http::respond_json(s, 503, &ApiError::new(503, "server_error", "the worker has stopped").body());
    }
    if !stream {
        let mut msg = Message::default();
        let mut ids = Vec::new();
        let mut held = KeepAlive { every: sh.args.keepalive, last: Instant::now(), started: false };
        while let Some(ev) = next_event_or(&rx, s, &cancel, held.next()) {
            let ev = match ev {
                Some(ev) => ev,
                None => {
                    if held.beat(s).is_err() {
                        cancel.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                    continue;
                }
            };
            match ev {
                Ev::Progress(..) => {}
                Ev::Reasoning(t) => msg.reasoning.push_str(&t),
                Ev::Content(t) => msg.content.push_str(&t),
                Ev::Tool(_, cid, c) => {
                    msg.tool_calls.push(c);
                    ids.push(cid);
                }
                Ev::Done { finish, usage, timings } => {
                    return held.respond(s, 200, &api::completion_json(&id, created, &model, &msg, &ids, finish, &usage, timings));
                }
                Ev::Error(e) => return held.respond(s, e.status, &e.body()),
            }
        }
        return Ok(());
    }
    http::sse_head(s)?;
    let chunk = |delta: Value, finish: Option<&str>| serde_json::to_string(&api::chunk_json(&id, created, &model, delta, finish)).unwrap();
    let write = |s: &mut TcpStream, data: &str| -> bool {
        if http::sse(s, data).is_err() {
            cancel.store(true, Ordering::Relaxed);
            return false;
        }
        true
    };
    if !write(s, &chunk(json!({"role": "assistant", "content": ""}), None)) {
        return Ok(());
    }
    while let Some(ev) = next_event(&rx, s, &cancel) {
        let ok = match ev {
            Ev::Progress(done, total) => {
                use std::io::Write;
                let r = s.write_all(format!(": prefill {done}/{total}\n\n").as_bytes()).and_then(|_| s.flush());
                if r.is_err() {
                    cancel.store(true, Ordering::Relaxed);
                }
                r.is_ok()
            }
            Ev::Reasoning(t) => write(s, &chunk(json!({"reasoning_content": t}), None)),
            Ev::Content(t) => write(s, &chunk(json!({"content": t}), None)),
            Ev::Tool(i, cid, c) => {
                write(s, &chunk(json!({"tool_calls": [{"index": i, "id": cid, "type": "function", "function": {"name": c.name, "arguments": ""}}]}), None))
                    && write(s, &chunk(json!({"tool_calls": [{"index": i, "function": {"arguments": c.arguments}}]}), None))
            }
            Ev::Done { finish, usage, timings } => {
                let mut last = api::chunk_json(&id, created, &model, json!({}), Some(finish));
                last["timings"] = timings;
                let mut ok = write(s, &serde_json::to_string(&last).unwrap());
                if ok && include_usage {
                    let u = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [], "usage": usage.json()});
                    ok = write(s, &serde_json::to_string(&u).unwrap());
                }
                if ok {
                    write(s, "[DONE]");
                }
                return Ok(());
            }
            Ev::Error(e) => {
                write(s, &serde_json::to_string(&e.body()).unwrap());
                return Ok(());
            }
        };
        if !ok {
            return Ok(());
        }
    }
    Ok(())
}

fn reload_characters(sh: &Arc<Shared>, jobs: &Sender<WorkerMsg>, s: &mut TcpStream) -> io::Result<()> {
    let state = sh.status.lock().unwrap().state;
    if state != "ok" {
        let e = ApiError::new(503, "server_error", format!("the model is not ready ({state})"));
        return http::respond_json(s, 503, &e.body());
    }
    let (tx, rx) = mpsc::channel();
    if jobs.send(WorkerMsg::Reload(tx)).is_err() {
        return http::respond_json(s, 503, &ApiError::new(503, "server_error", "the worker has stopped").body());
    }
    match rx.recv() {
        Ok(Ok(v)) => http::respond_json(s, 200, &v),
        Ok(Err(e)) => http::respond_json(s, 400, &ApiError::new(400, "invalid_request_error", e).body()),
        Err(_) => http::respond_json(s, 503, &ApiError::new(503, "server_error", "the worker stopped during reload").body()),
    }
}

fn handle(sh: Arc<Shared>, jobs: Sender<WorkerMsg>, mut s: TcpStream) {
    let _guard = ConnGuard(sh.clone());
    let _ = s.set_nodelay(true);
    let _ = s.set_read_timeout(Some(Duration::from_secs(60)));
    let req = match http::read_request(&mut s, sh.args.max_body) {
        Ok(r) => r,
        Err(HttpError::Bad(code, msg)) => {
            let _ = http::respond_json(&mut s, code, &ApiError::new(code, "invalid_request_error", msg).body());
            return;
        }
        Err(_) => return,
    };
    let _ = s.set_read_timeout(None);
    let r = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let h = health(&sh);
            let code = if h["status"] == "ok" { 200 } else { 503 };
            http::respond_json(&mut s, code, &h)
        }
        ("GET", "/v1/models") => {
            let reg = sh.reg.read().unwrap().clone();
            http::respond_json(
                &mut s,
                200,
                &super::models_list_json(&reg, sh.started, sh.args.max_ctx, &sh.args.model, Some("ref")),
            )
        }
        ("POST", "/v1/chat/completions") => chat(&sh, &jobs, &mut s, &req.body),
        ("POST", "/v1/characters/reload") => reload_characters(&sh, &jobs, &mut s),
        (_, "/health" | "/v1/models" | "/v1/chat/completions" | "/v1/characters/reload") => {
            http::respond_json(&mut s, 405, &ApiError::new(405, "invalid_request_error", format!("{} is not allowed on {}", req.method, req.path)).body())
        }
        _ => http::respond_json(&mut s, 404, &ApiError::new(404, "invalid_request_error", format!("no route {} {}", req.method, req.path)).body()),
    };
    if let Err(e) = r {
        if !sh.quiet() {
            eprintln!("serve: writing to the client: {e}");
        }
    }
}

/// The worker loads the model and the accept loop starts; returns once the model is loaded (or failed).
fn start(listener: TcpListener, sh: Arc<Shared>) -> Result<(), String> {
    let (jtx, jrx) = mpsc::channel::<WorkerMsg>();
    let (rtx, rrx) = mpsc::channel();
    let sh2 = sh.clone();
    std::thread::spawn(move || worker(sh2, jrx, rtx));
    std::thread::spawn(move || {
        for c in listener.incoming() {
            match c {
                Ok(mut s) => {
                    if sh.active_conns.fetch_add(1, Ordering::Relaxed) >= MAX_CONNS {
                        sh.active_conns.fetch_sub(1, Ordering::Relaxed);
                        let _ = http::respond_json(&mut s, 503, &ApiError::new(503, "server_busy", "too many concurrent connections").body());
                        continue;
                    }
                    let (sh, jtx) = (sh.clone(), jtx.clone());
                    std::thread::spawn(move || handle(sh, jtx, s));
                }
                Err(e) => {
                    if !sh.quiet() {
                        eprintln!("serve: accept: {e}");
                    }
                }
            }
        }
    });
    match rrx.recv() {
        Ok(r) => r,
        Err(_) => Err("the worker stopped while loading".into()),
    }
}

fn shared(
    a: Args,
    tok: Tokenizer,
    tpl: Option<ChatTemplate>,
    trunk: Trunk,
    reg: crate::cartridge::Registry,
) -> Result<Arc<Shared>, String> {
    let marks = match trunk {
        Trunk::Instruct => Some(Marks::of(&tok)?),
        Trunk::Base => None,
    };
    let base_eos = super::base_eos_id(&tok);
    let model_id = a.resolved_model_id(trunk);
    Ok(Arc::new(Shared {
        tok,
        tpl,
        trunk,
        model_id,
        marks,
        base_eos,
        reg: RwLock::new(Arc::new(reg)),
        status: Mutex::new(Status { state: "loading", ..Default::default() }),
        queued: AtomicUsize::new(0),
        active_conns: AtomicUsize::new(0),
        serial: AtomicUsize::new(0),
        started: now_s(),
        args: a,
    }))
}

/// Start the CPU reference server in-process on an ephemeral `127.0.0.1:0` port (for `inkpot studio`).
pub fn start_ephemeral(mut a: Args) -> Result<std::net::SocketAddr, String> {
    a.quiet = true;
    let trunk = Trunk::resolve(&a.trunk, &a.ckpt)?;
    super::require_experimental_base(trunk, a.experimental_base)?;
    super::warn_if_base_trunk_quiet(trunk, a.quiet);
    let tok = Tokenizer::load(&a.ckpt.join("tokenizer.json"))?;
    let tpl = match trunk {
        Trunk::Instruct => Some(super::load_instruct_template(&a.ckpt)?),
        Trunk::Base => None,
    };
    start_ephemeral_with(a, tok, tpl, trunk)
}

pub(crate) fn start_ephemeral_with(
    mut a: Args,
    tok: Tokenizer,
    tpl: Option<ChatTemplate>,
    trunk: Trunk,
) -> Result<std::net::SocketAddr, String> {
    super::require_experimental_base(trunk, a.experimental_base)?;
    let _ = rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global();
    a.quiet = true;
    let cfg = TextConfig::load(&a.ckpt.join("config.json"))?;
    let model_id = a.resolved_model_id(trunk);
    let reg = crate::cartridge::Registry::load_quiet(&model_id, a.cartridge.as_deref(), a.characters.as_deref(), &cfg, a.quiet)?;
    reg.warn_trunk_mismatches_quiet(trunk.as_str(), a.quiet);
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("127.0.0.1:0: {e}"))?;
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    a.port = addr.port();
    let sh = shared(a, tok, tpl, trunk, reg)?;
    start(listener, sh)?;
    Ok(addr)
}

pub fn run(a: Args) -> Result<bool, String> {
    rayon::ThreadPoolBuilder::new().num_threads(a.threads).build_global().map_err(|e| e.to_string())?;
    if let Some(limit) = a.max_lifetime {
        let pf = a.pidfile.clone();
        let quiet = a.quiet;
        std::thread::spawn(move || {
            std::thread::sleep(limit);
            if !quiet && !crate::is_tui_stderr_suppressed() {
                eprintln!("serve: --max-lifetime {:.0} s reached: exiting", limit.as_secs_f64());
            }
            if let Some(p) = &pf {
                let _ = std::fs::remove_file(p);
            }
            std::process::exit(0);
        });
    }
    let t_text = Instant::now();
    let trunk = Trunk::resolve(&a.trunk, &a.ckpt)?;
    super::require_experimental_base(trunk, a.experimental_base)?;
    super::warn_if_base_trunk_quiet(trunk, a.quiet);
    let tok = Tokenizer::load(&a.ckpt.join("tokenizer.json"))?;
    let tpl = match trunk {
        Trunk::Instruct => Some(super::load_instruct_template(&a.ckpt)?),
        Trunk::Base => None,
    };
    let cfg = TextConfig::load(&a.ckpt.join("config.json"))?;
    let model_id = a.resolved_model_id(trunk);
    let reg = crate::cartridge::Registry::load_quiet(&model_id, a.cartridge.as_deref(), a.characters.as_deref(), &cfg, a.quiet)?;
    reg.warn_trunk_mismatches_quiet(trunk.as_str(), a.quiet);
    if !reg.is_empty() && !a.quiet && !crate::is_tui_stderr_suppressed() {
        eprintln!("serve: loaded {} character(s): {:?}", reg.order.len(), reg.order);
    }
    let text_load_s = t_text.elapsed().as_secs_f64();
    let listener = TcpListener::bind(("127.0.0.1", a.port)).map_err(|e| format!("127.0.0.1:{}: {e}", a.port))?;
    if let Some(p) = &a.pidfile {
        std::fs::write(p, format!("{}\n", std::process::id())).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    let sh = shared(a, tok, tpl, trunk, reg)?;
    if !sh.quiet() {
        eprintln!("serve: listening on 127.0.0.1:{} (backend ref, trunk {}; loading {})", sh.args.port, trunk.as_str(), sh.args.model.display());
    }
    start(listener, sh.clone())?;
    if !sh.quiet() {
        let s = sh.status.lock().unwrap();
        let a = &sh.args;
        eprintln!(
            "serve: ready in {:.2} s after the tokenizer and template, which took {text_load_s:.2} s before it (backend ref: {} threads, prefill chunks of {}, max-ctx {}, KV f32, every request cold; passes {}; edit {})",
            s.load_s,
            a.threads,
            a.chunk,
            a.max_ctx,
            s.passes,
            s.edit.as_ref().map_or("none".to_string(), |e| format!("{} ({})", e["spec"].as_str().unwrap_or(""), e["label"].as_str().unwrap_or(""))),
        );
    }
    loop {
        std::thread::park();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::forward::tests::{TINY, tiny_model};
    use std::io::{Read, Write};

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn flags_are_parsed_and_the_metal_servers_others_refused() {
        let a = parse_args(&args("m.safetensors --backend ref --port 18611 --threads 8 --chunk 256 --max-ctx 24576 --edit e.json --no-reuse --kv f32 --no-pack --max-lifetime 60 --pidfile p --model-id x --record r --sampler exact --keepalive 30")).unwrap();
        assert_eq!(a.keepalive, Some(Duration::from_secs(30)));
        assert_eq!((a.port, a.threads, a.chunk, a.max_ctx, a.model_id.as_deref()), (18611, 8, 256, 24576, Some("x")));
        assert_eq!((a.edit, a.record, a.pidfile, a.f32_sampler), (Some("e.json".into()), Some("r".into()), Some("p".into()), false));
        assert_eq!(a.max_lifetime, Some(Duration::from_secs(60)));
        assert_eq!(a.ckpt, PathBuf::from(""));
        let d = parse_args(&args("/x/m.safetensors --backend ref")).unwrap();
        assert_eq!((d.port, d.threads, d.chunk, d.max_ctx, d.f32_sampler, d.ckpt, d.keepalive), (18431, 16, 64, 8192, true, PathBuf::from("/x"), None));
        for (line, want) in [
            ("m --backend ref --kv half", "--kv half"),
            ("m --backend ref --pack p.inkpack", "--pack is not a flag"),
            ("m --backend ref --exact-resume", "--exact-resume is not a flag"),
            ("m --backend ref --idle-release 30", "--idle-release is not a flag"),
            ("m --backend ref --force-routes r.json", "--force-routes is not a flag"),
            ("m --backend ref --abort-under 15", "--abort-under is not a flag"),
            ("m --backend ref --start-min 50", "--start-min is not a flag"),
            ("m --backend ref --slots 1", "--slots is not a flag"),
            ("m --backend ref --batch 2", "--batch is not a flag"),
            ("m --backend ref --mix-chunk 256", "--mix-chunk is not a flag"),
            ("m --backend ref --prefill-share 0.5", "--prefill-share is not a flag"),
            ("m --backend ref --one-row-steps", "--one-row-steps is not a flag"),
            ("m --backend ref --frobnicate 1", "unknown flag --frobnicate"),
            ("m --backend ref --sampler fast", "--sampler takes"),
            ("m --backend ref --threads 0", "at least 1"),
            ("m", "needs macOS"),
            ("m --backend metal", "needs macOS"),
            ("m --backend cuda", "--backend takes ref"),
            ("--backend ref", "one safetensors file"),
        ] {
            let e = parse_args(&args(line)).unwrap_err();
            assert!(e.contains(want), "{line}: {e}");
        }
    }

    /// The tiny model's vocabulary (37 ids): 28 single bytes and the format's marks, so the server's own
    /// tokenizer, template and parser run on it.
    fn tiny_text() -> (Tokenizer, ChatTemplate) {
        let mut pieces: Vec<(u32, Vec<u8>, bool)> = b"abcdefghijklmnopqrstuvwxyz .".iter().enumerate().map(|(i, &b)| (i as u32, vec![b], false)).collect();
        for (k, s) in ["<|message_user|>", "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>", "<|content_tool_error|>", "<|end_message|>", "<|content_model_end_sampling|>"].iter().enumerate() {
            pieces.push((28 + k as u32, s.as_bytes().to_vec(), true));
        }
        let tpl = "{%- for m in messages -%}<|message_user|>{{ m.content }}{% if reasoning_effort is defined %} {{ reasoning_effort }}{% endif %}<|end_message|>{%- endfor -%}";
        (Tokenizer::from_pieces(&pieces), ChatTemplate::from_source(tpl).unwrap())
    }

    struct Tiny {
        dir: PathBuf,
    }

    impl Tiny {
        fn new(tag: &str) -> Tiny {
            let dir = std::env::temp_dir().join(format!("inkpot-r1-{tag}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("model.safetensors"), tiny_model()).unwrap();
            std::fs::write(dir.join("config.json"), TINY).unwrap();
            Tiny { dir }
        }

        /// A server on the tiny model on a free port; its address.
        fn serve(&self, chunk: usize, record: &str) -> std::net::SocketAddr {
            self.serve_with(chunk, record, None)
        }

        fn serve_with(&self, chunk: usize, record: &str, keepalive: Option<Duration>) -> std::net::SocketAddr {
            let a = Args {
                model: self.dir.join("model.safetensors"),
                ckpt: self.dir.clone(),
                port: 0,
                max_ctx: 64,
                threads: 1,
                chunk,
                trunk: "instruct".into(),
                experimental_base: false,
                edit: None,
                cartridge: None,
                characters: None,
                model_id: Some("tiny".into()),
                max_lifetime: None,
                pidfile: None,
                record: Some(self.dir.join(record)),
                f32_sampler: true,
                keepalive,
                profile: None,
                bandwidth: None,
                max_body: 1 << 20,
                quiet: false,
            };
            let (tok, tpl) = tiny_text();
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap();
            start(l, shared(a, tok, Some(tpl), Trunk::Instruct, crate::cartridge::Registry::empty("tiny")).unwrap()).unwrap();
            addr
        }
    }

    impl Drop for Tiny {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn call(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
        let mut c = TcpStream::connect(addr).unwrap();
        write!(c, "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        let code = out[9..12].parse().unwrap();
        (code, out.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default())
    }

    fn record(dir: &std::path::Path, resp: &Value) -> Value {
        let id = resp["id"].as_str().unwrap();
        serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{id}.json"))).unwrap()).unwrap()
    }

    fn ids(v: &Value) -> Vec<u32> {
        v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
    }

    /// `inkpot ref --generate`'s loop on the same file, written out here: the whole prompt as one chunk,
    /// the last row's logits, then a token at a time; stops after EOS (36) or `n` ids.
    fn ref_greedy(dir: &std::path::Path, prompt: &[u32], n: usize) -> (Vec<u32>, Vec<[f64; 4]>) {
        let st = SafeTensors::open(&dir.join("model.safetensors")).unwrap();
        let cfg = TextConfig::from_json(TINY).unwrap();
        let rf = Reference::new(Weights::new(&st, cfg).unwrap(), false);
        let d = rf.w.cfg.hidden;
        let mut s = rf.session();
        let (hid, _) = rf.forward(&mut s, prompt, None);
        let mut logits = rf.logits(&hid[(prompt.len() - 1) * d..]);
        let (mut out, mut top) = (Vec::new(), Vec::new());
        loop {
            let ((i1, v1), (i2, v2)) = top2(&logits);
            top.push([i1 as f64, v1 as f64, i2 as f64, v2 as f64]);
            out.push(i1 as u32);
            if i1 == 36 || out.len() == n {
                return (out, top);
            }
            let (h, _) = rf.forward(&mut s, &[i1 as u32], None);
            logits = rf.logits(&h);
        }
    }

    /// The request path end to end on the reference's tiny model: a greedy request's prompt is the
    /// template's and tokenizer's, its ids and top-2 logits are the reference's own loop's bit for bit
    /// (at chunk 3 and chunk 64), its message is what `chat::parse_all` makes of them; a seeded sampled
    /// request repeats; the effort reaches the template; errors keep OpenAI's shape.
    #[test]
    fn the_request_path_on_the_tiny_model() {
        let t = Tiny::new("path");
        let (a3, a64) = (t.serve(3, "rec3"), t.serve(64, "rec64"));
        let (code, h) = call(a3, "GET", "/health", "");
        let h: Value = serde_json::from_str(&h).unwrap();
        assert_eq!((code, h["status"].as_str(), h["backend"].as_str(), h["chunk"].as_u64(), h["kv"].as_str()), (200, Some("ok"), Some("ref"), Some(3), Some("f32")));
        assert!(h["edit"].is_null() && h["passes"] == 3, "{h}");
        let body = r#"{"model": "m", "messages": [{"role": "user", "content": "the cat sat on the mat. a dog ran"}], "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}], "temperature": 0, "max_tokens": 20, "reasoning_effort": "low"}"#;
        let (mut got, mut tops) = (Vec::new(), Vec::new());
        for (addr, rec) in [(a3, "rec3"), (a64, "rec64")] {
            let (code, resp) = call(addr, "POST", "/v1/chat/completions", body);
            assert_eq!(code, 200, "{resp}");
            let resp: Value = serde_json::from_str(&resp).unwrap();
            assert_eq!(resp["model"], "tiny");
            let r = record(&t.dir.join(rec), &resp);
            let prompt = ids(&r["prompt_ids"]);
            let (tok, tpl) = tiny_text();
            let text = tpl.render(&api::parse_request(body.as_bytes()).unwrap().messages, None, Some(&J::Str("low".into()))).unwrap();
            assert_eq!(text, "<|message_user|>the cat sat on the mat. a dog ran low<|end_message|>");
            assert_eq!(prompt, tok.encode(&text));
            let generated = ids(&r["generated_ids"]);
            assert!(generated.len() >= 10, "{generated:?}");
            let (want, want_top) = ref_greedy(&t.dir, &prompt, 20);
            assert_eq!(generated, want, "{rec}");
            // As f32 (what they are): serde_json's default float parsing may be one f64 ulp off.
            let f32s = |t: &[[f64; 4]]| t.iter().map(|x| x.map(|v| v as f32)).collect::<Vec<_>>();
            let top: Vec<[f64; 4]> = serde_json::from_value(r["top2"].clone()).unwrap();
            assert_eq!(f32s(&top), f32s(&want_top[..top.len()]), "{rec}");
            // The response's message is the parser's reading of the ids.
            let m = Marks::of(&tok).unwrap();
            let names: Vec<String> = (0..resp["choices"][0]["message"]["tool_calls"].as_array().map_or(0, Vec::len)).map(|i| call_id(resp["id"].as_str().unwrap(), i)).collect();
            assert_eq!(resp["choices"][0]["message"], api::message_json(&super::super::chat::parse_all_with_tools(&generated, &tok, m, true), &names));
            assert_eq!(resp["usage"]["completion_tokens"].as_u64(), Some(generated.len() as u64));
            assert_eq!(resp["usage"]["prompt_tokens"].as_u64(), Some(prompt.len() as u64));
            assert_eq!(resp["timings"]["effort"], "low");
            let fin = resp["choices"][0]["finish_reason"].as_str().unwrap();
            assert_eq!(fin, if generated.last() == Some(&36) { "stop" } else { "length" });
            got.push(generated);
            tops.push(top);
        }
        assert_eq!(got[0], got[1]);
        assert_eq!(tops[0], tops[1]);

        // M4: Without `tools` declared, decode-time constraints ban tool_json (32) and tool_text (33)
        // (even though unconstrained greedy above would have sampled 33 on step 10!).
        let no_tools_body = r#"{"model": "m", "messages": [{"role": "user", "content": "the cat sat on the mat. a dog ran"}], "temperature": 0, "max_tokens": 20, "reasoning_effort": "low"}"#;
        let (code, nt_resp) = call(a3, "POST", "/v1/chat/completions", no_tools_body);
        assert_eq!(code, 200, "{nt_resp}");
        let nt_resp: Value = serde_json::from_str(&nt_resp).unwrap();
        let nt_rec = record(&t.dir.join("rec3"), &nt_resp);
        let nt_ids = ids(&nt_rec["generated_ids"]);
        let (tok_m4, _) = tiny_text();
        let m4 = Marks::of(&tok_m4).unwrap();
        assert!(got[0].contains(&m4.tool_text), "sanity check: unconstrained tiny model hits tool_text");
        assert!(
            !nt_ids.contains(&m4.tool_json) && !nt_ids.contains(&m4.tool_text),
            "allow_tools=false must ban tool_json and tool_text at decode time: {nt_ids:?}"
        );
        // Seeded sampling repeats; another seed is allowed to differ (not asserted).
        let sampled = r#"{"messages": [{"role": "user", "content": "a b c"}], "temperature": 1.0, "top_p": 0.9, "top_k": 5, "seed": 7, "max_tokens": 12}"#;
        let draw = || {
            let (code, resp) = call(a3, "POST", "/v1/chat/completions", sampled);
            assert_eq!(code, 200, "{resp}");
            ids(&record(&t.dir.join("rec3"), &serde_json::from_str(&resp).unwrap())["generated_ids"])
        };
        assert_eq!(draw(), draw());
        // max_tokens and the context limit.
        let (_, resp) = call(a3, "POST", "/v1/chat/completions", r#"{"messages": [{"role": "user", "content": "x"}], "temperature": 0, "max_tokens": 1}"#);
        let resp: Value = serde_json::from_str(&resp).unwrap();
        assert_eq!(resp["usage"]["completion_tokens"], 1);
        let long = format!(r#"{{"messages": [{{"role": "user", "content": "{}"}}]}}"#, "ab ".repeat(30));
        let (code, resp) = call(a3, "POST", "/v1/chat/completions", &long);
        assert_eq!(code, 400, "{resp}");
        let (code, resp) = call(a3, "POST", "/v1/chat/completions", r#"{"messages": [{"role": "user", "content": "x"}], "n": 2}"#);
        assert_eq!((code, serde_json::from_str::<Value>(&resp).unwrap()["error"]["param"].as_str()), (400, Some("n")));
        assert_eq!(call(a3, "GET", "/nope", "").0, 404);
        assert_eq!(call(a3, "GET", "/v1/chat/completions", "").0, 405);
        let (code, m) = call(a3, "GET", "/v1/models", "");
        assert_eq!((code, serde_json::from_str::<Value>(&m).unwrap()["data"][0]["id"].as_str()), (200, Some("tiny")));
        // Streamed: the same ids' message, reassembled from the chunks.
        let (code, sse) = call(a3, "POST", "/v1/chat/completions", &body.replace(r#""temperature": 0"#, r#""temperature": 0, "stream": true"#));
        assert_eq!(code, 200);
        let (mut reasoning, mut content) = (String::new(), String::new());
        for l in sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
            let c: Value = serde_json::from_str(l).unwrap();
            reasoning.push_str(c["choices"][0]["delta"]["reasoning_content"].as_str().unwrap_or(""));
            content.push_str(c["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
        }
        let (tok, _) = tiny_text();
        let m = super::super::chat::parse_all_with_tools(&got[0], &tok, Marks::of(&tok).unwrap(), true);
        assert_eq!((reasoning, content), (m.reasoning, m.content));
        assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
    }

    /// One request at a time: two sent together are both answered, with the same ids (each is cold), and one of
    /// them waited for the other (its queue_ms covers the other's run).
    #[test]
    fn two_requests_at_once_queue_and_answer_alike() {
        let t = Tiny::new("queue");
        let addr = t.serve(8, "q");
        let body = r#"{"messages": [{"role": "user", "content": "a dog ran on the mat"}], "temperature": 0, "max_tokens": 24}"#;
        let hs: Vec<_> = (0..2).map(|_| std::thread::spawn(move || call(addr, "POST", "/v1/chat/completions", body))).collect();
        let rs: Vec<Value> = hs.into_iter().map(|h| h.join().unwrap()).map(|(code, b)| {
            assert_eq!(code, 200, "{b}");
            serde_json::from_str(&b).unwrap()
        }).collect();
        let (g0, g1) = (record(&t.dir.join("q"), &rs[0]), record(&t.dir.join("q"), &rs[1]));
        assert_eq!(g0["generated_ids"], g1["generated_ids"]);
        let q: Vec<f64> = rs.iter().map(|r| r["timings"]["queue_ms"].as_f64().unwrap()).collect();
        let run: Vec<f64> = rs.iter().map(|r| r["timings"]["prompt_ms"].as_f64().unwrap() + r["timings"]["predicted_ms"].as_f64().unwrap()).collect();
        let (waited, other) = if q[0] > q[1] { (0, 1) } else { (1, 0) };
        assert!(q[waited] >= 0.9 * run[other], "queue {q:?}, runs {run:?}");
    }

    /// --keepalive: an answer that takes longer than S comes as a chunked 200 of spaces and then the same JSON
    /// (here S = 1 ms, so every request is past it); the decoded body is what the plain server answers.
    #[test]
    fn keepalive_sends_spaces_then_the_same_answer() {
        let t = Tiny::new("keepalive");
        let (plain, held) = (t.serve(64, "plain"), t.serve_with(64, "held", Some(Duration::from_millis(1))));
        let body = r#"{"messages": [{"role": "user", "content": "the cat sat"}], "temperature": 0, "max_tokens": 16}"#;
        let (code, a) = call(plain, "POST", "/v1/chat/completions", body);
        assert_eq!(code, 200);
        let mut c = TcpStream::connect(held).unwrap();
        write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut raw = Vec::new();
        c.read_to_end(&mut raw).unwrap();
        let raw = String::from_utf8(raw).unwrap();
        let (head, mut rest) = raw.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 200 OK") && head.contains("Transfer-Encoding: chunked"), "{head}");
        let mut b = String::new();
        loop {
            let (size, tail) = rest.split_once("\r\n").unwrap();
            let n = usize::from_str_radix(size, 16).unwrap();
            if n == 0 {
                break;
            }
            b.push_str(&tail[..n]);
            rest = &tail[n + 2..];
        }
        assert!(b.starts_with(' '), "no keep-alive byte went out");
        let (a, b): (Value, Value) = (serde_json::from_str(&a).unwrap(), serde_json::from_str(&b).unwrap());
        assert_eq!(a["choices"], b["choices"]);
        assert_eq!(a["usage"], b["usage"]);
    }

    /// P1: Multi-character & live-knobs HTTP integration test on the tiny model:
    /// GET /v1/models, GET /health, base vs character vs per-request `knobs`/`inkpot_knobs`,
    /// system_prompt prepending + ignore_character_system, HTTP 404 model_not_found, HTTP 400 bad knobs.
    #[test]
    fn multi_character_and_live_knobs_http_routing() {
        let t = Tiny::new("multichar");
        let cfg = TextConfig::from_json(TINY).unwrap();
        let chars_root = t.dir.join("chars");
        let maren_dir = chars_root.join("maren");
        let cart = crate::cartridge::synthetic_all_targets_cartridge(&cfg);
        // Export synthetic cartridge into `chars/maren` as an inkpot cartridge with a system_prompt!
        let mut cart_maren = cart.clone();
        cart_maren.manifest.id = "maren".into();
        cart_maren.manifest.name = "Maren".into();
        cart_maren.manifest.description = "Warm blunt peer".into();
        cart_maren.manifest.system_prompt = Some("sys prompt ".into());
        cart_maren.manifest.default_knobs = BTreeMap::from([("warmth".into(), 0.5), ("economy".into(), 0.0)]);
        // Write maren using export::run via temp dir
        std::fs::create_dir_all(&maren_dir).unwrap();
        std::fs::write(
            maren_dir.join("character.json"),
            serde_json::to_string_pretty(&cart_maren.manifest.to_json_value()).unwrap(),
        )
        .unwrap();
        // Write knobs.safetensors for maren
        let mut knob_entries = Vec::new();
        for (kname, map) in &cart_maren.knobs {
            for (&(layer, target), pair) in map {
                let pref = format!("knob.{kname}.layers.{layer}.{}", target.knob_proj_name());
                knob_entries.push((format!("{pref}.A"), crate::safetensors::Dtype::F32, vec![pair.rank as u64, pair.in_dim as u64], pair.a.to_f32().iter().flat_map(|x| x.to_le_bytes()).collect()));
                knob_entries.push((format!("{pref}.B"), crate::safetensors::Dtype::F32, vec![pair.out_dim as u64, pair.rank as u64], pair.b.to_f32().iter().flat_map(|x| x.to_le_bytes()).collect()));
            }
        }
        crate::export::write_safetensors(&maren_dir.join("knobs.safetensors"), &knob_entries, &[]).unwrap();

        let reg = crate::cartridge::Registry::load("tiny", None, Some(&chars_root), &cfg).unwrap();
        let a = Args {
            model: t.dir.join("model.safetensors"),
            ckpt: t.dir.clone(),
            port: 0,
            max_ctx: 64,
            threads: 1,
            chunk: 16,
            trunk: "instruct".into(),
            experimental_base: false,
            edit: None,
            cartridge: None,
            characters: Some(chars_root.clone()),
            model_id: Some("tiny".into()),
            max_lifetime: None,
            pidfile: None,
            record: Some(t.dir.join("rec")),
            f32_sampler: true,
            keepalive: None,
            profile: None,
            bandwidth: None,
            max_body: 1 << 20,
            quiet: false,
        };
        let (tok, tpl) = tiny_text();
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        start(l, shared(a, tok, Some(tpl), Trunk::Instruct, reg).unwrap()).unwrap();

        // 1. GET /v1/models lists both base ("tiny") and character ("maren") with knob metadata
        let (code, body) = call(addr, "GET", "/v1/models", "");
        assert_eq!(code, 200);
        let models: Value = serde_json::from_str(&body).unwrap();
        let data = models["data"].as_array().unwrap();
        assert_eq!(data.len(), 2);
        assert_eq!(data[0]["id"], "tiny");
        assert_eq!(data[1]["id"], "maren");
        assert_eq!(data[1]["description"], "Warm blunt peer");
        assert_eq!(data[1]["has_tier_b"], true);
        assert_eq!(data[1]["available_knobs"], json!(["economy", "warmth"]));

        // 2. GET /health reports loaded characters
        let (code, body) = call(addr, "GET", "/health", "");
        assert_eq!(code, 200);
        let h: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(h["characters"], json!(["maren"]));
        assert_eq!(h["characters_count"], 1);

        // 3. Unknown model -> HTTP 404 model_not_found
        let (code, body) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "nonexistent", "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 4}"#,
        );
        assert_eq!(code, 404, "{body}");
        let err: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(err["error"]["code"], "model_not_found");

        // 4. Unknown knob -> HTTP 400 invalid_request_error listing available knobs
        let (code, body) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "maren", "messages": [{"role": "user", "content": "hi"}], "knobs": {"nope": 1.0}, "temperature": 0, "max_tokens": 4}"#,
        );
        assert_eq!(code, 400, "{body}");
        assert!(body.contains("warmth") && body.contains("economy"), "{body}");

        // 5. Knobs on base model -> HTTP 400
        let (code, _) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "knobs": {"warmth": 1.0}, "temperature": 0, "max_tokens": 4}"#,
        );
        assert_eq!(code, 400);

        // 6. Base vs maren with knobs=0 (ignore_character_system=true) -> identical generated_ids!
        let (c_base, b_base) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "tiny", "messages": [{"role": "user", "content": "the cat sat"}], "temperature": 0, "max_tokens": 8}"#,
        );
        assert_eq!(c_base, 200, "{b_base}");
        let r_base = record(&t.dir.join("rec"), &serde_json::from_str(&b_base).unwrap());

        let (c_zero, b_zero) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "maren", "messages": [{"role": "user", "content": "the cat sat"}], "knobs": {"warmth": 0.0, "economy": 0.0}, "ignore_character_system": true, "temperature": 0, "max_tokens": 8}"#,
        );
        assert_eq!(c_zero, 200, "{b_zero}");
        let r_zero = record(&t.dir.join("rec"), &serde_json::from_str(&b_zero).unwrap());
        assert_eq!(r_zero["generated_ids"], r_base["generated_ids"]);
        assert_eq!(r_zero["prompt_ids"], r_base["prompt_ids"]);

        // 7. Maren with non-zero knobs (via inkpot_knobs alias) moves top2 logits & system_prompt prepends
        let (c_steer, b_steer) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "maren", "messages": [{"role": "user", "content": "the cat sat"}], "inkpot_knobs": {"warmth": 4.0, "economy": 2.0}, "ignore_character_system": true, "temperature": 0, "max_tokens": 8}"#,
        );
        assert_eq!(c_steer, 200, "{b_steer}");
        let resp_steer: Value = serde_json::from_str(&b_steer).unwrap();
        assert_eq!(resp_steer["model"], "maren");
        assert_eq!(resp_steer["timings"]["character"], "maren");
        let r_steer = record(&t.dir.join("rec"), &resp_steer);
        assert_ne!(r_steer["top2"], r_base["top2"], "live knobs must move logits");

        // 8. Without ignore_character_system, character.system_prompt is prepended (longer prompt_ids!)
        let (c_sys, b_sys) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "maren", "messages": [{"role": "user", "content": "the cat sat"}], "temperature": 0, "max_tokens": 4}"#,
        );
        assert_eq!(c_sys, 200, "{b_sys}");
        let r_sys = record(&t.dir.join("rec"), &serde_json::from_str(&b_sys).unwrap());
        assert!(r_sys["prompt_ids"].as_array().unwrap().len() > r_base["prompt_ids"].as_array().unwrap().len());

        // 9. L4: knob overflow (1e39) and magnitude > 100 return HTTP 400
        let (c_ovf, _) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "maren", "messages": [{"role": "user", "content": "hi"}], "knobs": {"warmth": 1e39}, "temperature": 0, "max_tokens": 4}"#,
        );
        assert_eq!(c_ovf, 400);
        let (c_big, _) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "maren", "messages": [{"role": "user", "content": "hi"}], "knobs": {"warmth": 101.0}, "temperature": 0, "max_tokens": 4}"#,
        );
        assert_eq!(c_big, 400);

        // 10. L6 + H1: `--cartridge maren` keeps `--model-id` ("tiny") routable as unmodified base
        //     while listing & routing both "tiny" and "maren", defaulting omitted model to "maren",
        //     and returning 404 for unknown models.
        let reg_single = crate::cartridge::Registry::load("tiny", Some(&maren_dir), None, &cfg).unwrap();
        let a_single = Args {
            model: t.dir.join("model.safetensors"),
            ckpt: t.dir.clone(),
            port: 0,
            max_ctx: 64,
            threads: 1,
            chunk: 16,
            trunk: "instruct".into(),
            experimental_base: false,
            edit: None,
            cartridge: Some(maren_dir.clone()),
            characters: None,
            model_id: Some("tiny".into()),
            max_lifetime: None,
            pidfile: None,
            record: Some(t.dir.join("rec_single")),
            f32_sampler: true,
            keepalive: None,
            profile: None,
            bandwidth: None,
            max_body: 1 << 20,
            quiet: false,
        };
        let (tok2, tpl2) = tiny_text();
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = l2.local_addr().unwrap();
        start(l2, shared(a_single, tok2, Some(tpl2), Trunk::Instruct, reg_single).unwrap()).unwrap();

        let (code, body) = call(addr2, "GET", "/v1/models", "");
        assert_eq!(code, 200);
        let m2: Value = serde_json::from_str(&body).unwrap();
        let d2 = m2["data"].as_array().unwrap();
        assert_eq!(d2.len(), 2);
        assert_eq!(d2[0]["id"], "tiny");
        assert_eq!(d2[0]["available_knobs"], json!([]));
        assert_eq!(d2[1]["id"], "maren");
        assert_eq!(d2[1]["available_knobs"], json!(["economy", "warmth"]));

        // Requesting base "tiny" runs unmodified base (no character in timings, matches r_base)
        let (c_sb, b_sb) = call(
            addr2,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "tiny", "messages": [{"role": "user", "content": "the cat sat"}], "temperature": 0, "max_tokens": 8}"#,
        );
        assert_eq!(c_sb, 200, "{b_sb}");
        let resp_sb: Value = serde_json::from_str(&b_sb).unwrap();
        assert_eq!(resp_sb["model"], "tiny");
        assert!(resp_sb["timings"].get("character").is_none());
        let r_sb = record(&t.dir.join("rec_single"), &resp_sb);
        assert_eq!(r_sb["top2"], r_base["top2"]);

        // Omitting "model" routes to default character "maren"
        let (c_def, b_def) = call(
            addr2,
            "POST",
            "/v1/chat/completions",
            r#"{"messages": [{"role": "user", "content": "the cat sat"}], "ignore_character_system": true, "temperature": 0, "max_tokens": 8}"#,
        );
        assert_eq!(c_def, 200, "{b_def}");
        let resp_def: Value = serde_json::from_str(&b_def).unwrap();
        assert_eq!(resp_def["model"], "maren");
        assert_eq!(resp_def["timings"]["character"], "maren");

        // Unknown model with --cartridge returns 404
        let (c_unk, _) = call(
            addr2,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "nope", "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 4}"#,
        );
        assert_eq!(c_unk, 404);
    }

    #[test]
    fn characters_reload_picks_up_new_and_updated_cartridges() {
        let t = Tiny::new("reload");
        let cfg = TextConfig::from_json(TINY).unwrap();
        let chars_root = t.dir.join("chars");
        std::fs::create_dir_all(&chars_root).unwrap();

        let reg = crate::cartridge::Registry::load("tiny", None, Some(&chars_root), &cfg).unwrap();
        let a = Args {
            model: t.dir.join("model.safetensors"),
            ckpt: t.dir.clone(),
            port: 0,
            max_ctx: 64,
            threads: 1,
            chunk: 16,
            trunk: "instruct".into(),
            experimental_base: false,
            edit: None,
            cartridge: None,
            characters: Some(chars_root.clone()),
            model_id: Some("tiny".into()),
            max_lifetime: None,
            pidfile: None,
            record: None,
            f32_sampler: true,
            keepalive: None,
            profile: None,
            bandwidth: None,
            max_body: 1 << 20,
            quiet: true,
        };
        let (tok, tpl) = tiny_text();
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        start(l, shared(a, tok, Some(tpl), Trunk::Instruct, reg).unwrap()).unwrap();

        // Initially only base model
        let (code, body) = call(addr, "GET", "/v1/models", "");
        assert_eq!(code, 200);
        let m: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(m["data"].as_array().unwrap().len(), 1);

        // Method not allowed on GET
        assert_eq!(call(addr, "GET", "/v1/characters/reload", "").0, 405);

        // Create a new character on disk and reload
        let lor = chars_root.join("lorenzo");
        std::fs::create_dir_all(&lor).unwrap();
        let cart = crate::cartridge::synthetic_all_targets_cartridge(&cfg);
        let mut knob_entries = Vec::new();
        for (kname, map) in &cart.knobs {
            for (&(layer, target), pair) in map {
                let pref = format!("knob.{kname}.layers.{layer}.{}", target.knob_proj_name());
                knob_entries.push((format!("{pref}.A"), crate::safetensors::Dtype::F32, vec![pair.rank as u64, pair.in_dim as u64], pair.a.to_f32().iter().flat_map(|x| x.to_le_bytes()).collect()));
                knob_entries.push((format!("{pref}.B"), crate::safetensors::Dtype::F32, vec![pair.out_dim as u64, pair.rank as u64], pair.b.to_f32().iter().flat_map(|x| x.to_le_bytes()).collect()));
            }
        }
        crate::export::write_safetensors(&lor.join("knobs.safetensors"), &knob_entries, &[]).unwrap();
        std::fs::write(
            lor.join("character.json"),
            serde_json::to_string_pretty(&json!({
                "id": "lorenzo",
                "name": "Maestro Lorenzo",
                "description": "v1 apothecary",
                "scale": 1.0,
                "default_knobs": {"warmth": 0.25}
            })).unwrap(),
        ).unwrap();

        let (code, body) = call(addr, "POST", "/v1/characters/reload", "");
        assert_eq!(code, 200, "{body}");
        let rv: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(rv["characters"], json!(["lorenzo"]));
        assert_eq!(rv["characters_count"], 1);

        // /v1/models reflects the newly loaded character and param_bytes
        let (code, body) = call(addr, "GET", "/v1/models", "");
        assert_eq!(code, 200);
        let m: Value = serde_json::from_str(&body).unwrap();
        let data = m["data"].as_array().unwrap();
        assert_eq!(data.len(), 2);
        assert_eq!(data[1]["id"], "lorenzo");
        assert_eq!(data[1]["description"], "v1 apothecary");
        assert!(data[1]["param_bytes"].as_u64().unwrap() > 0);

        // Chat against newly reloaded character works
        let (code, body) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model": "lorenzo", "messages": [{"role": "user", "content": "hi"}], "knobs": {"warmth": 1.0}, "temperature": 0, "max_tokens": 4}"#,
        );
        assert_eq!(code, 200, "{body}");

        // Update character.json and reload again
        std::fs::write(
            lor.join("character.json"),
            serde_json::to_string_pretty(&json!({
                "id": "lorenzo",
                "name": "Maestro Lorenzo",
                "description": "v2 apothecary",
                "scale": 1.0,
                "default_knobs": {"warmth": 0.8}
            })).unwrap(),
        ).unwrap();
        let (code, _) = call(addr, "POST", "/v1/characters/reload", "");
        assert_eq!(code, 200);
        let (_, body) = call(addr, "GET", "/v1/models", "");
        let m: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(m["data"][1]["description"], "v2 apothecary");

        // Corrupt JSON fails reload with 400 and preserves previous registry
        std::fs::write(lor.join("character.json"), "{broken json").unwrap();
        let (code, _) = call(addr, "POST", "/v1/characters/reload", "");
        assert_eq!(code, 400);
        let (_, body) = call(addr, "GET", "/v1/models", "");
        let m: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(m["data"][1]["description"], "v2 apothecary");
    }

    #[test]
    fn base_trunk_end_to_end_without_chat_template_stops_cleanly_and_ignores_tools() {
        let t = Tiny::new("base-e2e");
        // Verify no chat_template.jinja exists in temp ckpt dir -> auto resolves to Trunk::Base.
        assert!(!t.dir.join("chat_template.jinja").exists());
        assert_eq!(Trunk::resolve("auto", &t.dir).unwrap(), Trunk::Base);

        // Map the 12 distinct bytes of `"User: x\nSpeaker:"` to IDs 0..12, and 24 disjoint single
        // bytes to IDs 12..36 so IDs 12..36 are guaranteed disjoint from the prompt token IDs.
        let prompt_bytes = b"User: x\nSpak";
        let output_bytes = b"bcdfghijlmnqtvyz01234567";
        let mut base_pieces: Vec<(u32, Vec<u8>, bool)> = (0..37u32)
            .map(|i| {
                if (i as usize) < prompt_bytes.len() {
                    (i, vec![prompt_bytes[i as usize]], false)
                } else if i == 36 {
                    (i, b"<|endoftext|>".to_vec(), true)
                } else {
                    (i, vec![output_bytes[(i - 12) as usize]], false)
                }
            })
            .collect();
        let probe_tok = Tokenizer::from_pieces(&base_pieces);
        let probe_msgs = vec![J::parse(r#"{"role":"user","content":"x"}"#).unwrap()];
        let probe_prompt_txt = super::super::format_base_prompt(&probe_msgs, "Speaker");
        assert_eq!(probe_prompt_txt, "User: x\nSpeaker:");
        let probe_ids = probe_tok.encode(&probe_prompt_txt);
        assert!(probe_ids.iter().all(|&id| id < 12), "prompt ids: {probe_ids:?}");
        let (greedy_ids, _) = ref_greedy(&t.dir, &probe_ids, 24);
        assert!(greedy_ids.len() >= 3, "expected >=3 generated tokens, got {greedy_ids:?}");
        let first_tok = greedy_ids[0];
        let stop_pos = (1..greedy_ids.len())
            .find(|&k| {
                let id = greedy_ids[k];
                id >= 12 && id != first_tok && !greedy_ids[..k].contains(&id)
            })
            .expect("found output-only stop token id >= 12");
        let stop_tok = greedy_ids[stop_pos];
        let user_msg = "x";

        // Case A: map `stop_tok` to `<|endoftext|>` (and if `first_tok >= 12`, prepend leading space to test trimming).
        let mut eot_pieces = base_pieces.clone();
        let test_leading_space = first_tok >= 12;
        if test_leading_space {
            eot_pieces[first_tok as usize] = (first_tok, b" hello".to_vec(), false);
        }
        if stop_tok != 36 {
            eot_pieces[36] = (36, b"Z".to_vec(), false);
        }
        eot_pieces[stop_tok as usize] = (stop_tok, b"<|endoftext|>".to_vec(), true);
        let tok_eot = Tokenizer::from_pieces(&eot_pieces);
        assert_eq!(tok_eot.encode(&probe_prompt_txt), probe_ids);
        let a_eot = Args {
            model: t.dir.join("model.safetensors"),
            ckpt: t.dir.clone(),
            port: 0,
            max_ctx: 64,
            threads: 1,
            chunk: 16,
            trunk: "auto".into(),
            experimental_base: true,
            edit: None,
            cartridge: None,
            characters: None,
            model_id: Some("tiny-base".into()),
            max_lifetime: None,
            pidfile: None,
            record: Some(t.dir.join("rec_eot")),
            f32_sampler: true,
            keepalive: None,
            profile: None,
            bandwidth: None,
            max_body: 1 << 20,
            quiet: true,
        };
        let resolved_trunk = Trunk::resolve(&a_eot.trunk, &a_eot.ckpt).unwrap();
        assert_eq!(resolved_trunk, Trunk::Base);
        let l_eot = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_eot = l_eot.local_addr().unwrap();
        start(
            l_eot,
            shared(a_eot, tok_eot, None, resolved_trunk, crate::cartridge::Registry::empty("tiny-base")).unwrap(),
        )
        .unwrap();

        // /health reports "trunk": "base"
        let (code, h_body) = call(addr_eot, "GET", "/health", "");
        assert_eq!(code, 200);
        let h: Value = serde_json::from_str(&h_body).unwrap();
        assert_eq!(h["trunk"].as_str(), Some("base"));

        // Non-streaming with `tools` provided -> gracefully ignored, stops cleanly on <|endoftext|>, leading space trimmed!
        let req_with_tools = format!(
            r#"{{
            "model": "tiny-base",
            "messages": [{{"role": "user", "content": "{user_msg}"}}],
            "tools": [{{"type": "function", "function": {{"name": "get_weather", "parameters": {{"type": "object"}}}}}}],
            "temperature": 0,
            "max_tokens": 16
        }}"#
        );
        let (code, resp_body) = call(addr_eot, "POST", "/v1/chat/completions", &req_with_tools);
        assert_eq!(code, 200, "{resp_body}");
        let resp: Value = serde_json::from_str(&resp_body).unwrap();
        assert_eq!(resp["choices"][0]["finish_reason"].as_str(), Some("stop"));
        assert!(resp["choices"][0]["message"].get("tool_calls").is_none());
        let content_eot = resp["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(!content_eot.starts_with(' '), "leading space must be stripped: {content_eot:?}");
        assert!(!content_eot.contains("<|endoftext|>"), "EOS token must not leak: {content_eot:?}");
        if test_leading_space {
            assert!(content_eot.starts_with("hello"), "expected trimmed 'hello...': {content_eot:?}");
        }

        // Streaming matches non-streaming exactly!
        let req_stream = format!(
            r#"{{
            "model": "tiny-base",
            "messages": [{{"role": "user", "content": "{user_msg}"}}],
            "tools": [{{"type": "function", "function": {{"name": "get_weather", "parameters": {{"type": "object"}}}}}}],
            "temperature": 0,
            "max_tokens": 16,
            "stream": true
        }}"#
        );
        let (code, sse) = call(addr_eot, "POST", "/v1/chat/completions", &req_stream);
        assert_eq!(code, 200, "{sse}");
        let mut streamed = String::new();
        let mut stream_finish = None;
        for l in sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
            let c: Value = serde_json::from_str(l).unwrap();
            streamed.push_str(c["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
            if let Some(fr) = c["choices"][0]["finish_reason"].as_str() {
                stream_finish = Some(fr.to_string());
            }
        }
        assert_eq!(streamed, content_eot);
        assert_eq!(stream_finish.as_deref(), Some("stop"));

        // Case B: map `stop_tok` to `"\nUser: fake"` (non-EOS text stop sequence) and verify StopMatcher halts cleanly!
        if test_leading_space {
            base_pieces[first_tok as usize] = (first_tok, b" hi".to_vec(), false);
        }
        base_pieces[stop_tok as usize] = (stop_tok, b"\nUser: fake".to_vec(), false);
        let tok_stop = Tokenizer::from_pieces(&base_pieces);
        assert_eq!(tok_stop.encode(&probe_prompt_txt), probe_ids);
        let a_stop = Args {
            model: t.dir.join("model.safetensors"),
            ckpt: t.dir.clone(),
            port: 0,
            max_ctx: 64,
            threads: 1,
            chunk: 16,
            trunk: "base".into(),
            experimental_base: true,
            edit: None,
            cartridge: None,
            characters: None,
            model_id: Some("tiny-base".into()),
            max_lifetime: None,
            pidfile: None,
            record: None,
            f32_sampler: true,
            keepalive: None,
            profile: None,
            bandwidth: None,
            max_body: 1 << 20,
            quiet: true,
        };
        let l_stop = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_stop = l_stop.local_addr().unwrap();
        start(
            l_stop,
            shared(a_stop, tok_stop, None, Trunk::Base, crate::cartridge::Registry::empty("tiny-base")).unwrap(),
        )
        .unwrap();

        let (code, resp_body) = call(addr_stop, "POST", "/v1/chat/completions", &req_with_tools);
        assert_eq!(code, 200, "{resp_body}");
        let resp: Value = serde_json::from_str(&resp_body).unwrap();
        assert_eq!(resp["choices"][0]["finish_reason"].as_str(), Some("stop"));
        let content_stop = resp["choices"][0]["message"]["content"].as_str().unwrap();
        if test_leading_space {
            assert!(content_stop.starts_with("hi"), "expected trimmed 'hi...': {content_stop:?}");
        }
        assert!(!content_stop.starts_with(' '), "leading space stripped: {content_stop:?}");
        assert!(!content_stop.contains("\nUser:"), "stop string must not leak: {content_stop:?}");
        assert!(!content_stop.contains("fake"), "text after stop must not leak: {content_stop:?}");

        // Streaming for `\nUser:` stop matches non-streaming exactly!
        let (code, sse) = call(addr_stop, "POST", "/v1/chat/completions", &req_stream);
        assert_eq!(code, 200, "{sse}");
        let mut streamed_stop = String::new();
        for l in sse.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
            let c: Value = serde_json::from_str(l).unwrap();
            streamed_stop.push_str(c["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
        }
        assert_eq!(streamed_stop, content_stop);

        // L9: When `--model-id` is NOT explicitly passed (`None`), Base trunk defaults to
        // `"inkling-2-mini-base"` in both `/health` and `/v1/models` (and Instruct defaults to `"inkling-2-mini"`).
        let a_default = Args {
            model: t.dir.join("model.safetensors"),
            ckpt: t.dir.clone(),
            port: 0,
            max_ctx: 64,
            threads: 1,
            chunk: 16,
            trunk: "auto".into(),
            experimental_base: true,
            edit: None,
            cartridge: None,
            characters: None,
            model_id: None,
            max_lifetime: None,
            pidfile: None,
            record: None,
            f32_sampler: true,
            keepalive: None,
            profile: None,
            bandwidth: None,
            max_body: 1 << 20,
            quiet: true,
        };
        assert_eq!(a_default.resolved_model_id(Trunk::Base), "inkling-2-mini-base");
        assert_eq!(a_default.resolved_model_id(Trunk::Instruct), "inkling-2-mini");
        let tok_def = Tokenizer::from_pieces(&base_pieces);
        let addr_def = start_ephemeral_with(a_default, tok_def, None, Trunk::Base).unwrap();
        let (code, h_def_body) = call(addr_def, "GET", "/health", "");
        assert_eq!(code, 200);
        let h_def: Value = serde_json::from_str(&h_def_body).unwrap();
        assert_eq!(h_def["model"].as_str(), Some("inkling-2-mini-base"));
        assert_eq!(h_def["trunk"].as_str(), Some("base"));
        let (code, m_def_body) = call(addr_def, "GET", "/v1/models", "");
        assert_eq!(code, 200);
        let m_def: Value = serde_json::from_str(&m_def_body).unwrap();
        assert_eq!(m_def["data"][0]["id"].as_str(), Some("inkling-2-mini-base"));
    }

    #[test]
    fn emitter_ignores_post_stop_content_and_flushes_prefix_before_tool_call() {
        let (tx, _rx) = mpsc::channel();
        let req = api::parse_request(
            br#"{"messages":[{"role":"user","content":"x"}],"stop":["END"],"parallel_tool_calls":false}"#,
        )
        .unwrap();
        let job = Job {
            id: "chatcmpl-00000001".into(),
            req,
            prompt: vec![],
            character_id: None,
            speaker_name: "Speaker".into(),
            effective_knobs: BTreeMap::new(),
            variant_key: 0,
            body: None,
            cancel: Arc::new(AtomicBool::new(false)),
            tx,
            enqueued: Instant::now(),
            admission: Value::Null,
        };
        // Case 1: Stop-string hit followed by trailing U+FFFD from parser.finish() is ignored.
        let mut em1 = Emitter {
            job: &job,
            msg: Message::default(),
            stop: StopMatcher::new(vec!["END".into()]),
            stopped: false,
        };
        em1.emit(Event::Content("fooEND".into()));
        assert!(em1.stopped);
        em1.emit(Event::Content("\u{FFFD}".into()));
        assert_eq!(em1.msg.content, "foo");

        // Case 2: Held stop-prefix ("EN") before a tool call with parallel_tool_calls=false is flushed, not dropped.
        let mut em2 = Emitter {
            job: &job,
            msg: Message::default(),
            stop: StopMatcher::new(vec!["END".into()]),
            stopped: false,
        };
        em2.emit(Event::Content("Hello EN".into()));
        assert_eq!(em2.msg.content, "Hello ");
        em2.emit(Event::Tool(ToolCall {
            name: "lookup".into(),
            arguments: "{}".into(),
        }));
        assert!(em2.stopped);
        assert_eq!(em2.msg.content, "Hello EN");
        assert_eq!(em2.msg.tool_calls.len(), 1);
    }

    #[test]
    fn quiet_ephemeral_server_boot_reload_and_chat_produce_zero_stderr() {
        const PROBE_ENV: &str = "INKPOT_QUIET_STDERR_PROBE";
        if std::env::var_os(PROBE_ENV).is_none() {
            let exe = std::env::current_exe().expect("current test binary");
            let out = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "serve::refserver::tests::quiet_ephemeral_server_boot_reload_and_chat_produce_zero_stderr",
                    "--nocapture",
                ])
                .env(PROBE_ENV, "1")
                .output()
                .expect("spawn stderr probe subprocess");
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success(),
                "probe subprocess failed (status {:?})\nstdout:\n{stdout}\nstderr:\n{stderr}",
                out.status
            );
            assert!(
                out.stderr.is_empty(),
                "expected zero stderr bytes in quiet/TUI mode, got {} byte(s):\n{stderr}",
                out.stderr.len()
            );
            return;
        }

        let t = Tiny::new("quiet-stderr-probe");
        let cfg = TextConfig::from_json(TINY).unwrap();
        let chars_root = t.dir.join("chars");
        let _ = std::fs::remove_dir_all(&chars_root);
        let stray = chars_root.join("stray_notes");
        let base_char = chars_root.join("base_char");
        std::fs::create_dir_all(&stray).unwrap();
        std::fs::create_dir_all(&base_char).unwrap();
        std::fs::write(stray.join("readme.txt"), "not a cartridge").unwrap();

        let write_base_cart = |dir: &std::path::Path, id: &str| {
            std::fs::create_dir_all(dir).unwrap();
            let mut cart = crate::cartridge::synthetic_all_targets_cartridge(&cfg);
            cart.manifest.id = id.into();
            cart.manifest.name = id.into();
            cart.manifest.target_trunk = Some("base".into());
            cart.manifest.default_knobs = BTreeMap::from([("warmth".into(), 0.25)]);
            std::fs::write(
                dir.join("character.json"),
                serde_json::to_string_pretty(&cart.manifest.to_json_value()).unwrap(),
            )
            .unwrap();
            let mut entries = Vec::new();
            for (kname, map) in &cart.knobs {
                for (&(layer, target), pair) in map {
                    let pref = format!("knob.{kname}.layers.{layer}.{}", target.knob_proj_name());
                    entries.push((
                        format!("{pref}.A"),
                        crate::safetensors::Dtype::F32,
                        vec![pair.rank as u64, pair.in_dim as u64],
                        pair.a.to_f32().iter().flat_map(|x| x.to_le_bytes()).collect(),
                    ));
                    entries.push((
                        format!("{pref}.B"),
                        crate::safetensors::Dtype::F32,
                        vec![pair.out_dim as u64, pair.rank as u64],
                        pair.b.to_f32().iter().flat_map(|x| x.to_le_bytes()).collect(),
                    ));
                }
            }
            crate::export::write_safetensors(&dir.join("knobs.safetensors"), &entries, &[]).unwrap();
        };

        write_base_cart(&base_char, "base_char");

        let a = Args {
            model: t.dir.join("model.safetensors"),
            ckpt: t.dir.clone(),
            port: 0,
            max_ctx: 64,
            threads: 1,
            chunk: 16,
            trunk: "instruct".into(),
            experimental_base: false,
            edit: None,
            cartridge: None,
            characters: Some(chars_root.clone()),
            model_id: Some("tiny".into()),
            max_lifetime: None,
            pidfile: None,
            record: None,
            f32_sampler: true,
            keepalive: None,
            profile: None,
            bandwidth: None,
            max_body: 1 << 20,
            quiet: true,
        };
        let (tok, tpl) = tiny_text();
        let addr = start_ephemeral_with(a, tok, Some(tpl), Trunk::Instruct).unwrap();

        // 1. Initial health & reload with both a non-cartridge dir and a target_trunk="base" character.
        let (code, body) = call(addr, "GET", "/health", "");
        assert_eq!(code, 200, "{body}");
        let (code, body) = call(addr, "POST", "/v1/characters/reload", "");
        assert_eq!(code, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["characters"], json!(["base_char"]));

        // 2. Add a second base-trunk character + another stray directory, reload, then delete it and reload.
        let base_char_2 = chars_root.join("base_char_2");
        let stray_2 = chars_root.join("scratch");
        std::fs::create_dir_all(&stray_2).unwrap();
        write_base_cart(&base_char_2, "base_char_2");
        let (code, body) = call(addr, "POST", "/v1/characters/reload", "");
        assert_eq!(code, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["characters"], json!(["base_char", "base_char_2"]));

        std::fs::remove_dir_all(&base_char_2).unwrap();
        let (code, body) = call(addr, "POST", "/v1/characters/reload", "");
        assert_eq!(code, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["characters"], json!(["base_char"]));

        // 3. Chat completion in quiet mode must also produce zero stderr.
        let (code, body) = call(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"model":"base_char","messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":4}"#,
        );
        assert_eq!(code, 200, "{body}");

        // 4. Base trunk notice is suppressed under quiet=true, and TUI guard suppresses even non-quiet calls.
        crate::serve::warn_if_base_trunk_quiet(Trunk::Base, true);
        crate::set_tui_stderr_suppressed(true);
        let reg = crate::cartridge::Registry::load("tiny", None, Some(&chars_root), &cfg).unwrap();
        reg.warn_trunk_mismatches("instruct");
        crate::serve::warn_if_base_trunk(Trunk::Base);
        crate::set_tui_stderr_suppressed(false);
        assert_eq!(
            reg.trunk_mismatches("instruct"),
            vec![("base_char".to_string(), "base".to_string())]
        );

        let _ = std::fs::remove_dir_all(&t.dir);
    }

    #[test]
    fn experimental_base_flag_gates_explicit_and_auto_detected_base_trunk() {
        // 1. CLI `--trunk base` fails without `--experimental-use-inkling-base` and succeeds with it.
        let err = parse_args(&args("m.safetensors --backend ref --trunk base")).unwrap_err();
        assert_eq!(err, super::super::EXPERIMENTAL_BASE_REQUIRED_ERR);

        let ok_base = parse_args(&args(
            "m.safetensors --backend ref --trunk base --experimental-use-inkling-base",
        ))
        .unwrap();
        assert_eq!(ok_base.trunk, "base");
        assert!(ok_base.experimental_base);

        let ok_auto = parse_args(&args("m.safetensors --backend ref --trunk auto")).unwrap();
        assert_eq!(ok_auto.trunk, "auto");
        assert!(!ok_auto.experimental_base);

        // 2. Auto-detecting a Base checkpoint (no chat_template.jinja) fails cleanly when
        //    `experimental_base == false`, and succeeds when `experimental_base == true`.
        let t = Tiny::new("exp-base-gate");
        assert!(!t.dir.join("chat_template.jinja").exists());

        let base_args = |allow: bool| Args {
            model: t.dir.join("model.safetensors"),
            ckpt: t.dir.clone(),
            port: 0,
            max_ctx: 64,
            threads: 1,
            chunk: 16,
            trunk: "auto".into(),
            experimental_base: allow,
            edit: None,
            cartridge: None,
            characters: None,
            model_id: None,
            max_lifetime: None,
            pidfile: None,
            record: None,
            f32_sampler: true,
            keepalive: None,
            profile: None,
            bandwidth: None,
            max_body: 1 << 20,
            quiet: true,
        };

        let auto_err = start_ephemeral(base_args(false)).unwrap_err();
        assert_eq!(auto_err, super::super::EXPERIMENTAL_BASE_REQUIRED_ERR);

        let pieces: Vec<(u32, Vec<u8>, bool)> = (0..37u32)
            .map(|i| {
                if i == 36 {
                    (i, b"<|endoftext|>".to_vec(), true)
                } else {
                    (i, vec![b'a' + (i as u8 % 26)], false)
                }
            })
            .collect();
        let tok_blocked = Tokenizer::from_pieces(&pieces);
        let direct_err =
            start_ephemeral_with(base_args(false), tok_blocked, None, Trunk::Base).unwrap_err();
        assert_eq!(direct_err, super::super::EXPERIMENTAL_BASE_REQUIRED_ERR);

        let tok_ok = Tokenizer::from_pieces(&pieces);
        let addr = start_ephemeral_with(base_args(true), tok_ok, None, Trunk::Base).unwrap();
        let (code, body) = call(addr, "GET", "/health", "");
        assert_eq!(code, 200, "{body}");
        let h: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(h["trunk"].as_str(), Some("base"));
        assert_eq!(h["model"].as_str(), Some("inkling-2-mini-base"));
    }
}
