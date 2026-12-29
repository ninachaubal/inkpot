//! Host-side request-path benchmark that needs no model. One JSON on
//! stdout (progress on stderr):
//!   admission: for each request body, the stages `chat()` runs on the connection thread before a job is
//!     queued (api::parse_request, ChatTemplate::render, Tokenizer::encode), in ms; and the bad case, one
//!     unbroken piece of 1, 4, 16 and 64 KB (a run of `=`, spaces then a letter, one long letters-only word)
//!     sent as the user message. Each cell carries the ids' count and an FNV-1a digest of the ids, so a
//!     change that moves one id shows.
//!   sampler: ms a token of `sample::sample` over the real logits in --logits (the oracle's .npy files), at
//!     the server's default (temperature 1, top_p 1) and at temperature 0.7, top_p 0.95, against the CPU
//!     argmax; `lost_tok_s` is what the draw costs at --step-ms a decode step. Each cell carries a digest of
//!     the tokens drawn (seeds 1..=draws per file), so a seeded draw that moves shows.
//! Usage:
//!   g3_ruler --ckpt <dir with tokenizer.json, chat_template.jinja> --bodies <bodies_dir>
//!            --logits <logits_dir> [--draws 20] [--step-ms 44.4] [--only admission|sampler] [--f32]
//! `--f32` turns the server's f32 sampler (`--sampler f32`, its default) on for the sampler cells and counts the draws that differ from the exact sampler's.
use std::path::{Path, PathBuf};
use std::time::Instant;

use inkpot::serve::api;
use inkpot::serve::sample::{self, Params, Rng};
use inkpot::serve::template::ChatTemplate;
use inkpot::serve::tokenizer::Tokenizer;
use serde_json::{Value, json};

fn fnv(ids: impl Iterator<Item = u32>) -> String {
    let mut h = 0xcbf29ce484222325u64;
    for i in ids {
        for b in i.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    format!("{h:016x}")
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn r3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// Run `f` until `budget_s` seconds have passed (at least `min`, at most `max` runs); the median of what
/// it returned per run, in ms, for each stage.
fn repeat<const N: usize>(min: usize, max: usize, budget_s: f64, mut f: impl FnMut() -> [f64; N]) -> [f64; N] {
    let t0 = Instant::now();
    let mut runs: Vec<[f64; N]> = vec![];
    // The minimum counts only while the runs are quick: one run that takes seconds is the answer.
    while runs.is_empty() || (runs.len() < min && t0.elapsed().as_secs_f64() < 3.0) || (runs.len() < max && t0.elapsed().as_secs_f64() < budget_s) {
        runs.push(f());
    }
    let mut out = [0.0; N];
    for k in 0..N {
        let mut col: Vec<f64> = runs.iter().map(|r| r[k]).collect();
        out[k] = median(&mut col);
    }
    out
}

struct Stages {
    parse_ms: f64,
    render_ms: f64,
    encode_ms: f64,
    bytes: usize,
    text_bytes: usize,
    ids: usize,
    digest: String,
}

fn stages(tok: &Tokenizer, tpl: &ChatTemplate, body: &[u8]) -> Stages {
    let (mut text_bytes, mut ids, mut digest) = (0, 0, String::new());
    let big = body.len() > 100_000;
    let [parse_ms, render_ms, encode_ms] = repeat(if big { 3 } else { 5 }, 200, 0.5, || {
        let a = Instant::now();
        let r = api::parse_request(body).expect("request body");
        let b = Instant::now();
        let tools = if r.tool_choice == api::ToolChoice::None { None } else { r.tools.as_deref() };
        let text = tpl.render(&r.messages, tools, r.reasoning_effort.as_ref()).expect("render");
        let c = Instant::now();
        let out = tok.encode(&text);
        let d = Instant::now();
        text_bytes = text.len();
        ids = out.len();
        digest = fnv(out.iter().copied());
        [(b - a).as_secs_f64() * 1e3, (c - b).as_secs_f64() * 1e3, (d - c).as_secs_f64() * 1e3]
    });
    Stages { parse_ms, render_ms, encode_ms, bytes: body.len(), text_bytes, ids, digest }
}

fn cell(s: &Stages) -> Value {
    json!({"body_bytes": s.bytes, "prompt_bytes": s.text_bytes, "tokens": s.ids, "ids_fnv": s.digest,
           "parse_ms": r3(s.parse_ms), "render_ms": r3(s.render_ms), "encode_ms": r3(s.encode_ms),
           "total_ms": r3(s.parse_ms + s.render_ms + s.encode_ms)})
}

/// One unbroken piece of `n` bytes of the three kinds.
fn piece(kind: &str, n: usize) -> String {
    match kind {
        "equals_run" => "=".repeat(n),
        "spaces_then_letter" => format!("{}x", " ".repeat(n - 1)),
        "letters_word" => (0..n).map(|i| (b'a' + ((i * 7 + i / 3) % 26) as u8) as char).collect(),
        _ => unreachable!(),
    }
}

fn admission(tok: &Tokenizer, tpl: &ChatTemplate, bodies: &Path) -> Value {
    let mut ordinary = serde_json::Map::new();
    let mut names: Vec<PathBuf> = std::fs::read_dir(bodies).expect("--bodies").map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    names.sort();
    for p in names {
        let name = p.file_stem().unwrap().to_string_lossy().into_owned();
        eprintln!("g3_ruler: admission {name}");
        let s = stages(tok, tpl, &std::fs::read(&p).unwrap());
        ordinary.insert(name, cell(&s));
    }
    let mut bad = serde_json::Map::new();
    for kind in ["equals_run", "spaces_then_letter", "letters_word"] {
        let mut row = serde_json::Map::new();
        for kb in [1usize, 4, 16, 64] {
            eprintln!("g3_ruler: admission {kind} {kb} KB");
            let body = serde_json::to_vec(&json!({"messages": [{"role": "user", "content": piece(kind, kb * 1024)}], "max_tokens": 8})).unwrap();
            row.insert(format!("{kb}KB"), cell(&stages(tok, tpl, &body)));
        }
        bad.insert(kind.into(), Value::Object(row));
    }
    json!({"ordinary": ordinary, "unbroken_piece": bad})
}

fn sampler(logits_dir: &Path, draws: usize, step_ms: f64, f32_mode: bool) -> Value {
    let mut files: Vec<PathBuf> = std::fs::read_dir(logits_dir).expect("--logits").map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "npy")).collect();
    files.sort();
    let all: Vec<(String, Vec<f32>)> = files
        .iter()
        .map(|p| {
            let (_, v) = inkpot::npy::read_f32(p).expect("logits");
            (p.file_stem().unwrap().to_string_lossy().into_owned(), v)
        })
        .collect();
    let mut configs = vec![
        ("default_t1_p1", Params { temperature: 1.0, top_p: 1.0, top_k: 0, f32_sampler: f32_mode }),
        ("t0.7_p0.95", Params { temperature: 0.7, top_p: 0.95, top_k: 0, f32_sampler: f32_mode }),
    ];
    if f32_mode {
        // --f32 (added after the baseline; it changes none of the numbers above): the flagged sampler also
        // covers every top_p = 1 request, so those two cells join, and each cell counts the draws that
        // differ from the exact sampler's.
        configs.push(("t0.7_p1", Params { temperature: 0.7, top_p: 1.0, top_k: 0, f32_sampler: true }));
        configs.push(("t1.5_p1", Params { temperature: 1.5, top_p: 1.0, top_k: 0, f32_sampler: true }));
    }
    let mut out = serde_json::Map::new();
    // The CPU argmax: what a greedy request does when the GPU's argmax cannot be used (never in the server's
    // plain greedy path, which takes the GPU's); the reference the others are measured against.
    let mut per = vec![];
    let mut toks = vec![];
    for (_, l) in &all {
        for _ in 0..draws {
            let t = Instant::now();
            let x = sample::argmax(l, &[]);
            per.push(t.elapsed().as_secs_f64() * 1e3);
            toks.push(x);
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let greedy_ms = mean(&per);
    out.insert("greedy_cpu_argmax".into(), json!({"ms_per_token": r3(greedy_ms), "median_ms": r3(median(&mut per)), "tokens_fnv": fnv(toks.iter().copied())}));
    for (name, p) in configs {
        eprintln!("g3_ruler: sampler {name}");
        let (mut per, mut toks, mut by_file, mut differing) = (vec![], vec![], vec![], 0usize);
        for (fname, l) in &all {
            let mut f = vec![];
            for seed in 1..=draws as u64 {
                let mut rng = Rng::new(seed);
                let t = Instant::now();
                let x = sample::sample(l, &[], &p, &mut rng);
                f.push(t.elapsed().as_secs_f64() * 1e3);
                toks.push(x);
                if f32_mode && x != sample::sample_reference(l, &[], &p, &mut Rng::new(seed)) {
                    differing += 1;
                }
            }
            by_file.push((fname.clone(), mean(&f)));
            per.extend(f);
        }
        let m = mean(&per);
        let worst = by_file.iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap();
        let rate = |ms: f64| 1000.0 / (step_ms + ms);
        let mut cell = json!({"ms_per_token": r3(m), "median_ms": r3(median(&mut per.clone())), "p95_ms": r3({ per.sort_by(|a, b| a.partial_cmp(b).unwrap()); per[per.len() * 95 / 100] }),
                   "worst_file": worst.0, "worst_file_mean_ms": r3(worst.1),
                   "tok_s_at_step": r3(rate(m)), "lost_tok_s_vs_no_sampler": r3(rate(0.0) - rate(m)), "lost_pct": r3((1.0 - rate(m) / rate(0.0)) * 100.0),
                   "tokens_fnv": fnv(toks.iter().copied()), "draws": toks.len()});
        if f32_mode {
            cell["differing_draws_vs_exact"] = json!(differing);
        }
        out.insert(name.into(), cell);
    }
    json!({"logits_files": all.len(), "vocab": all.first().map_or(0, |a| a.1.len()), "draws_per_file": draws, "step_ms_assumed": step_ms, "cells": out})
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let only = get("--only");
    let ckpt = PathBuf::from(get("--ckpt").expect("--ckpt"));
    let mut out = serde_json::Map::new();
    out.insert("ruler".into(), json!("g3_ruler v1"));
    if only.as_deref() != Some("sampler") {
        let t = Instant::now();
        let tok = Tokenizer::load(&ckpt.join("tokenizer.json")).expect("tokenizer");
        let tok_s = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let tpl = ChatTemplate::load(&ckpt.join("chat_template.jinja")).expect("template");
        out.insert("load".into(), json!({"tokenizer_s": r3(tok_s), "template_s": r3(t.elapsed().as_secs_f64())}));
        out.insert("admission".into(), admission(&tok, &tpl, Path::new(&get("--bodies").expect("--bodies"))));
    }
    if only.as_deref() != Some("admission") {
        let draws = get("--draws").map_or(20, |s| s.parse().unwrap());
        let step_ms = get("--step-ms").map_or(44.4, |s| s.parse().unwrap());
        let f32_mode = args.iter().any(|a| a == "--f32");
        out.insert("sampler".into(), sampler(Path::new(&get("--logits").expect("--logits")), draws, step_ms, f32_mode));
    }
    println!("{}", serde_json::to_string_pretty(&Value::Object(out)).unwrap());
}
