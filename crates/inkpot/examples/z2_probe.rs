//! Multi-row decode attention core benchmark probe for N rows of one stream. Prefills the prompt through
//! the engine's ordinary path (--kv half, the pack; batched, chunks of 512) up to p0 = plen − rows, then steps the
//! prompt's last `rows` tokens (positions p0 .. plen − 1) as the engine's own decode steps, capturing each row's
//! arena (q, bias table, sink, gate, out, gated) after its step, then times the forms of shaders/z2_probe.metal on
//! that real state and checks every row's bits (gpu::z2 has the method). The rows of N are the last N positions:
//! p = plen − N (the last prompt position minus N + 1). One JSON on stdout.
//!   z2_probe <model.safetensors> [--pack <file.inkpack>] [--prompt <prompt.json>] [--rows 8]
//!            [--n 2,4,8] [--reps 15] [--rounds 3] [--round 1|2|3|4|5|6|7|8|9|10]
//!   --round 1: R0, R1, R2, R3a, R3b, R5 and their diagnostics; 2: R3b, R3c, R3d, R4, the arithmetic alone (cached),
//!   the pure reads at the new grids; 3: R4 with the rows in groups of 2 or 4 (R4p), R3b with one row's inputs;
//!   4: R3b with one piece of the per-key arithmetic dropped at a time (diagnostics); 5: loads against arithmetic;
//!   6: the kernels compiled for at most 768 threads a group; 7: R4 with no per-row branch (selects); 8: R3b for
//!   every N (with --n 1,2,..,8), its arithmetic alone and its pure read; 9: the grid's walk (rows along x or y
//!   alone; a (g, sp)'s rows B apart along y); 10: R0 and R3b with the head size fixed at 128 (Z1's P7)
//!   z2_probe --msl      the probe's library compiled and its kernels made, without the model
#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use inkpot::gpu::engine::{Engine, KvFormat};
    use inkpot::reference::config::TextConfig;
    use inkpot::reference::weights::{Bf16Source, Weights};
    use inkpot::safetensors::SafeTensors;
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--msl") {
        for (n, max) in inkpot::gpu::z2::z2_msl()? {
            println!("{n}: at most {max} threads a group");
        }
        return Ok(());
    }
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let num = |n: &str, d: usize| -> Result<usize, String> { flag(n).map_or(Ok(d), |v| v.parse().map_err(|_| format!("{n}: {v}"))) };
    let model = std::path::PathBuf::from(args.first().ok_or("usage: z2_probe <model.safetensors> [--pack <file>] [--prompt <oracle json>] [--rows N] [--n 2,4,8] [--reps N] [--rounds N]")?);
    let prompt = flag("--prompt").ok_or("z2_probe needs --prompt <prompt.json>")?;
    let (rows, reps, rounds, round) = (num("--rows", 8)?, num("--reps", 15)?, num("--rounds", 3)?, num("--round", 1)?);
    let ns: Vec<usize> = flag("--n").unwrap_or_else(|| "2,4,8".into()).split(',').map(|x| x.parse().map_err(|_| format!("--n: {x}"))).collect::<Result<_, _>>()?;
    let st = SafeTensors::open(&model).map_err(|e| e.to_string())?;
    let cfg = TextConfig::load(&model.parent().unwrap_or(std::path::Path::new(".")).join("config.json"))?;
    let pack = flag("--pack").map(|p| inkpot::pack::Pack::open(std::path::Path::new(&p))).transpose()?;
    let src = pack.as_ref().map(|p| p as &dyn Bf16Source);
    let rw = Weights::with_source(&st, cfg, src)?;
    let eng = Engine::with_pack(&st, &rw, KvFormat::Half, pack.as_ref())?;
    let rec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&prompt).map_err(|e| format!("{prompt}: {e}"))?).map_err(|e| format!("{prompt}: {e}"))?;
    let pids: Vec<u32> = rec["prompt_ids"].as_array().ok_or(format!("{prompt}: no prompt_ids"))?.iter().map(|x| x.as_u64().map(|v| v as u32).ok_or(format!("{prompt}: prompt_ids"))).collect::<Result<_, _>>()?;
    let plen = pids.len();
    let p0 = plen.checked_sub(rows).ok_or("prompt shorter than --rows")?;
    // Z1's session: inkpot run --generate 16 --profile 4 holds plen + 16 + 4 + 1 positions.
    let mut s = eng.session(plen + 16 + 4 + 1)?;
    let pf = eng.prefiller(512, 64)?;
    let t0 = std::time::Instant::now();
    let mut p = 0;
    while p < p0 {
        let end = (p + 512).min(p0);
        eng.prefill(&pf, &mut s, &pids[p..end], None, false)?;
        p = end;
    }
    eprintln!("z2 probe: prefilled {p0} positions in {:.1} s", t0.elapsed().as_secs_f64());
    let mut cap = eng.z2_begin(&s, rows)?;
    for &t in &pids[p0..] {
        eng.step(&mut s, t, true, false)?;
        eng.z2_take(&s, &mut cap)?;
    }
    eprintln!("z2 probe: stepped positions {p0} .. {}; context {}", plen - 1, s.pos);
    let mut out = eng.z2_probe(&s, &cap, &ns, reps.max(7), rounds.max(1), round)?;
    out["prompt"] = serde_json::json!(prompt);
    out["prompt_len"] = serde_json::json!(plen);
    out["context"] = serde_json::json!(s.pos);
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("z2_probe needs Metal (macOS)");
}
