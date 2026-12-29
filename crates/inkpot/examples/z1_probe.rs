//! Long-context decode attention core benchmark probe. Prefills the prompt
//! through the engine's ordinary path (--kv half, the pack; batched, chunks of 512) up to its last position,
//! steps the last prompt token and the oracle's first `--extra` generated ids as decode steps (15: the last step at
//! context 39,945, the bench's), then times the variants of shaders/z1_probe.metal on that real KV and checks their
//! bits against the engine's (gpu::z1::z1_probe has the method). One JSON on stdout.
//!   z1_probe <model.safetensors> [--pack <file.inkpack>] [--prompt <prompt.json>] [--extra 15]
//!            [--reps 15] [--rounds 3] [--round 1|2|3|4|5|6]
//!   z1_probe --msl      the probe's library compiled and its kernels made, without the model
#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use inkpot::gpu::engine::{Engine, KvFormat};
    use inkpot::reference::config::TextConfig;
    use inkpot::reference::weights::{Bf16Source, Weights};
    use inkpot::safetensors::SafeTensors;
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--msl") {
        for (n, max) in inkpot::gpu::z1::z1_msl()? {
            println!("{n}: at most {max} threads a group");
        }
        return Ok(());
    }
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let num = |n: &str, d: usize| -> Result<usize, String> { flag(n).map_or(Ok(d), |v| v.parse().map_err(|_| format!("{n}: {v}"))) };
    let model = std::path::PathBuf::from(args.first().ok_or("usage: z1_probe <model.safetensors> [--pack <file>] [--prompt <oracle json>] [--extra N] [--reps N] [--rounds N]")?);
    let prompt = flag("--prompt").ok_or("z1_probe needs --prompt <prompt.json>")?;
    let (extra, reps, rounds, round) = (num("--extra", 15)?, num("--reps", 15)?, num("--rounds", 3)?, num("--round", 1)?);
    let st = SafeTensors::open(&model).map_err(|e| e.to_string())?;
    let cfg = TextConfig::load(&model.parent().unwrap_or(std::path::Path::new(".")).join("config.json"))?;
    let pack = flag("--pack").map(|p| inkpot::pack::Pack::open(std::path::Path::new(&p))).transpose()?;
    let src = pack.as_ref().map(|p| p as &dyn Bf16Source);
    let rw = Weights::with_source(&st, cfg, src)?;
    let eng = Engine::with_pack(&st, &rw, KvFormat::Half, pack.as_ref())?;
    let rec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&prompt).map_err(|e| format!("{prompt}: {e}"))?).map_err(|e| format!("{prompt}: {e}"))?;
    let ids = |k: &str| -> Result<Vec<u32>, String> {
        rec[k].as_array().ok_or(format!("{prompt}: no {k}"))?.iter().map(|x| x.as_u64().map(|v| v as u32).ok_or(format!("{prompt}: {k}"))).collect()
    };
    let (pids, gids) = (ids("prompt_ids")?, ids("gen_ids")?);
    let plen = pids.len();
    let mut seq = pids.clone();
    seq.extend_from_slice(&gids[..extra.min(gids.len())]);
    // The bench's session: inkpot run --generate 16 --profile 4 holds plen + 16 + 4 + 1 positions.
    let mut s = eng.session(plen + 16 + 4 + 1)?;
    let pf = eng.prefiller(512, 64)?;
    let t0 = std::time::Instant::now();
    let mut p = 0;
    while p < plen - 1 {
        let end = (p + 512).min(plen - 1);
        eng.prefill(&pf, &mut s, &seq[p..end], None, false)?;
        p = end;
    }
    eprintln!("z1 probe: prefilled {} positions in {:.1} s", plen - 1, t0.elapsed().as_secs_f64());
    for &t in &seq[plen - 1..] {
        eng.step(&mut s, t, true, false)?;
    }
    eprintln!("z1 probe: stepped {} positions; context {}", seq.len() - (plen - 1), s.pos);
    let mut out = eng.z1_probe(&s, reps.max(3), rounds.max(1), round)?;
    out["prompt"] = serde_json::json!(prompt);
    out["context"] = serde_json::json!(s.pos);
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("z1_probe needs Metal (macOS)");
}
