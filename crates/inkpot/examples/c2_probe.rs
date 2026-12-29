//! Benchmark probe for the grouped w13 NVFP4 kernel's per-holder cost on real weights
//! ("one x", "no x", NR 8 at cap 4, 512 and 1,024 threads a group), with the staged forms (E1a, E2) beside
//! today's kernels; identical routes at R = 1, 2, 4, 8, distinct, and real ones from a dump. One JSON on stdout
//! (gpu::c2::c2_probe has the method).
//!   c2_probe <model.safetensors> [--pack <file.inkpack>] [--reps 7] [--routes <routes.json>] [--what w13|w2|all]
#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use inkpot::gpu::engine::{Engine, KvFormat};
    use inkpot::reference::config::TextConfig;
    use inkpot::reference::weights::{Bf16Source, Weights};
    use inkpot::safetensors::SafeTensors;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let model = std::path::PathBuf::from(args.first().ok_or("usage: c2_probe <model.safetensors> [--pack <file>] [--reps N] [--routes <file>] [--what w13|w2|all]")?);
    let reps: usize = flag("--reps").map_or(Ok(7), |v| v.parse().map_err(|_| "--reps"))?;
    let what = flag("--what").unwrap_or_else(|| "all".into());
    let routes: Option<serde_json::Value> = flag("--routes").map(|p| std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}")).and_then(|s| serde_json::from_str(&s).map_err(|e| format!("{p}: {e}")))).transpose()?;
    let st = SafeTensors::open(&model).map_err(|e| e.to_string())?;
    let cfg = TextConfig::load(&model.parent().unwrap_or(std::path::Path::new(".")).join("config.json"))?;
    let pack = flag("--pack").map(|p| inkpot::pack::Pack::open(std::path::Path::new(&p))).transpose()?;
    let src = pack.as_ref().map(|p| p as &dyn Bf16Source);
    let rw = Weights::with_source(&st, cfg, src)?;
    let eng = Engine::with_pack(&st, &rw, KvFormat::F32, pack.as_ref())?;
    let out = eng.c2_probe(reps.max(3), routes.as_ref(), &what)?;
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("c2_probe needs Metal (macOS)");
}
