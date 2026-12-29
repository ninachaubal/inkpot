//! Grouped-expert benchmark probe: every visit's w13 and w2
//! (NVFP4 and MXFP8) for B rows, grouped in one dispatch against B one-row dispatches, on the real weights,
//! with the rows sharing all 8 experts or none; timed (median GPU µs a visit) and checked bit for bit. One JSON
//! on stdout (gpu::grouped::c1_probe has the method).
//!   c1_probe <model.safetensors> [--pack <file.inkpack>] [--reps 7] [--b 1,2,4,8] [--caps 2,4,8] [--q 1,2]
#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use inkpot::gpu::engine::{Engine, KvFormat};
    use inkpot::reference::config::TextConfig;
    use inkpot::reference::weights::{Bf16Source, Weights};
    use inkpot::safetensors::SafeTensors;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let list = |n: &str, d: &str| -> Result<Vec<usize>, String> { flag(n).unwrap_or_else(|| d.into()).split(',').map(|v| v.parse().map_err(|_| n.to_string())).collect() };
    let model = std::path::PathBuf::from(args.first().ok_or("usage: c1_probe <model.safetensors> [--pack <file>] [--reps N] [--b 1,2,4,8] [--caps 2,4,8] [--q 1,2]")?);
    let reps: usize = flag("--reps").map_or(Ok(7), |v| v.parse().map_err(|_| "--reps"))?;
    let bs = list("--b", "1,2,4,8")?;
    let caps = list("--caps", "2,4,8")?;
    let qs = list("--q", "1,2")?;
    let st = SafeTensors::open(&model).map_err(|e| e.to_string())?;
    let cfg = TextConfig::load(&model.parent().unwrap_or(std::path::Path::new(".")).join("config.json"))?;
    let pack = flag("--pack").map(|p| inkpot::pack::Pack::open(std::path::Path::new(&p))).transpose()?;
    let src = pack.as_ref().map(|p| p as &dyn Bf16Source);
    let rw = Weights::with_source(&st, cfg, src)?;
    let eng = Engine::with_pack(&st, &rw, KvFormat::F32, pack.as_ref())?;
    let out = eng.c1_probe(reps.max(3), &bs, &caps, &qs)?;
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("c1_probe needs Metal (macOS)");
}
