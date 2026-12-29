//! Benchmark probe for B-row twins of the packed head GEMV
//! (`gemv_px` on the unembedding) and of `gemv_multi_px` (every visit's attention projections), timed at
//! B = 1, 2, 4, 8 against B one-row dispatches on the real packed weights, and checked bit for bit against
//! them. One JSON on stdout (gpu::rows::p0_probe has the method).
//!   b1_p0 <model.safetensors> --pack <file.inkpack> [--reps 7] [--kv f32|half] [--b 1,2,4,8]
#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    use inkpot::gpu::engine::{Engine, KvFormat};
    use inkpot::reference::config::TextConfig;
    use inkpot::reference::weights::{Bf16Source, Weights};
    use inkpot::safetensors::SafeTensors;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let model = std::path::PathBuf::from(args.first().ok_or("usage: b1_p0 <model.safetensors> --pack <file> [--reps N] [--kv f32|half] [--b 1,2,4,8]")?);
    let pack_path = flag("--pack").ok_or("--pack <file.inkpack>: P0 times the packed kernels")?;
    let reps: usize = flag("--reps").map_or(Ok(7), |v| v.parse().map_err(|_| "--reps"))?;
    let kv = KvFormat::parse(flag("--kv").as_deref().unwrap_or("f32"))?;
    let bs: Vec<usize> = flag("--b").unwrap_or_else(|| "1,2,4,8".into()).split(',').map(|v| v.parse().map_err(|_| "--b")).collect::<Result<_, _>>()?;
    let st = SafeTensors::open(&model).map_err(|e| e.to_string())?;
    let cfg = TextConfig::load(&model.parent().unwrap_or(std::path::Path::new(".")).join("config.json"))?;
    let pack = inkpot::pack::Pack::open(std::path::Path::new(&pack_path))?;
    let src: Option<&dyn Bf16Source> = Some(&pack);
    let rw = Weights::with_source(&st, cfg, src)?;
    let eng = Engine::with_pack(&st, &rw, kv, Some(&pack))?;
    let out = eng.p0_probe(reps.max(3), &bs)?;
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("b1_p0 needs Metal (macOS)");
}
