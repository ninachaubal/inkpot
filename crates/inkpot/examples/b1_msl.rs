//! B1: compile the engine's Metal library (the decode source with shaders/rows.metal appended, both KV
//! formats) and make the B-row pipelines, without the model or any GPU work: a compile check.
#[cfg(target_os = "macos")]
fn main() -> Result<(), String> {
    const SOURCE: &str = concat!(
        include_str!("../src/shaders/inkpot.metal"),
        include_str!("../src/shaders/prefill.metal"),
        include_str!("../src/shaders/fused.metal"),
        include_str!("../src/shaders/pack.metal"),
        include_str!("../src/shaders/rows.metal")
    );
    let gpu = inkpot::metal::Gpu::new()?;
    for (kv, pre) in [("f32", ""), ("half", "#define INKPOT_KV_HALF 1\n")] {
        let t = std::time::Instant::now();
        let lib = gpu.library_with(&format!("{pre}{SOURCE}"), objc2_metal::MTLMathMode::Safe)?;
        for n in ["gemv_px_rows2", "gemv_px_rows4", "gemv_px_rows8", "gemv_multi_pre_rows2", "gemv_multi_pre_rows4", "gemv_multi_pre_rows8", "gemv_px", "gemv_multi_px"] {
            let p = gpu.pipeline(&lib, n)?;
            let (max, width) = inkpot::metal::pipeline_limits(&p);
            println!("{kv}: {n}: max {max} threads a group, simd width {width}");
        }
        println!("{kv}: compiled in {:.2} s", t.elapsed().as_secs_f64());
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {}
