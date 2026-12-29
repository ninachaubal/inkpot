//! C1: compile the engine's Metal library (both KV formats) and make the grouped expert pipelines and
//! route_topk's row twin, without the model or any GPU work: a compile check, and each pipeline's limit of
//! threads a group (it falls below 1,024 when a kernel's registers do not fit).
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
        let mut names: Vec<String> = Vec::new();
        for k in ["w13_nvfp4", "w13_mxfp8", "w2_nvfp4", "w2_mxfp8"] {
            for nr in [2, 4, 8] {
                names.push(format!("experts_{k}_rows{nr}"));
            }
        }
        for nr in [2, 4, 8] {
            names.push(format!("experts_w13_nvfp4_rowsq{nr}"));
        }
        for nr in [2, 4, 8] {
            for k in ["gemv_px_rowsq", "gemv_multi_pre_rowsq", "gemv_conv_px_rowsq"] {
                names.push(format!("{k}{nr}"));
            }
        }
        names.extend(["depth_mix_n_rows", "depth_mix_rows", "ctl_down_px_rows", "ctl_out_px_rows", "ctl_down_norm_rows"].map(String::from));
        for nr in [2, 4, 8] {
            names.push(format!("ctl_down_px_w{nr}"));
            names.push(format!("ctl_out_px_w{nr}"));
            names.push(format!("ctl_down_pre_rows{nr}"));
        }
        names.extend(["experts_w2_combine_rows", "route_topk_rows", "experts_w13_nvfp4", "experts_w2_nvfp4", "experts_w13_mxfp8", "experts_w2_mxfp8"].map(String::from));
        for n in &names {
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
