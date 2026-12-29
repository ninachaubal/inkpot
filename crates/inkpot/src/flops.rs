//! `inkpot flops`: Metal GPU arithmetic throughput, the wall for batched prefill. Scalar f32
//! FMA, and the simdgroup 8×8 multiply-accumulate in f32, half and bfloat (f32 accumulators), each
//! the GPU time of one dispatch (GPUEndTime − GPUStartTime), median of `reps` after a warm-up. Also
//! checks the lane layout of a simdgroup 8×8 matrix that the prefill kernels rely on.

use std::path::PathBuf;

use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLMathMode};
use serde_json::{Value, json};

use crate::metal::{self, Buffer, Gpu};

const SOURCE: &str = include_str!("shaders/flops.metal");

pub struct Args {
    pub reps: usize,
    pub json: Option<PathBuf>,
    /// Also time the prefill GEMM shapes on M × N × K.
    pub gemm: Option<(usize, usize, usize)>,
    /// Also time the prefill expert kernels: chunk rows, rows per expert.
    pub experts: Option<(usize, usize)>,
    /// Also time the Metal 4 tensor ops (`matmul2d`) on M × N × K, with their error against f64.
    pub tensor: Option<(usize, usize, usize)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ExpP {
    rows: u32,
    cols: u32,
    inter: u32,
    k: u32,
    x: u32,
    act: u32,
    down: u32,
    list: u32,
    tiles: u32,
    ntiles_at: u32,
    gc: f32,
    uc: f32,
}

/// The prefill expert kernels on synthetic NVFP4 matrices (128 experts, the model's shapes): `t`
/// rows × 8 assignments, `per` rows to each expert in tiles of 32, w13 (with the activation) then w2.
fn experts_bench(gpu: &Gpu, reps: usize, (t, per): (usize, usize)) -> Result<Vec<Value>, String> {
    let lib = gpu.library_with(crate::gpu::engine::SOURCE, MTLMathMode::Safe)?;
    let (d, inter, ne, k) = (2304usize, 1152usize, 128usize, 8usize);
    let n_assign = t * k;
    let mut rows = Vec::new();
    let mut rng = 0x9e3779b97f4a7c15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let used = (n_assign / per).min(ne);
    for (name, wrows, wcols, em) in [("pf_w13_nvfp4", 2 * inter, d, 32), ("pf_w2_nvfp4", d, inter, 32)] {
        let codes = gpu.buffer(ne * wrows * wcols / 2)?;
        for b in metal::buffer_slice_mut::<u64>(&codes, ne * wrows * wcols / 16) {
            *b = next();
        }
        let scales = gpu.buffer(ne * wrows * wcols / 16)?;
        for b in metal::buffer_slice_mut::<u8>(&scales, ne * wrows * wcols / 16) {
            *b = 0x28 + (next() % 16) as u8;
        }
        let gsb = gpu.buffer(ne * 4)?;
        metal::buffer_slice_mut::<f32>(&gsb, ne).fill(0.6 / 2688.0);
        // Arena: x (t × d), act (assignments × inter), down (assignments × d).
        let (xo, ao) = (0usize, t * d);
        let dno = ao + n_assign * inter;
        let arena = gpu.buffer(4 * (dno + n_assign * d))?;
        for (i, x) in metal::buffer_slice_mut::<f32>(&arena, dno).iter_mut().enumerate() {
            *x = ((i % 13) as f32 - 6.0) / 50.0;
        }
        // Ints: the list (assignment a goes to expert a % used, `per` each), the tiles, the count.
        let ntiles = used * per.div_ceil(em);
        let (lo, to, no) = (0usize, n_assign, n_assign + 3 * ntiles);
        let ib = gpu.buffer(4 * (no + 4))?;
        {
            let iv = metal::buffer_slice_mut::<u32>(&ib, no + 4);
            let mut w = 0;
            let mut ti = 0;
            for e in 0..used {
                let start = w;
                for j in 0..per {
                    iv[lo + w] = ((j * used + e) % n_assign) as u32;
                    w += 1;
                }
                for j in 0..per.div_ceil(em) {
                    iv[to + 3 * ti] = e as u32;
                    iv[to + 3 * ti + 1] = (start + em * j) as u32;
                    iv[to + 3 * ti + 2] = (per - em * j).min(em) as u32;
                    ti += 1;
                }
            }
            iv[no] = ntiles as u32;
        }
        let p = ExpP { rows: wrows as u32, cols: wcols as u32, inter: inter as u32, k: k as u32, x: xo as u32, act: ao as u32, down: dno as u32,
            list: lo as u32, tiles: to as u32, ntiles_at: no as u32, gc: 4.0, uc: 25.0 };
        let pl = gpu.pipeline(&lib, name)?;
        let mut times = Vec::new();
        for rep in 0..reps + 1 {
            let cb = gpu.queue.commandBuffer().ok_or("commandBuffer failed")?;
            let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;
            enc.setComputePipelineState(&pl);
            metal::set_bytes(&enc, &p, 0);
            metal::set_buffer(&enc, &arena, 1);
            metal::set_buffer(&enc, &codes, 2);
            metal::set_buffer(&enc, &scales, 3);
            metal::set_buffer(&enc, &gsb, 4);
            metal::set_buffer(&enc, &ib, 8);
            enc.dispatchThreadgroups_threadsPerThreadgroup(metal::size2(wrows.div_ceil(128), ntiles), metal::size1(128));
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            if rep > 0 {
                times.push(cb.GPUEndTime() - cb.GPUStartTime());
            }
        }
        times.sort_by(f64::total_cmp);
        let tm = times[times.len() / 2];
        let flop = 2.0 * (used * per * wrows * wcols) as f64;
        let bytes = (used * wrows * wcols * 9 / 16) as f64;
        let out = metal::buffer_slice::<f32>(&arena, dno + n_assign * d);
        let sum: f64 = if name.contains("w13") { out[ao..ao + used * per * inter].iter().map(|&x| x as f64).sum() } else { out[dno..].iter().map(|&x| x as f64).sum() };
        println!("  experts {name:<14} {t} rows, {used} experts × {per} rows: {:.3} ms  {:.2} TFLOP/s  {:.0} GB/s of weights  checksum {sum:.6e}", tm * 1e3, flop / tm / 1e12, bytes / tm / 1e9);
        rows.push(json!({"kernel": name, "rows": t, "experts": used, "per_expert": per, "gpu_s_median": tm, "tflops": flop / tm / 1e12, "checksum": sum}));
    }
    Ok(rows)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmP {
    m: u32,
    n: u32,
    k: u32,
    x: u32,
    ldx: u32,
    y: u32,
    ldy: u32,
    cap: f32,
}

/// The prefill GEMM shapes (shaders/prefill.metal): name, BM, BN, threads.
const SHAPES: [(&str, usize, usize, usize); 5] = [
    ("pf_gemm_bf16", 64, 64, 128),
    ("pf_gemm_bf16", 64, 64, 128),
    ("pf_gemm_64x64k32_tr", 64, 64, 128),
    ("pf_gemm_64x128k16", 64, 128, 256),
    ("pf_gemm_32x64k32", 32, 64, 64),
];

/// Time each GEMM shape on Y = X · Wᵀ (X m × k f32, W n × k BF16); all must give the same bits.
fn gemm_bench(gpu: &Gpu, reps: usize, (m, n, k): (usize, usize, usize)) -> Result<Vec<Value>, String> {
    let mode = if std::env::var("INKPOT_FAST").is_ok() { MTLMathMode::Fast } else { MTLMathMode::Safe };
    println!("  gemm: math mode {mode:?}");
    let lib = gpu.library_with(&format!("#define INKPOT_PROBES 1\n{}", crate::gpu::engine::SOURCE), mode)?;
    let wb = gpu.buffer(n * k * 2)?;
    for (i, w) in metal::buffer_slice_mut::<u16>(&wb, n * k).iter_mut().enumerate() {
        *w = crate::formats::f32_to_bf16((((i * 2654435761) % 1000) as f32 - 500.0) / 7000.0);
    }
    let yo = (m * k).div_ceil(4) * 4;
    let arena = gpu.buffer(4 * (yo + m * n))?;
    for (i, x) in metal::buffer_slice_mut::<f32>(&arena, m * k).iter_mut().enumerate() {
        *x = ((i % 13) as f32 - 6.0) / 5.0 + (i % 7) as f32 * 1e-3;
    }
    let p = GemmP { m: m as u32, n: n as u32, k: k as u32, x: 0, ldx: k as u32, y: yo as u32, ldy: n as u32, cap: 0.0 };
    let flop = 2.0 * (m * n * k) as f64;
    let mut base: Option<Vec<f32>> = None;
    let mut rows = Vec::new();
    for (name, bm, bn, threads) in SHAPES {
        let pl = gpu.pipeline(&lib, name)?;
        let mut times = Vec::new();
        for rep in 0..reps + 1 {
            let cb = gpu.queue.commandBuffer().ok_or("commandBuffer failed")?;
            let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;
            enc.setComputePipelineState(&pl);
            metal::set_bytes(&enc, &p, 0);
            metal::set_buffer(&enc, &arena, 1);
            metal::set_buffer(&enc, &wb, 2);
            enc.dispatchThreadgroups_threadsPerThreadgroup(metal::size2(m.div_ceil(bm), n.div_ceil(bn)), metal::size1(threads));
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            if rep > 0 {
                times.push(cb.GPUEndTime() - cb.GPUStartTime());
            }
        }
        times.sort_by(f64::total_cmp);
        let t = times[times.len() / 2];
        let y = metal::buffer_slice::<f32>(&arena, yo + m * n)[yo..].to_vec();
        let same = match &base {
            None => {
                base = Some(y);
                true
            }
            Some(b) => b.iter().zip(&y).all(|(a, c)| a.to_bits() == c.to_bits()),
        };
        println!("  gemm {m}×{n}×{k} {name:<20} {:.3} ms  {:.2} TFLOP/s  same bits as the first: {same}", t * 1e3, flop / t / 1e12);
        rows.push(json!({"kernel": name, "m": m, "n": n, "k": k, "gpu_s_median": t, "tflops": flop / t / 1e12, "same_bits": same}));
    }
    Ok(rows)
}

const TENSOR_SOURCE: &str = include_str!("shaders/tensor.metal");
/// T2: the probes that need MSL 4.1 (macOS 27's FP8 operand types and block scales), compiled apart.
const TENSOR41_SOURCE: &str = include_str!("shaders/tensor41.metal");

#[repr(C)]
#[derive(Clone, Copy)]
struct TmmP {
    m: u32,
    n: u32,
    k: u32,
}

fn half_to_f32(h: u16) -> f32 {
    let (s, e, f) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as u32);
    let v = match e {
        0 => f as f32 * (2.0f32).powi(-24),
        31 => if f == 0 { f32::INFINITY } else { f32::NAN },
        _ => (1024 + f) as f32 * (2.0f32).powi(e - 25),
    };
    if s == 1 { -v } else { v }
}

/// G1, "past the f32 wall": the Metal 4 tensor ops (MetalPerformancePrimitives `matmul2d`,
/// shaders/tensor.metal) on C = X · Wᵀ (X m × k, W n × k as a weight matrix is stored), each operand
/// pairing timed (one dispatch a command buffer, median of reps) and its error measured on 512
/// sampled outputs against f64: of the f32 X and BF16 W themselves (what the prefill computes), and
/// of the operands the kernel was given (the units' own accumulation). Also: the f32 X split exactly
/// into three BF16 parts (hi + mid + lo, K tripled), the same rows computed 32 rows down (is a row's
/// result independent of its place in the tile, as chunk-size bit-identity needs?), and the
/// prefill's own f32 simdgroup GEMM for comparison.
fn tensor_bench(gpu: &Gpu, reps: usize, (m, n, k): (usize, usize, usize)) -> Result<Vec<Value>, String> {
    use crate::formats::{bf16_to_f32, f32_to_bf16};
    let lib = match gpu.library_with(TENSOR_SOURCE, MTLMathMode::Safe) {
        Ok(l) => l,
        Err(e) => {
            println!("  tensor: {e}");
            return Ok(vec![json!({"error": e})]);
        }
    };
    if m % 64 != 0 || n % 64 != 0 || k % 64 != 0 {
        return Err("--tensor sizes must be multiples of 64".into());
    }
    let mut rng = 0x2545f4914f6cdd1du64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    // X: full 24-bit mantissas over a few octaves; W: BF16 as the file's.
    let xs: Vec<f32> = (0..m * k).map(|_| { let r = next(); ((r >> 40) as f32 / 16777216.0 * 2.0 - 1.0) * (2.0f32).powi((r % 6) as i32 - 3) }).collect();
    let wbits: Vec<u16> = (0..n * k).map(|_| f32_to_bf16(((next() >> 40) as f32 / 16777216.0 * 2.0 - 1.0) / 8.0)).collect();
    let wf: Vec<f32> = wbits.iter().map(|&b| bf16_to_f32(b)).collect();
    let fbuf = |v: &[f32]| -> Result<Buffer, String> {
        let b = gpu.buffer(v.len() * 4)?;
        metal::buffer_slice_mut::<f32>(&b, v.len()).copy_from_slice(v);
        Ok(b)
    };
    let ubuf = |v: &[u16]| -> Result<Buffer, String> {
        let b = gpu.buffer(v.len() * 2)?;
        metal::buffer_slice_mut::<u16>(&b, v.len()).copy_from_slice(v);
        Ok(b)
    };
    let cvt = |name: &str, src: &Buffer, len: usize| -> Result<Buffer, String> {
        let pl = gpu.pipeline(&lib, name)?;
        let dst = gpu.buffer(len * 2)?;
        gpu.run(|enc| {
            metal::set_buffer(enc, src, 1);
            metal::set_buffer(enc, &dst, 2);
            metal::dispatch(enc, &pl, len.div_ceil(256), 256);
        })?;
        Ok(dst)
    };
    let xf = fbuf(&xs)?;
    let wfb = fbuf(&wf)?;
    let wb = ubuf(&wbits)?;
    let xh = cvt("cvt_half", &xf, m * k)?;
    let xb = cvt("cvt_bfloat", &xf, m * k)?;
    let wh = cvt("cvt_half", &wfb, n * k)?;
    // The exact split: hi = bf16(x), mid = bf16(x − hi), lo = bf16(x − hi − mid); rows [hi | mid | lo], W rows [w | w | w].
    let mut x3 = vec![0u16; m * 3 * k];
    let mut split_exact = 0usize;
    for i in 0..m {
        for c in 0..k {
            let x = xs[i * k + c];
            let hi = f32_to_bf16(x);
            let r1 = x - bf16_to_f32(hi);
            let mid = f32_to_bf16(r1);
            let r2 = r1 - bf16_to_f32(mid);
            let lo = f32_to_bf16(r2);
            if bf16_to_f32(hi) + bf16_to_f32(mid) + bf16_to_f32(lo) == x && r2 == bf16_to_f32(lo) {
                split_exact += 1;
            }
            x3[i * 3 * k + c] = hi;
            x3[i * 3 * k + k + c] = mid;
            x3[i * 3 * k + 2 * k + c] = lo;
        }
    }
    let mut w3 = vec![0u16; n * 3 * k];
    for j in 0..n {
        for r in 0..3 {
            w3[j * 3 * k + r * k..j * 3 * k + (r + 1) * k].copy_from_slice(&wbits[j * k..(j + 1) * k]);
        }
    }
    let x3b = ubuf(&x3)?;
    let w3b = ubuf(&w3)?;
    println!("  tensor: X {m}×{k} f32 split into three BF16 parts exactly for {split_exact} of {} elements", m * k);
    let cbuf = gpu.buffer(m * n * 4)?;
    let samples: Vec<(usize, usize)> = (0..512).map(|s| ((s * 7919 + 13) % m, (s * 104729 + 7) % n)).collect();
    let truth: Vec<(f64, f64)> = samples
        .iter()
        .map(|&(i, j)| (0..k).fold((0.0, 0.0), |(s, a), c| { let p = xs[i * k + c] as f64 * wf[j * k + c] as f64; (s + p, a + p.abs()) }))
        .collect();
    let host = |b: &Buffer, kind: u8, len: usize| -> Vec<f32> {
        match kind {
            0 => metal::buffer_slice::<f32>(b, len).to_vec(),
            1 => metal::buffer_slice::<u16>(b, len).iter().map(|&h| half_to_f32(h)).collect(),
            _ => metal::buffer_slice::<u16>(b, len).iter().map(|&h| bf16_to_f32(h)).collect(),
        }
    };
    let flop = 2.0 * (m * n * k) as f64;
    let mut rows = Vec::new();
    // T2 (item 3): the input cooperative tensors' layout, and a product with B filled into one by its indices.
    {
        let ob = gpu.buffer((2 + 2 * 32 * 64 * 3) * 4)?;
        metal::buffer_slice_mut::<i32>(&ob, 2 + 2 * 32 * 64 * 3).fill(-7);
        let pl = gpu.pipeline(&lib, "coop_layout")?;
        gpu.run(|enc| {
            metal::set_buffer(enc, &ob, 1);
            metal::dispatch(enc, &pl, 1, 32);
        })?;
        let v = metal::buffer_slice::<i32>(&ob, 2 + 2 * 32 * 64 * 3).to_vec();
        let (rc, lc) = (v[0] as usize, v[1] as usize);
        let dump = |base: usize, cap: usize| -> Vec<Vec<[i32; 3]>> {
            (0..32).map(|l| (0..cap.min(64)).map(|i| { let o = base + (l * 64 + i) * 3; [v[o], v[o + 1], v[o + 2]] }).collect()).collect()
        };
        let (rl, ll) = (dump(2, rc), dump(2 + 32 * 64 * 3, lc));
        println!("  coop: right capacity {rc}, lane 0 {:?}, lane 1 {:?}", &rl[0], &rl[1]);
        println!("  coop: left capacity {lc}, lane 0 {:?}, lane 1 {:?}", &ll[0], &ll[1]);
        // the check: A 32 × k (half), W 32 × k (BF16): C against f64
        let kk = k;
        // f32 → half for values that half holds exactly (multiples of 1/64 under 1 here)
        let f16 = |x: f32| -> u16 {
            if x == 0.0 { return 0; }
            let b = x.to_bits();
            (((b >> 16) & 0x8000) | ((((b >> 23) & 255) - 112) << 10) | ((b >> 13) & 1023)) as u16
        };
        let a16: Vec<u16> = (0..32 * kk).map(|i| f16(((i * 37 % 101) as f32 - 50.0) / 64.0)).collect();
        let w16: Vec<u16> = (0..32 * kk).map(|i| f32_to_bf16(((i * 53 % 89) as f32 - 44.0) / 32.0)).collect();
        let (ab, wb2, cb2) = (ubuf(&a16)?, ubuf(&w16)?, gpu.buffer(32 * 32 * 4)?);
        let pl = gpu.pipeline(&lib, "coop_check")?;
        let p = TmmP { m: 32, n: 32, k: kk as u32 };
        gpu.run(|enc| {
            metal::set_bytes(enc, &p, 0);
            metal::set_buffer(enc, &ab, 1);
            metal::set_buffer(enc, &wb2, 2);
            metal::set_buffer(enc, &cb2, 3);
            metal::dispatch(enc, &pl, 1, 32);
        })?;
        let c = metal::buffer_slice::<f32>(&cb2, 32 * 32);
        let mut e = 0.0f64;
        for i in 0..32 {
            for j in 0..32 {
                let (s, m) = (0..kk).fold((0.0f64, 0.0f64), |(s, m), q| { let x = half_to_f32(a16[i * kk + q]) as f64 * bf16_to_f32(w16[j * kk + q]) as f64; (s + x, m + x.abs()) });
                e = e.max((c[i * 32 + j] as f64 - s).abs() / m.max(1e-30));
            }
        }
        println!("  coop: C = A · B with B in a right-input cooperative tensor filled by its indices (index 0 = n, 1 = k): max rel err {e:.2e}");
        rows.push(json!({"kernel": "coop_layout", "right_capacity": rc, "left_capacity": lc, "right": rl, "left": ll, "coop_check_rel_err": e}));
    }
    // MSL 4.1 FP8 operand and block-scale probes: the macros a load-time compile
    // defines, then the FP8 kernels if they compiled.
    let lib41 = match gpu.library_with_version(TENSOR41_SOURCE, MTLMathMode::Safe, 0x40001) {
        Ok(l) => Some(l),
        Err(e) => {
            println!("  tensor41: {e}");
            rows.push(json!({"kernel": "msl 4.1 library", "error": e}));
            None
        }
    };
    if let Some(l) = &lib41 {
        let ob = gpu.buffer(64)?;
        let pl = gpu.pipeline(l, "macros41")?;
        gpu.run(|enc| {
            metal::set_buffer(enc, &ob, 1);
            metal::dispatch(enc, &pl, 1, 32);
        })?;
        let v = metal::buffer_slice::<i32>(&ob, 9).to_vec();
        let names = ["__METAL_VERSION__", "__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__", "defined(__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0)",
            "__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0", "__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2", "defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__)",
            "defined(__HAVE_TENSOR_MULTIPLANE__)", "defined(__HAVE_TENSOR__)", "defined(__HAVE_BFLOAT__)"];
        let m41: serde_json::Map<String, Value> = names.iter().zip(&v).map(|(n, x)| (n.to_string(), json!(x))).collect();
        println!("  tensor41: a load-time compile at MSL 4.1 defines {}", names.iter().zip(&v).map(|(n, x)| format!("{n} = {x}")).collect::<Vec<_>>().join(", "));
        rows.push(json!({"kernel": "macros41", "macros": m41}));
    }
    // FP8 operands (W's probe b): W as E4M3 bytes (no NaN) with a UE8M0 scale per 32 of K (exponents 124..131),
    // X as half. The truth for these: W's decoded values (exact in f32) times the half X.
    let e4m3 = |b: u8| -> f32 {
        let (s, e, f) = (b >> 7, ((b >> 3) & 15) as i32, (b & 7) as f32);
        let v = if e == 0 { f / 8.0 * (2.0f32).powi(-6) } else { (1.0 + f / 8.0) * (2.0f32).powi(e - 7) };
        if s == 1 { -v } else { v }
    };
    let w8: Vec<u8> = (0..n * k).map(|_| { let mut b = (next() >> 56) as u8; if b & 0x7F == 0x7F { b ^= 0x08; } b }).collect();
    let s8: Vec<u8> = (0..n * k / 32).map(|_| 124 + (next() % 8) as u8).collect();
    let w8f: Vec<f32> = (0..n * k).map(|i| e4m3(w8[i]) * (2.0f32).powi(s8[(i / k) * (k / 32) + (i % k) / 32] as i32 - 127)).collect();
    let w8u: Vec<f32> = w8.iter().map(|&b| e4m3(b)).collect();
    let bbuf = |v: &[u8]| -> Result<Buffer, String> {
        let b = gpu.buffer(v.len())?;
        metal::buffer_slice_mut::<u8>(&b, v.len()).copy_from_slice(v);
        Ok(b)
    };
    let (w8b, s8b) = (bbuf(&w8)?, bbuf(&s8)?);
    let w8fb = fbuf(&w8f)?;
    let w8ub = fbuf(&w8u)?;
    // Operand kinds: 0 f32, 1 half, 2 bf16; the host's copy of an FP8 W is its f32 values (w8fb, w8ub).
    #[derive(Clone, Copy)]
    enum Grid {
        /// TSM × TSN a simdgroup, SM × SN simdgroups a threadgroup (shaders/tensor.metal `tmm`).
        Sg(usize, usize, usize, usize),
        /// 2 × 2 simdgroups of 32 × 32 on a 1-D grid of 64 × 64 tiles, walked in Morton order or row order (M / 64 must be 8).
        Morton,
        /// A threadgroup of 128 threads on BM × BN of C.
        Tile(usize, usize),
    }
    struct Var<'a> {
        name: &'static str,
        label: String,
        lib: usize,
        a: &'a Buffer,
        ak: u8,
        b: &'a Buffer,
        bk: u8,
        bhost: Option<&'a Buffer>,
        s: Option<&'a Buffer>,
        kk: usize,
        grid: Grid,
    }
    fn var<'a>(name: &'static str, a: &'a Buffer, ak: u8, b: &'a Buffer, bk: u8, grid: Grid, kk: usize) -> Var<'a> {
        Var { name, label: name.to_string(), lib: 0, a, ak, b, bk, bhost: None, s: None, kk, grid }
    }
    let v = |name: &'static str, a, ak, b, bk, grid| var(name, a, ak, b, bk, grid, k);
    let sg22 = |tsm, tsn| Grid::Sg(tsm, tsn, 2, 2);
    let mut vars: Vec<Var> = vec![
        // G1's (tensor2-*.json entries 0-17), in its order
        v("tmm_h_h_x_32x32k32", &xh, 1, &wh, 1, sg22(32, 32)),
        v("tmm_b_b_x_32x32k32", &xb, 2, &wb, 2, sg22(32, 32)),
        v("tmm_b_b_x_32x32k64", &xb, 2, &wb, 2, sg22(32, 32)),
        v("tmm_b_b_x_32x32k128", &xb, 2, &wb, 2, sg22(32, 32)),
        v("tmm_b_b_x_64x32k64", &xb, 2, &wb, 2, sg22(64, 32)),
        v("tmm_b_b_x_16x32k16", &xb, 2, &wb, 2, sg22(16, 32)),
        v("tmm_b_b_r_32x32k32", &xb, 2, &wb, 2, sg22(32, 32)),
        v("tmm_f_f_x_32x32k32", &xf, 0, &wfb, 0, sg22(32, 32)),
        v("tmm_f_f_x_32x32k64", &xf, 0, &wfb, 0, sg22(32, 32)),
        v("tmm_f_f_r_32x32k32", &xf, 0, &wfb, 0, sg22(32, 32)),
        v("tmm_f_b_x_32x32k32", &xf, 0, &wb, 2, sg22(32, 32)),
        v("tmm_f_b_x_32x32k64", &xf, 0, &wb, 2, sg22(32, 32)),
        v("tmm_f_b_x_32x32k128", &xf, 0, &wb, 2, sg22(32, 32)),
        v("tmm_f_b_x_64x32k64", &xf, 0, &wb, 2, sg22(64, 32)),
        v("tmm_f_b_x_32x64k64", &xf, 0, &wb, 2, sg22(32, 64)),
        v("tmm_f_b_r_32x32k32", &xf, 0, &wb, 2, sg22(32, 32)),
        Var { label: "split3 32x32k32".into(), kk: 3 * k, ..v("tmm_b_b_x_32x32k32", &x3b, 2, &w3b, 2, sg22(32, 32)) },
        Var { label: "split3 32x32k64".into(), kk: 3 * k, ..v("tmm_b_b_x_32x32k64", &x3b, 2, &w3b, 2, sg22(32, 32)) },
        // T2: BF16 relaxed at BK 64 and 128; MLX's dense tile (4 × 4 simdgroups of 32 × 32); half and half × BF16
        v("tmm_b_b_r_32x32k64", &xb, 2, &wb, 2, sg22(32, 32)),
        v("tmm_b_b_r_32x32k128", &xb, 2, &wb, 2, sg22(32, 32)),
        v("tmm_b_b_r_32x32k32_44", &xb, 2, &wb, 2, Grid::Sg(32, 32, 4, 4)),
        v("tmm_b_b_x_32x32k32_44", &xb, 2, &wb, 2, Grid::Sg(32, 32, 4, 4)),
        v("tmm_b_b_r_32x32k64_44", &xb, 2, &wb, 2, Grid::Sg(32, 32, 4, 4)),
        v("tmm_h_h_r_32x32k32", &xh, 1, &wh, 1, sg22(32, 32)),
        v("tmm_h_h_x_32x32k64", &xh, 1, &wh, 1, sg22(32, 32)),
        v("tmm_h_h_r_32x32k64", &xh, 1, &wh, 1, sg22(32, 32)),
        v("tmm_h_b_x_32x32k32", &xh, 1, &wb, 2, sg22(32, 32)),
        v("tmm_h_b_r_32x32k32", &xh, 1, &wb, 2, sg22(32, 32)),
        v("tmm_h_b_x_32x32k64", &xh, 1, &wb, 2, sg22(32, 32)),
        v("tmm_h_b_r_32x32k64", &xh, 1, &wb, 2, sg22(32, 32)),
        v("tmm_f_b_r_32x32k64", &xf, 0, &wb, 2, sg22(32, 32)),
        // the guide's tile: static extents, the Morton walk; and as one execution_simdgroups<4> op
        v("guide_b_b_x_k128_static", &xb, 2, &wb, 2, sg22(32, 32)),
        v("guide_b_b_x_k128_morton", &xb, 2, &wb, 2, Grid::Morton),
        v("guide_b_b_r_k128_morton", &xb, 2, &wb, 2, Grid::Morton),
        v("guide_b_b_x_k64_static", &xb, 2, &wb, 2, sg22(32, 32)),
        v("guide_b_b_x_k64_morton", &xb, 2, &wb, 2, Grid::Morton),
        v("guide_b_b_r_k64_morton", &xb, 2, &wb, 2, Grid::Morton),
        v("guide_b_b_x_k64_linear", &xb, 2, &wb, 2, Grid::Morton),
        v("guide_b_b_x_k32_morton", &xb, 2, &wb, 2, Grid::Morton),
        v("guide_f_b_r_k32_static", &xf, 0, &wb, 2, sg22(32, 32)),
        v("guide_f_b_r_k32_morton", &xf, 0, &wb, 2, Grid::Morton),
        v("guide_f_b_r_k32_linear", &xf, 0, &wb, 2, Grid::Morton),
        v("guide_f_b_r_k64_morton", &xf, 0, &wb, 2, Grid::Morton),
        v("guide_h_b_x_k64_linear", &xh, 1, &wb, 2, Grid::Morton),
        v("guide_h_h_x_k64_linear", &xh, 1, &wh, 1, Grid::Morton),
        v("guide_b_b_x_k32_linear", &xb, 2, &wb, 2, Grid::Morton),
        v("sg4_b_b_x_k32", &xb, 2, &wb, 2, Grid::Tile(64, 64)),
        v("sg4_b_b_x_k64", &xb, 2, &wb, 2, Grid::Tile(64, 64)),
        v("sg4_b_b_x_k128", &xb, 2, &wb, 2, Grid::Tile(64, 64)),
        v("sg4_b_b_r_k64", &xb, 2, &wb, 2, Grid::Tile(64, 64)),
        // the experts' tile shape, both operands staged in threadgroup memory (f32: mode 2's; BF16; half)
        v("etile_f_f_r_gk32", &xf, 0, &wfb, 0, Grid::Tile(32, 128)),
        v("etile_b_b_x_gk32", &xb, 2, &wb, 2, Grid::Tile(32, 128)),
        v("etile_b_b_r_gk32", &xb, 2, &wb, 2, Grid::Tile(32, 128)),
        v("etile_b_b_x_gk64", &xb, 2, &wb, 2, Grid::Tile(32, 128)),
        v("etile_b_b_r_gk64", &xb, 2, &wb, 2, Grid::Tile(32, 128)),
        v("etile_h_h_x_gk64", &xh, 1, &wh, 1, Grid::Tile(32, 128)),
        // MLX's sorted-MoE tile: W staged in threadgroup BF16, X from device
        v("moe_b_b_r_bm64", &xb, 2, &wb, 2, Grid::Tile(64, 64)),
        v("moe_b_b_r_bm32", &xb, 2, &wb, 2, Grid::Tile(32, 64)),
        // the experts' threadgroup shape from device memory, beside the FP8 probe
        v("tmm_b_b_r_32x32k64_14", &xb, 2, &wb, 2, Grid::Sg(32, 32, 1, 4)),
        v("tmm_h_h_r_32x32k64_14", &xh, 1, &wh, 1, Grid::Sg(32, 32, 1, 4)),
        v("tmm_h_h_x_32x32k64_14", &xh, 1, &wh, 1, Grid::Sg(32, 32, 1, 4)),
    ];
    if lib41.is_some() {
        for (name, scaled) in [("fp8_h_e4m3s_x_k64", true), ("fp8_h_e4m3s_r_k64", true), ("fp8_h_e4m3s_x_k32", true), ("fp8_h_e4m3_x_k64", false)] {
            vars.push(Var { lib: 1, bhost: Some(if scaled { &w8fb } else { &w8ub }), s: scaled.then_some(&s8b), ..v(name, &xh, 1, &w8b, 0, Grid::Tile(32, 128)) });
        }
    }
    let libs = [Some(&lib), lib41.as_ref()];
    let groups = |g: Grid, mm: usize| -> (usize, usize, usize) {
        match g {
            Grid::Sg(tsm, tsn, sm, sn) => (mm.div_ceil(sm * tsm), n / (sn * tsn), 32 * sm * sn),
            Grid::Morton => ((m / 64) * (n / 64), 1, 128),
            Grid::Tile(bm, bn) => (mm.div_ceil(bm), n / bn, 128),
        }
    };
    let mut pls = Vec::new();
    for x in &vars {
        let p = if matches!(x.grid, Grid::Morton) && m / 64 != 8 {
            Err("the Morton walk needs M = 512".to_string())
        } else {
            libs[x.lib].ok_or("no library".to_string()).and_then(|l| gpu.pipeline(l, x.name))
        };
        if let Err(e) = &p {
            println!("  tensor {}: {e}", x.label);
        }
        pls.push(p.ok());
    }
    let launch = |x: &Var, pl: &crate::metal::Pipeline, mm: usize, aoff: usize, cb_: &Buffer| -> Result<f64, String> {
        let p = TmmP { m: mm as u32, n: n as u32, k: x.kk as u32 };
        let (gx, gy, threads) = groups(x.grid, mm);
        let cb = gpu.queue.commandBuffer().ok_or("commandBuffer failed")?;
        let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;
        enc.setComputePipelineState(pl);
        metal::set_bytes(&enc, &p, 0);
        metal::set_buffer_at(&enc, x.a, aoff, 1);
        metal::set_buffer(&enc, x.b, 2);
        metal::set_buffer(&enc, cb_, 3);
        if let Some(s) = x.s {
            metal::set_buffer(&enc, s, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(metal::size2(gx, gy), metal::size1(threads));
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if cb.status() != objc2_metal::MTLCommandBufferStatus::Completed {
            return Err(format!("{}: command buffer {:?}", x.name, cb.status()));
        }
        Ok(cb.GPUEndTime() - cb.GPUStartTime())
    };
    // Timing: one warm-up each, then `reps` rounds, every variant once a round (interleaved).
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); vars.len()];
    for round in 0..reps + 1 {
        for (i, x) in vars.iter().enumerate() {
            if let Some(pl) = &pls[i] {
                let t = launch(x, pl, m, 0, &cbuf)?;
                if round > 0 {
                    times[i].push(t);
                }
            }
        }
    }
    for (i, x) in vars.iter().enumerate() {
        let Some(pl) = &pls[i] else {
            rows.push(json!({"kernel": x.label, "error": "did not compile or not run"}));
            continue;
        };
        let ts = &times[i];
        let mut sorted = ts.clone();
        sorted.sort_by(f64::total_cmp);
        let t = sorted[sorted.len() / 2];
        launch(x, pl, m, 0, &cbuf)?;
        let c = metal::buffer_slice::<f32>(&cbuf, m * n).to_vec();
        let kk = x.kk;
        let av = host(x.a, x.ak, m * kk);
        let bv = match x.bhost {
            Some(h) => host(h, 0, n * kk),
            None => host(x.b, x.bk, n * kk),
        };
        let (mut e_f32, mut e_op) = (0.0f64, 0.0f64);
        for (si, &(i, j)) in samples.iter().enumerate() {
            let got = c[i * n + j] as f64;
            let (r, mag) = truth[si];
            e_f32 = e_f32.max((got - r).abs() / mag);
            let (ro, mo) = (0..kk).fold((0.0, 0.0), |(s, q), cc| { let p = av[i * kk + cc] as f64 * bv[j * kk + cc] as f64; (s + p, q + p.abs()) });
            e_op = e_op.max((got - ro).abs() / mo);
        }
        // The same rows from 32 rows further down (A offset by 32 rows, M − 32 rows).
        let c2buf = gpu.buffer(m * n * 4)?;
        let elem = match x.ak { 0 => 4, _ => 2 };
        launch(x, pl, m - 32, 32 * kk * elem, &c2buf)?;
        let c2 = metal::buffer_slice::<f32>(&c2buf, (m - 32) * n);
        let same_rows = (0..(m - 32) * n).all(|q| c2[q].to_bits() == c[32 * n + q].to_bits());
        let tf = flop * kk as f64 / k as f64 / t / 1e12;
        let (lo, hi) = (sorted[0], sorted[sorted.len() - 1]);
        let fp8 = x.bhost.is_some();
        println!("  tensor {m}×{n}×{k} {:<24} {:.3} ms  {:.2} TFLOP/s ({:.2}-{:.2} over {} runs; {tf:.2} executed)  max rel err vs f64: of f32 X·W {}, of its operands {e_op:.2e}; rows independent of place: {same_rows}",
            x.label, t * 1e3, flop / t / 1e12, flop / hi / 1e12, flop / lo / 1e12, ts.len(), if fp8 { "n/a (W is FP8)".to_string() } else { format!("{e_f32:.2e}") });
        rows.push(json!({"kernel": x.label, "m": m, "n": n, "k": k, "k_executed": kk, "gpu_s_median": t, "gpu_s_runs": ts, "tflops": flop / t / 1e12,
            "tflops_min": flop / hi / 1e12, "tflops_max": flop / lo / 1e12, "tflops_executed": tf,
            "rel_err_vs_f32_truth": if fp8 { Value::Null } else { json!(e_f32) }, "rel_err_vs_operands": e_op, "rows_independent_of_place": same_rows}));
    }
    // The prefill's own f32 simdgroup GEMM (pf_gemm_bf16) on the same X and W, for the error scale.
    let elib = gpu.library_with(crate::gpu::engine::SOURCE, MTLMathMode::Safe)?;
    let pl = gpu.pipeline(&elib, "pf_gemm_bf16")?;
    let arena = gpu.buffer(4 * (m * k + m * n))?;
    metal::buffer_slice_mut::<f32>(&arena, m * k).copy_from_slice(&xs);
    let p = GemmP { m: m as u32, n: n as u32, k: k as u32, x: 0, ldx: k as u32, y: (m * k) as u32, ldy: n as u32, cap: 0.0 };
    let mut times = Vec::new();
    for rep in 0..reps + 1 {
        let cb = gpu.queue.commandBuffer().ok_or("commandBuffer failed")?;
        let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;
        enc.setComputePipelineState(&pl);
        metal::set_bytes(&enc, &p, 0);
        metal::set_buffer(&enc, &arena, 1);
        metal::set_buffer(&enc, &wb, 2);
        enc.dispatchThreadgroups_threadsPerThreadgroup(metal::size2(m.div_ceil(64), n.div_ceil(64)), metal::size1(128));
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();
        if rep > 0 {
            times.push(cb.GPUEndTime() - cb.GPUStartTime());
        }
    }
    times.sort_by(f64::total_cmp);
    let t = times[times.len() / 2];
    let y = &metal::buffer_slice::<f32>(&arena, m * k + m * n)[m * k..];
    let e = samples.iter().zip(&truth).map(|(&(i, j), &(r, mag))| (y[i * n + j] as f64 - r).abs() / mag).fold(0.0f64, f64::max);
    println!("  tensor {m}×{n}×{k} {:<20} {:.3} ms  {:.2} TFLOP/s  max rel err vs f64 of f32 X·W {e:.2e}", "pf_gemm_bf16 (simd)", t * 1e3, flop / t / 1e12);
    rows.push(json!({"kernel": "pf_gemm_bf16", "m": m, "n": n, "k": k, "gpu_s_median": t, "tflops": flop / t / 1e12, "rel_err_vs_f32_truth": e}));
    Ok(rows)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ProbeP {
    iters: u32,
    a: f32,
    b: f32,
}

/// The (row, column) of thread_elements()[0] for `lane` (element [1] is the next column), as the
/// prefill kernels assume.
pub fn mma_layout(lane: usize) -> (usize, usize) {
    let q = lane >> 2;
    ((q & 4) + ((lane >> 1) & 3), ((q & 2) << 1) + ((lane & 1) << 1))
}

pub fn run(a: &Args) -> Result<bool, String> {
    let gpu = Gpu::new()?;
    let lib = gpu.library_with(SOURCE, MTLMathMode::Safe)?;
    let info = gpu.info();
    println!("flops: {} ({} threads per threadgroup at most)", info.name, info.max_threads_per_threadgroup);

    // The layout check.
    let pl = gpu.pipeline(&lib, "mma_layout")?;
    let out = gpu.buffer(64 * 4)?;
    gpu.run(|enc| {
        metal::set_buffer(enc, &out, 1);
        metal::dispatch(enc, &pl, 1, 32);
    })?;
    let got = metal::buffer_slice::<f32>(&out, 64).to_vec();
    let layout_ok = (0..32).all(|l| {
        let (r, c) = mma_layout(l);
        got[2 * l] == (8 * r + c) as f32 && got[2 * l + 1] == (8 * r + c + 1) as f32
    });
    println!("  simdgroup 8x8 lane layout as assumed: {layout_ok}");

    let groups = 512usize;
    let threads = 256usize;
    let n = groups * threads;
    let out = gpu.buffer(n * 4)?;
    let mut rows = Vec::new();
    for (name, iters, flop_per_thread_iter) in [("fma_f32", 16384u32, 64.0), ("mma_f32", 4096, 8.0 * 1024.0 / 32.0), ("mma_f16", 4096, 8.0 * 1024.0 / 32.0), ("mma_bf16", 4096, 8.0 * 1024.0 / 32.0),
        ("mma_tg_16", 256, 4.0 * 16.0 * 1024.0 / 32.0), ("mma_tg_16a", 256, 4.0 * 16.0 * 1024.0 / 32.0), ("mma_tg_16n", 256, 4.0 * 16.0 * 1024.0 / 32.0), ("mma_tg_4", 256, 4.0 * 4.0 * 1024.0 / 32.0),
        ("mma_tg2_16", 256, 4.0 * 16.0 * 1024.0 / 32.0), ("mma_tg_8", 256, 4.0 * 8.0 * 1024.0 / 32.0), ("mma_tg_9", 256, 4.0 * 9.0 * 1024.0 / 32.0)] {
        let pl = match gpu.pipeline(&lib, name) {
            Ok(p) => p,
            Err(e) => {
                println!("  {name}: {e}");
                rows.push(json!({"kernel": name, "error": e}));
                continue;
            }
        };
        let p = ProbeP { iters, a: 0.999, b: 1e-4 };
        let mut times = Vec::new();
        for rep in 0..a.reps + 1 {
            let cb = gpu.queue.commandBuffer().ok_or("commandBuffer failed")?;
            let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;
            enc.setComputePipelineState(&pl);
            metal::set_bytes(&enc, &p, 0);
            metal::set_buffer(&enc, &out, 1);
            enc.dispatchThreadgroups_threadsPerThreadgroup(metal::size1(groups), metal::size1(threads));
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            if rep > 0 {
                times.push(cb.GPUEndTime() - cb.GPUStartTime());
            }
        }
        times.sort_by(f64::total_cmp);
        let t = times[times.len() / 2];
        let flops = n as f64 * iters as f64 * flop_per_thread_iter;
        println!("  {name:<9} {:.3} ms  {:.2} TFLOP/s", t * 1e3, flops / t / 1e12);
        rows.push(json!({"kernel": name, "gpu_s_median": t, "flop": flops, "tflops": flops / t / 1e12, "times": times}));
    }
    let gemm = match a.gemm {
        Some(shape) => gemm_bench(&gpu, a.reps, shape)?,
        None => vec![],
    };
    let experts = match a.experts {
        Some(shape) => experts_bench(&gpu, a.reps, shape)?,
        None => vec![],
    };
    let tensor = match a.tensor {
        Some(shape) => tensor_bench(&gpu, a.reps, shape)?,
        None => vec![],
    };
    let v: Value = json!({"device": info.name, "mma_layout_as_assumed": layout_ok, "layout_got": got, "probes": rows, "gemm": gemm, "experts": experts, "tensor": tensor,
        "method": "one dispatch of 512 × 256 threads per command buffer; GPU time; median of reps after one warm-up"});
    if let Some(p) = &a.json {
        std::fs::write(p, serde_json::to_string_pretty(&v).unwrap()).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(layout_ok)
}
