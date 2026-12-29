//! `inkpot bandwidth`: Apple Silicon Metal memory bandwidth, measured with kernels shaped like decode.
//!
//! The number: bytes of matrix read per second while computing y = A·x, A = N × 2304 BF16,
//! from one GPU dispatch per command buffer timed by GPUStartTime/GPUEndTime, median of `reps`
//! after `warmup`. A lives in pages we mmap ourselves (anonymous, or a file), wrapped as a Metal
//! buffer with no copy. Same buffer, read as u8 with a per-byte decode; and a plain streaming read.
//! CPU reference: the same buffer summed by 1..n threads.

use std::fs::File;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::time::Instant;

use memmap2::{Mmap, MmapMut, MmapOptions};
use serde_json::{Value, json};

use crate::metal::{self, Buffer, Gpu};
use crate::sys;

const K: usize = 2304;
const BF16_ROW_BYTES: usize = K * 2;
/// Rows are a multiple of this: 8 rows per simdgroup × 32 simdgroups per 1,024-thread group.
const ROW_QUANTUM: usize = 256;
const PAGE: usize = 16384;
const SOURCE: &str = include_str!("shaders/bandwidth.metal");

/// The memory rule (DESIGN.md "The machine is shared"): start at ≥ 50 % free, abort under 15 %.
const START_FREE_PCT: i32 = 50;
const ABORT_FREE_PCT: i32 = 15;

pub struct Args {
    pub gib: f64,
    pub reps: usize,
    pub warmup: usize,
    pub file: Option<PathBuf>,
    pub json: Option<PathBuf>,
    pub skip_cpu: bool,
    pub quick: bool,
    /// Only wrap the pages as a no-copy buffer and stop: does Metal accept a mapping this size?
    pub wrap_only: bool,
}

enum Pages {
    Anon(MmapMut),
    File(Mmap),
}

impl Pages {
    fn ptr(&self) -> *const u8 {
        match self {
            Pages::Anon(m) => m.as_ptr(),
            Pages::File(m) => m.as_ptr(),
        }
    }
    fn bytes(&self, len: usize) -> &[u8] {
        // SAFETY: callers ask for at most the mapped length (checked at construction).
        unsafe { std::slice::from_raw_parts(self.ptr(), len) }
    }
}

#[derive(Default)]
struct Guard {
    min_free: i32,
    log: Vec<(String, i32)>,
}

impl Guard {
    fn check(&mut self, at: &str) -> Result<(), String> {
        let free = sys::memory_free_percent().ok_or("cannot read kern.memorystatus_level")?;
        self.min_free = self.min_free.min(free);
        self.log.push((at.to_string(), free));
        if free < ABORT_FREE_PCT {
            return Err(format!("ABORT: memory free {free} % < {ABORT_FREE_PCT} % at {at}"));
        }
        Ok(())
    }
}

struct Stats {
    median: f64,
    min: f64,
    max: f64,
}

fn stats(xs: &[f64]) -> Stats {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let median = if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) };
    Stats { median, min: v[0], max: v[n - 1] }
}

/// SplitMix64: a fast deterministic fill that the compiler cannot see through.
fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fill with BF16 values in ±[0.5, 1): sign and 7 mantissa bits random, exponent fixed.
fn fill(buf: &mut [u8], threads: usize) {
    let words: &mut [u64] = bytemuck_u64(buf);
    let chunk = words.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, part) in words.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                let base = (ci * chunk) as u64;
                for (i, w) in part.iter_mut().enumerate() {
                    *w = (splitmix(base + i as u64) & 0x807F_807F_807F_807F) | 0x3F00_3F00_3F00_3F00;
                }
            });
        }
    });
}

fn bytemuck_u64(buf: &mut [u8]) -> &mut [u64] {
    assert!(buf.as_ptr() as usize % 8 == 0 && buf.len() % 8 == 0);
    // SAFETY: alignment and length checked; u64 has no invalid bit patterns.
    unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u64>(), buf.len() / 8) }
}

fn as_u64s(buf: &[u8]) -> &[u64] {
    assert!(buf.as_ptr() as usize % 8 == 0 && buf.len() % 8 == 0);
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u64>(), buf.len() / 8) }
}

/// The CPU read: 16 independent accumulators, so the loop vectorises to wide loads and adds.
fn cpu_sum(words: &[u64]) -> u64 {
    let mut acc = [0u64; 16];
    let mut chunks = words.chunks_exact(16);
    for c in &mut chunks {
        for i in 0..16 {
            acc[i] = acc[i].wrapping_add(c[i]);
        }
    }
    let mut s = chunks.remainder().iter().fold(0u64, |a, &w| a.wrapping_add(w));
    for a in acc {
        s = s.wrapping_add(a);
    }
    s
}

fn cpu_read(words: &[u64], threads: usize) -> (f64, u64) {
    let chunk = words.len().div_ceil(threads);
    let t0 = Instant::now();
    let total = std::thread::scope(|s| {
        let hs: Vec<_> = words.chunks(chunk).map(|part| s.spawn(move || cpu_sum(part))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).fold(0u64, u64::wrapping_add)
    });
    (t0.elapsed().as_secs_f64(), total)
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Check sampled rows of y against a float64 reference. Returns the worst error relative to Σ|a·x|
/// and how many rows could be compared: a file's arbitrary bytes read as BF16 can decode to Inf, NaN
/// or values whose f32 sum overflows, and those rows are skipped, not passed.
fn verify(a: &[u8], x: &[f32], y: &[f32], rows: usize, u8_rows: bool) -> (f64, usize) {
    let samples = 512.min(rows);
    let mut worst = 0f64;
    let mut compared = 0;
    for i in 0..samples {
        let r = (splitmix(i as u64 ^ 0xABCD) as usize) % rows;
        let (mut s, mut mag) = (0f64, 0f64);
        for j in 0..K {
            let w = if u8_rows {
                a[r * K + j] as f64 - 128.0
            } else {
                let o = r * BF16_ROW_BYTES + 2 * j;
                bf16_to_f32(u16::from_le_bytes([a[o], a[o + 1]])) as f64
            };
            s += w * x[j] as f64;
            mag += (w * x[j] as f64).abs();
        }
        if !(mag < 1e30) {
            continue;
        }
        compared += 1;
        let err = (y[r] as f64 - s).abs() / mag.max(1e-30);
        worst = worst.max(if err.is_nan() { f64::INFINITY } else { err });
    }
    (worst, compared)
}

fn b_len(b: &Buffer) -> usize {
    use objc2_metal::MTLBuffer;
    b.length()
}

fn gbps(bytes: usize, s: f64) -> f64 {
    bytes as f64 / s / 1e9
}

pub fn run(a: &Args) -> Result<bool, String> {
    let mut guard = Guard { min_free: 100, ..Default::default() };
    let free0 = sys::memory_free_percent().ok_or("cannot read kern.memorystatus_level")?;
    let gpu = Gpu::new()?;
    let info = gpu.info();
    let levels = sys::perf_levels();
    let ncpu = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!(
        "device  {}: unified memory {}, maxBufferLength {:.2} GiB, recommendedMaxWorkingSetSize {:.2} GiB, max threads/group {}",
        info.name,
        info.unified_memory,
        info.max_buffer_length as f64 / (1u64 << 30) as f64,
        info.recommended_max_working_set as f64 / (1u64 << 30) as f64,
        info.max_threads_per_threadgroup
    );
    let lv: Vec<String> = levels.iter().map(|(n, c)| format!("{c} {n}")).collect();
    println!(
        "cpu     {} ({} logical); memory {:.0} GiB; free {free0} % (kern.memorystatus_level)",
        lv.join(" + "),
        ncpu,
        sys::sysctl_u64("hw.memsize").unwrap_or(0) as f64 / (1u64 << 30) as f64
    );
    if free0 < START_FREE_PCT {
        return Err(format!("memory free {free0} % < {START_FREE_PCT} %: not starting (DESIGN.md memory rule)"));
    }

    // The matrix: rows × 2,304 BF16, rows a multiple of ROW_QUANTUM, inside the requested size.
    let want = (a.gib * (1u64 << 30) as f64) as usize;
    let (mut pages, avail, kind) = match &a.file {
        None => {
            let len = want.div_ceil(PAGE) * PAGE;
            let m = MmapOptions::new().len(len).map_anon().map_err(|e| format!("mmap anon {len}: {e}"))?;
            (Pages::Anon(m), len, "anonymous mmap".to_string())
        }
        Some(p) => {
            let f = File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            // SAFETY: read-only view of a file nobody writes while we run.
            let m = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", p.display()))?;
            let len = (m.len().min(want) / PAGE) * PAGE;
            (Pages::File(m), len, format!("file mmap of {}", p.display()))
        }
    };
    if a.wrap_only {
        // Wrap the whole mapping (a file's last partial page included: the kernel maps whole pages)
        // and stop. Nothing is read through the buffer, so no page is faulted in.
        let len = match &pages {
            Pages::Anon(m) => m.len(),
            Pages::File(m) => m.len().min(want).div_ceil(PAGE) * PAGE,
        };
        let t = Instant::now();
        // SAFETY: page-aligned mapping of at least `len` bytes (whole pages), alive past `b`.
        let b = unsafe { gpu.buffer_no_copy(NonNull::new(pages.ptr() as *mut _).unwrap(), len) };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let gib = len as f64 / (1u64 << 30) as f64;
        return match b {
            Ok(b) => {
                println!("wrap    newBufferWithBytesNoCopy accepted {len} B ({gib:.3} GiB) of {kind} in {ms:.2} ms; buffer length {}", b_len(&b));
                Ok(true)
            }
            Err(e) => {
                println!("wrap    REFUSED {len} B ({gib:.3} GiB) of {kind}: {e}");
                Ok(false)
            }
        };
    }

    let rows = (avail / BF16_ROW_BYTES / ROW_QUANTUM) * ROW_QUANTUM;
    let bytes = rows * BF16_ROW_BYTES;
    let buf_len = bytes.div_ceil(PAGE) * PAGE;
    println!(
        "matrix  A = {rows} × {K} BF16 = {bytes} B ({:.3} GiB), {kind}; as u8: {} × {K}",
        bytes as f64 / (1u64 << 30) as f64,
        2 * rows
    );
    if bytes as u64 > info.max_buffer_length {
        return Err(format!("{bytes} B exceeds maxBufferLength {}: one no-copy buffer cannot hold it", info.max_buffer_length));
    }

    let t_fill = Instant::now();
    if let Pages::Anon(m) = &mut pages {
        fill(&mut m[..], ncpu);
    } else {
        // Fault the file pages in once so the first timed pass is not the SSD.
        let _ = cpu_read(as_u64s(pages.bytes(bytes)), ncpu);
    }
    let fill_s = t_fill.elapsed().as_secs_f64();
    guard.check("after fill")?;

    let t_wrap = Instant::now();
    // SAFETY: the mapping is page-aligned, `buf_len` ≤ the mapped length, and `pages` outlives `abuf`
    // (both live to the end of this function; `abuf` is declared later, so it drops first).
    let abuf: Buffer = unsafe { gpu.buffer_no_copy(NonNull::new(pages.ptr() as *mut _).unwrap(), buf_len)? };
    let wrap_s = t_wrap.elapsed().as_secs_f64();
    assert_eq!(metal::buffer_slice::<u8>(&abuf, 1).as_ptr(), pages.ptr(), "the buffer must alias our pages");

    let xbuf = gpu.buffer(K * 4)?;
    for (j, v) in metal::buffer_slice_mut::<f32>(&xbuf, K).iter_mut().enumerate() {
        *v = (splitmix(j as u64 + 7) >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
    }
    let x: Vec<f32> = metal::buffer_slice::<f32>(&xbuf, K).to_vec();
    let ybuf = gpu.buffer(2 * rows * 4)?;

    let t_compile = Instant::now();
    let rs: &[usize] = if a.quick { &[4] } else { &[1, 2, 4, 8] };
    let tgs: &[usize] = if a.quick { &[256] } else { &[64, 128, 256, 512, 1024] };
    let mut libs = Vec::new();
    for &r in rs {
        libs.push((r, gpu.library(&format!("#define ROWS_PER_SG {r}\n{SOURCE}"))?));
    }
    let compile_s = t_compile.elapsed().as_secs_f64();
    let fill_what = if a.file.is_some() { "fault-in (one CPU read of the file pages)" } else { "fill" };
    println!("setup   {fill_what} {fill_s:.2} s; no-copy wrap {:.1} ms; MSL compile at load {compile_s:.2} s ({} libraries)", wrap_s * 1e3, libs.len());

    let mut results: Vec<Value> = Vec::new();
    let mut first_dispatch = None;
    println!("\n| kernel | rows/simdgroup | threads/group | GB/s median | min | max | spread | check |");
    println!("|---|---:|---:|---:|---:|---:|---:|---|");
    for kernel in ["gemv_bf16", "gemv_u8"] {
        for (r, lib) in &libs {
            let p = gpu.pipeline(lib, kernel)?;
            let (max_tg, width) = metal::pipeline_limits(&p);
            assert_eq!(width, 32, "this kernel assumes 32-lane simdgroups");
            for &tg in tgs.iter().filter(|&&t| t <= max_tg) {
                let groups = rows / (r * tg / 32);
                assert_eq!(groups * r * tg / 32, rows);
                let mut times = Vec::new();
                for i in 0..a.warmup + a.reps {
                    let t = gpu.run(|enc| {
                        metal::set_buffer(enc, &abuf, 0);
                        metal::set_buffer(enc, &xbuf, 1);
                        metal::set_buffer(enc, &ybuf, 2);
                        metal::dispatch(enc, &p, groups, tg);
                    })?;
                    first_dispatch.get_or_insert(t);
                    if i >= a.warmup {
                        times.push(t.gpu_s);
                    }
                }
                let ny = if kernel == "gemv_u8" { 2 * rows } else { rows };
                let (err, compared) =
                    verify(pages.bytes(bytes), &x, metal::buffer_slice::<f32>(&ybuf, ny), ny, kernel == "gemv_u8");
                let ok = err < 1e-4 && compared > 0;
                let g: Vec<f64> = times.iter().map(|&t| gbps(bytes, t)).collect();
                let s = stats(&g);
                let spread = (s.max - s.min) / s.median;
                println!(
                    "| {kernel} | {r} | {tg} | {:.1} | {:.1} | {:.1} | {:.1} % | {} (rel err {err:.1e}, {compared} rows) |",
                    s.median,
                    s.min,
                    s.max,
                    100.0 * spread,
                    if ok { "OK" } else { "FAIL" }
                );
                results.push(json!({"kernel": kernel, "rows_per_simdgroup": r, "threads_per_group": tg,
                    "gpu_s": times, "gbps": g, "gbps_median": s.median, "gbps_min": s.min, "gbps_max": s.max,
                    "spread": spread, "verify_rel_err": err, "verify_rows": compared, "verified": ok}));
                guard.check(&format!("{kernel} r{r} tg{tg}"))?;
            }
        }
    }

    // The plain wall: XOR every uint4 once.
    let n_u4 = (bytes / 16) as u32;
    let lib = &libs[0].1;
    let p = gpu.pipeline(lib, "stream_read")?;
    let grids: &[usize] = if a.quick { &[1 << 18] } else { &[1 << 16, 1 << 18, 1 << 20] };
    let obuf = gpu.buffer(16 << 20)?;
    // The XOR of every per-thread uint4, folded to 64 bits, must equal the XOR of the whole buffer.
    let want_xor = as_u64s(pages.bytes(bytes)).iter().fold(0u64, |x, &w| x ^ w);
    for &grid in grids {
        let tg = 1024.min(metal::pipeline_limits(&p).0);
        let mut times = Vec::new();
        for i in 0..a.warmup + a.reps {
            let t = gpu.run(|enc| {
                metal::set_buffer(enc, &abuf, 0);
                metal::set_buffer(enc, &obuf, 1);
                metal::set_bytes(enc, &n_u4, 2);
                metal::dispatch(enc, &p, grid / tg, tg);
            })?;
            if i >= a.warmup {
                times.push(t.gpu_s);
            }
        }
        let got = metal::buffer_slice::<u64>(&obuf, 2 * grid).iter().fold(0u64, |x, &w| x ^ w);
        let ok = got == want_xor;
        let g: Vec<f64> = times.iter().map(|&t| gbps(bytes, t)).collect();
        let s = stats(&g);
        let spread = (s.max - s.min) / s.median;
        println!(
            "| stream_read (xor) | – | {tg} × {} groups | {:.1} | {:.1} | {:.1} | {:.1} % | {} |",
            grid / tg,
            s.median,
            s.min,
            s.max,
            100.0 * spread,
            if ok { "OK" } else { "FAIL" }
        );
        results.push(json!({"kernel": "stream_read", "threads": grid, "threads_per_group": tg, "gpu_s": times,
            "gbps": g, "gbps_median": s.median, "gbps_min": s.min, "gbps_max": s.max, "spread": spread, "verified": ok}));
        guard.check(&format!("stream_read grid{grid}"))?;
    }

    let mut cpu = Vec::new();
    if !a.skip_cpu {
        println!("\n| CPU threads | GB/s median | min | max | spread |");
        println!("|---:|---:|---:|---:|---:|");
        let words = as_u64s(pages.bytes(bytes));
        let want = cpu_sum(words);
        let mut counts: Vec<usize> = vec![1, 2, 4, 6, 8, ncpu];
        counts.retain(|&c| c <= ncpu);
        counts.dedup();
        for &n in &counts {
            let mut g = Vec::new();
            for i in 0..a.warmup.max(1) + a.reps {
                let (s, sum) = cpu_read(words, n);
                if sum != want {
                    return Err(format!("CPU read with {n} threads summed wrong"));
                }
                if i >= a.warmup.max(1) {
                    g.push(gbps(bytes, s));
                }
            }
            let s = stats(&g);
            let spread = (s.max - s.min) / s.median;
            println!("| {n} | {:.1} | {:.1} | {:.1} | {:.1} % |", s.median, s.min, s.max, 100.0 * spread);
            cpu.push(json!({"threads": n, "gbps": g, "gbps_median": s.median, "gbps_min": s.min, "gbps_max": s.max, "spread": spread}));
            guard.check(&format!("cpu {n}"))?;
        }
    }

    let best = |k: &str| {
        results
            .iter()
            .filter(|r| r["kernel"] == k && r["verified"] == true)
            .max_by(|x, y| x["gbps_median"].as_f64().unwrap().total_cmp(&y["gbps_median"].as_f64().unwrap()))
            .cloned()
    };
    let (bb, bu, bs) = (best("gemv_bf16"), best("gemv_u8"), best("stream_read"));
    println!();
    if let Some(b) = &bb {
        println!(
            "BEST gemv_bf16: {:.1} GB/s (median of {}; min {:.1}, max {:.1}) at {} rows/simdgroup, {} threads/group",
            b["gbps_median"].as_f64().unwrap(),
            a.reps,
            b["gbps_min"].as_f64().unwrap(),
            b["gbps_max"].as_f64().unwrap(),
            b["rows_per_simdgroup"],
            b["threads_per_group"]
        );
        println!(
            "        = bytes of matrix read per second while computing y = A·x, A = {rows} × {K} BF16, buffer {:.2} GiB",
            bytes as f64 / (1u64 << 30) as f64
        );
    }
    if let Some(b) = &bu {
        println!("BEST gemv_u8:   {:.1} GB/s", b["gbps_median"].as_f64().unwrap());
    }
    if let Some(b) = &bs {
        println!("BEST stream:    {:.1} GB/s", b["gbps_median"].as_f64().unwrap());
    }
    let fd = first_dispatch.unwrap();
    println!("first dispatch on the fresh no-copy buffer: GPU {:.1} ms, wall {:.1} ms", fd.gpu_s * 1e3, fd.wall_s * 1e3);
    let free1 = sys::memory_free_percent().unwrap_or(-1);
    let fp = sys::footprint_self();
    match fp {
        Some((now, peak)) => println!(
            "memory  free {free0} % before, {} % lowest, {free1} % after; footprint now {:.2} GiB, peak {:.2} GiB",
            guard.min_free,
            now as f64 / (1u64 << 30) as f64,
            peak as f64 / (1u64 << 30) as f64
        ),
        None => println!("memory  free {free0} % before, {} % lowest, {free1} % after; footprint unavailable", guard.min_free),
    }

    if let Some(path) = &a.json {
        let doc = json!({
            "definition": format!("bytes of matrix read per second while computing y = A·x, A = {rows} × {K} BF16, buffer {bytes} B; GPU time from GPUStartTime/GPUEndTime of one dispatch per command buffer; median of {} after {} warm-up", a.reps, a.warmup),
            "device": {"name": info.name, "max_buffer_length": info.max_buffer_length,
                       "recommended_max_working_set": info.recommended_max_working_set, "unified_memory": info.unified_memory},
            "cpu_levels": levels.iter().map(|(n, c)| json!({"name": n, "cores": c})).collect::<Vec<_>>(),
            "buffer": {"kind": kind, "rows": rows, "cols": K, "bytes": bytes, "no_copy_len": buf_len},
            "setup_s": {"fill": fill_s, "no_copy_wrap": wrap_s, "msl_compile": compile_s,
                        "first_dispatch_gpu": fd.gpu_s, "first_dispatch_wall": fd.wall_s},
            "reps": a.reps, "warmup": a.warmup,
            "gpu": results, "cpu": cpu,
            "best": {"gemv_bf16": bb, "gemv_u8": bu, "stream_read": bs},
            "memory_free_pct": {"before": free0, "lowest": guard.min_free, "after": free1, "log": guard.log},
            "footprint": fp.map(|(n, p)| json!({"now": n, "peak": p})),
        });
        std::fs::write(path, serde_json::to_string_pretty(&doc).unwrap() + "\n")
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    drop(abuf);
    drop(pages);
    Ok(bb.is_some() && results.iter().all(|r| r["verified"] == true))
}
