//! L1-measure: `ops::attention` against `ops::attention_tiled` on random inputs at the model's shape
//! (24 query heads, 8 KV heads, d 128, bias extent 1,024), one call each, 8 threads.
//!   cargo run --release --example l1_attn_bench -- <n,t[,window]>…
use std::time::Instant;

use inkpot::reference::ops::{KvCache, attention, attention_tiled, l2_clip};

fn main() {
    let threads = std::env::var("L1_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let (heads, kvh, d, r) = (24, 8, 128, 1024);
    let mut s = 1u64;
    let mut f = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 33) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
    };
    for arg in std::env::args().skip(1) {
        let v: Vec<usize> = arg.split(',').map(|x| x.parse().unwrap()).collect();
        let (n, t, window) = (v[0], v[1], v.get(2).copied());
        let mut kv = KvCache::new(kvh * d, window);
        let mut k: Vec<f32> = (0..n * kvh * d).map(|_| f()).collect();
        l2_clip(&mut k, d, None, 22.6, false);
        let vv: Vec<f32> = (0..n * kvh * d).map(|_| f()).collect();
        kv.append(&k, &vv);
        let q: Vec<f32> = (0..t * heads * d).map(|_| f() * 3.0).collect();
        let bias: Vec<f32> = (0..t * heads * r).map(|_| f()).collect();
        let sinks: Vec<f32> = (0..t * heads).map(|_| f()).collect();
        let pos0 = n - t;
        let t0 = Instant::now();
        let a = attention(&q, &kv, &bias, &sinks, pos0, heads, kvh, d, r, window, false, None);
        let ta = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let b = attention_tiled(&q, &kv, &bias, &sinks, pos0, heads, kvh, d, r, window, None);
        let tb = t0.elapsed().as_secs_f64();
        let same = a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits());
        println!("n {n} t {t} window {window:?}: default {ta:.3} s, tiled {tb:.3} s, x{:.2}, bit-identical {same}", ta / tb);
    }
}
