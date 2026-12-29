//! G3 (F10): what the worker does on the CPU for the checkpoint's saved ring rows, with the real session layout
//! (48 visits, the 40 sliding ones a ring of 1,024 slots of K and V, kvd 1,024; the 8 full ones max_ctx positions) on
//! an ordinary buffer the size of the session at --max-ctx 8192. Three checkpoint cycles in a row (a second
//! request's checkpoint follows the first's): the cycles after the first are what a server in use sees.
//! The layout and the shape of the bench are the host audit's (bench/src/bin/ckpt.rs). One JSON on stdout.
use std::time::Instant;

use inkpot::serve::state::{Checkpoint, Layout, VisitLayout};
use serde_json::json;

fn layout(max_ctx: usize, elem: usize) -> (Layout, usize, usize) {
    // inkpot's schedule: layers 5, 11, 17, 23 are full attention; the core 6..17 runs three times.
    let mut layers: Vec<usize> = (0..6).collect();
    for _ in 0..3 {
        layers.extend(6..18);
    }
    layers.extend(18..24);
    let (mut kvn, mut cn) = (0, 0);
    let mut visits = vec![];
    for &l in &layers {
        let sliding = ![5, 11, 17, 23].contains(&l);
        let kvd = 1024;
        let cap = if sliding { 1024 } else { max_ctx };
        let k = kvn;
        kvn += cap * kvd;
        let v = kvn;
        kvn += cap * kvd;
        let cs = [kvd, kvd, 2304, 2304];
        let mut at = [0; 4];
        for j in 0..4 {
            at[j] = cn;
            cn += 2 * 3 * cs[j];
        }
        visits.push(VisitLayout { k, v, cap, sliding, kvd, conv_at: at, conv_c: cs });
    }
    (Layout { visits, kv_elem: elem }, kvn * elem, cn)
}

fn ms(t: Instant) -> f64 {
    (t.elapsed().as_secs_f64() * 1e5).round() / 100.0
}

fn main() {
    let mut out = serde_json::Map::new();
    for (name, elem) in [("f32", 4usize), ("half", 2)] {
        let (l, kv_bytes, conv_n) = layout(8192, elem);
        let mut kv = vec![0u8; kv_bytes];
        for (i, b) in kv.iter_mut().enumerate().step_by(4096) {
            *b = i as u8;
        }
        let mut conv = vec![1.0f32; conv_n];
        let x = 2000;
        let mut cycles = vec![];
        for _ in 0..3 {
            let mut c = Checkpoint::take(&l, &conv, x);
            // Decode steps right after the checkpoint, one row saved before each.
            let mut per = vec![];
            for p in x..x + 300 {
                let t = Instant::now();
                c.before_step(&l, &kv, p);
                per.push(t.elapsed().as_secs_f64() * 1e6);
            }
            per.sort_by(|a, b| a.partial_cmp(b).unwrap());
            drop(c);
            // A batched chunk of 512 positions right after X, then the rest of the window.
            let mut c2 = Checkpoint::take(&l, &conv, x);
            let t = Instant::now();
            for p in x..x + 512 {
                c2.before_step(&l, &kv, p);
            }
            let chunk = ms(t);
            for p in x + 512..x + 1024 {
                c2.before_step(&l, &kv, p);
            }
            let (rows, bytes) = (c2.saved_rows(), c2.bytes());
            let t = Instant::now();
            c2.restore(&l, &mut kv, &mut conv);
            let restore = ms(t);
            let t = Instant::now();
            drop(c2);
            cycles.push(json!({"before_decode_step_us_median": (per[per.len() / 2] * 10.0).round() / 10.0, "before_512_chunk_ms": chunk, "restore_1024_rows_ms": restore, "drop_ms": ms(t), "rows": rows, "bytes": bytes}));
        }
        out.insert(name.into(), json!({"session_mb": kv_bytes / 1_000_000, "cycles": cycles}));
    }
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}
