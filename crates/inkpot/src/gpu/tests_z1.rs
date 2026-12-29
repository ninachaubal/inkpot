//! Z1's decode attention core against the kernel it replaces, bit for bit, at the model's shapes (24 query heads,
//! 8 KV heads, head size 128) on random inputs, without the model: the engine's library (both KV formats), one
//! visit's AttnDP as engine.rs builds it, today's `attention_gqa` (and `attention_split`), each followed by today's
//! attention_merge when split, against `attention_gqa0` followed by `attention_merge0` (G2's core before Z1's E1
//! and E5), out and gated compared as bits. The cases: a full visit at 40k (nsplit 64, keys_per 625), a sliding one past its ring (pos > cap, the
//! ring wrapped), one before (pos < cap), one unsplit, a ring smaller than a step (cap 6, wrapping inside a lane
//! group's step), and keys_per not a multiple of anything.

use super::engine::{Group, Rec, SOURCE};
use super::z1::Dp;
use crate::metal::{self, Buffer, Gpu};

const HQ: usize = 24;
const HKV: usize = 8;
const D: usize = 128;
const R: usize = 1024;

struct Case {
    name: &'static str,
    pos: usize,
    window: Option<usize>,
    cap: usize,
    keys: usize,
}

const CASES: [Case; 7] = [
    Case { name: "full at 40k, nsplit 64 keys_per 625", pos: 39_944, window: None, cap: 39_951, keys: 256 },
    Case { name: "sliding past its ring (pos > cap)", pos: 39_944, window: Some(1024), cap: 1024, keys: 256 },
    Case { name: "sliding before its ring fills (pos < cap)", pos: 700, window: Some(1024), cap: 1024, keys: 256 },
    Case { name: "unsplit", pos: 200, window: None, cap: 4096, keys: 256 },
    Case { name: "full, 12 splits of 251", pos: 3000, window: None, cap: 3001, keys: 256 },
    Case { name: "a ring of 6, unsplit", pos: 19, window: Some(6), cap: 6, keys: 256 },
    Case { name: "a ring of 6, split every 4", pos: 19, window: Some(6), cap: 6, keys: 4 },
];

struct Rng(u64);

impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
    }
    /// A finite half's bits, |x| in about [2^-6, 2).
    fn h(&mut self) -> u16 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let x = (self.0 >> 20) as u16;
        let e = 9 + ((self.0 >> 40) % 7) as u16;
        (x & 0x8000) | (e << 10) | (x & 0x3ff)
    }
}

/// The arena's layout for one visit: q, bias, sinks, gate, out, gated, part.
fn dp_of(c: &Case) -> (Dp, usize) {
    let (q, bias) = (0, HQ * D);
    let sinks = bias + HQ * R;
    let gate = sinks + HQ;
    let out = gate + HQ * D;
    let gated = out + HQ * D;
    let part = gated + HQ * D;
    let floats = part + 64 * HQ * (D + 2);
    let lo = c.window.map_or(0, |w| (c.pos + 1).saturating_sub(w));
    let nkeys = c.pos + 1 - lo;
    let nsplit = nkeys.div_ceil(c.keys).min(64);
    let dp = Dp {
        heads: HQ as u32,
        group: (HQ / HKV) as u32,
        d: D as u32,
        kvd: (HKV * D) as u32,
        r_len: R as u32,
        pos: c.pos as u32,
        lo: lo as u32,
        cap: c.cap as u32,
        q: q as u32,
        bias: bias as u32,
        sinks: sinks as u32,
        gate: gate as u32,
        out: out as u32,
        gated: gated as u32,
        kbase: 0,
        vbase: (c.cap * HKV * D) as u32,
        nsplit: nsplit as u32,
        keys_per: nkeys.div_ceil(nsplit) as u32,
        part: part as u32,
        scale: (D as f32).powf(-0.5),
    };
    (dp, floats)
}

/// One kernel (and the merge when split: attention_merge0 after attention_gqa0, else today's attention_merge) on the
/// case's inputs: out and gated as bits.
fn run(gpu: &Gpu, lib: &metal::Library, kernel: &str, dp: &Dp, arena: &Buffer, kv: &Buffer) -> Vec<u32> {
    let pl = gpu.pipeline(lib, kernel).unwrap();
    let merge = gpu.pipeline(lib, if kernel == "attention_gqa0" { "attention_merge0" } else { "attention_merge" }).unwrap();
    let b = super::z1::dp_bytes(dp);
    let (hq, hkv, nsplit) = (dp.heads as usize, HKV, dp.nsplit as usize);
    let n = hq * D;
    for off in [dp.out, dp.gated] {
        let o = off as usize;
        metal::buffer_slice_mut::<f32>(arena, o + n)[o..].fill(f32::from_bits(0x7fc0_dead));
    }
    let mut rec = Rec::new(&gpu.queue, false);
    if kernel == "attention_split" {
        rec.go_raw(Group::AttnCore, &pl, &b, &[(1, arena, 0), (10, kv, 0)], (hq, nsplit), 256, 0).unwrap();
    } else {
        rec.go_raw(Group::AttnCore, &pl, &b, &[(1, arena, 0), (10, kv, 0)], (hkv, nsplit), 256 * hq / hkv, 0).unwrap();
    }
    if nsplit > 1 {
        rec.go_raw(Group::AttnCore, &merge, &b, &[(1, arena, 0)], (hq, 1), 32, 0).unwrap();
    }
    rec.finish().unwrap();
    let a = metal::buffer_slice::<f32>(arena, dp.gated as usize + n);
    let mut v: Vec<u32> = a[dp.out as usize..dp.out as usize + n].iter().map(|x| x.to_bits()).collect();
    v.extend(a[dp.gated as usize..dp.gated as usize + n].iter().map(|x| x.to_bits()));
    v
}

/// Today's core (`attention_gqa`, and `attention_split`, with today's merge) gives the pre-Z1 core's bits in every case,
/// f32 and half KV.
#[test]
fn gpu_z1_attention_gqa_is_gqa0_bit_for_bit_at_model_shapes() {
    let gpu = Gpu::new().unwrap();
    for (kvn, pre, eb) in [("f32", "", 4usize), ("half", "#define INKPOT_KV_HALF 1\n", 2)] {
        let lib = gpu.library_with(&format!("{pre}{SOURCE}"), objc2_metal::MTLMathMode::Safe).unwrap();
        for c in &CASES {
            let (dp, floats) = dp_of(c);
            let mut rng = Rng(0x5eed ^ c.pos as u64 ^ c.cap as u64);
            let arena = gpu.buffer(4 * floats).unwrap();
            let a = metal::buffer_slice_mut::<f32>(&arena, floats);
            for (i, x) in a.iter_mut().enumerate() {
                // q scaled so the softmax is neither flat nor one-hot; sinks and bias as they come.
                *x = rng.f() * if i < HQ * D { 4.0 } else { 1.0 };
            }
            let kvf = 2 * c.cap * HKV * D;
            let kv = gpu.buffer(eb * kvf).unwrap();
            if eb == 2 {
                for x in metal::buffer_slice_mut::<u16>(&kv, kvf) {
                    *x = rng.h();
                }
            } else {
                for x in metal::buffer_slice_mut::<f32>(&kv, kvf) {
                    *x = rng.f();
                }
            }
            let want = run(&gpu, &lib, "attention_gqa0", &dp, &arena, &kv);
            assert!(want.iter().all(|&b| f32::from_bits(b).is_finite()), "{kvn} {}: gqa0 gave a non-finite output", c.name);
            for k in ["attention_gqa", "attention_split"] {
                let got = run(&gpu, &lib, k, &dp, &arena, &kv);
                let n = got.iter().zip(&want).filter(|(x, y)| x != y).count();
                assert_eq!(n, 0, "{kvn} KV, {} (nsplit {}, keys_per {}): {k} differs from attention_gqa0 at {n} of {} values", c.name, dp.nsplit, dp.keys_per, got.len());
            }
            if c.pos == 39_944 && c.window.is_none() {
                assert_eq!((dp.nsplit, dp.keys_per), (64, 625));
            }
        }
    }
}
