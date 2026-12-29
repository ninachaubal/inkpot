//! L1-measure (`inkpot ref --attn-diag <dir>`, off by default): how concentrated the full-attention
//! visits' softmax weights are, and how much of each visit's KV a certified bound could leave
//! unread. `ops::attention` (and `ops::attention_tiled`) hand each sampled (query, head) here after
//! its logits, max, exps and denominator are computed; nothing here feeds back into the output.
//!
//! Per (visit, head, query position p), with n = p + 1 keys and w_j = e_j / Z (Z = Σ e_j + e_sink,
//! accumulated in f64 from the forward pass's own f32 exps):
//! - the sink's, the near region's (the last `near` positions, where the bias lives) and the far
//!   region's mass;
//! - the positions needed for 99 / 99.9 / 99.99 / 99.9999 % of the mass (the sink counts as held);
//! - a histogram of s_j − m in 1-nat bins (bin b holds m − s ∈ [b, b + 1), the last bin ≥ 110), the
//!   count of e_j == 0.0, and the smallest s_j − m;
//! - the distances p − j of the 32 largest weights, max |bias| of the head's table, and ‖q‖;
//! - f(ε) for ε ∈ {1e-4, 1e-6} per scheme: the near region is always read and the sink is known;
//!   far units are skipped in ascending order of their upper bound UB while
//!   Σ_skipped n_u · exp(UB_u − m) ≤ ε · Z · (1 − ε). f is the share of the n positions read, and
//!   the exact mass skipped is reported beside it.
//!
//! The schemes: `oracle` (exact scores); `k8` (E4M3 keys, one power-of-two scale per 32 elements),
//! `i8` and `k4` (int8 and int4, an absmax scale per 32), each with UB = s̃ + ‖q‖ · ‖k − k̃‖ · scale;
//! `page64_ball` (pages of 64 positions, UB = (q·c + ‖q‖ · r) · scale with c the f32 mean and r the
//! largest ‖k − c‖) and `page64_box` (UB = Σ_i max(q_i lo_i, q_i hi_i) · scale). Pages are aligned to
//! absolute multiples of 64 and summarise all 64 of their positions (a valid bound for the far part
//! of a page the near region cuts); n_u is the page's count of far positions.
//!
//! The 3 query heads of a KV head are processed together, once all three have reported, so the
//! key copies are read once for the three and the union of their read sets is exact.

use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Instant;

use serde_json::{Value, json};

use super::ops::KvCache;

/// The ε of f(ε).
pub const EPS: [f64; 2] = [1e-4, 1e-6];
/// The schemes, in record order.
pub const SCHEMES: [&str; 6] = ["oracle", "k8", "i8", "k4", "page64_ball", "page64_box"];
const PAGE: usize = 64;
const BLOCK: usize = 32;
/// Histogram bins of m − s: [0, 1), [1, 2), …, [109, 110), then ≥ 110.
const BINS: usize = 111;
/// Mass shares the counts are taken at.
const MASS: [f64; 4] = [0.99, 0.999, 0.9999, 0.999999];

/// Round to the nearest E4M3 (fn) value, ties to even, saturating at ±448.
pub fn round_e4m3(x: f32) -> f32 {
    let a = x.abs();
    if a == 0.0 || !a.is_finite() {
        return x;
    }
    // Spacing 2^(e − 3) for normal values (e ≥ −6), 2^−9 for subnormals.
    let e = ((a.to_bits() >> 23) as i32 - 127).max(-6);
    let q = 2f32.powi(e - 3);
    ((a / q).round_ties_even() * q).min(448.0).copysign(x)
}

/// A block's E4M3 copy: the smallest power-of-two scale that puts its absmax at or under 448.
fn quant_k8(k: &[f32], out: &mut Vec<f32>) {
    for b in k.chunks(BLOCK) {
        let amax = b.iter().fold(0f32, |a, &x| a.max(x.abs()));
        if amax == 0.0 {
            out.extend(std::iter::repeat_n(0.0, b.len()));
            continue;
        }
        let mut s = 2f32.powi(((amax / 448.0) as f64).log2().ceil() as i32);
        if amax / s > 448.0 {
            s *= 2.0;
        }
        out.extend(b.iter().map(|&x| round_e4m3(x / s) * s));
    }
}

/// A block's symmetric integer copy with an absmax scale: codes in [−top, top].
fn quant_int(k: &[f32], top: f32, out: &mut Vec<f32>) {
    for b in k.chunks(BLOCK) {
        let amax = b.iter().fold(0f32, |a, &x| a.max(x.abs()));
        if amax == 0.0 {
            out.extend(std::iter::repeat_n(0.0, b.len()));
            continue;
        }
        let s = amax / top;
        out.extend(b.iter().map(|&x| (x / s).round_ties_even().clamp(-top, top) * s));
    }
}

/// Σ a·b in f64 (b widened; the products of f32 values are exact in f64).
#[inline]
fn dot64(a: &[f64], b: &[f32]) -> f64 {
    let n = a.len() / 8 * 8;
    let mut acc = [0f64; 8];
    for (ca, cb) in a[..n].chunks_exact(8).zip(b[..n].chunks_exact(8)) {
        for l in 0..8 {
            acc[l] = ca[l].mul_add(cb[l] as f64, acc[l]);
        }
    }
    let mut s = acc.iter().sum::<f64>();
    for (x, y) in a[n..].iter().zip(&b[n..]) {
        s = x.mul_add(*y as f64, s);
    }
    s
}

fn dist64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>().sqrt()
}

/// One full visit's key copies and page summaries, kept in step with its KV cache.
#[derive(Default)]
struct VisitCache {
    len: usize,
    /// k8, i8, k4 copies, [pos][kv_head][d]; ‖k − k̃‖, [pos][kv_head].
    quant: [Vec<f32>; 3],
    err: [Vec<f64>; 3],
    pages: usize,
    /// Per page and KV head: the f32 mean, the radius about it, the per-dimension min and max.
    centre: Vec<f32>,
    radius: Vec<f64>,
    lo: Vec<f32>,
    hi: Vec<f32>,
}

/// What one (query, head) hands over: copies of the vectors `attention` computed.
struct HeadIn {
    h: usize,
    q: Vec<f32>,
    logits: Vec<f32>,
    e: Vec<f32>,
    sink: f32,
    m: f32,
    z: f32,
    max_bias: f32,
}

#[derive(Default)]
struct Stats {
    heads: u64,
    groups: u64,
    /// Records with any e_j == 0.0.
    zero_records: u64,
    /// Per scheme and ε: records whose exact skipped mass exceeded ε (expected 0), and the largest
    /// skipped mass / ε seen.
    violations: [[u64; 2]; 6],
    worst: [[f64; 2]; 6],
}

pub struct AttnDiag {
    every: usize,
    tail: usize,
    min_pos: usize,
    /// The prompt's length (the tail is its last `tail` positions).
    plen: usize,
    /// The near region (the bias extent): always read, never bounded.
    near: usize,
    kv_heads: usize,
    group: usize,
    d: usize,
    /// Positions to reserve per visit cache (the sequence length).
    cap: usize,
    cache: Vec<RwLock<VisitCache>>,
    pending: Mutex<HashMap<(usize, usize, usize), Vec<HeadIn>>>,
    out: Mutex<Box<dyn Write + Send>>,
    stats: Mutex<Stats>,
    busy_ns: AtomicU64,
    /// Wall time and calls of every visit's attention (sliding, full), timed by the forward pass
    /// only when the diagnostic is on.
    attn_ns: [AtomicU64; 2],
    attn_calls: [AtomicU64; 2],
    prompt: String,
}

/// The diagnostic as one visit's attention sees it.
pub struct VisitDiag<'a> {
    pub diag: &'a AttnDiag,
    pub vi: usize,
    pub layer: usize,
    pub pass: usize,
}

impl AttnDiag {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        out: Box<dyn Write + Send>,
        prompt: &str,
        visits: usize,
        plen: usize,
        cap: usize,
        every: usize,
        tail: usize,
        min_pos: usize,
        near: usize,
        heads: usize,
        kv_heads: usize,
        d: usize,
    ) -> AttnDiag {
        AttnDiag {
            every,
            tail,
            min_pos,
            plen,
            near,
            kv_heads,
            group: heads / kv_heads,
            d,
            cap,
            cache: (0..visits).map(|_| RwLock::new(VisitCache::default())).collect(),
            pending: Mutex::new(HashMap::new()),
            out: Mutex::new(out),
            stats: Mutex::new(Stats::default()),
            busy_ns: AtomicU64::new(0),
            attn_ns: Default::default(),
            attn_calls: Default::default(),
            prompt: prompt.to_string(),
        }
    }

    /// Whether the query at `pos` is sampled: p ≥ min_pos with p % every == 0, or one of the
    /// prompt's last `tail` positions.
    pub fn wants(&self, pos: usize) -> bool {
        (pos >= self.min_pos && pos % self.every == 0) || (pos < self.plen && pos + self.tail >= self.plen)
    }

    pub fn visit(&self, vi: usize, layer: usize, pass: usize) -> VisitDiag<'_> {
        VisitDiag { diag: self, vi, layer, pass }
    }

    /// One visit's attention took `ns` (`full`: a full-attention visit).
    pub fn time_attention(&self, full: bool, ns: u64) {
        self.attn_ns[full as usize].fetch_add(ns, Ordering::Relaxed);
        self.attn_calls[full as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Flush the records; the run's counts as JSON.
    pub fn finish(&self) -> Result<Value, String> {
        self.out.lock().unwrap().flush().map_err(|e| e.to_string())?;
        let st = self.stats.lock().unwrap();
        let per = |f: &dyn Fn(usize, usize) -> Value| -> Value {
            SCHEMES.iter().enumerate().map(|(s, name)| (name.to_string(), json!([f(s, 0), f(s, 1)]))).collect::<serde_json::Map<_, _>>().into()
        };
        Ok(json!({
            "prompt": self.prompt, "every": self.every, "tail": self.tail, "min_pos": self.min_pos, "prompt_len": self.plen,
            "near": self.near, "page": PAGE, "block": BLOCK, "eps": EPS, "mass": MASS,
            "head_records": st.heads, "group_records": st.groups, "records_with_exact_zeros": st.zero_records,
            "skipped_over_eps_records": per(&|s, k| json!(st.violations[s][k])),
            "skipped_over_eps_worst_ratio": per(&|s, k| json!(st.worst[s][k])),
            "pending_left": self.pending.lock().unwrap().len(),
            "diag_thread_s": self.busy_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            "attention_s": {"sliding": self.attn_ns[0].load(Ordering::Relaxed) as f64 * 1e-9, "full": self.attn_ns[1].load(Ordering::Relaxed) as f64 * 1e-9},
            "attention_calls": {"sliding": self.attn_calls[0].load(Ordering::Relaxed), "full": self.attn_calls[1].load(Ordering::Relaxed)},
        }))
    }
}

impl VisitDiag<'_> {
    pub fn wants(&self, pos: usize) -> bool {
        self.diag.wants(pos)
    }

    /// Bring the visit's key copies and page summaries up to the KV cache (before the attention's
    /// parallel loop; reads the KV rows only).
    pub fn prepare(&self, kv: &KvCache) {
        let dg = self.diag;
        let (kvh, d) = (dg.kv_heads, dg.d);
        let mut c = dg.cache[self.vi].write().unwrap();
        assert!(kv.window.is_none() && kv.first == 0, "the diagnostic runs on full visits only");
        if c.len == 0 {
            for s in 0..3 {
                c.quant[s].reserve_exact(dg.cap * kvh * d);
                c.err[s].reserve_exact(dg.cap * kvh);
            }
        }
        let c = &mut *c;
        for pos in c.len..kv.next_pos() {
            let k = kv.key(pos);
            for g in 0..kvh {
                let kg = &k[g * d..(g + 1) * d];
                for s in 0..3 {
                    let at = c.quant[s].len();
                    match s {
                        0 => quant_k8(kg, &mut c.quant[s]),
                        1 => quant_int(kg, 127.0, &mut c.quant[s]),
                        _ => quant_int(kg, 7.0, &mut c.quant[s]),
                    }
                    let e = dist64(kg, &c.quant[s][at..at + d]);
                    c.err[s].push(e);
                }
            }
        }
        c.len = kv.next_pos();
        while (c.pages + 1) * PAGE <= c.len {
            let p0 = c.pages * PAGE;
            for g in 0..kvh {
                let rows = |j: usize| &kv.key(p0 + j)[g * d..(g + 1) * d];
                let mut sum = vec![0f32; d];
                let mut lo = vec![f32::INFINITY; d];
                let mut hi = vec![f32::NEG_INFINITY; d];
                for j in 0..PAGE {
                    for (i, &x) in rows(j).iter().enumerate() {
                        sum[i] += x;
                        lo[i] = lo[i].min(x);
                        hi[i] = hi[i].max(x);
                    }
                }
                let centre: Vec<f32> = sum.iter().map(|&s| s / PAGE as f32).collect();
                let r = (0..PAGE).map(|j| dist64(rows(j), &centre)).fold(0f64, f64::max);
                c.centre.extend_from_slice(&centre);
                c.radius.push(r);
                c.lo.extend_from_slice(&lo);
                c.hi.extend_from_slice(&hi);
            }
            c.pages += 1;
        }
    }

    /// One sampled (query, head) of a full visit: its query (as attention uses it), every visible
    /// key's logit (bias included), the sink, the max, the exps and the f32 denominator, and its
    /// bias table. The KV head's group is processed when its last head arrives.
    #[allow(clippy::too_many_arguments)]
    pub fn record_head(&self, pos: usize, h: usize, q: &[f32], logits: &[f32], sink: f32, m: f32, e: &[f32], z: f32, table: &[f32]) {
        let t0 = Instant::now();
        let dg = self.diag;
        let g = h / dg.group;
        let hin = HeadIn {
            h,
            q: q.to_vec(),
            logits: logits.to_vec(),
            e: e.to_vec(),
            sink,
            m,
            z,
            max_bias: table.iter().fold(0f32, |a, &x| a.max(x.abs())),
        };
        let done = {
            let mut p = dg.pending.lock().unwrap();
            let key = (self.vi, pos, g);
            let v = p.entry(key).or_default();
            v.push(hin);
            if v.len() == dg.group { p.remove(&key) } else { None }
        };
        if let Some(mut heads) = done {
            heads.sort_by_key(|x| x.h);
            self.process(pos, g, &heads);
        }
        dg.busy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    fn process(&self, pos: usize, g: usize, heads: &[HeadIn]) {
        let dg = self.diag;
        let (kvh, d) = (dg.kv_heads, dg.d);
        let n = pos + 1;
        let near = n.min(dg.near);
        let nf = n - near;
        let scale = (d as f32).powf(-0.5) as f64;
        let c = dg.cache[self.vi].read().unwrap();
        assert!(c.len >= n, "the key copies lag the KV cache");
        let nh = heads.len();
        let q64: Vec<Vec<f64>> = heads.iter().map(|x| x.q.iter().map(|&v| v as f64).collect()).collect();
        let qn: Vec<f64> = q64.iter().map(|q| q.iter().map(|v| v * v).sum::<f64>().sqrt()).collect();

        // The key copies' bound terms exp(UB_j − m) of every far position, for the three heads
        // together (each copy row read once): [head][scheme] → (term, j).
        let mut terms: Vec<[Vec<(f64, u32)>; 3]> = (0..nh).map(|_| std::array::from_fn(|_| Vec::with_capacity(nf))).collect();
        for j in 0..nf {
            for s in 0..3 {
                let at = j * kvh + g;
                let kt = &c.quant[s][at * d..(at + 1) * d];
                let err = c.err[s][at];
                for (hi, x) in heads.iter().enumerate() {
                    let ub = dot64(&q64[hi], kt) * scale + qn[hi] * err * scale;
                    terms[hi][s].push(((ub - x.m as f64).exp(), j as u32));
                }
            }
        }
        // Pages with any far position: [head][ball, box] → (n_u · exp(UB_u − m), page). A page not
        // yet complete has no summary and is read (only when the near region is under a page).
        let npf = nf.div_ceil(PAGE).min(c.pages);
        let mut pterms: Vec<[Vec<(f64, u32)>; 2]> = (0..nh).map(|_| [Vec::with_capacity(npf), Vec::with_capacity(npf)]).collect();
        for u in 0..npf {
            let at = u * kvh + g;
            let (cen, r) = (&c.centre[at * d..(at + 1) * d], c.radius[at]);
            let (lo, hi) = (&c.lo[at * d..(at + 1) * d], &c.hi[at * d..(at + 1) * d]);
            let nu = (PAGE.min(nf - u * PAGE)) as f64;
            for (hx, x) in heads.iter().enumerate() {
                let q = &q64[hx];
                let ball = (dot64(q, cen) + qn[hx] * r) * scale;
                let bx = q.iter().zip(lo).zip(hi).map(|((&qi, &l), &h)| (qi * l as f64).max(qi * h as f64)).sum::<f64>() * scale;
                let m = x.m as f64;
                pterms[hx][0].push((nu * (ball - m).exp(), u as u32));
                pterms[hx][1].push((nu * (bx - m).exp(), u as u32));
            }
        }
        drop(c);

        // Per (scheme, ε), how many heads skipped each far position (for the unions of oracle, k8).
        let mut skipped_by: [[Vec<u8>; 2]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| vec![0u8; nf]));
        let mut reads: [[Vec<usize>; 2]; 2] = Default::default();
        let mut lines = Vec::with_capacity(nh + 1);
        let mut st_local = Stats::default();
        for (hx, x) in heads.iter().enumerate() {
            let es = (x.sink - x.m).exp();
            let zz = x.e.iter().map(|&v| v as f64).sum::<f64>() + es as f64;
            let near_e: f64 = x.e[nf..].iter().map(|&v| v as f64).sum();
            let far_e: f64 = x.e[..nf].iter().map(|&v| v as f64).sum();
            // Every position by weight (bits of a non-negative f32 order as the value), index below.
            let mut by_w: Vec<u64> = x.e.iter().enumerate().map(|(j, &v)| ((v.to_bits() as u64) << 32) | j as u64).collect();
            by_w.sort_unstable();
            let w_of = |k: u64| f32::from_bits((k >> 32) as u32) as f64;
            let mut counts = [0usize; 4];
            {
                let mut held = es as f64;
                let mut k = 0;
                let mut it = by_w.iter().rev();
                for (mi, &share) in MASS.iter().enumerate() {
                    while held < share * zz {
                        match it.next() {
                            Some(&b) => {
                                held += w_of(b);
                                k += 1;
                            }
                            None => break,
                        }
                    }
                    counts[mi] = k;
                }
            }
            let top: Vec<usize> = by_w.iter().rev().take(32).map(|&b| pos - (b & 0xFFFF_FFFF) as usize).collect();
            let mut hist = [0u32; BINS];
            let mut zeros = 0u64;
            let mut min_gap = 0f32;
            for (&s, &w) in x.logits.iter().zip(&x.e) {
                let gap = s - x.m;
                min_gap = min_gap.min(gap);
                hist[((-gap).floor() as usize).min(BINS - 1)] += 1;
                zeros += (w == 0.0) as u64;
            }

            // f(ε): the far positions skipped by each scheme, and the exact mass they carry.
            let budget = |k: usize| EPS[k] * zz * (1.0 - EPS[k]);
            let mut fs = [[0f64; 2]; 6];
            let mut skip_mass = [[0f64; 2]; 6];
            // oracle: the far positions by exact weight, ascending.
            let far_sorted: Vec<(f64, u32)> = by_w.iter().filter(|&&b| ((b & 0xFFFF_FFFF) as usize) < nf).map(|&b| (w_of(b), (b & 0xFFFF_FFFF) as u32)).collect();
            let mut per_scheme: Vec<Vec<(f64, u32)>> = Vec::with_capacity(4);
            per_scheme.push(far_sorted);
            for s in 0..3 {
                let mut t = std::mem::take(&mut terms[hx][s]);
                t.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                per_scheme.push(t);
            }
            for (s, t) in per_scheme.iter().enumerate() {
                for k in 0..2 {
                    let b = budget(k);
                    let mut acc = 0f64;
                    let mut cnt = 0;
                    for &(v, _) in t {
                        if acc + v > b {
                            break;
                        }
                        acc += v;
                        cnt += 1;
                    }
                    let exact: f64 = t[..cnt].iter().map(|&(_, j)| x.e[j as usize] as f64).sum();
                    fs[s][k] = (n - cnt) as f64 / n as f64;
                    skip_mass[s][k] = exact / zz;
                    if s < 2 {
                        for &(_, j) in &t[..cnt] {
                            skipped_by[s][k][j as usize] += 1;
                        }
                        reads[s][k].push(n - cnt);
                    }
                }
            }
            for p in 0..2 {
                let mut t = std::mem::take(&mut pterms[hx][p]);
                t.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                for k in 0..2 {
                    let b = budget(k);
                    let (mut acc, mut pos_skipped, mut exact) = (0f64, 0usize, 0f64);
                    for &(v, u) in &t {
                        if acc + v > b {
                            break;
                        }
                        acc += v;
                        let (a, z) = (u as usize * PAGE, ((u as usize + 1) * PAGE).min(nf));
                        pos_skipped += z - a;
                        exact += x.e[a..z].iter().map(|&v| v as f64).sum::<f64>();
                    }
                    fs[4 + p][k] = (n - pos_skipped) as f64 / n as f64;
                    skip_mass[4 + p][k] = exact / zz;
                }
            }
            for s in 0..6 {
                for k in 0..2 {
                    let r = skip_mass[s][k] / EPS[k];
                    st_local.worst[s][k] = st_local.worst[s][k].max(r);
                    st_local.violations[s][k] += (skip_mass[s][k] > EPS[k]) as u64;
                }
            }
            st_local.heads += 1;
            st_local.zero_records += (zeros > 0) as u64;
            let per = |v: &[[f64; 2]; 6]| -> Value {
                SCHEMES.iter().enumerate().map(|(s, name)| (name.to_string(), json!(v[s]))).collect::<serde_json::Map<_, _>>().into()
            };
            lines.push(json!({"t": "h", "vi": self.vi, "layer": self.layer, "pass": self.pass + 1, "p": pos, "h": x.h, "g": g, "n": n,
                "sink": es as f64 / zz, "near": near_e / zz, "far": far_e / zz, "z_rel": (x.z as f64 - zz) / zz,
                "c": counts, "hist": hist.to_vec(), "zeros": zeros, "min_gap": min_gap, "top": top,
                "max_bias": x.max_bias, "qn": qn[hx], "f": per(&fs), "skip": per(&skip_mass)}));
        }
        // The union of the three heads' read sets: near, plus every far position some head reads.
        let mut union = [[0usize; 2]; 2];
        for s in 0..2 {
            for k in 0..2 {
                union[s][k] = n - skipped_by[s][k].iter().filter(|&&c| c as usize == nh).count();
            }
        }
        let agg = |s: usize, f: &dyn Fn(&Vec<usize>) -> usize| json!([f(&reads[s][0]), f(&reads[s][1])]);
        lines.push(json!({"t": "g", "vi": self.vi, "layer": self.layer, "pass": self.pass + 1, "p": pos, "g": g, "n": n, "heads": nh,
            "union": {"oracle": union[0], "k8": union[1]},
            "sum": {"oracle": agg(0, &|v| v.iter().sum()), "k8": agg(1, &|v| v.iter().sum())},
            "max": {"oracle": agg(0, &|v| *v.iter().max().unwrap()), "k8": agg(1, &|v| *v.iter().max().unwrap())}}));
        st_local.groups += 1;
        let mut text = String::new();
        for l in &lines {
            text.push_str(&serde_json::to_string(l).unwrap());
            text.push('\n');
        }
        dg.out.lock().unwrap().write_all(text.as_bytes()).expect("writing the attention records");
        let mut st = dg.stats.lock().unwrap();
        st.heads += st_local.heads;
        st.groups += st_local.groups;
        st.zero_records += st_local.zero_records;
        for s in 0..6 {
            for k in 0..2 {
                st.violations[s][k] += st_local.violations[s][k];
                st.worst[s][k] = st.worst[s][k].max(st_local.worst[s][k]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_rounding() {
        assert_eq!(round_e4m3(1.0), 1.0);
        assert_eq!(round_e4m3(1.0625), 1.0); // the tie goes to even
        assert_eq!(round_e4m3(1.1875), 1.25);
        assert_eq!(round_e4m3(447.0), 448.0);
        assert_eq!(round_e4m3(1000.0), 448.0);
        assert_eq!(round_e4m3(-3.0 / 512.0), -3.0 / 512.0); // subnormal, m/8 · 2^-6
        assert_eq!(round_e4m3(1.0 / 2048.0), 0.0);
        // Every E4M3 value is a fixed point.
        for b in 0u8..=0x7E {
            let v = crate::formats::e4m3_to_f32(b);
            assert_eq!(round_e4m3(v), v, "{b:#x}");
        }
    }

    #[test]
    fn key_copies_are_close_and_bounded() {
        let k: Vec<f32> = (0..128).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03).collect();
        for (s, tol) in [(0, 0.07), (1, 0.01), (2, 0.2)] {
            let mut out = Vec::new();
            match s {
                0 => quant_k8(&k, &mut out),
                1 => quant_int(&k, 127.0, &mut out),
                _ => quant_int(&k, 7.0, &mut out),
            }
            let rel = dist64(&k, &out) / dist64(&k, &vec![0.0; 128]);
            assert!(rel > 0.0 && rel < tol, "{} {rel}", SCHEMES[1 + s]);
        }
    }
}
