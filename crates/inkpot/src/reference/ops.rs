//! The arithmetic of the forward pass, in f32, written plainly. Every function computes each token's
//! result the same way whatever the number of tokens or threads, so a prompt run in one chunk, in
//! several, or one token at a time gives bit-identical results (tested in `forward`).
//!
//! Ported from the definition in mlx-lm `models/inkling2/layers.py` (MIT); see docs/MODEL.md.

use rayon::prelude::*;

use crate::formats::round_bf16;

use super::attn_diag::VisitDiag;
use super::weights::{Bf16Mat, ExpertMat};

/// Σ a·b in f32, sixteen running sums (fused multiply-add), then summed pairwise.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len() / 16 * 16;
    let mut acc = [0f32; 16];
    for (ca, cb) in a[..n].chunks_exact(16).zip(b[..n].chunks_exact(16)) {
        for l in 0..16 {
            acc[l] = ca[l].mul_add(cb[l], acc[l]);
        }
    }
    let mut tail = 0f32;
    for (x, y) in a[n..].iter().zip(&b[n..]) {
        tail = x.mul_add(*y, tail);
    }
    let mut w = 16;
    while w > 1 {
        w /= 2;
        for l in 0..w {
            acc[l] += acc[l + w];
        }
    }
    acc[0] + tail
}

/// Round to BF16 in place when `on` (the `--round bf16` points); otherwise a no-op.
#[inline]
pub fn rb(on: bool, xs: &mut [f32]) {
    if on {
        for x in xs {
            *x = round_bf16(*x);
        }
    }
}

fn rows_per_task(rows: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    rows.div_ceil(threads * 16).max(4)
}

/// y = x · Wᵀ for `t` tokens: `x` is t × cols, the result t × rows. `row(r, buf)` writes row r of W
/// into `buf` as f32; each row is produced once and dotted with every token.
pub fn matmul_rows<F>(rows: usize, cols: usize, x: &[f32], t: usize, row: F) -> Vec<f32>
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    debug_assert_eq!(x.len(), t * cols);
    let chunk = rows_per_task(rows);
    let mut yt = vec![0f32; rows * t];
    yt.par_chunks_mut(chunk * t).enumerate().for_each(|(ci, out)| {
        let mut buf = vec![0f32; cols];
        for (j, o) in out.chunks_exact_mut(t).enumerate() {
            row(ci * chunk + j, &mut buf);
            for (k, v) in o.iter_mut().enumerate() {
                *v = dot(&buf, &x[k * cols..(k + 1) * cols]);
            }
        }
    });
    if t == 1 {
        return yt;
    }
    let mut y = vec![0f32; t * rows];
    for r in 0..rows {
        for k in 0..t {
            y[k * rows + r] = yt[r * t + k];
        }
    }
    y
}

/// y = x · Wᵀ for a BF16 matrix in the file. (R2: on x86-64 AVX-512 builds, `kernels::bf16`, the
/// same bits.)
pub fn matmul(w: &Bf16Mat, x: &[f32], t: usize) -> Vec<f32> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
    return super::kernels::bf16(w, w.rows, x, t);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable"))))]
    matmul_rows(w.rows, w.cols, x, t, |r, buf| w.row_to_f32(r, buf))
}

/// y = x · W_eᵀ for one expert's matrix, decoded row by row. (R2: on x86-64 AVX-512 builds,
/// `kernels::expert`, the same bits.)
pub fn matmul_expert(w: &ExpertMat, e: usize, x: &[f32], t: usize, e4m3: &[f32; 256]) -> Vec<f32> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
    return super::kernels::expert(w, e, x, t, e4m3);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable"))))]
    matmul_rows(w.rows, w.cols, x, t, |r, buf| w.decode_row(e, r, buf, e4m3))
}

/// 1 / sqrt(mean(x²) + eps), as `mx.fast.rms_norm` forms it.
#[inline]
pub fn rms_factor(x: &[f32], eps: f32) -> f32 {
    1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt()
}

/// mlx-lm `unweighted_rms_norm` over rows of `d`.
pub fn rms_unweighted(x: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    // R2: rows in parallel (each row as before).
    y.par_chunks_exact_mut(d).for_each(|row| {
        let n = rms_factor(row, eps);
        for v in row {
            *v *= n;
        }
    });
    y
}

/// `nn.RMSNorm` with weight `w` over rows of `d`. The reference computes w · (x · n) in f32 when x is
/// f32; when x is BF16 (`bf16_input`, only the embedding and layer 0's input) it is
/// bf16(w · bf16(x · n)), which `round` reproduces.
pub fn rms_weighted(x: &[f32], w: &[f32], eps: f32, bf16_input: bool, round: bool) -> Vec<f32> {
    let d = w.len();
    let inner = bf16_input && round;
    let mut y = x.to_vec();
    // R2: rows in parallel (each row as before).
    y.par_chunks_exact_mut(d).for_each(|row| {
        let n = rms_factor(row, eps);
        for (v, &g) in row.iter_mut().zip(w) {
            let xn = *v * n;
            *v = g * if inner { round_bf16(xn) } else { xn };
        }
    });
    y
}

/// The attention over depth (mlx-lm `_depth_attention`): for each token, learned queries (q × d) attend
/// over the sources (each t × d: the block states, then the partial block), which are also the
/// values. Logits are (source · query) / sqrt(d). Returns t × q × d.
pub fn depth_mix(sources: &[&[f32]], queries: &[f32], t: usize, d: usize) -> Vec<f32> {
    let nq = queries.len() / d;
    let scale = (d as f32).powf(-0.5);
    let mut out = vec![0f32; t * nq * d];
    out.par_chunks_mut(nq * d).enumerate().for_each(|(k, o)| {
        for j in 0..nq {
            let q = &queries[j * d..(j + 1) * d];
            let logits: Vec<f32> = sources.iter().map(|s| dot(&s[k * d..(k + 1) * d], q) * scale).collect();
            let w = softmax(&logits);
            let oj = &mut o[j * d..(j + 1) * d];
            for (s, &wi) in sources.iter().zip(&w) {
                for (v, &x) in oj.iter_mut().zip(&s[k * d..(k + 1) * d]) {
                    *v = wi.mul_add(x, *v);
                }
            }
        }
    });
    out
}

pub fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = x.iter().map(|&v| (v - m).exp()).collect();
    let z: f32 = e.iter().sum();
    e.iter().map(|&v| v / z).collect()
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The window a short convolution sees: the state's K−1 earlier inputs, then the t new ones. The
/// state becomes the window's last K−1 rows (mlx-lm `_conv_input`, `_conv_state`).
fn conv_window(x: &[f32], state: &mut Vec<f32>, c: usize, k: usize) -> Vec<f32> {
    let mut win = Vec::with_capacity(state.len() + x.len());
    win.extend_from_slice(state);
    win.extend_from_slice(x);
    let keep = (k - 1) * c;
    state.copy_from_slice(&win[win.len() - keep..]);
    win
}

/// mlx-lm `ShortConvolution`: a causal depthwise convolution (tap K−1 on the current token), then
/// (conv + x) / sqrt(K + 1). x is t × c; `w[ch·K + j]`. The reference runs the conv in BF16 (its
/// output is rounded) and rounds the result.
pub fn short_conv(x: &[f32], state: &mut Vec<f32>, w: &[f32], c: usize, k: usize, round: bool) -> Vec<f32> {
    let t = x.len() / c;
    let win = conv_window(x, state, c, k);
    let div = ((k + 1) as f64).sqrt() as f32;
    let mut y = vec![0f32; t * c];
    y.par_chunks_mut(c).enumerate().for_each(|(i, yi)| {
        for ch in 0..c {
            let mut s = 0f32;
            for j in 0..k {
                s = w[ch * k + j].mul_add(win[(i + j) * c + ch], s);
            }
            if round {
                s = round_bf16(s);
            }
            let v = (s + x[i * c + ch]) / div;
            yi[ch] = if round { round_bf16(v) } else { v };
        }
    });
    y
}

/// mlx-lm `DynamicShortConvolution` (the K and V convolutions of the full-attention layers): taps
/// static_w[lag·c + ch] + dyn[t][h·K + lag], lag 0 = the current token, h = ch / (c / heads); then
/// (conv + x) / sqrt(2K + 1). The sum is f32 in the reference; only the result is rounded.
pub fn dynamic_conv(
    x: &[f32],
    dynw: &[f32],
    state: &mut Vec<f32>,
    static_w: &[f32],
    c: usize,
    k: usize,
    heads: usize,
    round: bool,
) -> Vec<f32> {
    let t = x.len() / c;
    let win = conv_window(x, state, c, k);
    let per_head = c / heads;
    let div = ((2 * k + 1) as f64).sqrt() as f32;
    let mut y = vec![0f32; t * c];
    y.par_chunks_mut(c).enumerate().for_each(|(i, yi)| {
        for ch in 0..c {
            let h = ch / per_head;
            let mut s = 0f32;
            for lag in 0..k {
                let tap = static_w[lag * c + ch] + dynw[i * heads * k + h * k + lag];
                s = win[(i + k - 1 - lag) * c + ch].mul_add(tap, s);
            }
            let v = (s + x[i * c + ch]) / div;
            yi[ch] = if round { round_bf16(v) } else { v };
        }
    });
    y
}

/// mlx-lm `_l2_clip` on rows of `d`: s = x · scale; s · min(threshold / (‖s‖ + 1e-6), 1).
/// `scale` is per row-position (heads × d, repeated over tokens) or none.
pub fn l2_clip(x: &mut [f32], d: usize, scale: Option<&[f32]>, threshold: f32, round: bool) {
    let per = scale.map_or(d, <[f32]>::len);
    // R2: rows in parallel (each row as before).
    x.par_chunks_exact_mut(d).enumerate().with_min_len(16).for_each(|(i, row)| {
        if let Some(s) = scale {
            let off = (i * d) % per;
            for (v, &g) in row.iter_mut().zip(&s[off..off + d]) {
                *v *= g;
            }
        }
        let norm = dot(row, row).sqrt();
        let f = (threshold / (norm + 1e-6)).min(1.0);
        for v in row.iter_mut() {
            *v *= f;
        }
        rb(round, row);
    });
}

/// Round an f32 to the nearest IEEE half (binary16) value, ties to even, kept as f32. Used only to
/// emulate the oracle's prefill attention kernel (`--round oracle`, a diagnostic).
pub fn round_f16(x: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let a = x.abs();
    if a >= 65520.0 {
        return f32::INFINITY.copysign(x);
    }
    // The spacing of halves at |x|: 2^(e − 10) for normal halves (e ≥ −14), 2^−24 below.
    let e = (a.to_bits() >> 23) as i32 - 127;
    let q = f32::from_bits(((e.max(-14) - 10 + 127) as u32) << 23);
    ((a / q).round_ties_even() * q).copysign(x)
}

/// The keys and values one visit has seen, f32 (BF16 values when `--round bf16`), [pos][kv_head][d].
/// A sliding visit keeps at least the last `window` positions and drops older ones in batches.
#[derive(Clone)]
pub struct KvCache {
    pub first: usize,
    pub len: usize,
    pub row: usize,
    pub window: Option<usize>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

impl KvCache {
    pub fn new(row: usize, window: Option<usize>) -> KvCache {
        KvCache { first: 0, len: 0, row, window, keys: Vec::new(), values: Vec::new() }
    }

    pub fn next_pos(&self) -> usize {
        self.first + self.len
    }

    pub fn append(&mut self, k: &[f32], v: &[f32]) {
        self.keys.extend_from_slice(k);
        self.values.extend_from_slice(v);
        self.len += k.len() / self.row;
    }

    /// For a sliding visit, forget positions no later query can see (the next query is at
    /// `next_pos()` and sees `window` positions back to `next_pos() − window + 1`). Drops only once
    /// twice the window is held, so decoding does not move the cache every token.
    pub fn trim(&mut self) {
        let Some(w) = self.window else { return };
        if self.len <= 2 * w {
            return;
        }
        let keep = w - 1;
        let drop = self.len - keep;
        self.keys.drain(..drop * self.row);
        self.values.drain(..drop * self.row);
        self.first += drop;
        self.len = keep;
    }

    pub fn key(&self, pos: usize) -> &[f32] {
        let i = pos - self.first;
        &self.keys[i * self.row..(i + 1) * self.row]
    }

    pub fn value(&self, pos: usize) -> &[f32] {
        let i = pos - self.first;
        &self.values[i * self.row..(i + 1) * self.row]
    }

    /// Bytes held (keys and values of the positions kept) and bytes allocated.
    pub fn bytes(&self) -> (usize, usize) {
        (2 * self.len * self.row * 4, (self.keys.capacity() + self.values.capacity()) * 4)
    }
}

/// The relative bias tables: for each row of `r` (a query and head, d_rel values), r · proj over
/// the extent R (proj is d_rel × R, row-major). Returns rows of R.
pub fn bias_table(r: &[f32], proj: &[f32], drel: usize, rl: usize, round: bool) -> Vec<f32> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
    return super::kernels::bias_table(r, proj, drel, rl, round);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable"))))]
    bias_table_rows(r, proj, drel, rl, round)
}

/// `bias_table` as the reference has always computed it (R2: the portable path, and the kernel's test).
pub fn bias_table_rows(r: &[f32], proj: &[f32], drel: usize, rl: usize, round: bool) -> Vec<f32> {
    let mut bias = vec![0f32; r.len() / drel * rl];
    bias.par_chunks_mut(rl).enumerate().for_each(|(i, b)| {
        let rr = &r[i * drel..(i + 1) * drel];
        for (x, bx) in b.iter_mut().enumerate() {
            let mut s = 0f32;
            for j in 0..drel {
                s = rr[j].mul_add(proj[j * rl + x], s);
            }
            *bx = s;
        }
        rb(round, b);
    });
    bias
}

/// The positions a query at `pos` attends to: `[lo, pos]` (causal; at most `window` back).
pub fn visible(pos: usize, window: Option<usize>) -> std::ops::RangeInclusive<usize> {
    let lo = window.map_or(0, |w| (pos + 1).saturating_sub(w));
    lo..=pos
}

/// The relative bias a query at `pos` adds to the logit of the key at `key`: the table entry at the
/// distance pos − key when the distance is below R, else 0 (mlx-lm `Attention._attention`).
#[inline]
pub fn rel_bias(table: &[f32], pos: usize, key: usize) -> f32 {
    let d = pos - key;
    if d < table.len() { table[d] } else { 0.0 }
}

/// Causal attention with a relative bias and a sink logit, for the t queries at positions
/// pos0..pos0+t (all keys already in `kv`). q is t × heads × d; bias t × heads × R; sinks t × heads.
/// Query head h reads KV head h / (heads / kv_heads). The sink joins the softmax with no value.
/// `half`: emulate mlx-lm's prefill kernel (`kernels.py` `relative_attention`, used when more than
/// one token runs at once): q, k, v rounded to IEEE half, and the probabilities rounded to half
/// where they multiply v (the denominator stays f32). A diagnostic, off in the reference.
/// `diag` (`--attn-diag`, full visits only): hand each sampled (query, head)'s logits, max, exps and
/// denominator to the L1 diagnostic, which only reads them; `None` is the reference.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    kv: &KvCache,
    bias: &[f32],
    sinks: &[f32],
    pos0: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
    r: usize,
    window: Option<usize>,
    half: bool,
    diag: Option<&VisitDiag>,
) -> Vec<f32> {
    if let Some(dg) = diag {
        dg.prepare(kv);
    }
    let t = q.len() / (heads * d);
    let h16 = |x: f32| if half { round_f16(x) } else { x };
    let group = heads / kv_heads;
    let scale = (d as f32).powf(-0.5);
    let mut out = vec![0f32; t * heads * d];
    out.par_chunks_mut(d).enumerate().for_each(|(i, o)| {
        let (k, h) = (i / heads, i % heads);
        let pos = pos0 + k;
        let g = h / group;
        let qh: Vec<f32> = q[i * d..(i + 1) * d].iter().map(|&x| h16(x)).collect();
        let table = &bias[i * r..(i + 1) * r];
        let range = visible(pos, window);
        let mut kbuf = vec![0f32; d];
        let logits: Vec<f32> = range
            .clone()
            .map(|j| {
                let k = &kv.key(j)[g * d..(g + 1) * d];
                let k = if half {
                    for (b, &x) in kbuf.iter_mut().zip(k) {
                        *b = round_f16(x);
                    }
                    &kbuf[..]
                } else {
                    k
                };
                dot(&qh, k) * scale + rel_bias(table, pos, j)
            })
            .collect();
        let sink = sinks[i];
        let m = logits.iter().copied().fold(sink, f32::max);
        let e: Vec<f32> = logits.iter().map(|&s| (s - m).exp()).collect();
        let z = e.iter().sum::<f32>() + (sink - m).exp();
        if let Some(dg) = diag.filter(|dg| dg.wants(pos)) {
            dg.record_head(pos, h, &qh, &logits, sink, m, &e, z, table);
        }
        if half {
            for (j, &w) in range.zip(&e) {
                let p = round_f16(w);
                for (v, &x) in o.iter_mut().zip(&kv.value(j)[g * d..(g + 1) * d]) {
                    *v = p.mul_add(round_f16(x), *v);
                }
            }
            for v in o.iter_mut() {
                *v /= z;
            }
            return;
        }
        for (j, &w) in range.zip(&e) {
            let p = w / z;
            for (v, &x) in o.iter_mut().zip(&kv.value(j)[g * d..(g + 1) * d]) {
                *v = p.mul_add(x, *v);
            }
        }
    });
    out
}

/// `dot(q_p, k)` for 16 queries at once (`qt[e][p]` = q_p[e]), bit for bit: per query the same
/// sixteen running sums (fused), the same pairwise tree and the same tail as `dot`, with the
/// queries in the vector lanes instead of the sums. AVX-512 where the build has it (Linux x86-64
/// `target-cpu=native`); elsewhere the same operations on arrays.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline]
fn dot16(qt: &[[f32; 16]], k: &[f32]) -> [f32; 16] {
    use std::arch::x86_64::*;
    let d = k.len();
    let n = d / 16 * 16;
    let mut out = [0f32; 16];
    // SAFETY: the build enables avx512f; every load and store is of 16 f32 inside a [f32; 16].
    unsafe {
        let mut acc = [_mm512_setzero_ps(); 16];
        for c in 0..n / 16 {
            for l in 0..16 {
                let e = c * 16 + l;
                acc[l] = _mm512_fmadd_ps(_mm512_loadu_ps(qt[e].as_ptr()), _mm512_set1_ps(k[e]), acc[l]);
            }
        }
        let mut tail = _mm512_setzero_ps();
        for e in n..d {
            tail = _mm512_fmadd_ps(_mm512_loadu_ps(qt[e].as_ptr()), _mm512_set1_ps(k[e]), tail);
        }
        let mut w = 16;
        while w > 1 {
            w /= 2;
            for l in 0..w {
                acc[l] = _mm512_add_ps(acc[l], acc[l + w]);
            }
        }
        _mm512_storeu_ps(out.as_mut_ptr(), _mm512_add_ps(acc[0], tail));
    }
    out
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
#[inline]
fn dot16(qt: &[[f32; 16]], k: &[f32]) -> [f32; 16] {
    let d = k.len();
    let n = d / 16 * 16;
    let mut acc = [[0f32; 16]; 16];
    for c in 0..n / 16 {
        for l in 0..16 {
            let (kv, q) = (k[c * 16 + l], &qt[c * 16 + l]);
            for p in 0..16 {
                acc[l][p] = q[p].mul_add(kv, acc[l][p]);
            }
        }
    }
    let mut tail = [0f32; 16];
    for e in n..d {
        for p in 0..16 {
            tail[p] = qt[e][p].mul_add(k[e], tail[p]);
        }
    }
    let mut w = 16;
    while w > 1 {
        w /= 2;
        for l in 0..w {
            for p in 0..16 {
                acc[l][p] += acc[l + w][p];
            }
        }
    }
    std::array::from_fn(|p| acc[0][p] + tail[p])
}

/// o += Σ_j p_j · v_j (fused, ascending j) over the rows `ja..` of one KV head's slice `g`, with
/// the output in registers through the rows (AVX-512 and d = 128; otherwise `attention`'s loop).
#[inline]
fn accumulate_v(o: &mut [f32], ps: &[f32], kv: &KvCache, ja: usize, g: usize, d: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    if d == 128 {
        use std::arch::x86_64::*;
        // SAFETY: the build enables avx512f; o and each value row slice hold 128 f32.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); 8];
            for (c, a) in acc.iter_mut().enumerate() {
                *a = _mm512_loadu_ps(o.as_ptr().add(c * 16));
            }
            for (jj, &p) in ps.iter().enumerate() {
                let x = kv.value(ja + jj)[g * 128..(g + 1) * 128].as_ptr();
                let pv = _mm512_set1_ps(p);
                for (c, a) in acc.iter_mut().enumerate() {
                    *a = _mm512_fmadd_ps(pv, _mm512_loadu_ps(x.add(c * 16)), *a);
                }
            }
            for (c, a) in acc.iter().enumerate() {
                _mm512_storeu_ps(o.as_mut_ptr().add(c * 16), *a);
            }
        }
        return;
    }
    for (jj, &p) in ps.iter().enumerate() {
        for (v, &x) in o.iter_mut().zip(&kv.value(ja + jj)[g * d..(g + 1) * d]) {
            *v = p.mul_add(x, *v);
        }
    }
}

/// `attention` again, the same arithmetic in another loop order (`--attn-tiled`, a diagnostic for
/// long prompts; no `half`). The default loop streams a KV head's whole K and V once per (query,
/// head); this one runs a KV head's 3 query heads × 16 queries together: their logits with the key
/// outer (`dot16`, each K row read once for the tile), then each (query, head)'s max, exps and
/// denominator exactly as there, then V in key blocks of 256 with each output in registers through
/// the block, so every output still sums its keys in ascending order with the same
/// `p = w / z; o = p.mul_add(x, o)`. Bit-identical by construction (tested against `attention`).
#[allow(clippy::too_many_arguments)]
pub fn attention_tiled(
    q: &[f32],
    kv: &KvCache,
    bias: &[f32],
    sinks: &[f32],
    pos0: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
    r: usize,
    window: Option<usize>,
    diag: Option<&VisitDiag>,
) -> Vec<f32> {
    const QB: usize = 16;
    const KB: usize = 256;
    if let Some(dg) = diag {
        dg.prepare(kv);
    }
    let t = q.len() / (heads * d);
    let group = heads / kv_heads;
    let scale = (d as f32).powf(-0.5);
    let nqb = t.div_ceil(QB);
    let tiles: Vec<(Vec<usize>, Vec<f32>)> = (0..kv_heads * nqb)
        .into_par_iter()
        .map(|ti| {
            let (g, qb) = (ti / nqb, ti % nqb);
            // The tile's (query, head) items as rows i = k · heads + h of q, and their visible keys.
            let items: Vec<usize> = (qb * QB..((qb + 1) * QB).min(t)).flat_map(|k| (g * group..(g + 1) * group).map(move |h| k * heads + h)).collect();
            let pos: Vec<usize> = items.iter().map(|&i| pos0 + i / heads).collect();
            let span: Vec<(usize, usize)> = pos.iter().map(|&p| visible(p, window).into_inner()).collect();
            let lo = span.iter().map(|x| x.0).min().unwrap();
            let hi = span.iter().map(|x| x.1).max().unwrap();
            let mut logits: Vec<Vec<f32>> = span.iter().map(|x| vec![0f32; x.1 + 1 - x.0]).collect();
            for lane0 in (0..items.len()).step_by(16) {
                let lanes = (items.len() - lane0).min(16);
                let qt: Vec<[f32; 16]> = (0..d).map(|e| std::array::from_fn(|p| if p < lanes { q[items[lane0 + p] * d + e] } else { 0.0 })).collect();
                let (a, b) = (span[lane0..lane0 + lanes].iter().map(|x| x.0).min().unwrap(), span[lane0..lane0 + lanes].iter().map(|x| x.1).max().unwrap());
                for j in a..=b {
                    let dots = dot16(&qt, &kv.key(j)[g * d..(g + 1) * d]);
                    for p in 0..lanes {
                        let (it, i) = (lane0 + p, items[lane0 + p]);
                        let (sa, sb) = span[it];
                        if j >= sa && j <= sb {
                            logits[it][j - sa] = dots[p] * scale + rel_bias(&bias[i * r..(i + 1) * r], pos[it], j);
                        }
                    }
                }
            }
            let mut es: Vec<Vec<f32>> = Vec::with_capacity(items.len());
            let mut zs: Vec<f32> = Vec::with_capacity(items.len());
            for (it, &i) in items.iter().enumerate() {
                let lg = &logits[it];
                let sink = sinks[i];
                let m = lg.iter().copied().fold(sink, f32::max);
                let e: Vec<f32> = lg.iter().map(|&s| (s - m).exp()).collect();
                let z = e.iter().sum::<f32>() + (sink - m).exp();
                if let Some(dg) = diag.filter(|dg| dg.wants(pos[it])) {
                    dg.record_head(pos[it], i % heads, &q[i * d..(i + 1) * d], lg, sink, m, &e, z, &bias[i * r..(i + 1) * r]);
                }
                es.push(e);
                zs.push(z);
            }
            drop(logits);
            let mut o = vec![0f32; items.len() * d];
            let mut ps = vec![0f32; KB];
            let mut j0 = lo;
            while j0 <= hi {
                let j1 = (j0 + KB - 1).min(hi);
                for (it, oi) in o.chunks_exact_mut(d).enumerate() {
                    let (a, b) = span[it];
                    let (ja, jb) = (j0.max(a), j1.min(b));
                    if ja > jb {
                        continue;
                    }
                    let w = &es[it][ja - a..=jb - a];
                    for (p, &x) in ps.iter_mut().zip(w) {
                        *p = x / zs[it];
                    }
                    accumulate_v(oi, &ps[..w.len()], kv, ja, g, d);
                }
                j0 = j1 + 1;
            }
            (items, o)
        })
        .collect();
    let mut out = vec![0f32; t * heads * d];
    for (items, o) in tiles {
        for (it, &i) in items.iter().enumerate() {
            out[i * d..(i + 1) * d].copy_from_slice(&o[it * d..(it + 1) * d]);
        }
    }
    out
}

/// mlx-lm `TopKRouter` / `expert_routing`: sigmoid scores, the top k of score + bias (ties to the
/// lower index), weights = score / (Σ + 1e-20) · route_scale. Returns (expert, weight) in rank order.
pub fn route(logits: &[f32], bias: &[f32], k: usize, route_scale: f32) -> Vec<(usize, f32)> {
    let score: Vec<f32> = logits
        .iter()
        .map(|&x| {
            let y = 1.0 / (1.0 + x.abs().exp());
            if x < 0.0 { y } else { 1.0 - y }
        })
        .collect();
    let mut biased: Vec<f32> = score.iter().zip(bias).map(|(s, b)| s + b).collect();
    let mut chosen = Vec::with_capacity(k);
    for _ in 0..k {
        let mut best = 0;
        for e in 1..biased.len() {
            if biased[e] > biased[best] {
                best = e;
            }
        }
        chosen.push(best);
        biased[best] = f32::NEG_INFINITY;
    }
    let mut total = 0f32;
    for &e in &chosen {
        total += score[e];
    }
    chosen.iter().map(|&e| (e, score[e] / (total + 1e-20) * route_scale)).collect()
}

/// Diagnostics: the routing weights of a given expert set, as `route` would weight it.
pub fn route_forced(logits: &[f32], experts: &[usize], route_scale: f32) -> Vec<(usize, f32)> {
    let score = |x: f32| {
        let y = 1.0 / (1.0 + x.abs().exp());
        if x < 0.0 { y } else { 1.0 - y }
    };
    let mut total = 0f32;
    for &e in experts {
        total += score(logits[e]);
    }
    experts.iter().map(|&e| (e, score(logits[e]) / (total + 1e-20) * route_scale)).collect()
}

/// mlx-lm `_softcapped_swiglu`: tanh(g / gc) · gc · sigmoid(g) · tanh(u / uc) · uc. Note the sigmoid
/// takes the UNcapped gate.
#[inline]
pub fn softcapped_swiglu(g: f32, u: f32, gc: f32, uc: f32) -> f32 {
    (g / gc).tanh() * gc * sigmoid(g) * ((u / uc).tanh() * uc)
}

/// The head's soft cap: tanh(x / cap) · cap.
#[inline]
pub fn softcap(x: f32, cap: f32) -> f32 {
    (x / cap).tanh() * cap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_is_exact_on_small_integers() {
        let a: Vec<f32> = (0..37).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..37).map(|i| (i % 5) as f32 - 2.0).collect();
        let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert_eq!(dot(&a, &b), want);
    }

    #[test]
    fn softcap_bounds_and_monotonic() {
        assert_eq!(softcap(0.0, 30.0), 0.0);
        assert!((softcap(1000.0, 30.0) - 30.0).abs() < 1e-5);
        assert!((softcap(-1000.0, 30.0) + 30.0).abs() < 1e-5);
        assert!((softcap(3.0, 30.0) - 30.0 * (0.1f32).tanh()).abs() < 1e-6);
        let xs: Vec<f32> = (-400..400).map(|i| i as f32 * 0.25).collect();
        for w in xs.windows(2) {
            assert!(softcap(w[0], 30.0) < softcap(w[1], 30.0));
        }
    }

    #[test]
    fn swiglu_uses_the_uncapped_gate_in_the_sigmoid() {
        let (g, u) = (10.0f32, 2.0f32);
        let want = (g / 4.0).tanh() * 4.0 * sigmoid(g) * ((u / 25.0).tanh() * 25.0);
        assert_eq!(softcapped_swiglu(g, u, 4.0, 25.0), want);
        assert!(softcapped_swiglu(g, u, 4.0, 25.0) > 3.9 * sigmoid(4.0) * 1.99);
    }

    #[test]
    fn the_attention_mask() {
        // Sliding window 4: a query at 10 sees 7..=10; full attention sees everything before it.
        assert_eq!(visible(10, Some(4)), 7..=10);
        assert_eq!(visible(2, Some(4)), 0..=2);
        assert_eq!(visible(10, None), 0..=10);
        assert_eq!(visible(0, Some(1024)), 0..=0);
        assert_eq!(visible(1023, Some(1024)).count(), 1024);
        assert_eq!(visible(5000, Some(1024)), 3977..=5000);
        // The bias table covers distances 0..R; beyond it the bias is 0 (full layers only).
        let table = [0.5, 0.25, 0.125];
        assert_eq!(rel_bias(&table, 9, 9), 0.5);
        assert_eq!(rel_bias(&table, 9, 7), 0.125);
        assert_eq!(rel_bias(&table, 9, 6), 0.0);
    }

    #[test]
    fn attention_with_a_sink_and_no_keys_but_one() {
        // One key, one head: weight = e^s / (e^s + e^sink), output = weight · v.
        let mut kv = KvCache::new(2, None);
        kv.append(&[1.0, 0.0], &[3.0, -1.0]);
        let q = [2.0f32, 0.0];
        let out = attention(&q, &kv, &[0.5], &[1.0], 0, 1, 1, 2, 1, None, false, None);
        let s = 2.0 * (2.0f32).powf(-0.5) + 0.5;
        let w = s.exp() / (s.exp() + 1.0f32.exp());
        assert!((out[0] - 3.0 * w).abs() < 1e-6 && (out[1] + w).abs() < 1e-6, "{out:?}");
    }

    struct Lcg(u64);
    impl Lcg {
        /// Uniform in [-a, a).
        fn f(&mut self, a: f32) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0) * a
        }
        fn v(&mut self, n: usize, a: f32) -> Vec<f32> {
            (0..n).map(|_| self.f(a)).collect()
        }
    }

    /// A KV cache of `n` positions and one chunk of `t` queries at its end (q, bias, sinks), keys
    /// clipped as the model clips them; `spread` sharpens the scores.
    #[allow(clippy::type_complexity)]
    fn random_attention(seed: u64, n: usize, t: usize, heads: usize, kv_heads: usize, d: usize, r: usize, window: Option<usize>, spread: f32) -> (KvCache, Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut g = Lcg(seed);
        let mut kv = KvCache::new(kv_heads * d, window);
        let mut k = g.v(n * kv_heads * d, 1.0);
        l2_clip(&mut k, d, None, 3.0, false);
        kv.append(&k, &g.v(n * kv_heads * d, 1.0));
        let q: Vec<f32> = g.v(t * heads * d, spread);
        (kv, q, g.v(t * heads * r, 1.0), g.v(t * heads, 2.0))
    }

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    /// `attention_tiled` against `attention`, bit for bit: one key, chunks of 1 to 37 queries, more
    /// keys than one key block, query blocks cut short, a sliding window, d with a `dot` tail.
    #[test]
    fn tiled_attention_is_bit_identical() {
        let (heads, kv_heads) = (6, 2);
        for (seed, (n, t, window, d, r)) in [
            (1, 1, None, 128, 8),
            (40, 40, None, 128, 8),
            (300, 37, None, 128, 32),
            (600, 17, None, 20, 8),
            (700, 20, Some(64), 128, 8),
            (700, 1, Some(64), 128, 8),
            (530, 33, Some(300), 16, 4),
        ]
        .into_iter()
        .enumerate()
        {
            let (kv, q, bias, sinks) = random_attention(seed as u64 + 3, n, t, heads, kv_heads, d, r, window, 4.0);
            let pos0 = n - t;
            let a = attention(&q, &kv, &bias, &sinks, pos0, heads, kv_heads, d, r, window, false, None);
            let b = attention_tiled(&q, &kv, &bias, &sinks, pos0, heads, kv_heads, d, r, window, None);
            assert!(a.iter().all(|x| x.is_finite()));
            assert_eq!(bits(&a), bits(&b), "n {n} t {t} window {window:?} d {d}");
        }
    }

    #[derive(Clone, Default)]
    struct Sink(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Sink {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// `diag: Some` gives the same output as `None`, bit for bit, in both loops, and its records are
    /// sane: the masses sum to 1, the oracle's set is the smallest, every skipped mass is within ε.
    #[test]
    fn the_attention_diagnostic_changes_no_output() {
        use super::super::attn_diag::{AttnDiag, EPS, SCHEMES};
        let (heads, kv_heads, d, r) = (6, 2, 128, 8);
        for (n, t, spread) in [(700, 24, 6.0), (333, 5, 1.0), (40, 7, 3.0)] {
            let (kv, q, bias, sinks) = random_attention(n as u64, n, t, heads, kv_heads, d, r, None, spread);
            let pos0 = n - t;
            let plain = attention(&q, &kv, &bias, &sinks, pos0, heads, kv_heads, d, r, None, false, None);
            for tiled in [false, true] {
                let sink = Sink::default();
                let dg = AttnDiag::new(Box::new(sink.clone()), "test", 1, n, n, 4, 3, 16, r, heads, kv_heads, d);
                let vd = dg.visit(0, 0, 0);
                let out = if tiled {
                    attention_tiled(&q, &kv, &bias, &sinks, pos0, heads, kv_heads, d, r, None, Some(&vd))
                } else {
                    attention(&q, &kv, &bias, &sinks, pos0, heads, kv_heads, d, r, None, false, Some(&vd))
                };
                assert_eq!(bits(&plain), bits(&out), "n {n} tiled {tiled}");
                let meta = dg.finish().unwrap();
                let sampled = (pos0..n).filter(|&p| dg.wants(p)).count();
                assert!(sampled > 0);
                assert_eq!(meta["head_records"], sampled * heads, "{meta}");
                assert_eq!(meta["group_records"], sampled * kv_heads);
                assert_eq!(meta["pending_left"], 0);
                let text = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
                let recs: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
                assert_eq!(recs.len(), sampled * (heads + kv_heads));
                for rec in recs.iter().filter(|x| x["t"] == "h") {
                    let m = |k: &str| rec[k].as_f64().unwrap();
                    assert!((m("sink") + m("near") + m("far") - 1.0).abs() < 1e-9, "{rec}");
                    let n = rec["n"].as_u64().unwrap() as f64;
                    for k in 0..2 {
                        let fo = rec["f"]["oracle"][k].as_f64().unwrap();
                        assert!(fo >= (n.min(r as f64)) / n && fo <= 1.0);
                        for s in SCHEMES {
                            assert!(rec["f"][s][k].as_f64().unwrap() >= fo - 1e-12, "{s} {rec}");
                            assert!(rec["skip"][s][k].as_f64().unwrap() <= EPS[k], "{s} {rec}");
                        }
                    }
                    let c: Vec<u64> = rec["c"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                    assert!(c.windows(2).all(|w| w[0] <= w[1]) && c[3] as f64 <= n);
                    assert_eq!(rec["hist"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).sum::<u64>() as f64, n);
                }
                for rec in recs.iter().filter(|x| x["t"] == "g") {
                    for s in ["oracle", "k8"] {
                        for k in 0..2 {
                            let (u, mx, sm) = (rec["union"][s][k].as_u64().unwrap(), rec["max"][s][k].as_u64().unwrap(), rec["sum"][s][k].as_u64().unwrap());
                            assert!(mx <= u && u <= sm, "{rec}");
                        }
                    }
                }
                // With sharp scores and 700 keys, some far keys are skipped.
                if n == 700 {
                    assert!(recs.iter().any(|x| x["t"] == "h" && x["f"]["oracle"][0].as_f64().unwrap() < 1.0));
                }
            }
        }
    }

    #[test]
    fn kv_trim_keeps_what_the_window_needs() {
        let mut kv = KvCache::new(1, Some(4));
        for p in 0..20 {
            kv.append(&[p as f32], &[p as f32]);
            kv.trim();
            let next = kv.next_pos();
            assert_eq!(next, p + 1);
            // The next query (at p + 1) sees p − 2 ..= p + 1.
            for j in visible(p + 1, Some(4)) {
                if j <= p {
                    assert_eq!(kv.key(j), &[j as f32]);
                }
            }
            assert!(kv.len <= 8);
        }
    }

    #[test]
    fn routing_top_k_ties_and_weights() {
        let logits = [0.0f32, 2.0, -1.0, 2.0, 1.0];
        let bias = [0.0f32; 5];
        let r = route(&logits, &bias, 3, 8.0);
        let ids: Vec<usize> = r.iter().map(|x| x.0).collect();
        assert_eq!(ids, [1, 3, 4]); // the tie between 1 and 3 goes to the lower index first
        let s: f32 = r.iter().map(|x| x.1).sum();
        assert!((s - 8.0).abs() < 1e-5);
        // The bias picks the experts but does not enter the weights.
        let r = route(&logits, &[0.0, 0.0, 5.0, 0.0, 0.0], 1, 1.0);
        assert_eq!(r[0].0, 2);
        assert!((r[0].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn short_conv_is_causal_and_keeps_state() {
        // c = 1, K = 4, taps [1, 2, 3, 4]: y_t = (x_{t-3} + 2 x_{t-2} + 3 x_{t-1} + 4 x_t + x_t) / sqrt(5).
        let w = [1.0f32, 2.0, 3.0, 4.0];
        let mut st = vec![0f32; 3];
        let y = short_conv(&[1.0, 0.0, 0.0, 0.0, 0.0], &mut st, &w, 1, 4, false);
        let r5 = 5f32.sqrt();
        assert_eq!(y, [5.0 / r5, 3.0 / r5, 2.0 / r5, 1.0 / r5, 0.0]);
        // Split the same input in two calls: same result.
        let mut st = vec![0f32; 3];
        let mut y2 = short_conv(&[1.0, 0.0], &mut st, &w, 1, 4, false);
        y2.extend(short_conv(&[0.0, 0.0, 0.0], &mut st, &w, 1, 4, false));
        assert_eq!(y, y2);
    }

    #[test]
    fn half_rounding() {
        assert_eq!(round_f16(1.0), 1.0);
        assert_eq!(round_f16(1.0 + 1.0 / 2048.0), 1.0); // the tie goes to even
        assert_eq!(round_f16(1.0 + 3.0 / 2048.0), 1.0 + 2.0 / 1024.0);
        assert_eq!(round_f16(65504.0), 65504.0);
        assert_eq!(round_f16(70000.0), f32::INFINITY);
        assert_eq!(round_f16(2f32.powi(-24)), 2f32.powi(-24)); // smallest subnormal half
        assert_eq!(round_f16(2f32.powi(-26)), 0.0);
        assert_eq!(round_f16(3.0 * 2f32.powi(-25)), 2f32.powi(-23)); // 1.5 quanta rounds to 2
        assert_eq!(round_f16(-0.1), -0.0999755859375);
    }

    #[test]
    fn l2_clip_only_shrinks() {
        let mut x = [3.0f32, 4.0, 0.3, 0.4];
        l2_clip(&mut x, 2, None, 1.0, false);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
        assert_eq!(&x[2..], &[0.3, 0.4]);
    }
}
