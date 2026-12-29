//! R2: the reference's matrix products with AVX-512, for Linux x86-64 builds (`.cargo/config.toml`'s
//! `target-cpu=native` on Linux x86-64). `ops::matmul`, `ops::matmul_expert` and `Reference::logits`
//! call these under `cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature =
//! "ref-portable")))`; every other build (the Mac's, and `--features ref-portable` here) runs today's
//! `ops::matmul_rows` path unchanged.
//!
//! Bit for bit the same as `matmul_rows` with `Bf16Mat::row_to_f32` or `ExpertMat::decode_row`, by
//! construction:
//! - every weight is the f32 the row decoders write: the BF16 pattern shifted up 16 bits; NVFP4
//!   `E2M1[code] · (e4m3(scale) · (g / 2688))` (the scale formed once per 16 as `decode_nvfp4_row`
//!   forms it, then the same one multiplication); MXFP8 `e4m3(value) · e8m0(scale)` (the E4M3 value
//!   built from its bits exactly, `e4m3x16`, then the same one multiplication);
//! - every (row, token) result is `ops::dot` of that row and that token: sixteen running sums by
//!   fused multiply-add over the chunks of 16 in ascending order (the sixteen lanes of one register
//!   are dot's sixteen sums), the same pairwise tree (8, 4, 2, 1), then the tail summed alone by
//!   fused multiply-add from 0 and added last.
//!
//! What changes is only what runs beside what: one token (decode) decodes several rows' weights in
//! registers and dots them in one pass over the chunks, with no row buffer, and prefetches the next
//! rows' bytes (the hardware alone holds a thread at about 6 GB/s on the mapped weights, 37 GB/s with
//! a software prefetch (`serve --bandwidth`); several tokens (prefill) decode
//! four rows into a buffer and dot them with four tokens at a time. Tested against `matmul_rows` on
//! random data below, and on the tiny models' logits in `forward`'s tests.

use std::arch::x86_64::*;
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::formats::{E2M1, bf16_to_f32, e8m0_to_f32};

use super::weights::{Bf16Mat, ExpertFormat, ExpertMat};

/// The rows of one weight matrix, read 16 values at a time.
trait Rows: Sync {
    /// Rows a one-token pass reads at once (and so how far ahead the next group's prefetch runs): four
    /// expert rows (1-9 KB), two BF16 rows (9-12 KB; four read 2-3 % slower on Linux x86-64 AVX-512, also with
    /// the prefetch to L2).
    const GROUP: usize = 4;
    fn cols(&self) -> usize;
    /// Where row r's values and its scales start (pointers only: never read past the matrix), for
    /// the prefetch; bytes of one row's values and of one row's scales (0: none).
    fn row_at(&self, r: usize) -> (*const u8, *const u8);
    fn row_bytes(&self) -> (usize, usize);
    /// Values 16c .. 16c + 16 of row r, the f32s the reference's row decoder writes there.
    /// SAFETY: r is a row of the matrix and 16c + 16 <= cols.
    unsafe fn chunk(&self, r: usize, c: usize) -> __m512;
    /// Value e of row r (the tail past the last whole chunk; only BF16 rows have one).
    fn value(&self, r: usize, e: usize) -> f32;
}

struct Bf16Rows<'a> {
    data: &'a [u16],
    cols: usize,
}

impl Rows for Bf16Rows<'_> {
    const GROUP: usize = 2;
    fn cols(&self) -> usize {
        self.cols
    }
    fn row_at(&self, r: usize) -> (*const u8, *const u8) {
        (self.data.as_ptr().wrapping_add(r * self.cols) as *const u8, std::ptr::null())
    }
    fn row_bytes(&self) -> (usize, usize) {
        (2 * self.cols, 0)
    }
    #[inline(always)]
    unsafe fn chunk(&self, r: usize, c: usize) -> __m512 {
        // SAFETY: (the caller's) the 16 u16 at r · cols + 16c are inside the row.
        unsafe {
            let p = self.data.as_ptr().add(r * self.cols + c * 16) as *const __m256i;
            _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(p))))
        }
    }
    fn value(&self, r: usize, e: usize) -> f32 {
        bf16_to_f32(self.data[r * self.cols + e])
    }
}

/// One expert's NVFP4 rows: two E2M1 codes a byte (element 2j in the low nibble), an E4M3 scale per
/// 16, the expert's tensor scale g.
struct Nvfp4Rows<'a> {
    codes: &'a [u8],
    scales: &'a [u8],
    /// g / 2688, as `decode_nvfp4_row` forms it.
    gs: f32,
    e4m3: &'a [f32; 256],
    cols: usize,
    lut: __m512,
}

impl Rows for Nvfp4Rows<'_> {
    fn cols(&self) -> usize {
        self.cols
    }
    fn row_at(&self, r: usize) -> (*const u8, *const u8) {
        (self.codes.as_ptr().wrapping_add(r * self.cols / 2), self.scales.as_ptr().wrapping_add(r * self.cols / 16))
    }
    fn row_bytes(&self) -> (usize, usize) {
        (self.cols / 2, self.cols / 16)
    }
    #[inline(always)]
    unsafe fn chunk(&self, r: usize, c: usize) -> __m512 {
        // SAFETY: (the caller's) block c of row r: 8 code bytes and one scale byte inside the expert.
        unsafe {
            let scale = *self.e4m3.get_unchecked(*self.scales.get_unchecked(r * (self.cols / 16) + c) as usize) * self.gs;
            let b = _mm_loadl_epi64(self.codes.as_ptr().add(r * (self.cols / 2) + c * 8) as *const __m128i);
            let m = _mm_set1_epi8(0x0F);
            let nib = _mm_unpacklo_epi8(_mm_and_si128(b, m), _mm_and_si128(_mm_srli_epi16::<4>(b), m));
            _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_cvtepu8_epi32(nib), self.lut), _mm512_set1_ps(scale))
        }
    }
    fn value(&self, _: usize, _: usize) -> f32 {
        unreachable!("NVFP4 rows are whole blocks of 16")
    }
}

/// One expert's MXFP8 rows: E4M3 values, an E8M0 scale per 32.
struct Mxfp8Rows<'a> {
    values: &'a [u8],
    scales: &'a [u8],
    e8m0: &'a [f32; 256],
    cols: usize,
}

impl Rows for Mxfp8Rows<'_> {
    fn cols(&self) -> usize {
        self.cols
    }
    fn row_at(&self, r: usize) -> (*const u8, *const u8) {
        (self.values.as_ptr().wrapping_add(r * self.cols), self.scales.as_ptr().wrapping_add(r * self.cols / 32))
    }
    fn row_bytes(&self) -> (usize, usize) {
        (self.cols, self.cols / 32)
    }
    #[inline(always)]
    unsafe fn chunk(&self, r: usize, c: usize) -> __m512 {
        // SAFETY: (the caller's) 16 values of row r and their block's scale, inside the expert.
        unsafe {
            let scale = *self.e8m0.get_unchecked(*self.scales.get_unchecked(r * (self.cols / 32) + c / 2) as usize);
            let b = _mm_loadu_si128(self.values.as_ptr().add(r * self.cols + c * 16) as *const __m128i);
            _mm512_mul_ps(e4m3x16(b), _mm512_set1_ps(scale))
        }
    }
    fn value(&self, _: usize, _: usize) -> f32 {
        unreachable!("MXFP8 rows are whole blocks of 32")
    }
}

/// Rows already decoded to f32 (a prefill task's buffer).
struct F32Rows<'a> {
    buf: &'a [f32],
    cols: usize,
}

impl Rows for F32Rows<'_> {
    fn cols(&self) -> usize {
        self.cols
    }
    fn row_at(&self, r: usize) -> (*const u8, *const u8) {
        (self.buf.as_ptr().wrapping_add(r * self.cols) as *const u8, std::ptr::null())
    }
    fn row_bytes(&self) -> (usize, usize) {
        (4 * self.cols, 0)
    }
    #[inline(always)]
    unsafe fn chunk(&self, r: usize, c: usize) -> __m512 {
        // SAFETY: (the caller's) 16 f32 inside row r of the buffer.
        unsafe { _mm512_loadu_ps(self.buf.as_ptr().add(r * self.cols + c * 16)) }
    }
    fn value(&self, r: usize, e: usize) -> f32 {
        self.buf[r * self.cols + e]
    }
}

/// 16 E4M3 bytes → their f32s, exactly `formats::e4m3_to_f32`: the 7 magnitude bits placed at the top
/// of an f32's exponent and mantissa (bits << 20) and scaled by 2^120 (exact: a normal E4M3 becomes
/// 2^(e − 7) · (1 + m/8), a subnormal one, an f32 subnormal times 2^120, m · 2^-9), the sign bit set
/// as `sign * mag` sets it, and S.1111.111 the f32 NaN `e4m3_to_f32` returns (0x7FC00000, either sign).
#[inline(always)]
unsafe fn e4m3x16(b: __m128i) -> __m512 {
    // SAFETY: register operations only; the build enables avx512f.
    unsafe {
        let v = _mm512_cvtepu8_epi32(b);
        let mag = _mm512_and_si512(v, _mm512_set1_epi32(0x7F));
        let f = _mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32::<20>(mag)), _mm512_set1_ps(f32::from_bits((127 + 120) << 23)));
        let sign = _mm512_slli_epi32::<24>(_mm512_and_si512(v, _mm512_set1_epi32(0x80)));
        let f = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(f), sign));
        let nan = _mm512_cmpeq_epi32_mask(mag, _mm512_set1_epi32(0x7F));
        _mm512_mask_blend_ps(nan, f, _mm512_castsi512_ps(_mm512_set1_epi32(f32::NAN.to_bits() as i32)))
    }
}

fn e8m0_table() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| e8m0_to_f32(i as u8)))
}

/// `dot`'s pairwise tree over the sixteen lane sums (lane l += lane l + w for w = 8, 4, 2, 1), then
/// + the tail.
#[inline(always)]
unsafe fn finish(v: __m512, tail: f32) -> f32 {
    // SAFETY: register operations only; the build enables avx512f.
    unsafe {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)));
        let y = _mm256_add_ps(lo, hi);
        let x = _mm_add_ps(_mm256_castps256_ps128(y), _mm256_extractf128_ps::<1>(y));
        let x = _mm_add_ps(x, _mm_movehl_ps(x, x));
        let x = _mm_add_ss(x, _mm_shuffle_ps::<0b01>(x, x));
        _mm_cvtss_f32(x) + tail
    }
}

#[inline(always)]
fn prefetch(p: *const u8) {
    // SAFETY: a hint; it reads nothing and never faults.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(p as *const i8) };
}

/// Prefetch rows r0 .. r0 + n of `s` (values and scales) at once: a task's first group.
#[inline(always)]
fn prefetch_rows<S: Rows>(s: &S, r0: usize, n: usize) {
    let (vb, sb) = s.row_bytes();
    let (pv, ps) = s.row_at(r0);
    for o in (0..n * vb).step_by(64) {
        prefetch(pv.wrapping_add(o));
    }
    for o in (0..n * sb).step_by(64) {
        prefetch(ps.wrapping_add(o));
    }
}

/// One token: rows r0 .. r0 + R of `s` dotted with x, in one pass over the chunks, while the next R
/// rows' values (and, at the start, their scales) are prefetched in step.
#[inline(always)]
fn dot_rows<S: Rows, const R: usize>(s: &S, r0: usize, x: &[f32], out: &mut [f32]) {
    let cols = s.cols();
    let n16 = cols / 16;
    let (vb, sb) = s.row_bytes();
    let (pv, ps) = s.row_at(r0 + R);
    if sb > 0 {
        for o in (0..R * sb).step_by(64) {
            prefetch(ps.wrapping_add(o));
        }
    }
    let step = R * vb / n16.max(1);
    let mut line = 0;
    // SAFETY: rows r0 .. r0 + R exist (the callers) and c < n16, so every chunk is inside its row and
    // every x load inside x (cols values).
    unsafe {
        let mut acc = [_mm512_setzero_ps(); R];
        for c in 0..n16 {
            let xv = _mm512_loadu_ps(x.as_ptr().add(c * 16));
            for (i, a) in acc.iter_mut().enumerate() {
                *a = _mm512_fmadd_ps(s.chunk(r0 + i, c), xv, *a);
            }
            while line < (c + 1) * step {
                prefetch(pv.wrapping_add(line));
                line += 64;
            }
        }
        for (i, a) in acc.iter().enumerate() {
            let mut tail = 0f32;
            for (e, &xe) in x.iter().enumerate().skip(n16 * 16) {
                tail = s.value(r0 + i, e).mul_add(xe, tail);
            }
            out[i] = finish(*a, tail);
        }
    }
}

/// R rows (of a decoded buffer) × T tokens (x rows k0 ..) at once, each (row, token) its own `dot`;
/// results to out[(r0 + i) · t + k0 + j].
#[inline(always)]
fn dot_block<const R: usize, const T: usize>(b: &F32Rows, x: &[f32], k0: usize, out: &mut [f32], r0: usize, t: usize) {
    let cols = b.cols;
    let n16 = cols / 16;
    // SAFETY: rows 0 .. R of the buffer and tokens k0 .. k0 + T of x exist (the caller), c < n16.
    unsafe {
        let mut acc = [[_mm512_setzero_ps(); T]; R];
        for c in 0..n16 {
            let xv: [__m512; T] = std::array::from_fn(|j| _mm512_loadu_ps(x.as_ptr().add((k0 + j) * cols + c * 16)));
            for (i, ai) in acc.iter_mut().enumerate() {
                let w = b.chunk(i, c);
                for (a, &xj) in ai.iter_mut().zip(&xv) {
                    *a = _mm512_fmadd_ps(w, xj, *a);
                }
            }
        }
        for (i, ai) in acc.iter().enumerate() {
            for (j, a) in ai.iter().enumerate() {
                let xk = &x[(k0 + j) * cols..(k0 + j + 1) * cols];
                let mut tail = 0f32;
                for e in n16 * 16..cols {
                    tail = b.value(i, e).mul_add(xk[e], tail);
                }
                out[(r0 + i) * t + k0 + j] = finish(*a, tail);
            }
        }
    }
}

fn rows_per_task(rows: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    rows.div_ceil(threads * 16).max(4).next_multiple_of(4)
}

/// Tokens a prefill task runs against one decoded group of rows before the next group (x's rows for
/// them stay in the core's L2).
const TOKEN_TILE: usize = 64;

/// y = x · Wᵀ for t tokens and rows 0 .. rows of `s`: `matmul_rows`'s result, bit for bit.
fn matmul<S: Rows>(s: &S, rows: usize, x: &[f32], t: usize) -> Vec<f32> {
    let cols = s.cols();
    assert_eq!(x.len(), t * cols, "x is t × cols");
    let chunk = rows_per_task(rows);
    if t == 1 {
        // One token: tasks of at least 16 rows (each prefetches its first group, then the next group as it
        // goes); a matrix of at most 2^19 weights (the routers, the controllers, the sinks, the dynamic
        // convolutions' projections: 0.1-0.6 MB) on the calling thread, which reads it faster than
        // the pool's fork and join take.
        let gemv = |r0: usize, out: &mut [f32]| {
            prefetch_rows(s, r0, out.len().min(S::GROUP));
            let mut r = 0;
            if S::GROUP == 2 {
                while r + 2 <= out.len() {
                    dot_rows::<S, 2>(s, r0 + r, x, &mut out[r..r + 2]);
                    r += 2;
                }
            }
            while r + 4 <= out.len() {
                dot_rows::<S, 4>(s, r0 + r, x, &mut out[r..r + 4]);
                r += 4;
            }
            while r < out.len() {
                dot_rows::<S, 1>(s, r0 + r, x, &mut out[r..r + 1]);
                r += 1;
            }
        };
        let mut y = vec![0f32; rows];
        if rows * cols <= 1 << 19 {
            gemv(0, &mut y);
            return y;
        }
        // Tasks of about 256 KB of weights (a few microseconds each; 64 KB to 512 KB read alike), but at
        // least two a thread.
        let (vb, sb) = s.row_bytes();
        let threads = rayon::current_num_threads().max(1);
        let task = ((256 << 10) / (vb + sb)).min(rows.div_ceil(2 * threads)).max(16).next_multiple_of(4);
        y.par_chunks_mut(task).enumerate().for_each(|(ci, out)| gemv(ci * task, out));
        return y;
    }
    let n16 = cols / 16;
    let mut yt = vec![0f32; rows * t];
    yt.par_chunks_mut(chunk * t).enumerate().for_each(|(ci, out)| {
        let r0 = ci * chunk;
        let nr = out.len() / t;
        let mut buf = vec![0f32; 4 * cols];
        for k1 in (0..t).step_by(TOKEN_TILE) {
            let k2 = (k1 + TOKEN_TILE).min(t);
            for g0 in (0..nr).step_by(4) {
                let g = (nr - g0).min(4);
                for i in 0..g {
                    let row = &mut buf[i * cols..(i + 1) * cols];
                    // SAFETY: row r0 + g0 + i of the matrix, its whole chunks, into its buffer row.
                    unsafe {
                        for c in 0..n16 {
                            _mm512_storeu_ps(row.as_mut_ptr().add(c * 16), s.chunk(r0 + g0 + i, c));
                        }
                    }
                    for (e, v) in row.iter_mut().enumerate().skip(n16 * 16) {
                        *v = s.value(r0 + g0 + i, e);
                    }
                }
                let b = F32Rows { buf: &buf, cols };
                let mut k = k1;
                while k < k2 {
                    let tb = (k2 - k).min(4);
                    match (g, tb) {
                        (4, 4) => dot_block::<4, 4>(&b, x, k, out, g0, t),
                        (4, 3) => dot_block::<4, 3>(&b, x, k, out, g0, t),
                        (4, 2) => dot_block::<4, 2>(&b, x, k, out, g0, t),
                        (4, 1) => dot_block::<4, 1>(&b, x, k, out, g0, t),
                        (3, 4) => dot_block::<3, 4>(&b, x, k, out, g0, t),
                        (3, 3) => dot_block::<3, 3>(&b, x, k, out, g0, t),
                        (3, 2) => dot_block::<3, 2>(&b, x, k, out, g0, t),
                        (3, 1) => dot_block::<3, 1>(&b, x, k, out, g0, t),
                        (2, 4) => dot_block::<2, 4>(&b, x, k, out, g0, t),
                        (2, 3) => dot_block::<2, 3>(&b, x, k, out, g0, t),
                        (2, 2) => dot_block::<2, 2>(&b, x, k, out, g0, t),
                        (2, 1) => dot_block::<2, 1>(&b, x, k, out, g0, t),
                        (1, 4) => dot_block::<1, 4>(&b, x, k, out, g0, t),
                        (1, 3) => dot_block::<1, 3>(&b, x, k, out, g0, t),
                        (1, 2) => dot_block::<1, 2>(&b, x, k, out, g0, t),
                        _ => dot_block::<1, 1>(&b, x, k, out, g0, t),
                    }
                    k += tb;
                }
            }
        }
    });
    let mut y = vec![0f32; t * rows];
    for r in 0..rows {
        for k in 0..t {
            y[k * rows + r] = yt[r * t + k];
        }
    }
    y
}

/// `ops::matmul` (and the head's `matmul_rows` over its first `rows` rows) for a BF16 matrix.
pub fn bf16(w: &Bf16Mat, rows: usize, x: &[f32], t: usize) -> Vec<f32> {
    assert!(rows <= w.rows && w.data.len() >= rows * w.cols);
    matmul(&Bf16Rows { data: &w.data[..rows * w.cols], cols: w.cols }, rows, x, t)
}

/// `ops::matmul_expert`: expert e's matrix.
pub fn expert(w: &ExpertMat, e: usize, x: &[f32], t: usize, e4m3: &[f32; 256]) -> Vec<f32> {
    let n = w.rows * w.cols;
    match w.format {
        ExpertFormat::Nvfp4 => {
            assert!(w.cols % 16 == 0);
            let (codes, scales) = (&w.data[e * n / 2..(e + 1) * n / 2], &w.scales[e * n / 16..(e + 1) * n / 16]);
            // SAFETY: the build enables avx512f; E2M1 holds 16 f32.
            let lut = unsafe { _mm512_loadu_ps(E2M1.as_ptr()) };
            matmul(&Nvfp4Rows { codes, scales, gs: w.global[e] / 2688.0f32, e4m3, cols: w.cols, lut }, w.rows, x, t)
        }
        ExpertFormat::Mxfp8 => {
            assert!(w.cols % 32 == 0);
            let (values, scales) = (&w.data[e * n..(e + 1) * n], &w.scales[e * n / 32..(e + 1) * n / 32]);
            matmul(&Mxfp8Rows { values, scales, e8m0: e8m0_table(), cols: w.cols }, w.rows, x, t)
        }
    }
}

/// `ops::bias_table` (the relative bias of each query and head: its d_rel values · proj, d_rel × R),
/// sixteen distances at a time: each lane's sum is the scalar one, Σ_j by fused multiply-add from 0 in
/// ascending j; distances past the last 16 as before.
pub fn bias_table(r: &[f32], proj: &[f32], drel: usize, rl: usize, round: bool) -> Vec<f32> {
    assert!(proj.len() >= drel * rl);
    let mut bias = vec![0f32; r.len() / drel * rl];
    bias.par_chunks_mut(rl).enumerate().with_min_len(4).for_each(|(i, b)| {
        let rr = &r[i * drel..(i + 1) * drel];
        let n16 = rl / 16 * 16;
        for x0 in (0..n16).step_by(16) {
            // SAFETY: the build enables avx512f; x0 + 16 <= rl, so every load is inside proj's row j and the
            // store inside b.
            unsafe {
                let mut s = _mm512_setzero_ps();
                for (j, &rj) in rr.iter().enumerate() {
                    s = _mm512_fmadd_ps(_mm512_set1_ps(rj), _mm512_loadu_ps(proj.as_ptr().add(j * rl + x0)), s);
                }
                _mm512_storeu_ps(b.as_mut_ptr().add(x0), s);
            }
        }
        for (x, bx) in b.iter_mut().enumerate().skip(n16) {
            let mut s = 0f32;
            for j in 0..drel {
                s = rr[j].mul_add(proj[j * rl + x], s);
            }
            *bx = s;
        }
        super::ops::rb(round, b);
    });
    bias
}

#[cfg(test)]
mod tests {
    use super::super::ops::matmul_rows;
    use super::*;
    use crate::formats::e4m3_table;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self, a: f32) -> f32 {
            (self.next() as f32 / (1u64 << 31) as f32 * 2.0 - 1.0) * a
        }
    }

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    /// Results that differ: by bits, except that two NaNs are the same result. (Rust leaves the sign
    /// and payload of a NaN that arithmetic produces unspecified, and x86 picks between two NaN operands
    /// by the position the compiler gave them in the instruction, so no build defines those bits; every
    /// other value, infinities and signed zeros included, must match exactly.) Also: how many NaNs.
    fn differ(want: &[f32], got: &[f32]) -> (Vec<(usize, u32, u32)>, usize) {
        assert_eq!(want.len(), got.len());
        let bad = want.iter().zip(got).enumerate().filter(|(_, (a, b))| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan())).map(|(i, (a, b))| (i, a.to_bits(), b.to_bits())).take(4).collect();
        (bad, want.iter().filter(|a| a.is_nan()).count())
    }

    #[test]
    fn e4m3_from_bits_is_the_table_over_all_256_codes() {
        let t = e4m3_table();
        for b0 in (0..256).step_by(16) {
            let bytes: [u8; 16] = std::array::from_fn(|i| (b0 + i) as u8);
            let mut out = [0f32; 16];
            // SAFETY: the build enables avx512f; 16 bytes in, 16 f32 out.
            unsafe { _mm512_storeu_ps(out.as_mut_ptr(), e4m3x16(_mm_loadu_si128(bytes.as_ptr() as *const __m128i))) };
            for (i, v) in out.iter().enumerate() {
                assert_eq!(v.to_bits(), t[b0 + i].to_bits(), "code {:#04x}", b0 + i);
            }
        }
    }

    #[test]
    fn the_pairwise_tree_is_dots() {
        let mut g = Lcg(5);
        for _ in 0..200 {
            let a: Vec<f32> = (0..16).map(|_| g.f(3.0)).collect();
            let one = vec![1f32; 16];
            let tail = g.f(1.0);
            // dot(a, 1) with 16 values: each lane's sum is a[l] exactly (fma(a, 1, 0)); then the tree.
            let want = super::super::ops::dot(&a, &one) + tail;
            // SAFETY: the build enables avx512f.
            let got = unsafe { finish(_mm512_loadu_ps(a.as_ptr()), tail) };
            assert_eq!(want.to_bits(), got.to_bits());
        }
    }

    /// BF16 matrices of every shape class the model and the tiny models use (rows not a multiple of 4,
    /// cols with a tail, one token and several, token tiles cut short), with random bit patterns that
    /// include subnormals, zeros of both signs, infinities and NaNs in some rows.
    #[test]
    fn bf16_matmul_is_matmul_rows_bit_for_bit() {
        let mut g = Lcg(11);
        for &(rows, cols) in &[(1, 16), (3, 8), (4, 24), (5, 64), (9, 100), (24, 2304), (37, 64), (64, 4608), (130, 2304), (7, 3072)] {
            for &t in &[1usize, 2, 3, 4, 5, 7, 8, 17, 64, 65, 130] {
                if rows * cols * t > 6_000_000 {
                    continue;
                }
                let data: Vec<u16> = (0..rows * cols)
                    .map(|i| {
                        let u = g.next() as u16;
                        // Mostly ordinary magnitudes (exponent 0x70-0x8F), some of everything.
                        if i % 97 == 0 { u } else { (u & 0x807F) | (((0x70 + (u >> 8) % 32) as u16) << 7) }
                    })
                    .collect();
                let x: Vec<f32> = (0..t * cols).map(|_| g.f(2.0)).collect();
                let w = Bf16Mat { data: &data, rows, cols };
                let want = matmul_rows(rows, cols, &x, t, |r, buf| w.row_to_f32(r, buf));
                let got = bf16(&w, rows, &x, t);
                let (bad, _) = differ(&want, &got);
                assert!(bad.is_empty(), "rows {rows} cols {cols} t {t}: e.g. {bad:x?}");
                if rows > 1 {
                    let got = bf16(&w, rows - 1, &x, t);
                    let want = matmul_rows(rows - 1, cols, &x, t, |r, buf| w.row_to_f32(r, buf));
                    assert!(differ(&want, &got).0.is_empty(), "the first {} rows", rows - 1);
                }
                // The same matrix with only ordinary values: every result finite, by bits.
                let tame: Vec<u16> = data.iter().map(|&u| (u & 0x807F) | (((0x70 + (u >> 8) % 32) as u16) << 7)).collect();
                let w = Bf16Mat { data: &tame, rows, cols };
                let want = matmul_rows(rows, cols, &x, t, |r, buf| w.row_to_f32(r, buf));
                assert!(want.iter().all(|v| v.is_finite()));
                assert_eq!(bits(&want), bits(&bf16(&w, rows, &x, t)), "tame rows {rows} cols {cols} t {t}");
            }
        }
    }

    /// The model's BF16 matrices at one token (and two), ordinary values: q and the attention gate, k
    /// and v, r, o (the pool's one-token tasks); the router, the sinks, the dynamic convolutions'
    /// projection, the controller's down and its forget and gain (at most 2^19 weights: the calling
    /// thread); and a head-like matrix read over fewer rows than it holds (the head's 200058 of 201024).
    /// Every result finite, by bits.
    #[test]
    fn one_token_bf16_at_the_models_shapes() {
        let mut g = Lcg(53);
        // (rows read, cols, rows held)
        for &(rows, cols, held) in &[(3072, 2304, 3072), (1024, 2304, 1024), (384, 2304, 384), (2304, 3072, 2304), (128, 2304, 128), (24, 2304, 24), (32, 2304, 32), (64, 4608, 64), (2304, 64, 2304), (19931, 2304, 20000)] {
            let data: Vec<u16> = (0..held * cols)
                .map(|_| {
                    let u = g.next() as u16;
                    (u & 0x807F) | (((0x70 + (u >> 8) % 32) as u16) << 7)
                })
                .collect();
            let w = Bf16Mat { data: &data, rows: held, cols };
            for t in [1usize, 2] {
                let x: Vec<f32> = (0..t * cols).map(|_| g.f(2.0)).collect();
                let want = matmul_rows(rows, cols, &x, t, |r, buf| w.row_to_f32(r, buf));
                let got = bf16(&w, rows, &x, t);
                assert!(want.iter().all(|v| v.is_finite()), "rows {rows} of {held} cols {cols} t {t}: not finite");
                let (bad, _) = differ(&want, &got);
                assert!(bad.is_empty(), "rows {rows} of {held} cols {cols} t {t}: e.g. {bad:x?}");
                assert_eq!(bits(&want), bits(&got), "rows {rows} of {held} cols {cols} t {t}");
            }
        }
    }

    /// Expert matrices, NVFP4 and MXFP8, at the model's shapes and smaller: every code byte occurs,
    /// several experts, one and several tokens. `wild`: every scale byte now and then (NaN, zero,
    /// subnormal and huge scales) and tensor scales from tiny to huge, so some results overflow or are
    /// NaN; otherwise the model's kind of scales and every result is finite and must match by bits.
    #[test]
    fn expert_matmul_is_matmul_rows_bit_for_bit() {
        let e4 = e4m3_table();
        let mut g = Lcg(23);
        let mut nans = 0;
        for wild in [false, true] {
            for format in [ExpertFormat::Nvfp4, ExpertFormat::Mxfp8] {
                for &(rows, cols) in &[(1, 32), (4, 64), (7, 32), (9, 1152), (12, 2304), (33, 64), (2304, 1152), (5, 2304)] {
                    for &t in &[1usize, 2, 3, 4, 5, 9, 16, 33] {
                        let ne = 3;
                        if rows * cols * t > 12_000_000 {
                            continue;
                        }
                        let (nb, ns) = if format == ExpertFormat::Nvfp4 { (cols / 2, cols / 16) } else { (cols, cols / 32) };
                        // Every code byte; but MXFP8's two NaN codes (S.1111.111) only when wild.
                        let data: Vec<u8> = (0..ne * rows * nb).map(|_| g.next() as u8).map(|b| if !wild && format == ExpertFormat::Mxfp8 && b & 0x7F == 0x7F { b ^ 1 } else { b }).collect();
                        // Ordinary scales: NVFP4 E4M3 0x28-0x47 (0.125-1.75 before g / 2688), MXFP8 E8M0 112-127.
                        let scales: Vec<u8> = (0..ne * rows * ns)
                            .map(|i| {
                                let u = g.next() as u8;
                                if wild && i % 13 == 0 { u } else if format == ExpertFormat::Nvfp4 { 0x28 + u % 32 } else { 112 + u % 16 }
                            })
                            .collect();
                        let global = if wild { vec![3.0e-38f32, 0.62, 1.0e30] } else { vec![0.62f32, 1.4, 0.07] };
                        let w = ExpertMat { format, data: &data, scales: &scales, rows, cols, global };
                        let x: Vec<f32> = (0..t * cols).map(|_| g.f(2.0)).collect();
                        for e in 0..ne {
                            let want = matmul_rows(rows, cols, &x, t, |r, buf| w.decode_row(e, r, buf, &e4));
                            let got = expert(&w, e, &x, t, &e4);
                            let (bad, n) = differ(&want, &got);
                            assert!(bad.is_empty(), "{format:?} wild {wild} rows {rows} cols {cols} t {t} expert {e}: e.g. {bad:x?}");
                            if !wild {
                                assert!(want.iter().all(|v| v.is_finite()));
                                assert_eq!(bits(&want), bits(&got));
                            }
                            nans += n;
                        }
                    }
                }
            }
        }
        assert!(nans > 0, "the wild scales should make some results NaN");
    }

    /// Expert matrices at the model's shapes, w13 (2304 × 2304) and w2 (2304 × 1152), NVFP4 and MXFP8:
    /// the second of two experts (its data and scales past the first's), one token, three, and 70 (past
    /// one 64-token tile, so each group of rows is decoded again for the second). The model's kind of
    /// scales: every result finite, by bits.
    #[test]
    fn experts_at_the_models_shapes() {
        let e4 = e4m3_table();
        let mut g = Lcg(59);
        for format in [ExpertFormat::Nvfp4, ExpertFormat::Mxfp8] {
            for &(rows, cols) in &[(2304, 2304), (2304, 1152)] {
                let ne = 2;
                let (nb, ns) = if format == ExpertFormat::Nvfp4 { (cols / 2, cols / 16) } else { (cols, cols / 32) };
                // Every code byte but MXFP8's two NaN codes (S.1111.111).
                let data: Vec<u8> = (0..ne * rows * nb).map(|_| g.next() as u8).map(|b| if format == ExpertFormat::Mxfp8 && b & 0x7F == 0x7F { b ^ 1 } else { b }).collect();
                // NVFP4 E4M3 0x28-0x47 (0.125-1.75 before g / 2688), MXFP8 E8M0 112-127.
                let scales: Vec<u8> = (0..ne * rows * ns)
                    .map(|_| {
                        let u = g.next() as u8;
                        if format == ExpertFormat::Nvfp4 { 0x28 + u % 32 } else { 112 + u % 16 }
                    })
                    .collect();
                let global = if format == ExpertFormat::Nvfp4 { vec![0.62f32, 1.4] } else { vec![] };
                let w = ExpertMat { format, data: &data, scales: &scales, rows, cols, global };
                for t in [1usize, 3, 70] {
                    let x: Vec<f32> = (0..t * cols).map(|_| g.f(2.0)).collect();
                    let want = matmul_rows(rows, cols, &x, t, |r, buf| w.decode_row(1, r, buf, &e4));
                    let got = expert(&w, 1, &x, t, &e4);
                    assert!(want.iter().all(|v| v.is_finite()), "{format:?} rows {rows} cols {cols} t {t}: not finite");
                    let (bad, _) = differ(&want, &got);
                    assert!(bad.is_empty(), "{format:?} rows {rows} cols {cols} t {t}: e.g. {bad:x?}");
                    assert_eq!(bits(&want), bits(&got), "{format:?} rows {rows} cols {cols} t {t}");
                }
            }
        }
    }

    #[test]
    fn bias_table_is_the_scalar_one_bit_for_bit() {
        let mut g = Lcg(41);
        for &(rows, drel, rl) in &[(1, 16, 1024), (24, 16, 1024), (6144, 16, 1024), (5, 4, 8), (7, 16, 1030), (3, 4, 24), (2, 16, 16)] {
            let r: Vec<f32> = (0..rows * drel).map(|_| g.f(2.0)).collect();
            let proj: Vec<f32> = (0..drel * rl).map(|_| g.f(1.0)).collect();
            for round in [false, true] {
                let want = super::super::ops::bias_table_rows(&r, &proj, drel, rl, round);
                let got = bias_table(&r, &proj, drel, rl, round);
                assert_eq!(bits(&want), bits(&got), "rows {rows} drel {drel} R {rl} round {round}");
            }
        }
    }

    /// The scales' whole code space on its own, every code under every scale: one row per scale byte,
    /// all 256 code bytes (NVFP4: every nibble pair) in it, dotted with ones and with random x.
    #[test]
    fn every_code_under_every_scale() {
        let e4 = e4m3_table();
        let mut g = Lcg(31);
        for format in [ExpertFormat::Nvfp4, ExpertFormat::Mxfp8] {
            let cols = if format == ExpertFormat::Nvfp4 { 512 } else { 256 };
            let rows = 256;
            let (nb, ns) = if format == ExpertFormat::Nvfp4 { (cols / 2, cols / 16) } else { (cols, cols / 32) };
            let scales: Vec<u8> = (0..rows * ns).map(|i| (i / ns) as u8).collect();
            // All 256 code bytes in every row; for MXFP8 also with its two NaN codes replaced by 0x00 and
            // 0x80, so the other 254 are seen in finite results.
            let all: Vec<u8> = (0..rows * nb).map(|i| (i % 256) as u8).collect();
            let no_nan: Vec<u8> = all.iter().map(|&b| if b & 0x7F == 0x7F { b & 0x80 } else { b }).collect();
            for (data, gl) in [(&all, 0.62f32), (&all, 1.0e-30), (&all, 7.0e35), (&no_nan, 0.62), (&no_nan, 1.0e-30)] {
                if format == ExpertFormat::Nvfp4 && data == &no_nan {
                    continue;
                }
                let w = ExpertMat { format, data, scales: &scales, rows, cols, global: vec![gl] };
                for x in [vec![1f32; cols], (0..cols).map(|_| g.f(1.0)).collect::<Vec<f32>>(), (0..2 * cols).map(|_| g.f(1.0)).collect()] {
                    let t = x.len() / cols;
                    let want = matmul_rows(rows, cols, &x, t, |r, buf| w.decode_row(0, r, buf, &e4));
                    let got = expert(&w, 0, &x, t, &e4);
                    let (bad, _) = differ(&want, &got);
                    assert!(bad.is_empty(), "{format:?} g {gl} t {t}: e.g. {bad:x?}");
                    // Most rows' results are finite at ordinary tensor scales (all but the NaN scales' and
                    // MXFP8's scales of 2^120 and up), and those match by bits above.
                    let finite = want.iter().filter(|v| v.is_finite()).count();
                    if gl < 1.0 && (format == ExpertFormat::Nvfp4 || data == &no_nan) {
                        assert!(finite > want.len() / 2, "{format:?} g {gl}: {finite} finite of {}", want.len());
                    }
                }
            }
        }
    }
}
