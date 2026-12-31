//! Choosing the next token from the logits. Temperature 0 is greedy (the first maximum, as the GPU's
//! argmax). Otherwise, in this order: logits / temperature, keep the top_k largest (0: all), softmax,
//! keep the smallest set of most likely tokens whose mass reaches top_p, draw. The draw uses
//! SplitMix64 seeded from the request's `seed` (or the clock), so a seeded request repeats exactly.
//! Banned ids never come out; `only`, when given, is the whole choice (tool_choice "none" allows
//! only the thinking and text marks right after a block header, so no tool call can start).

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn from_clock() -> Rng {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        Rng(t ^ (std::process::id() as u64).rotate_left(32))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    /// `--sampler f32` (the server's default): draw with f32 weights and block sums where top_p is 1
    /// (`sample_f32`). `false` selects exact f64 weights everywhere.
    pub f32_sampler: bool,
}

impl Params {
    pub const fn exact(temperature: f64, top_p: f64, top_k: usize) -> Params {
        Params { temperature, top_p, top_k, f32_sampler: false }
    }

    pub fn greedy(&self) -> bool {
        self.temperature == 0.0
    }
}

pub fn argmax(logits: &[f32], banned: &[u32]) -> u32 {
    let mut best = (f32::NEG_INFINITY, u32::MAX);
    for (i, &x) in logits.iter().enumerate() {
        if x > best.0 && !banned.contains(&(i as u32)) {
            best = (x, i as u32);
        }
    }
    if best.1 == u32::MAX { 0 } else { best.1 }
}

/// The GPU's argmax, if it is an id of the vocabulary. When every logit is NaN the kernel's argmax finds no
/// maximum and returns 0xffffffff: that must fail the request, not become a token.
pub fn checked_id(id: u32, vocab: usize) -> Result<u32, String> {
    if (id as usize) < vocab { Ok(id) } else { Err(format!("the model produced no valid token (argmax id {id}, vocabulary {vocab}): its logits are not numbers")) }
}

/// The choice restricted to `only` (in id order, so ties go to the lower id as in `argmax`):
/// greedy, or a draw from the softmax over those ids at the temperature (top_k and top_p are moot
/// over a handful).
pub fn sample_only(logits: &[f32], only: &[u32], p: &Params, rng: &mut Rng) -> u32 {
    let mut ids: Vec<u32> = only.iter().copied().filter(|&i| (i as usize) < logits.len()).collect();
    ids.sort_unstable();
    let Some(&first) = ids.first() else { return argmax(logits, &[]) };
    if p.greedy() {
        return ids.iter().copied().fold(first, |b, i| if logits[i as usize] > logits[b as usize] { i } else { b });
    }
    let max = ids.iter().map(|&i| logits[i as usize] as f64 / p.temperature).fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = ids.iter().map(|&i| (logits[i as usize] as f64 / p.temperature - max).exp()).collect();
    let mut u = rng.unit() * w.iter().sum::<f64>();
    for (k, &i) in ids.iter().enumerate() {
        u -= w[k];
        if u < 0.0 {
            return i;
        }
    }
    *ids.last().unwrap()
}

/// Probabilities below this are left out of the top_p sort; exact unless top_p is within the
/// left-out mass (≤ vocab × 1e-9 ≈ 2e-4) of 1, when everything is sorted.
pub(crate) const NUCLEUS_FLOOR: f64 = 1e-9;

pub fn sample(logits: &[f32], banned: &[u32], p: &Params, rng: &mut Rng) -> u32 {
    if p.greedy() {
        return argmax(logits, banned);
    }
    if banned.is_empty() && p.top_k == 0 && logits.iter().all(|x| x.is_finite()) {
        if p.top_p >= 1.0 && p.f32_sampler {
            return SCRATCH_F32.with(|s| {
                let (w, blocks) = &mut *s.borrow_mut();
                sample_f32(logits, p, rng, w, blocks)
            });
        }
        return SCRATCH.with(|s| {
            let (w, head) = &mut *s.borrow_mut();
            sample_all(logits, p, rng, w, head)
        });
    }
    sample_reference(logits, banned, p, rng)
}

thread_local! {
    /// The weights and the nucleus candidates of the last draw: a draw over 200,058 logits needs 1.6 MB and
    /// 3.2 MB, and allocating (and faulting) them anew on every token was a share of its time.
    static SCRATCH: std::cell::RefCell<(Vec<f64>, Vec<(u32, f64)>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

thread_local! {
    static SCRATCH_F32: std::cell::RefCell<(Vec<f32>, Vec<f64>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// exp(x) for x <= 0 in f32, written to vectorise: 2^(x log2 e) as an integer power and a fraction in
/// [-0.5, 0.5] with a degree-6 polynomial (relative error about 2e-7 near 0, growing with |x|: the product x log2 e rounds in f32). Below -87 it is 0. (The host audit's
/// `alt.rs`.)
#[inline(always)]
pub(crate) fn exp_f32(x: f32) -> f32 {
    let x = x.max(-87.0);
    let t = x * std::f32::consts::LOG2_E;
    // Round to nearest with the 1.5 * 2^23 trick (vectorises; |t| < 2^22 here).
    let k = (t + 12582912.0) - 12582912.0;
    let y = (t - k) * std::f32::consts::LN_2;
    let poly = 1.0 + y * (1.0 + y * (0.5 + y * (1.0 / 6.0 + y * (1.0 / 24.0 + y * (1.0 / 120.0 + y * (1.0 / 720.0))))));
    f32::from_bits(((k as i32 + 127) << 23) as u32) * poly
}

/// The top_p = 1 draw with f32 weights: the same distribution up to the rounding of each weight (about
/// 1e-7 relative), eight-lane partial sums per block of 1,024 ids, block totals in f64, then the walk inside
/// the chosen block. NOT exact: a seeded draw differs from `sample_reference`'s when u falls within that
/// rounding of a boundary, which happens on near-flat distributions (the audit counted 6 of 24,000 draws).
fn sample_f32(logits: &[f32], p: &Params, rng: &mut Rng, w: &mut Vec<f32>, blocks: &mut Vec<f64>) -> u32 {
    const B: usize = 1024;
    let inv_t = (1.0 / p.temperature) as f32;
    let mut m8 = [f32::NEG_INFINITY; 8];
    let lanes = logits.chunks_exact(8);
    let rest = lanes.remainder();
    for c in lanes {
        for i in 0..8 {
            m8[i] = if c[i] > m8[i] { c[i] } else { m8[i] };
        }
    }
    let max = rest.iter().chain(m8.iter()).copied().fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
    w.clear();
    w.extend(logits.iter().map(|&x| exp_f32((x - max) * inv_t)));
    blocks.clear();
    blocks.extend(w.chunks(B).map(|c| {
        let mut acc = [0f32; 8];
        let cc = c.chunks_exact(8);
        let r = cc.remainder();
        for x in cc {
            for i in 0..8 {
                acc[i] += x[i];
            }
        }
        for (i, &v) in r.iter().enumerate() {
            acc[i] += v;
        }
        acc.iter().map(|&a| a as f64).sum::<f64>()
    }));
    let total: f64 = blocks.iter().sum();
    let mut u = rng.unit() * total;
    for (bi, &s) in blocks.iter().enumerate() {
        if u < s {
            for (j, &v) in w[bi * B..(bi * B + B).min(w.len())].iter().enumerate() {
                u -= v as f64;
                if u < 0.0 {
                    return (bi * B + j) as u32;
                }
            }
            return ((bi * B + B).min(w.len()) - 1) as u32;
        }
        u -= s;
    }
    (w.len() - 1) as u32
}

/// `sample_reference` for the common request (no banned id, no top_k, every logit finite): the same f64
/// operations in the same order, so the same token for the same RNG state, bit for bit, without the
/// per-token (id, weight) vector, and with top_p's sort done only as far as the nucleus reaches.
fn sample_all(logits: &[f32], p: &Params, rng: &mut Rng, w: &mut Vec<f64>, head: &mut Vec<(u32, f64)>) -> u32 {
    let inv_t = 1.0 / p.temperature;
    w.clear();
    let mut max = f64::NEG_INFINITY;
    w.extend(logits.iter().map(|&x| {
        let v = x as f64 * inv_t;
        max = f64::max(max, v);
        v
    }));
    let mut total = 0.0;
    for x in w.iter_mut() {
        *x = (*x - max).exp();
        total += *x;
    }
    // The reference divides every weight, then sums the mass in the order it walks.
    let nucleus = p.top_p < 1.0;
    // The nucleus's candidates: every weight at or over the floor, taken while dividing (all of them when
    // their mass does not reach top_p, below), and their mass in id order.
    head.clear();
    let mut floor_mass = 0.0;
    for (i, x) in w.iter_mut().enumerate() {
        *x /= total;
        if nucleus && *x >= NUCLEUS_FLOOR {
            floor_mass += *x;
            head.push((i as u32, *x));
        }
    }
    if !nucleus {
        // Id order (the reference's sort by id is a no-op on a vector built in id order).
        let mass: f64 = w.iter().sum();
        let mut u = rng.unit() * mass;
        for (i, &x) in w.iter().enumerate() {
            u -= x;
            if u < 0.0 {
                return i as u32;
            }
        }
        return (w.len() - 1) as u32;
    }
    // The shortest prefix of the candidates in (weight descending, id) order that reaches top_p. Blocks of
    // the largest remaining candidates are selected and sorted until the prefix is found; when a block would
    // be a quarter of what is left, the rest is sorted at once (a flat distribution).
    if floor_mass < p.top_p {
        head.clear();
        head.extend(w.iter().enumerate().map(|(i, &x)| (i as u32, x)));
    }
    let by_weight = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    let (mut done, mut acc, mut cut, mut block) = (0, 0.0, None, 256);
    while done < head.len() && cut.is_none() {
        let mut end = (done + block).min(head.len());
        if (end - done) * 4 >= head.len() - done {
            end = head.len();
        }
        if end < head.len() {
            head[done..].select_nth_unstable_by(end - done - 1, by_weight);
        }
        head[done..end].sort_unstable_by(by_weight);
        for (k, c) in head[done..end].iter().enumerate() {
            acc += c.1;
            if acc >= p.top_p {
                cut = Some(done + k + 1);
                break;
            }
        }
        done = end;
        block *= 4;
    }
    head.truncate(cut.unwrap_or(head.len()));
    let mass: f64 = head.iter().map(|c| c.1).sum();
    let mut u = rng.unit() * mass;
    for c in head.iter() {
        u -= c.1;
        if u < 0.0 {
            return c.0;
        }
    }
    head.last().unwrap().0
}

/// The sampler as it was before G3's rewrite: the reference that `sample`'s fast path is tested against, and
/// the path for requests with a banned id, a top_k or a non-finite logit.
pub fn sample_reference(logits: &[f32], banned: &[u32], p: &Params, rng: &mut Rng) -> u32 {
    if p.greedy() {
        return argmax(logits, banned);
    }
    let inv_t = 1.0 / p.temperature;
    let mut cand: Vec<(u32, f64)> = logits
        .iter()
        .enumerate()
        .filter(|(i, x)| x.is_finite() && !banned.contains(&(*i as u32)))
        .map(|(i, &x)| (i as u32, x as f64 * inv_t))
        .collect();
    if cand.is_empty() {
        return argmax(logits, banned);
    }
    let by_logit = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if p.top_k > 0 && p.top_k < cand.len() {
        cand.select_nth_unstable_by(p.top_k - 1, by_logit);
        cand.truncate(p.top_k);
    }
    let max = cand.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for c in cand.iter_mut() {
        c.1 = (c.1 - max).exp();
        total += c.1;
    }
    for c in cand.iter_mut() {
        c.1 /= total;
    }
    if p.top_p < 1.0 {
        let mut head: Vec<(u32, f64)> = cand.iter().copied().filter(|c| c.1 >= NUCLEUS_FLOOR).collect();
        if head.iter().map(|c| c.1).sum::<f64>() < p.top_p {
            head = cand.clone();
        }
        head.sort_by(by_logit);
        let mut acc = 0.0;
        let mut n = 0;
        for c in &head {
            acc += c.1;
            n += 1;
            if acc >= p.top_p {
                break;
            }
        }
        head.truncate(n);
        cand = head;
    } else {
        cand.sort_by_key(|c| c.0);
    }
    let mass: f64 = cand.iter().map(|c| c.1).sum();
    let mut u = rng.unit() * mass;
    for c in &cand {
        u -= c.1;
        if u < 0.0 {
            return c.0;
        }
    }
    cand.last().unwrap().0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_the_first_maximum_and_skips_banned() {
        let l = [0.0, 3.0, 3.0, 1.0];
        let g = Params::exact(0.0, 1.0, 0);
        assert_eq!(sample(&l, &[], &g, &mut Rng::new(1)), 1);
        assert_eq!(sample(&l, &[1], &g, &mut Rng::new(1)), 2);
    }

    #[test]
    fn top_k_one_and_tiny_top_p_are_greedy_and_seeds_repeat() {
        let l: Vec<f32> = (0..1000).map(|i| ((i * 37) % 101) as f32 * 0.1).collect();
        let best = argmax(&l, &[]);
        for p in [Params::exact(1.0, 1.0, 1), Params::exact(1.0, 1e-6, 0)] {
            for s in 0..20 {
                assert_eq!(sample(&l, &[], &p, &mut Rng::new(s)), best);
            }
        }
        let p = Params::exact(0.8, 0.9, 50);
        let a: Vec<u32> = (0..50).map(|s| sample(&l, &[], &p, &mut Rng::new(s))).collect();
        let b: Vec<u32> = (0..50).map(|s| sample(&l, &[], &p, &mut Rng::new(s))).collect();
        assert_eq!(a, b);
        assert!(a.iter().any(|&x| x != best), "sampling never left the argmax");
    }

    /// The fast path is the reference: the same token for every seeded draw, over peaked, flat, tied and
    /// two-way logits and the parameter sets a client sends.
    #[test]
    fn the_fast_path_draws_what_the_reference_draws() {
        let mut r = Rng::new(7);
        let mut shapes: Vec<Vec<f32>> = vec![];
        for n in [2usize, 5, 300, 5000, 200_058] {
            // Peaked (one or two large logits over a low floor), flat, tied, and a random spread.
            let mut peaked: Vec<f32> = (0..n).map(|_| (r.unit() * 4.0 - 14.0) as f32).collect();
            peaked[n / 3] = 26.5;
            peaked[n / 2] = 25.0;
            shapes.push(peaked);
            shapes.push((0..n).map(|_| (r.unit() * 0.02) as f32).collect());
            shapes.push((0..n).map(|i| ((i % 7) as f32) * 0.5).collect());
            shapes.push((0..n).map(|_| (r.unit() * 12.0 - 6.0) as f32).collect());
            if n >= 2 {
                let mut two = vec![-30.0f32; n];
                two[0] = 3.0;
                two[n - 1] = 3.0;
                shapes.push(two);
            }
        }
        let params = [
            (1.0, 1.0),
            (0.7, 0.95),
            (1.3, 0.9),
            (1.0, 0.5),
            (0.3, 0.999999999),
            (1.0, 0.99999999999),
            (2.0, 0.2),
            (0.01, 0.9),
            (5.0, 1.0),
        ];
        let mut drawn = 0;
        for l in &shapes {
            // Fewer draws over the big vectors: each one is a few ms in a test build.
            let draws = if l.len() > 10_000 { 12 } else { 200 };
            for &(temperature, top_p) in &params {
                let p = Params::exact(temperature, top_p, 0);
                for seed in 0..draws {
                    let a = sample(l, &[], &p, &mut Rng::new(seed));
                    let b = sample_reference(l, &[], &p, &mut Rng::new(seed));
                    assert_eq!(a, b, "n {} T {temperature} top_p {top_p} seed {seed}", l.len());
                    drawn += 1;
                }
            }
        }
        assert!(drawn > 10_000);
    }

    /// The f32 sampler (flag, off by default) draws from the same distribution: frequencies over a seeded batch
    /// match the exact weights, and it agrees with the exact draw on nearly every seed.
    #[test]
    fn the_f32_sampler_follows_the_same_distribution() {
        let mut r = Rng::new(11);
        let l: Vec<f32> = (0..3000).map(|_| (r.unit() * 6.0 - 3.0) as f32).collect();
        let p = Params { temperature: 0.9, top_p: 1.0, top_k: 0, f32_sampler: true };
        let n = 4000u64;
        let mut differ = 0;
        for seed in 0..n {
            let a = sample(&l, &[], &p, &mut Rng::new(seed));
            let b = sample_reference(&l, &[], &p, &mut Rng::new(seed));
            differ += (a != b) as u32;
        }
        assert!(differ <= 4, "{differ} of {n} draws differ");
        // exp_f32 against f64 over its range.
        for i in 0..2000 {
            let x = -(i as f32) * 0.04;
            let (a, b) = (exp_f32(x) as f64, (x as f64).exp());
            assert!((a - b).abs() <= 1e-7 * (1.0 + x.abs() as f64) * 3.0 * b + 1e-37, "{x}: {a} {b}");
        }
    }

    #[test]
    fn an_argmax_outside_the_vocabulary_is_an_error() {
        assert_eq!(checked_id(199_999, 200_058), Ok(199_999));
        assert!(checked_id(u32::MAX, 200_058).is_err());
        assert!(checked_id(200_058, 200_058).is_err());
    }

    #[test]
    fn only_restricts_the_choice() {
        let l = [5.0, 1.0, 2.0, 2.0];
        let g = Params::exact(0.0, 1.0, 0);
        assert_eq!(sample_only(&l, &[3, 1, 2], &g, &mut Rng::new(1)), 2);
        let t = Params::exact(1.0, 1.0, 0);
        let mut r = Rng::new(3);
        assert!((0..200).all(|_| [1, 3].contains(&sample_only(&l, &[3, 1], &t, &mut r))));
    }

    #[test]
    fn draws_follow_the_distribution() {
        // Two tokens with p = 0.75 and 0.25 at temperature 1.
        let l = [(3.0f32).ln(), 0.0];
        let p = Params::exact(1.0, 1.0, 0);
        let mut r = Rng::new(42);
        let n = 20000;
        let zeros = (0..n).filter(|_| sample(&l, &[], &p, &mut r) == 0).count();
        let f = zeros as f64 / n as f64;
        assert!((f - 0.75).abs() < 0.015, "{f}");
    }
}
