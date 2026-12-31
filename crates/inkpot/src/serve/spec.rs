//! Platform-independent speculative decoding verification, checkpoint bookkeeping, adaptive
//! chain-length control, and bundled MTP path resolution.
//!
//! Covers both:
//! - Greedy verification (`temperature == 0.0`): token-for-token identical to plain decode.
//! - Sampled verification (`temperature > 0.0`): exact Leviathan et al. (2023) rejection
//!   sampling paired with 23-bit SplitMix64 Gumbel-Max GPU drafting, mathematically exact
//!   for arbitrary `temperature`, `top_p`, `top_k`, `banned`, and `only` restrictions.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::sample::{self, NUCLEUS_FLOOR, Params, Rng, argmax, checked_id, exp_f32, sample_only};
use super::state::Resume;
use crate::reference::draft::DraftConfig;
use crate::safetensors::SafeTensors;

// -------------------------------------------------------------------------------------------------
// 23-bit SplitMix64 Gumbel-Max CPU reference (bit-exact match with `shaders/mtp.metal`)

/// SplitMix64 hash mixing `(seed, v)` — identical to `mtp_gumbel_noise` in `shaders/mtp.metal`.
#[inline]
pub fn splitmix64_token(seed: u64, v: u32) -> u64 {
    let mut z = seed.wrapping_add((v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Convert a 23-bit unsigned integer `bits in 0..=8_388_607` into a strictly open-interval
/// float32 uniform `u in (0, 1)`:
/// - `bits = 0`         -> `u = 2^-24` (`0x3380_0000`)
/// - `bits = 8_388_607` -> `u = 1.0 - 2^-24` (`0x3f7f_ffff`)
///
/// Both extreme endpoints stay strictly inside `(0, 1)` in IEEE-754 float32 so `-ln(-ln(u))`
/// is always strictly finite.
#[inline]
pub fn gumbel_uniform_from_23bits(bits: u32) -> f32 {
    debug_assert!(bits < (1u32 << 23));
    (bits as f32 + 0.5f32) * (1.0f32 / 8_388_608.0f32)
}

/// Deterministic 23-bit Gumbel(0, 1) noise `-ln(-ln(u))` matching `shaders/mtp.metal`.
#[inline]
pub fn gumbel_noise_f32(seed: u64, v: u32) -> f32 {
    let z = splitmix64_token(seed, v);
    let bits = (z >> 41) as u32;
    let u = gumbel_uniform_from_23bits(bits);
    -(-u.ln()).ln()
}

/// CPU reference for `mtp_fold_sampled` + `mtp_pick_sampled`.
/// Returns `(draft_id, q_draft_id)` where `q_draft_id = softmax(logits * inv_t)[draft_id]`.
pub fn gumbel_max_sample_cpu(logits: &[f32], inv_t: f32, seed: u64) -> (u32, f32) {
    assert!(!logits.is_empty() && inv_t > 0.0 && inv_t.is_finite());
    let mut best_gk = f32::NEG_INFINITY;
    let mut best_id = u32::MAX;
    let mut best_scaled = f32::NEG_INFINITY;
    let mut max_scaled = f64::NEG_INFINITY;
    let mut sum_exp = 0.0f64;
    for (v, &lg) in logits.iter().enumerate() {
        let scaled = lg * inv_t;
        let gkey = scaled + gumbel_noise_f32(seed, v as u32);
        if gkey > best_gk || (gkey == best_gk && (v as u32) < best_id) {
            best_gk = gkey;
            best_id = v as u32;
            best_scaled = scaled;
        }
        let sf = scaled as f64;
        if sum_exp == 0.0 {
            max_scaled = sf;
            sum_exp = 1.0;
        } else if sf > max_scaled {
            sum_exp = 1.0 + sum_exp * (max_scaled - sf).exp();
            max_scaled = sf;
        } else {
            sum_exp += (sf - max_scaled).exp();
        }
    }
    let q = ((best_scaled as f64 - max_scaled).exp() / sum_exp) as f32;
    (best_id, q)
}

// -------------------------------------------------------------------------------------------------
// Draft mode & reusable scratch buffers

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DraftMode {
    /// Deterministic argmax draft (`temperature == 0.0`, `top_k == 1`, or `top_p < 0.05`).
    Greedy,
    /// Temperature-matched Gumbel-Max draft (`inv_t = 1.0 / T_draft`).
    Sampled { temperature: f32, inv_t: f32 },
}

pub fn select_draft_mode(p: &Params) -> DraftMode {
    if p.greedy() || p.top_k == 1 || p.top_p < 0.05 {
        DraftMode::Greedy
    } else {
        let t = p.temperature as f32;
        DraftMode::Sampled { temperature: t, inv_t: 1.0 / t }
    }
}

/// Reusable scratch buffers for speculative verification (avoids per-token 200k-vocab allocations).
#[derive(Default)]
pub struct SpecScratch {
    p_f32: Vec<f32>,
    q_f32: Vec<f32>,
    p_f64: Vec<f64>,
    q_f64: Vec<f64>,
    cand: Vec<(u32, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyDecision {
    /// Draft token accepted; emit it and continue to the next draft row.
    Accept(u32),
    /// Draft token rejected; emit the correction token and stop the cycle (`commit_a = j`).
    Reject(u32),
}

// -------------------------------------------------------------------------------------------------
// Greedy verification (temperature == 0.0)

/// Verify one draft token greedily against target row `row_logits`.
/// Matches `serve::sample` identically across ties, `banned`, `only`, and NaN guard.
pub fn verify_greedy_row(
    row_logits: &[f32],
    gpu_argmax: u32,
    draft: u32,
    banned: &[u32],
    only: Option<&[u32]>,
    vocab: usize,
) -> Result<VerifyDecision, String> {
    let target = sample_bonus_greedy(row_logits, gpu_argmax, banned, only, vocab)?;
    if target == draft {
        Ok(VerifyDecision::Accept(draft))
    } else {
        Ok(VerifyDecision::Reject(target))
    }
}

/// Greedy choice on a target row (used both for greedy verification and for the bonus row).
pub fn sample_bonus_greedy(
    row_logits: &[f32],
    gpu_argmax: u32,
    banned: &[u32],
    only: Option<&[u32]>,
    vocab: usize,
) -> Result<u32, String> {
    let g = checked_id(gpu_argmax, vocab)?;
    if let Some(ids) = only {
        let mut dummy = Rng::new(0);
        return Ok(sample_only(row_logits, ids, &Params::exact(0.0, 1.0, 0), &mut dummy));
    }
    if !banned.contains(&g) {
        Ok(g)
    } else {
        Ok(argmax(row_logits, banned))
    }
}

// -------------------------------------------------------------------------------------------------
// Exact Leviathan rejection sampling (temperature > 0.0)

/// Vectorized f32 unnormalized softmax weights matching `sample::sample_f32`; returns total sum in f64.
fn compute_unnorm_softmax_f32(logits: &[f32], temperature: f64, out: &mut Vec<f32>) -> f64 {
    const B: usize = 1024;
    let inv_t = (1.0 / temperature) as f32;
    let mut m8 = [f32::NEG_INFINITY; 8];
    let lanes = logits.chunks_exact(8);
    let rest = lanes.remainder();
    for c in lanes {
        for i in 0..8 {
            if c[i] > m8[i] {
                m8[i] = c[i];
            }
        }
    }
    let max = rest
        .iter()
        .chain(m8.iter())
        .copied()
        .fold(f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
    out.clear();
    out.extend(logits.iter().map(|&x| exp_f32((x - max) * inv_t)));
    let mut total = 0.0f64;
    for chunk in out.chunks(B) {
        let mut acc = [0.0f32; 8];
        let cc = chunk.chunks_exact(8);
        let r = cc.remainder();
        for x in cc {
            for i in 0..8 {
                acc[i] += x[i];
            }
        }
        for (i, &v) in r.iter().enumerate() {
            acc[i] += v;
        }
        total += acc.iter().map(|&a| a as f64).sum::<f64>();
    }
    total
}

/// Exact f64 target probability vector matching `serve::sample` (`only`, `banned`, `top_k`, `top_p`,
/// `NUCLEUS_FLOOR = 1e-9`). Always normalized to sum to 1.0 over surviving ids.
pub fn compute_target_probs_f64(
    logits: &[f32],
    banned: &[u32],
    only: Option<&[u32]>,
    p: &Params,
    out: &mut Vec<f64>,
    cand: &mut Vec<(u32, f64)>,
) {
    let v = logits.len();
    out.clear();
    out.resize(v, 0.0);

    if let Some(ids_slice) = only {
        let mut ids: Vec<u32> = ids_slice.iter().copied().filter(|&i| (i as usize) < v).collect();
        ids.sort_unstable();
        ids.dedup();
        if !ids.is_empty() {
            let max = ids
                .iter()
                .map(|&i| logits[i as usize] as f64 / p.temperature)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for &i in &ids {
                let w = (logits[i as usize] as f64 / p.temperature - max).exp();
                out[i as usize] = w;
                sum += w;
            }
            if sum > 0.0 {
                for &i in &ids {
                    out[i as usize] /= sum;
                }
                return;
            }
        }
    }

    let inv_t = 1.0 / p.temperature;
    cand.clear();
    if banned.is_empty() && p.top_k == 0 && logits.iter().all(|x| x.is_finite()) {
        let mut max = f64::NEG_INFINITY;
        for &x in logits {
            let s = x as f64 * inv_t;
            if s > max {
                max = s;
            }
        }
        let mut total = 0.0;
        for (i, &x) in logits.iter().enumerate() {
            let w = (x as f64 * inv_t - max).exp();
            out[i] = w;
            total += w;
        }
        let nucleus = p.top_p < 1.0;
        let mut floor_mass = 0.0;
        for (i, x) in out.iter_mut().enumerate() {
            *x /= total;
            if nucleus && *x >= NUCLEUS_FLOOR {
                floor_mass += *x;
                cand.push((i as u32, *x));
            }
        }
        if !nucleus {
            return;
        }
        if floor_mass < p.top_p {
            cand.clear();
            cand.extend(out.iter().enumerate().map(|(i, &x)| (i as u32, x)));
        }
        let by_weight = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let (mut done, mut acc, mut cut, mut block) = (0, 0.0, None, 256);
        while done < cand.len() && cut.is_none() {
            let mut end = (done + block).min(cand.len());
            if (end - done) * 4 >= cand.len() - done {
                end = cand.len();
            }
            if end < cand.len() {
                cand[done..].select_nth_unstable_by(end - done - 1, by_weight);
            }
            cand[done..end].sort_unstable_by(by_weight);
            for (k, c) in cand[done..end].iter().enumerate() {
                acc += c.1;
                if acc >= p.top_p {
                    cut = Some(done + k + 1);
                    break;
                }
            }
            done = end;
            block *= 4;
        }
        cand.truncate(cut.unwrap_or(cand.len()));
        out.fill(0.0);
        let mass: f64 = cand.iter().map(|c| c.1).sum();
        if mass > 0.0 {
            for &(id, w) in cand.iter() {
                out[id as usize] = w / mass;
            }
        }
        return;
    }

    // General path: banned ids, top_k, or non-finite logits.
    for (i, &x) in logits.iter().enumerate() {
        if x.is_finite() && !banned.contains(&(i as u32)) {
            cand.push((i as u32, x as f64 * inv_t));
        }
    }
    if cand.is_empty() {
        let fallback = argmax(logits, banned);
        if (fallback as usize) < v {
            out[fallback as usize] = 1.0;
        }
        return;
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
        let mass: f64 = head.iter().map(|c| c.1).sum();
        if mass > 0.0 {
            for (id, w) in head {
                out[id as usize] = w / mass;
            }
        }
    } else {
        for &(id, w) in cand.iter() {
            out[id as usize] = w;
        }
    }
}

fn compute_softmax_f64(logits: &[f32], temperature: f64, out: &mut Vec<f64>) {
    let inv_t = 1.0 / temperature;
    let max = logits.iter().map(|&x| x as f64 * inv_t).fold(f64::NEG_INFINITY, f64::max);
    out.clear();
    let mut total = 0.0;
    out.extend(logits.iter().map(|&x| {
        let w = (x as f64 * inv_t - max).exp();
        total += w;
        w
    }));
    if total > 0.0 {
        for w in out.iter_mut() {
            *w /= total;
        }
    }
}

fn draw_from_probs_f64(probs: &[f64], rng: &mut Rng) -> u32 {
    let total: f64 = probs.iter().sum();
    let mut u = rng.unit() * total;
    let mut last_nz = 0u32;
    for (i, &w) in probs.iter().enumerate() {
        if w > 0.0 {
            last_nz = i as u32;
            u -= w;
            if u < 0.0 {
                return i as u32;
            }
        }
    }
    last_nz
}

fn draw_from_f32_unnorm(w: &[f32], total: f64, rng: &mut Rng) -> u32 {
    let mut u = rng.unit() * total;
    let mut last_nz = 0u32;
    for (i, &v) in w.iter().enumerate() {
        if v > 0.0 {
            last_nz = i as u32;
            u -= v as f64;
            if u < 0.0 {
                return i as u32;
            }
        }
    }
    last_nz
}

/// Verify one draft token under exact Leviathan rejection sampling (`temperature > 0.0`).
///
/// `draft_logits_fn` is ONLY invoked on rejection when `draft_mode` is `DraftMode::Sampled`,
/// keeping accepted steps zero-copy / zero-read on the draft logits buffer.
#[allow(clippy::too_many_arguments)]
pub fn verify_sampled_row<'a, F>(
    row_logits: &[f32],
    gpu_argmax: u32,
    draft: u32,
    draft_q: f32,
    draft_mode: DraftMode,
    draft_logits_fn: F,
    banned: &[u32],
    only: Option<&[u32]>,
    params: &Params,
    rng: &mut Rng,
    scratch: &mut SpecScratch,
    vocab: usize,
) -> Result<VerifyDecision, String>
where
    F: FnOnce() -> &'a [f32],
{
    checked_id(gpu_argmax, vocab)?;
    if params.greedy() {
        return verify_greedy_row(row_logits, gpu_argmax, draft, banned, only, vocab);
    }
    let d = draft as usize;
    if d >= row_logits.len() {
        return Err(format!("spec verify: draft id {draft} outside logits len {}", row_logits.len()));
    }

    let q_d = match draft_mode {
        DraftMode::Greedy => 1.0f64,
        DraftMode::Sampled { .. } => draft_q as f64,
    };

    let use_f32_fast = params.f32_sampler
        && only.is_none()
        && banned.is_empty()
        && params.top_k == 0
        && params.top_p >= 1.0
        && row_logits.iter().all(|x| x.is_finite());

    if use_f32_fast {
        let p_total = compute_unnorm_softmax_f32(row_logits, params.temperature, &mut scratch.p_f32);
        let p_d = if p_total > 0.0 { (scratch.p_f32[d] as f64) / p_total } else { 0.0 };
        let u = rng.unit();
        if q_d > 0.0 && (p_d >= q_d || u * q_d < p_d) {
            return Ok(VerifyDecision::Accept(draft));
        }
        // Rejected: form residual r[i] = max(0, p[i] - q[i]).
        let inv_p = if p_total > 0.0 { 1.0 / p_total } else { 0.0 };
        let tok = match draft_mode {
            DraftMode::Greedy => {
                // q = delta(d) -> r[i] = p[i] for i != d, 0 for i == d.
                let z_r = (1.0 - p_d).max(0.0);
                if z_r > 1e-12 {
                    let mut r_u = rng.unit() * (p_total - scratch.p_f32[d] as f64).max(0.0);
                    let mut chosen = None;
                    let mut last_nz = 0u32;
                    for (i, &w) in scratch.p_f32.iter().enumerate() {
                        if i == d || w <= 0.0 {
                            continue;
                        }
                        last_nz = i as u32;
                        r_u -= w as f64;
                        if r_u < 0.0 {
                            chosen = Some(i as u32);
                            break;
                        }
                    }
                    chosen.unwrap_or(last_nz)
                } else {
                    draw_from_f32_unnorm(&scratch.p_f32, p_total, rng)
                }
            }
            DraftMode::Sampled { temperature: t_draft, .. } => {
                let d_logits = draft_logits_fn();
                let q_total = compute_unnorm_softmax_f32(d_logits, t_draft as f64, &mut scratch.q_f32);
                let inv_q = if q_total > 0.0 { 1.0 / q_total } else { 0.0 };
                let mut z_r = 0.0f64;
                for (&pw, &qw) in scratch.p_f32.iter().zip(scratch.q_f32.iter()) {
                    let diff = (pw as f64) * inv_p - (qw as f64) * inv_q;
                    if diff > 0.0 {
                        z_r += diff;
                    }
                }
                if z_r > 1e-12 {
                    let mut r_u = rng.unit() * z_r;
                    let mut chosen = None;
                    let mut last_nz = 0u32;
                    for (i, (&pw, &qw)) in scratch.p_f32.iter().zip(scratch.q_f32.iter()).enumerate() {
                        let diff = (pw as f64) * inv_p - (qw as f64) * inv_q;
                        if diff > 0.0 {
                            last_nz = i as u32;
                            r_u -= diff;
                            if r_u < 0.0 {
                                chosen = Some(i as u32);
                                break;
                            }
                        }
                    }
                    chosen.unwrap_or(last_nz)
                } else {
                    draw_from_f32_unnorm(&scratch.p_f32, p_total, rng)
                }
            }
        };
        return Ok(VerifyDecision::Reject(tok));
    }

    // Exact f64 path (top_p, top_k, banned, only, --sampler exact, or non-finite logits).
    compute_target_probs_f64(row_logits, banned, only, params, &mut scratch.p_f64, &mut scratch.cand);
    let p_d = scratch.p_f64[d];
    let u = rng.unit();
    if q_d > 0.0 && (p_d >= q_d || u * q_d < p_d) {
        return Ok(VerifyDecision::Accept(draft));
    }

    let tok = match draft_mode {
        DraftMode::Greedy => {
            let mut z_r = 0.0f64;
            for (i, &pv) in scratch.p_f64.iter().enumerate() {
                if i != d && pv > 0.0 {
                    z_r += pv;
                }
            }
            if z_r > 1e-12 {
                let mut r_u = rng.unit() * z_r;
                let mut chosen = None;
                let mut last_nz = 0u32;
                for (i, &pv) in scratch.p_f64.iter().enumerate() {
                    if i == d || pv <= 0.0 {
                        continue;
                    }
                    last_nz = i as u32;
                    r_u -= pv;
                    if r_u < 0.0 {
                        chosen = Some(i as u32);
                        break;
                    }
                }
                chosen.unwrap_or(last_nz)
            } else {
                draw_from_probs_f64(&scratch.p_f64, rng)
            }
        }
        DraftMode::Sampled { temperature: t_draft, .. } => {
            let d_logits = draft_logits_fn();
            compute_softmax_f64(d_logits, t_draft as f64, &mut scratch.q_f64);
            let mut z_r = 0.0f64;
            for (&pv, &qv) in scratch.p_f64.iter().zip(scratch.q_f64.iter()) {
                let diff = pv - qv;
                if diff > 0.0 {
                    z_r += diff;
                }
            }
            if z_r > 1e-12 {
                let mut r_u = rng.unit() * z_r;
                let mut chosen = None;
                let mut last_nz = 0u32;
                for (i, (&pv, &qv)) in scratch.p_f64.iter().zip(scratch.q_f64.iter()).enumerate() {
                    let diff = pv - qv;
                    if diff > 0.0 {
                        last_nz = i as u32;
                        r_u -= diff;
                        if r_u < 0.0 {
                            chosen = Some(i as u32);
                            break;
                        }
                    }
                }
                chosen.unwrap_or(last_nz)
            } else {
                draw_from_probs_f64(&scratch.p_f64, rng)
            }
        }
    };
    Ok(VerifyDecision::Reject(tok))
}

/// Sample the bonus token from target row `K` when all `K` drafts were accepted.
pub fn sample_bonus_row(
    row_logits: &[f32],
    gpu_argmax: u32,
    banned: &[u32],
    only: Option<&[u32]>,
    params: &Params,
    rng: &mut Rng,
    vocab: usize,
) -> Result<u32, String> {
    if params.greedy() {
        return sample_bonus_greedy(row_logits, gpu_argmax, banned, only, vocab);
    }
    checked_id(gpu_argmax, vocab)?;
    if let Some(ids) = only {
        Ok(sample_only(row_logits, ids, params, rng))
    } else {
        Ok(sample::sample(row_logits, banned, params, rng))
    }
}

/// Helper for computing the exact `commit_a` index when emitting tokens through a cycle
/// that may terminate early on EOS, stop string, `max_new`, or cancellation.
/// Returns `(emitted_tokens, accepted_drafts, commit_a)`:
/// - `emitted_tokens` has length `1..=draft_k + 1`.
/// - `commit_a == emitted_tokens.len() - 1` (the last verified row whose KV/conv/taps must be committed).
pub fn run_verify_chain_with_stop<FStep, FStop>(
    draft_k: usize,
    mut verify_row: FStep,
    mut sample_bonus: impl FnMut() -> Result<u32, String>,
    mut should_stop_after: FStop,
) -> Result<(Vec<u32>, usize, usize), String>
where
    FStep: FnMut(usize) -> Result<VerifyDecision, String>,
    FStop: FnMut(u32, usize) -> bool,
{
    let mut emitted = Vec::with_capacity(draft_k + 1);
    let mut accepted = 0usize;
    for j in 0..draft_k {
        match verify_row(j)? {
            VerifyDecision::Accept(tok) => {
                emitted.push(tok);
                accepted += 1;
                if should_stop_after(tok, emitted.len()) {
                    return Ok((emitted, accepted, j));
                }
            }
            VerifyDecision::Reject(tok) => {
                emitted.push(tok);
                let _ = should_stop_after(tok, emitted.len());
                return Ok((emitted, accepted, j));
            }
        }
    }
    let bonus = sample_bonus()?;
    emitted.push(bonus);
    let _ = should_stop_after(bonus, emitted.len());
    Ok((emitted, accepted, draft_k))
}

// -------------------------------------------------------------------------------------------------
// Pure-Rust MTP Checkpoint, Back1 Undo, and Slot Bookkeeping

/// Store operations needed by `MtpBookkeeping` (implemented by Metal buffer on macOS and by
/// an in-memory fake store in Linux unit tests).
pub trait MtpStoreOps {
    /// Read all windowed layers' `(k_row, v_row)` raw bytes at ring slot `slot`.
    fn read_ring_slot(&self, slot: usize) -> Vec<u8>;
    /// Restore all windowed layers' `(k_row, v_row)` raw bytes into ring slot `slot`.
    fn write_ring_slot(&mut self, slot: usize, bytes: &[u8]);
}

#[derive(Clone, Debug)]
pub struct MtpCheckpoint {
    pub pos: usize,
    pub frnn: Vec<f32>,
    /// Pre-overwrite raw bytes of windowed layers' ring slots for positions `q in [pos-cap, pos)`.
    pub saved: BTreeMap<usize, Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct MtpUndo {
    /// Position whose 1-row push can be undone (`restoring returns ctx_hi to pos`).
    pub pos: usize,
    /// Previous `frnn` (9 KB) before pushing `pos`.
    pub prev_frnn: Vec<f32>,
    /// Previous windowed layers' ring bytes at slot `pos % cap` (8 KB), or empty if `pos < cap`.
    pub prev_slot_bytes: Vec<u8>,
}

/// Platform-independent state machine tracking one slot's MTP context store, pending taps,
/// `f_rnn`, checkpoint ring backups, and 1-row `Back1` undo record.
#[derive(Clone, Debug)]
pub struct MtpBookkeeping {
    pub hidden: usize,
    pub cap: usize,
    pub max_ctx: usize,
    /// Positions `0..ctx_hi` are materialized in the GPU store.
    pub ctx_hi: usize,
    /// Staged committed taps `(first_pos, flat [rows][4][hidden] f32)` awaiting flush.
    pub pending: Option<(usize, Vec<f32>)>,
    /// `f_rnn` of position `ctx_hi - 1` (`hidden` f32s; zeros when `ctx_hi == 0`).
    pub frnn: Vec<f32>,
    /// Mirrors `serve::state::Store.ckpt` for zero-cost multi-turn prefix reuse.
    pub ckpt: Option<MtpCheckpoint>,
    /// 17 KB undo record for single-token `Resume::Back1`.
    pub last_undo: Option<MtpUndo>,
}

impl MtpBookkeeping {
    pub fn new(hidden: usize, cap: usize, max_ctx: usize) -> Self {
        Self {
            hidden,
            cap,
            max_ctx,
            ctx_hi: 0,
            pending: None,
            frnn: vec![0.0; hidden],
            ckpt: None,
            last_undo: None,
        }
    }

    pub fn row_floats(&self) -> usize {
        4 * self.hidden
    }

    /// Logical upper bound (committed positions pushed + staged pending rows).
    pub fn hi(&self) -> usize {
        match &self.pending {
            Some((first, data)) => first + data.len() / self.row_floats(),
            None => self.ctx_hi,
        }
    }

    pub fn pending_rows(&self) -> usize {
        self.pending.as_ref().map_or(0, |(_, d)| d.len() / self.row_floats())
    }

    pub fn reset(&mut self) {
        self.ctx_hi = 0;
        self.pending = None;
        self.frnn.fill(0.0);
        self.ckpt = None;
        self.last_undo = None;
    }

    /// Stage committed taps for positions `first..first + rows`.
    pub fn stage(&mut self, first: usize, taps: &[f32]) -> Result<(), String> {
        let w = self.row_floats();
        if taps.len() % w != 0 {
            return Err(format!("taps of {} floats are not rows of {w}", taps.len()));
        }
        let rows = taps.len() / w;
        if rows == 0 {
            return Ok(());
        }
        let hi = self.hi();
        if first != hi {
            return Err(format!(
                "mtp stage: positions {first}..{} do not follow current context 0..{hi}",
                first + rows
            ));
        }
        if first + rows > self.max_ctx {
            return Err(format!(
                "mtp stage: positions up to {} past max_ctx {}",
                first + rows,
                self.max_ctx
            ));
        }
        match &mut self.pending {
            Some((_, buf)) => buf.extend_from_slice(taps),
            None => self.pending = Some((first, taps.to_vec())),
        }
        Ok(())
    }

    /// Save ring slots about to be overwritten by pushing `first..first + n` into `store`,
    /// and record the 17 KB undo snapshot when `n == 1`.
    pub fn before_push<S: MtpStoreOps>(&mut self, store: &S, first: usize, n: usize) {
        if n == 0 {
            return;
        }
        if n == 1 {
            let prev_slot_bytes = if first >= self.cap {
                store.read_ring_slot(first % self.cap)
            } else {
                Vec::new()
            };
            self.last_undo = Some(MtpUndo {
                pos: first,
                prev_frnn: self.frnn.clone(),
                prev_slot_bytes,
            });
        } else {
            self.last_undo = None;
        }

        if let Some(ckpt) = &mut self.ckpt {
            let lo = ckpt.pos.saturating_sub(self.cap);
            for p in first..first + n {
                if p >= self.cap {
                    let q = p - self.cap;
                    if q >= lo && q < ckpt.pos && !ckpt.saved.contains_key(&q) {
                        ckpt.saved.insert(q, store.read_ring_slot(q % self.cap));
                    }
                }
            }
        }
    }

    /// Finalize a GPU push covering `first..first + n` with the newly computed `frnn` of `first + n - 1`.
    pub fn after_push(&mut self, new_hi: usize, new_frnn: &[f32]) {
        debug_assert_eq!(new_frnn.len(), self.hidden);
        self.ctx_hi = new_hi;
        self.frnn.copy_from_slice(new_frnn);
    }

    /// Record a checkpoint at `pos`. Caller must flush pending taps first so `ctx_hi == pos`.
    pub fn set_checkpoint(&mut self, pos: usize) -> Result<(), String> {
        if self.pending.is_some() || self.ctx_hi != pos {
            return Err(format!(
                "mtp checkpoint at {pos} requires flushed context at {pos}, got ctx_hi={} pending={}",
                self.ctx_hi,
                self.pending_rows()
            ));
        }
        self.ckpt = Some(MtpCheckpoint {
            pos,
            frnn: self.frnn.clone(),
            saved: BTreeMap::new(),
        });
        Ok(())
    }

    /// Synchronize MTP slot state with `serve::state::Store::begin` result `(at, how)`.
    /// Returns `true` if `self.hi() == at` (safe to run speculative decode), `false` if out of sync.
    pub fn sync_resume<S: MtpStoreOps>(&mut self, store: &mut S, at: usize, how: Resume) -> bool {
        match how {
            Resume::Cold => {
                self.reset();
                at == 0
            }
            Resume::Extend => self.hi() == at,
            Resume::Back1 => {
                // Fast case: the single position `at` was only staged in `pending`, not flushed yet.
                let w = self.row_floats();
                if let Some((first, ref mut data)) = self.pending {
                    let rows = data.len() / w;
                    if first + rows == at + 1 && rows >= 1 {
                        if rows == 1 {
                            self.pending = None;
                        } else {
                            data.truncate((rows - 1) * w);
                        }
                        return self.hi() == at;
                    }
                }
                // Flushed case: restore from 17 KB `last_undo`.
                if self.pending.is_none() && self.ctx_hi == at + 1 {
                    if let Some(undo) = self.last_undo.take() {
                        if undo.pos == at {
                            if !undo.prev_slot_bytes.is_empty() {
                                store.write_ring_slot(at % self.cap, &undo.prev_slot_bytes);
                            }
                            self.frnn = undo.prev_frnn;
                            self.ctx_hi = at;
                            return true;
                        }
                    }
                }
                false
            }
            Resume::Checkpoint => {
                if let Some(ckpt) = &mut self.ckpt {
                    if ckpt.pos == at {
                        for (&q, bytes) in &ckpt.saved {
                            store.write_ring_slot(q % self.cap, bytes);
                        }
                        ckpt.saved.clear();
                        self.frnn = ckpt.frnn.clone();
                        self.ctx_hi = at;
                        self.pending = None;
                        self.last_undo = None;
                        return true;
                    }
                }
                false
            }
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Adaptive draft_k EMA controller

/// Per-stream adaptive chain length & bailout controller.
/// Protects throughput on extreme overdrive knobs or high temperatures (`T > 1.3`) where
/// acceptance drops below speculative break-even, while keeping full `draft_k = 7` otherwise.
#[derive(Clone, Debug)]
pub struct AdaptiveDraftK {
    pub ema_accept: f64,
    pub low_streak: usize,
    pub fallback_tokens: usize,
    pub probe_after_fallback: bool,
}

impl Default for AdaptiveDraftK {
    fn default() -> Self {
        Self::new()
    }
}

impl AdaptiveDraftK {
    pub const FALLBACK_WINDOW: usize = 16;
    pub const LOW_STREAK_LIMIT: usize = 4;

    pub fn new() -> Self {
        Self {
            ema_accept: 3.0,
            low_streak: 0,
            fallback_tokens: 0,
            probe_after_fallback: false,
        }
    }

    /// Choose `draft_k in 0..=max_k` (`0` means run 1 plain decode step while still staging taps).
    pub fn next_k(&self, max_k: usize) -> usize {
        if max_k == 0 || self.fallback_tokens > 0 {
            return 0;
        }
        if self.probe_after_fallback {
            return 4.min(max_k);
        }
        let target = if self.ema_accept >= 2.2 {
            7
        } else if self.ema_accept >= 1.2 {
            4
        } else {
            2
        };
        target.min(max_k)
    }

    /// Call after a plain 1-row decode step during fallback cooldown.
    pub fn on_plain_token(&mut self) {
        if self.fallback_tokens > 0 {
            self.fallback_tokens -= 1;
            if self.fallback_tokens == 0 {
                self.probe_after_fallback = true;
            }
        }
    }

    /// Call after a speculative verify cycle that proposed `drafted` drafts and accepted `accepted`.
    pub fn on_spec_cycle(&mut self, accepted: usize, drafted: usize) {
        const ALPHA: f64 = 0.25;
        self.ema_accept = (1.0 - ALPHA) * self.ema_accept + ALPHA * (accepted as f64);
        self.probe_after_fallback = false;
        if drafted > 0 && self.ema_accept < 0.6 {
            self.low_streak += 1;
            if self.low_streak >= Self::LOW_STREAK_LIMIT {
                self.fallback_tokens = Self::FALLBACK_WINDOW;
                self.low_streak = 0;
            }
        } else {
            self.low_streak = 0;
        }
    }
}

// -------------------------------------------------------------------------------------------------
// CLI flag & bundled `mtp.safetensors` resolution

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecMode {
    Auto,
    Off,
}

impl SpecMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(SpecMode::Auto),
            "off" | "none" => Ok(SpecMode::Off),
            _ => Err(format!("--spec takes auto or off, not {s:?}")),
        }
    }
}

#[derive(Clone, Debug)]
pub enum MtpResolution {
    Disabled,
    SkippedBase,
    NotFound,
    Rejected(String),
    Ready { path: PathBuf, cfg: DraftConfig },
}

fn load_draft_config(ckpt: &Path, mtp_path: &Path) -> Result<DraftConfig, String> {
    let candidates = [
        ckpt.join("config.json"),
        mtp_path.parent().unwrap_or(Path::new(".")).join("config.json"),
    ];
    let mut last_err = String::from("config.json not found");
    for cp in &candidates {
        if cp.is_file() {
            match std::fs::read_to_string(cp) {
                Ok(txt) => match DraftConfig::from_json(&txt) {
                    Ok(cfg) => return Ok(cfg),
                    Err(e) => last_err = format!("{}: {e}", cp.display()),
                },
                Err(e) => last_err = format!("{}: {e}", cp.display()),
            }
        }
    }
    Err(last_err)
}

/// Resolve whether bundled MTP speculative decoding should load, skip, fail fatally, or fall back.
pub fn resolve_mtp(
    mode: SpecMode,
    explicit_mtp: Option<&Path>,
    ckpt: &Path,
    model: &Path,
    is_base: bool,
) -> Result<MtpResolution, String> {
    if mode == SpecMode::Off && explicit_mtp.is_none() {
        return Ok(MtpResolution::Disabled);
    }
    if let Some(path) = explicit_mtp {
        if !path.is_file() {
            return Err(format!("--mtp {}: file does not exist", path.display()));
        }
        SafeTensors::open(path).map_err(|e| format!("--mtp {}: {e}", path.display()))?;
        let cfg = load_draft_config(ckpt, path)
            .map_err(|e| format!("--mtp {}: {e}", path.display()))?;
        return Ok(MtpResolution::Ready { path: path.to_path_buf(), cfg });
    }
    // Auto mode: skip on Base checkpoints (bundled MTP targets Instruct traces).
    if is_base {
        return Ok(MtpResolution::SkippedBase);
    }
    let mut probes = vec![ckpt.join("mtp.safetensors")];
    if let Some(parent) = model.parent() {
        let p = parent.join("mtp.safetensors");
        if p != probes[0] {
            probes.push(p);
        }
    }
    let Some(found) = probes.into_iter().find(|p| p.is_file()) else {
        return Ok(MtpResolution::NotFound);
    };
    if let Err(e) = SafeTensors::open(&found) {
        return Ok(MtpResolution::Rejected(format!("{}: {e}", found.display())));
    }
    match load_draft_config(ckpt, &found) {
        Ok(cfg) => Ok(MtpResolution::Ready { path: found, cfg }),
        Err(e) => Ok(MtpResolution::Rejected(format!("{}: {e}", found.display()))),
    }
}

/// Per-request speculative decoding telemetry summary (included in `timings.spec`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SpecStats {
    pub cycles: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub emitted_in_spec: usize,
}

impl SpecStats {
    pub fn record_cycle(&mut self, drafted: usize, accepted: usize, emitted: usize) {
        self.cycles += 1;
        self.drafted += drafted;
        self.accepted += accepted;
        self.emitted_in_spec += emitted;
    }

    pub fn accept_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }

    pub fn tokens_per_cycle(&self) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            self.emitted_in_spec as f64 / self.cycles as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gumbel_23bit_endpoints_are_strictly_open_and_finite() {
        let u_min = gumbel_uniform_from_23bits(0);
        let u_max = gumbel_uniform_from_23bits((1u32 << 23) - 1);
        assert_eq!(u_min, 2.0f32.powi(-24));
        assert_eq!(u_max, 1.0f32 - 2.0f32.powi(-24));
        assert_eq!(u_max.to_bits(), 0x3f7f_ffff);
        assert!(u_min > 0.0 && u_min < 1.0);
        assert!(u_max > 0.0 && u_max < 1.0);

        let g_min = -(-u_min.ln()).ln();
        let g_max = -(-u_max.ln()).ln();
        assert!(g_min.is_finite(), "g_min must be finite, got {g_min}");
        assert!(g_max.is_finite(), "g_max must be finite, got {g_max}");
        assert!(g_min < 0.0 && g_max > 10.0);

        // Contrast: prove why 24-bit would have failed at max endpoint.
        let bad_24 = (((1u32 << 24) - 1) as f32 + 0.5f32) * (1.0f32 / 16_777_216.0f32);
        assert_eq!(bad_24, 1.0f32, "24-bit rounds to 1.0f in IEEE-754 f32");
    }

    #[test]
    fn spec_gumbel_max_matches_softmax_and_is_finite() {
        let logits = [-30.0f32, -5.0, 0.0, 0.4, 1.2, 1.8, 2.1, 30.0 - 27.5];
        let t = 0.7f32;
        let inv_t = 1.0 / t;
        let mut expected = vec![0.0f64; logits.len()];
        compute_softmax_f64(&logits, t as f64, &mut expected);

        let n_draws = 100_000usize;
        let mut counts = vec![0usize; logits.len()];
        let mut rng = Rng::new(0xDEAD_BEEF_1234_5678);
        for _ in 0..n_draws {
            let seed = rng.next_u64();
            let (id, q) = gumbel_max_sample_cpu(&logits, inv_t, seed);
            assert!(q.is_finite() && (0.0..=1.0001).contains(&q));
            assert!(
                (q as f64 - expected[id as usize]).abs() < 1e-5,
                "q mismatch for id {id}: {q} vs {}",
                expected[id as usize]
            );
            counts[id as usize] += 1;
        }
        let tv: f64 = 0.5
            * counts
                .iter()
                .zip(&expected)
                .map(|(&c, &p)| (c as f64 / n_draws as f64 - p).abs())
                .sum::<f64>();
        assert!(tv < 0.005, "Gumbel-Max TV distance too large: {tv:.6}");

        // Edge logits (-30..+30) stay finite.
        let edge = [-30.0f32, -29.9, 0.0, 29.9, 30.0];
        let (id, q) = gumbel_max_sample_cpu(&edge, 1.0 / 0.1, 42);
        assert!((id as usize) < edge.len() && q.is_finite());
    }

    #[test]
    fn spec_greedy_matches_argmax_banned_and_only() {
        let logits = [1.0f32, 3.0, 3.0, 2.5, -1.0];
        // Tie goes to lower id (1).
        assert_eq!(
            verify_greedy_row(&logits, 1, 1, &[], None, 5).unwrap(),
            VerifyDecision::Accept(1)
        );
        assert_eq!(
            verify_greedy_row(&logits, 1, 2, &[], None, 5).unwrap(),
            VerifyDecision::Reject(1)
        );
        // Banned id 1 skips to id 2.
        assert_eq!(
            verify_greedy_row(&logits, 1, 2, &[1], None, 5).unwrap(),
            VerifyDecision::Accept(2)
        );
        assert_eq!(
            verify_greedy_row(&logits, 1, 1, &[1], None, 5).unwrap(),
            VerifyDecision::Reject(2)
        );
        // `only` restricts to [0, 3, 4] -> best is 3.
        assert_eq!(
            verify_greedy_row(&logits, 1, 3, &[], Some(&[4, 3, 0]), 5).unwrap(),
            VerifyDecision::Accept(3)
        );
        assert_eq!(
            verify_greedy_row(&logits, 1, 1, &[], Some(&[4, 3, 0]), 5).unwrap(),
            VerifyDecision::Reject(3)
        );
        // NaN guard: gpu_argmax == u32::MAX must error.
        assert!(verify_greedy_row(&logits, u32::MAX, 0, &[], None, 5).is_err());
    }

    #[test]
    fn spec_rejection_sampling_recovers_exact_target_distribution() {
        // Test across T in {0.5, 0.7, 1.0, 1.4}, top_p in {0.9, 1.0}, top_k in {0, 4},
        // banned, only, f32 vs exact, and adversarial/mismatched draft distribution q!
        let target_logits = [0.2f32, 1.7, 1.1, -0.4, 2.3, 0.9, -1.5, 1.9, 0.0, 1.4];
        let draft_logits_good = [0.1f32, 1.5, 1.3, -0.2, 2.1, 0.8, -1.0, 2.0, 0.2, 1.2];
        let draft_logits_adv = [2.5f32, -1.0, 0.5, 2.2, -0.8, 1.9, 1.5, -1.2, 2.0, -0.5];

        type SpecCase<'a> = (&'a str, &'a [f32], Params, &'a [u32], Option<&'a [u32]>);
        let configs: Vec<SpecCase<'_>> = vec![
            ("T=0.5 f32", &draft_logits_good, Params { temperature: 0.5, top_p: 1.0, top_k: 0, f32_sampler: true }, &[], None),
            ("T=0.7 f32", &draft_logits_good, Params { temperature: 0.7, top_p: 1.0, top_k: 0, f32_sampler: true }, &[], None),
            ("T=0.7 exact", &draft_logits_good, Params::exact(0.7, 1.0, 0), &[], None),
            ("T=1.0 top_p=0.9", &draft_logits_good, Params::exact(1.0, 0.9, 0), &[], None),
            ("T=1.4 top_k=4", &draft_logits_good, Params::exact(1.4, 1.0, 4), &[], None),
            ("T=0.7 banned", &draft_logits_good, Params::exact(0.7, 1.0, 0), &[4, 7], None),
            ("T=0.7 only", &draft_logits_good, Params::exact(0.7, 1.0, 0), &[], Some(&[1, 3, 5])),
            ("T=0.7 adversarial_q f32", &draft_logits_adv, Params { temperature: 0.7, top_p: 1.0, top_k: 0, f32_sampler: true }, &[], None),
            ("T=1.0 adversarial_q top_p=0.9", &draft_logits_adv, Params::exact(1.0, 0.9, 0), &[], None),
            ("T=0.7 top_k=1 greedy_draft", &draft_logits_adv, Params::exact(0.7, 1.0, 1), &[], None),
        ];

        let n_draws = 100_000usize;
        let mut scratch = SpecScratch::default();
        let mut expected = Vec::new();
        let mut cand = Vec::new();

        for (label, d_logits, params, banned, only) in configs {
            compute_target_probs_f64(&target_logits, banned, only, &params, &mut expected, &mut cand);
            let mode = select_draft_mode(&params);
            let mut rng = Rng::new(0xCAFE_BABE_0000_0001);
            let mut counts = vec![0usize; target_logits.len()];
            let mut draft_reads_on_accept = 0usize;
            let mut draft_reads_on_reject = 0usize;

            for _ in 0..n_draws {
                let (draft_id, draft_q) = match mode {
                    DraftMode::Greedy => (argmax(d_logits, &[]), 1.0f32),
                    DraftMode::Sampled { inv_t, .. } => {
                        let seed = rng.next_u64();
                        gumbel_max_sample_cpu(d_logits, inv_t, seed)
                    }
                };
                let mut read_called = false;
                let dec = verify_sampled_row(
                    &target_logits,
                    4,
                    draft_id,
                    draft_q,
                    mode,
                    || {
                        read_called = true;
                        d_logits
                    },
                    banned,
                    only,
                    &params,
                    &mut rng,
                    &mut scratch,
                    target_logits.len(),
                )
                .unwrap();
                let tok = match dec {
                    VerifyDecision::Accept(t) => {
                        if read_called {
                            draft_reads_on_accept += 1;
                        }
                        t
                    }
                    VerifyDecision::Reject(t) => {
                        if read_called {
                            draft_reads_on_reject += 1;
                        }
                        t
                    }
                };
                assert!(
                    expected[tok as usize] > 0.0,
                    "{label}: emitted zero-probability token {tok} (banned/outside nucleus)"
                );
                counts[tok as usize] += 1;
            }
            assert_eq!(
                draft_reads_on_accept, 0,
                "{label}: draft_logits must NEVER be read on accepted steps"
            );
            if matches!(mode, DraftMode::Sampled { .. }) && !label.contains("top_k=1") {
                assert!(draft_reads_on_reject > 0, "{label}: expected some rejections");
            }
            let tv: f64 = 0.5
                * counts
                    .iter()
                    .zip(&expected)
                    .map(|(&c, &p)| (c as f64 / n_draws as f64 - p).abs())
                    .sum::<f64>();
            assert!(tv < 0.005, "{label}: TV distance {tv:.6} >= 0.005");

            // Chi-square goodness-of-fit over bins with expected count >= 50.
            let mut chi2 = 0.0;
            let mut df = 0usize;
            for (&c, &p) in counts.iter().zip(&expected) {
                let exp_c = p * n_draws as f64;
                if exp_c >= 50.0 {
                    let d = c as f64 - exp_c;
                    chi2 += d * d / exp_c;
                    df += 1;
                }
            }
            if df > 1 {
                // Generous 5-sigma upper bound: df + 5*sqrt(2*df)
                let limit = (df as f64) + 5.0 * (2.0 * df as f64).sqrt();
                assert!(chi2 < limit, "{label}: chi2={chi2:.2} exceeded {limit:.2} (df={df})");
            }
        }
    }

    #[test]
    fn spec_chain_stop_eos_max_tokens_commit_index() {
        // 1. Mid-cycle EOS at accepted draft j = 2 -> commit_a = 2, emitted = 3 tokens.
        let drafts = [10u32, 20, 99, 40, 50];
        let (emitted, acc, commit_a) = run_verify_chain_with_stop(
            drafts.len(),
            |j| Ok(VerifyDecision::Accept(drafts[j])),
            || Ok(60),
            |tok, _| tok == 99,
        )
        .unwrap();
        assert_eq!(emitted, vec![10, 20, 99]);
        assert_eq!(acc, 3);
        assert_eq!(commit_a, 2);

        // 2. Rejection at j = 1 -> commit_a = 1, emitted = 2 tokens (accepted 1).
        let (emitted, acc, commit_a) = run_verify_chain_with_stop(
            drafts.len(),
            |j| {
                if j == 0 {
                    Ok(VerifyDecision::Accept(10))
                } else {
                    Ok(VerifyDecision::Reject(77))
                }
            },
            || unreachable!("bonus must not run on rejection"),
            |_, _| false,
        )
        .unwrap();
        assert_eq!(emitted, vec![10, 77]);
        assert_eq!(acc, 1);
        assert_eq!(commit_a, 1);

        // 3. max_tokens hit on draft j = 3 -> commit_a = 3, bonus skipped.
        let (emitted, acc, commit_a) = run_verify_chain_with_stop(
            drafts.len(),
            |j| Ok(VerifyDecision::Accept(drafts[j])),
            || unreachable!("bonus must not run after max_tokens"),
            |_, count| count >= 4,
        )
        .unwrap();
        assert_eq!(emitted, vec![10, 20, 99, 40]);
        assert_eq!(acc, 4);
        assert_eq!(commit_a, 3);

        // 4. All drafts accepted -> bonus emitted, commit_a = draft_k.
        let (emitted, acc, commit_a) = run_verify_chain_with_stop(
            drafts.len(),
            |j| Ok(VerifyDecision::Accept(drafts[j])),
            || Ok(88),
            |_, _| false,
        )
        .unwrap();
        assert_eq!(emitted, vec![10, 20, 99, 40, 50, 88]);
        assert_eq!(acc, 5);
        assert_eq!(commit_a, 5);
    }

    struct FakeMtpStore {
        cap: usize,
        slot_bytes: usize,
        ring: Vec<Vec<u8>>,
        linear: Vec<u32>,
    }

    impl FakeMtpStore {
        fn new(cap: usize, slot_bytes: usize, max_ctx: usize) -> Self {
            Self {
                cap,
                slot_bytes,
                ring: vec![vec![0u8; slot_bytes]; cap],
                linear: vec![0u32; max_ctx],
            }
        }
        fn push_range(&mut self, bk: &mut MtpBookkeeping, first: usize, n: usize) {
            bk.before_push(self, first, n);
            for p in first..first + n {
                let b = (p as u32).to_le_bytes();
                let mut row = vec![0u8; self.slot_bytes];
                row[..4].copy_from_slice(&b);
                self.ring[p % self.cap] = row;
                self.linear[p] = p as u32 + 1;
            }
            let frnn = vec![(first + n - 1) as f32; bk.hidden];
            bk.pending = None;
            bk.after_push(first + n, &frnn);
        }
        fn ring_tag(&self, slot: usize) -> u32 {
            u32::from_le_bytes(self.ring[slot][..4].try_into().unwrap())
        }
    }

    impl MtpStoreOps for FakeMtpStore {
        fn read_ring_slot(&self, slot: usize) -> Vec<u8> {
            self.ring[slot].clone()
        }
        fn write_ring_slot(&mut self, slot: usize, bytes: &[u8]) {
            self.ring[slot] = bytes.to_vec();
        }
    }

    #[test]
    fn mtp_bookkeeping_cold_extend_back1_checkpoint_and_compaction() {
        let (hidden, cap, max_ctx) = (8usize, 4usize, 32usize);
        let mut store = FakeMtpStore::new(cap, 16, max_ctx);
        let mut bk = MtpBookkeeping::new(hidden, cap, max_ctx);
        let mk_taps = |n: usize| vec![1.0f32; n * 4 * hidden];

        // 1. Prefill 0..6 (wraps ring of cap=4: ring holds positions 2, 3, 4, 5) + checkpoint at 6.
        bk.stage(0, &mk_taps(6)).unwrap();
        assert_eq!(bk.hi(), 6);
        store.push_range(&mut bk, 0, 6);
        bk.set_checkpoint(6).unwrap();
        assert_eq!(bk.ctx_hi, 6);
        assert_eq!(bk.frnn[0], 5.0);
        for p in 2..6 {
            assert_eq!(store.ring_tag(p % cap), p as u32);
        }

        // 2. Extend by 1 token at pos 6 (evicts pos 2 from ring -> checkpoint saves pos 2!).
        assert!(bk.sync_resume(&mut store, 6, Resume::Extend));
        bk.stage(6, &mk_taps(1)).unwrap();
        store.push_range(&mut bk, 6, 1);
        assert_eq!(store.ring_tag(6 % cap), 6);
        assert_eq!(bk.ckpt.as_ref().unwrap().saved.len(), 1);
        assert!(bk.ckpt.as_ref().unwrap().saved.contains_key(&2));

        // 3. Back1 on flushed pos 6 -> restores pos 2 into ring & frnn = 5.0 & ctx_hi = 6!
        assert!(bk.sync_resume(&mut store, 6, Resume::Back1));
        assert_eq!(bk.ctx_hi, 6);
        assert_eq!(bk.frnn[0], 5.0);
        assert_eq!(store.ring_tag(2 % cap), 2, "Back1 undo must restore overwritten ring slot");

        // 4. Stage 1 row at pos 6 (unflushed) and Back1 -> drops pending row cleanly!
        bk.stage(6, &mk_taps(1)).unwrap();
        assert_eq!(bk.hi(), 7);
        assert!(bk.sync_resume(&mut store, 6, Resume::Back1));
        assert_eq!(bk.hi(), 6);
        assert!(bk.pending.is_none());

        // 5. Generate 10 more tokens (pos 6..16, wrapping ring 2.5x) then Resume::Checkpoint(6)!
        store.push_range(&mut bk, 6, 5);
        store.push_range(&mut bk, 11, 5);
        assert_eq!(bk.ctx_hi, 16);
        assert_eq!(bk.ckpt.as_ref().unwrap().saved.len(), 4); // saved all 4 visible ring slots 2,3,4,5
        assert!(bk.sync_resume(&mut store, 6, Resume::Checkpoint));
        assert_eq!(bk.ctx_hi, 6);
        assert_eq!(bk.frnn[0], 5.0);
        for p in 2..6 {
            assert_eq!(store.ring_tag(p % cap), p as u32, "Checkpoint restore missed pos {p}");
        }
        // Layer 1 linear positions 0..6 were untouched throughout.
        for p in 0..6 {
            assert_eq!(store.linear[p], p as u32 + 1);
        }

        // 6. Compaction / divergent prompt -> Resume::Cold resets everything cleanly.
        assert!(bk.sync_resume(&mut store, 0, Resume::Cold));
        assert_eq!(bk.hi(), 0);
        assert!(bk.ckpt.is_none());
        assert_eq!(bk.frnn[0], 0.0);

        // 7. Defensive invariant: Extend with mismatched pos returns false.
        assert!(!bk.sync_resume(&mut store, 9, Resume::Extend));
    }

    #[test]
    fn adaptive_draft_k_controller_steps_down_and_bails_out_then_probes() {
        let mut ctrl = AdaptiveDraftK::new();
        assert_eq!(ctrl.next_k(7), 7);
        assert_eq!(ctrl.next_k(3), 3);

        // Sustained low acceptance drives EMA down: 7 -> 4 -> 2 -> 16-token plain fallback.
        let mut saw_4 = false;
        let mut saw_2 = false;
        for _ in 0..20 {
            let k = ctrl.next_k(7);
            if k == 4 {
                saw_4 = true;
            }
            if k == 2 {
                saw_2 = true;
            }
            if k == 0 {
                break;
            }
            ctrl.on_spec_cycle(0, k);
        }
        assert!(saw_4 && saw_2, "controller must step down through k=4 and k=2");
        assert_eq!(ctrl.next_k(7), 0, "controller must enter plain fallback after low streak");
        assert_eq!(ctrl.fallback_tokens, AdaptiveDraftK::FALLBACK_WINDOW);

        // 16 plain tokens elapse -> probes with draft_k = 4!
        for _ in 0..AdaptiveDraftK::FALLBACK_WINDOW {
            assert_eq!(ctrl.next_k(7), 0);
            ctrl.on_plain_token();
        }
        assert_eq!(ctrl.next_k(7), 4, "must probe draft_k=4 after fallback window");

        // Good acceptance climbs back to draft_k = 7.
        for _ in 0..8 {
            ctrl.on_spec_cycle(5, 7);
        }
        assert_eq!(ctrl.next_k(7), 7);
    }

    #[test]
    fn resolve_mtp_handles_off_base_missing_and_corrupt() {
        let tmp = std::env::temp_dir().join(format!("inkpot-spec-res-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let model = tmp.join("model.safetensors");

        assert!(matches!(
            resolve_mtp(SpecMode::Off, None, &tmp, &model, false).unwrap(),
            MtpResolution::Disabled
        ));
        assert!(matches!(
            resolve_mtp(SpecMode::Auto, None, &tmp, &model, true).unwrap(),
            MtpResolution::SkippedBase
        ));
        assert!(matches!(
            resolve_mtp(SpecMode::Auto, None, &tmp, &model, false).unwrap(),
            MtpResolution::NotFound
        ));
        // Explicit missing --mtp is fatal.
        let missing = tmp.join("missing.safetensors");
        assert!(resolve_mtp(SpecMode::Auto, Some(&missing), &tmp, &model, false).is_err());

        // Corrupt mtp.safetensors in auto mode -> graceful Rejected fallback.
        std::fs::write(tmp.join("mtp.safetensors"), b"not safetensors").unwrap();
        assert!(matches!(
            resolve_mtp(SpecMode::Auto, None, &tmp, &model, false).unwrap(),
            MtpResolution::Rejected(_)
        ));
        // Same corrupt file with explicit --mtp -> fatal error.
        assert!(
            resolve_mtp(SpecMode::Auto, Some(&tmp.join("mtp.safetensors")), &tmp, &model, false)
                .is_err()
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
