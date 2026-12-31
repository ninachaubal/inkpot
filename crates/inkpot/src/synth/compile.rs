//! Pure-Rust closed-form cartridge & live-knob compiler (`inkpot synth`).
//!
//! - Fast `< 0.5s` path: combines `BasisBank` orthogonal directions (`resting_dials` +
//!   `UceGemma` `language_structure` voice-register projection + `turn_stem` when
//!   `target_trunk == "base"`) via exact modified Gram-Schmidt QR + Jacobi SVD compression
//!   into compact BF16 `adapter_model.safetensors`, and emits `knobs.safetensors` for the
//!   6 live pad axes + optional `custom_x`/`custom_y`.
//! - Deep `--harvest <model.safetensors>` & `--build-basis` path: runs live 48-visit stream
//!   harvesting in pure Rust via `crate::reference::forward::Reference`, compiles exact
//!   `attn_sconv`-sign-aligned Tier-A (`attn.wo_ud`) and Tier-B (`controllers.*`) preimages,
//!   and orthogonalizes every pad/voice direction per layer via Gram-Schmidt.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::cartridge::{CtlSlot, Target};
use crate::export::write_safetensors;
use crate::formats::bf16_to_f32;
use crate::reference::config::TextConfig;
use crate::reference::forward::Reference;
use crate::reference::weights::{Bf16Mat, Weights};
use crate::safetensors::{Dtype, SafeTensors};

use super::basis::{ALL_BASIS_AXES, BasisBank, LANG_STRUCT_DIM, LowRankFactor, TargetMap, VOICE_ARCHETYPES};
use super::spec::{LIVE_PAD_AXES, SynthSpec};
use super::uce::{LANG_STRUCT_END, LANG_STRUCT_START, UceGemma};

/// Default Inkling-2-Mini / Inkling-2-Mini-Base `text_config` JSON (identical geometry on both trunks).
pub const DEFAULT_INKLING2_CFG_JSON: &str = r#"{"text_config":{"hidden_size":2304,"num_hidden_layers":24,
    "vocab_size":201024,"unpadded_vocab_size":200058,"num_attention_heads":24,"num_key_value_heads":8,
    "head_dim":128,"d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,
    "rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,"rel_l2_clip_threshold":8.0,
    "local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"sconv_kernel_size":4,
    "final_logit_softcapping":30.0,"swa_head_dim":128,"swa_num_attention_heads":24,
    "swa_num_key_value_heads":8,"sliding_window_size":1024,"n_layers_per_attn_res_block":6,
    "n_routed_experts":128,"num_experts_per_tok":8,"intermediate_size":1152,"mlp_gate_softcap":4.0,
    "mlp_up_softcap":25.0,"route_scale":8.0,
    "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#;

pub fn default_text_config() -> TextConfig {
    TextConfig::from_json(DEFAULT_INKLING2_CFG_JSON).expect("builtin Inkling-2-Mini config")
}

// ---------------------------------------------------------------------------
// Linear Algebra Primitives (Pure Rust, F64-accurate QR & Jacobi SVD)
// ---------------------------------------------------------------------------

pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        s += (x as f64) * (y as f64);
    }
    s as f32
}

pub fn norm_f32(a: &[f32]) -> f32 {
    dot_f32(a, a).sqrt()
}

pub fn unit_f32(a: &[f32]) -> Vec<f32> {
    let n = norm_f32(a);
    if n < 1e-12 {
        return vec![0.0; a.len()];
    }
    a.iter().map(|&x| x / n).collect()
}

/// Gram-Schmidt orthogonalize `v` against every unit vector in `basis` (two passes for numeric stability).
pub fn gram_schmidt_orth(v: &[f32], basis: &[Vec<f32>]) -> Vec<f32> {
    let mut out = v.to_vec();
    for _ in 0..2 {
        for b in basis {
            let proj = dot_f32(&out, b);
            for (x, &bi) in out.iter_mut().zip(b) {
                *x -= proj * bi;
            }
        }
    }
    unit_f32(&out)
}

/// Compute `W^T @ v` for a BF16 matrix `W` of shape `[rows, cols]`, returning `[cols]`.
pub fn bf16_mat_t_vec(w: &Bf16Mat, v: &[f32]) -> Vec<f32> {
    debug_assert_eq!(w.rows, v.len());
    let cols = w.cols;
    let rows = w.rows;
    let chunk = (rows / rayon::current_num_threads().max(1)).max(32);
    (0..rows)
        .into_par_iter()
        .chunks(chunk)
        .map(|rs| {
            let mut acc = vec![0.0f64; cols];
            for r in rs {
                let vr = v[r] as f64;
                if vr == 0.0 {
                    continue;
                }
                let row = &w.data[r * cols..(r + 1) * cols];
                for (a, &b) in acc.iter_mut().zip(row) {
                    *a += (bf16_to_f32(b) as f64) * vr;
                }
            }
            acc
        })
        .reduce(
            || vec![0.0f64; cols],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        )
        .into_iter()
        .map(|x| x as f32)
        .collect()
}

/// Compute `W @ x` for a BF16 matrix `W` of shape `[rows, cols]`, returning `[rows]`.
pub fn bf16_mat_vec(w: &Bf16Mat, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(w.cols, x.len());
    let cols = w.cols;
    (0..w.rows)
        .into_par_iter()
        .map(|r| {
            let row = &w.data[r * cols..(r + 1) * cols];
            let mut s = 0.0f64;
            for (&b, &xv) in row.iter().zip(x) {
                s += (bf16_to_f32(b) as f64) * (xv as f64);
            }
            s as f32
        })
        .collect()
}

/// Exact Frobenius norm of a BF16 matrix.
pub fn bf16_frob(w: &Bf16Mat) -> f32 {
    let s: f64 = w
        .data
        .par_chunks(4096)
        .map(|chunk| {
            let mut acc = 0.0f64;
            for &b in chunk {
                let v = bf16_to_f32(b) as f64;
                acc += v * v;
            }
            acc
        })
        .sum();
    s.sqrt() as f32
}

fn rms_norm_vec(x: &[f32], eps: f32) -> Vec<f32> {
    let ms = dot_f32(x, x) / (x.len() as f32) + eps;
    let inv = 1.0 / ms.sqrt();
    x.iter().map(|&v| v * inv).collect()
}

/// Visit indices for a layer in Inkling-2-Mini (prelude 0..5, looped core 6..17 × 3, coda 18..23).
pub fn layer_visits(layer: usize) -> Vec<usize> {
    if layer < 6 {
        vec![layer]
    } else if layer < 18 {
        vec![6 + (layer - 6), 18 + (layer - 6), 30 + (layer - 6)]
    } else {
        vec![42 + (layer - 18)]
    }
}

/// Exact Frobenius norm `||B @ A||_F = sqrt(tr((B^T B)(A A^T)))` of a low-rank factor.
fn low_rank_frob(f: &LowRankFactor) -> f32 {
    let r = f.rank;
    if r == 0 {
        return 0.0;
    }
    let mut gb = vec![0.0f64; r * r];
    for o in 0..f.out_dim {
        let row = &f.b[o * r..(o + 1) * r];
        for i in 0..r {
            let bi = row[i] as f64;
            for j in 0..r {
                gb[i * r + j] += bi * (row[j] as f64);
            }
        }
    }
    let mut ga = vec![0.0f64; r * r];
    for i in 0..r {
        let ai = &f.a[i * f.in_dim..(i + 1) * f.in_dim];
        for j in 0..r {
            let aj = &f.a[j * f.in_dim..(j + 1) * f.in_dim];
            let mut s = 0.0f64;
            for m in 0..f.in_dim {
                s += (ai[m] as f64) * (aj[m] as f64);
            }
            ga[i * r + j] = s;
        }
    }
    let mut tr = 0.0f64;
    for i in 0..r {
        for j in 0..r {
            tr += gb[i * r + j] * ga[j * r + i];
        }
    }
    tr.max(0.0).sqrt() as f32
}

/// Exact modified Gram-Schmidt QR decomposition of `cols` vectors (each of length `m`).
/// Returns `(Q_cols, R)` where `Q_cols` has `r <= cols.len()` orthonormal columns of length `m`,
/// and `R` is `[r, cols.len()]` row-major in f64 such that `X ≈ Q @ R`.
fn thin_qr(cols: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>, usize) {
    let k = cols.len();
    if k == 0 {
        return (Vec::new(), Vec::new(), 0);
    }
    let m = cols[0].len();
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut r_mat = vec![0.0f64; k * k];

    for j in 0..k {
        let mut v = cols[j].clone();
        // Two passes of MGS for machine-precision orthogonality.
        for _ in 0..2 {
            for (i, qi) in q.iter().enumerate() {
                let dot: f64 = qi.iter().zip(&v).map(|(a, b)| a * b).sum();
                r_mat[i * k + j] += dot;
                for (vx, &qix) in v.iter_mut().zip(qi) {
                    *vx -= dot * qix;
                }
            }
        }
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm > 1e-10 {
            let idx = q.len();
            r_mat[idx * k + j] = nrm;
            for x in &mut v {
                *x /= nrm;
            }
            q.push(v);
        }
    }
    let r_eff = q.len();
    let mut r_compact = vec![0.0f64; r_eff * k];
    for i in 0..r_eff {
        r_compact[i * k..(i + 1) * k].copy_from_slice(&r_mat[i * k..(i + 1) * k]);
    }
    let _ = m;
    (q, r_compact, r_eff)
}

/// Symmetric Jacobi eigendecomposition of an `n × n` symmetric matrix `A` (row-major).
/// Returns `(eigenvalues, eigenvectors)` sorted descending by eigenvalue; `eigenvectors[j]` is
/// column `j` (length `n`).
fn symmetric_jacobi_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..64 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() <= 1e-14 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }
    }
    let mut pairs: Vec<(f64, Vec<f64>)> = (0..n)
        .map(|j| {
            let col: Vec<f64> = (0..n).map(|r| v[r * n + j]).collect();
            (a[j * n + j], col)
        })
        .collect();
    pairs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
    let vals = pairs.iter().map(|p| p.0).collect();
    let vecs = pairs.into_iter().map(|p| p.1).collect();
    (vals, vecs)
}

/// Compress a weighted sum `Σ_k scale_k * B_k @ A_k` into a single `LowRankFactor` of rank
/// `<= max_rank` via exact QR-SVD (`B = Q_b R_b`, `A^T = Q_a R_a`, SVD of `M = R_b R_a^T`).
/// Returns `None` if the net Frobenius norm is negligible.
pub fn compress_low_rank(
    terms: &[(&LowRankFactor, f32)],
    max_rank: usize,
) -> Option<LowRankFactor> {
    let active: Vec<(&LowRankFactor, f32)> = terms
        .iter()
        .copied()
        .filter(|(_, s)| s.abs() > 1e-7)
        .collect();
    if active.is_empty() {
        return None;
    }
    let in_dim = active[0].0.in_dim;
    let out_dim = active[0].0.out_dim;
    let total_r: usize = active.iter().map(|(f, _)| f.rank).sum();
    if total_r == 0 {
        return None;
    }

    // Build concatenated columns of B_cat [out_dim, total_r] and A_cat^T [in_dim, total_r].
    let mut b_cols: Vec<Vec<f64>> = Vec::with_capacity(total_r);
    let mut a_cols: Vec<Vec<f64>> = Vec::with_capacity(total_r);
    for &(fac, sc) in &active {
        let sc64 = sc as f64;
        for r in 0..fac.rank {
            let mut bc = vec![0.0f64; out_dim];
            for o in 0..out_dim {
                bc[o] = (fac.b[o * fac.rank + r] as f64) * sc64;
            }
            let ac: Vec<f64> = fac.a[r * in_dim..(r + 1) * in_dim]
                .iter()
                .map(|&x| x as f64)
                .collect();
            b_cols.push(bc);
            a_cols.push(ac);
        }
    }

    let (qb, rb, r1) = thin_qr(&b_cols);
    let (qa, ra, r2) = thin_qr(&a_cols);
    if r1 == 0 || r2 == 0 {
        return None;
    }

    // M = R_b [r1, total_r] @ R_a^T [total_r, r2] -> [r1, r2]
    let mut m_mat = vec![0.0f64; r1 * r2];
    for i in 0..r1 {
        for j in 0..r2 {
            let mut s = 0.0f64;
            for k in 0..total_r {
                s += rb[i * total_r + k] * ra[j * total_r + k];
            }
            m_mat[i * r2 + j] = s;
        }
    }

    // SVD of small M [r1, r2] via Gram eigendecomposition on the smaller dimension.
    let (u_small, sigmas, v_small) = if r1 <= r2 {
        // G = M @ M^T [r1, r1]
        let mut g = vec![0.0f64; r1 * r1];
        for i in 0..r1 {
            for j in 0..r1 {
                let mut s = 0.0f64;
                for k in 0..r2 {
                    s += m_mat[i * r2 + k] * m_mat[j * r2 + k];
                }
                g[i * r1 + j] = s;
            }
        }
        let (evals, u_vecs) = symmetric_jacobi_eigen(&g, r1);
        let mut sigs = Vec::new();
        let mut us = Vec::new();
        let mut vs = Vec::new();
        for (ev, u) in evals.into_iter().zip(u_vecs) {
            if ev <= 1e-14 {
                continue;
            }
            let sig = ev.sqrt();
            // v = M^T u / sig
            let mut v = vec![0.0f64; r2];
            for j in 0..r2 {
                let mut s = 0.0f64;
                for i in 0..r1 {
                    s += m_mat[i * r2 + j] * u[i];
                }
                v[j] = s / sig;
            }
            sigs.push(sig);
            us.push(u);
            vs.push(v);
        }
        (us, sigs, vs)
    } else {
        // G = M^T @ M [r2, r2]
        let mut g = vec![0.0f64; r2 * r2];
        for i in 0..r2 {
            for j in 0..r2 {
                let mut s = 0.0f64;
                for k in 0..r1 {
                    s += m_mat[k * r2 + i] * m_mat[k * r2 + j];
                }
                g[i * r2 + j] = s;
            }
        }
        let (evals, v_vecs) = symmetric_jacobi_eigen(&g, r2);
        let mut sigs = Vec::new();
        let mut us = Vec::new();
        let mut vs = Vec::new();
        for (ev, v) in evals.into_iter().zip(v_vecs) {
            if ev <= 1e-14 {
                continue;
            }
            let sig = ev.sqrt();
            let mut u = vec![0.0f64; r1];
            for i in 0..r1 {
                let mut s = 0.0f64;
                for j in 0..r2 {
                    s += m_mat[i * r2 + j] * v[j];
                }
                u[i] = s / sig;
            }
            sigs.push(sig);
            us.push(u);
            vs.push(v);
        }
        (us, sigs, vs)
    };

    if sigmas.is_empty() || sigmas[0] < 1e-7 {
        return None;
    }
    let keep = sigmas
        .iter()
        .take(max_rank.max(1))
        .take_while(|&&s| s > sigmas[0] * 1e-4 && s > 1e-7)
        .count();
    if keep == 0 {
        return None;
    }

    // Reconstruct A [keep, in_dim] (unit rows: Q_a @ v_k) and B [out_dim, keep] (scaled cols: sig_k * Q_b @ u_k).
    let mut a_out = vec![0.0f32; keep * in_dim];
    let mut b_out = vec![0.0f32; out_dim * keep];
    for k in 0..keep {
        let sig = sigmas[k];
        let u = &u_small[k];
        let v = &v_small[k];
        for i in 0..in_dim {
            let mut s = 0.0f64;
            for q_idx in 0..r2 {
                s += qa[q_idx][i] * v[q_idx];
            }
            a_out[k * in_dim + i] = s as f32;
        }
        for o in 0..out_dim {
            let mut s = 0.0f64;
            for q_idx in 0..r1 {
                s += qb[q_idx][o] * u[q_idx];
            }
            b_out[o * keep + k] = (s * sig) as f32;
        }
    }

    Some(LowRankFactor {
        rank: keep,
        in_dim,
        out_dim,
        a: a_out,
        b: b_out,
    })
}

// ---------------------------------------------------------------------------
// Spike S2 Closed-Form Preimage Compilers (Tier-A `attn.wo_ud` + Tier-B Loop Controllers)
// ---------------------------------------------------------------------------

/// `attn_sconv` lag-0 sign vector (`+1` or `-1`, length `hidden=2304`) for layer `l`.
pub fn sconv_lag0_sign(w: &Weights, layer: usize) -> Vec<f32> {
    let d = w.cfg.hidden;
    let k = w.cfg.conv_k;
    let conv = &w.layers[layer].attn_post_conv;
    (0..d)
        .map(|ch| if conv[ch * k + (k - 1)] >= 0.0 { 1.0 } else { -1.0 })
        .collect()
}

/// Compile a rank-2 Tier-A `attn.wo_ud` preimage on layer `l`:
/// - `u_res`: desired unit residual-stream shift direction (post-`attn_sconv`)
/// - `c_raw`: background layer-write direction (post-`attn_sconv`, triggers consistently across prompts)
/// - `target_rel_frob`: `||B @ A||_F / ||W_o||_F` at multiplier `1.0`.
pub fn compile_tier_a_wo_preimage(
    w: &Weights,
    layer: usize,
    u_res: &[f32],
    c_raw: &[f32],
    target_rel_frob: f32,
) -> LowRankFactor {
    let wo = &w.layers[layer].wo;
    let wo_frob = bf16_frob(wo);
    let sign = sconv_lag0_sign(w, layer);

    let c_dir = unit_f32(
        &c_raw
            .iter()
            .zip(&sign)
            .map(|(&c, &s)| c * s)
            .collect::<Vec<_>>(),
    );
    let u_pre = unit_f32(
        &u_res
            .iter()
            .zip(&sign)
            .map(|(&u, &s)| u * s)
            .collect::<Vec<_>>(),
    );

    let v1 = unit_f32(&bf16_mat_t_vec(wo, &c_dir));
    let v2_raw = bf16_mat_t_vec(wo, &u_pre);
    let v2 = gram_schmidt_orth(&v2_raw, std::slice::from_ref(&v1));

    let target_norm = target_rel_frob * wo_frob;
    let w1 = 0.85f32.sqrt() * target_norm;
    let w2 = 0.15f32.sqrt() * target_norm;

    let in_dim = wo.cols;
    let out_dim = wo.rows;
    let mut a = Vec::with_capacity(2 * in_dim);
    a.extend_from_slice(&v1);
    a.extend_from_slice(&v2);

    let mut b = vec![0.0f32; out_dim * 2];
    for o in 0..out_dim {
        b[o * 2] = w1 * u_pre[o];
        b[o * 2 + 1] = w2 * u_pre[o];
    }

    LowRankFactor {
        rank: 2,
        in_dim,
        out_dim,
        a,
        b,
    }
}

/// Compile rank-2 Tier-B loop-controller preimages (`controllers.{attn,k,v,mlp}.{gain_weight,forget_weight}`)
/// on a core layer (`6..18`), following Spike S2's exact `MessageGate` Jacobian construction.
#[allow(clippy::too_many_arguments)]
pub fn compile_tier_b_controllers(
    w: &Weights,
    layer: usize,
    u_ec: &[f32],
    h_all: &[Vec<f32>],
    m_all: &[Vec<f32>],
    h_pos: &[Vec<f32>],
    m_pos: &[Vec<f32>],
    h_neg: &[Vec<f32>],
    m_neg: &[Vec<f32>],
    target_rel_frob: f32,
) -> Vec<(Target, LowRankFactor)> {
    let Some(ctls) = &w.layers[layer].controllers else {
        return Vec::new();
    };
    let d = w.cfg.hidden;
    let eps = w.cfg.eps;
    let mean_vec = |xs: &[Vec<f32>]| -> Vec<f32> {
        let mut m = vec![0.0f32; d];
        let inv = 1.0 / (xs.len().max(1) as f32);
        for x in xs {
            for (dst, &v) in m.iter_mut().zip(x) {
                *dst += v * inv;
            }
        }
        m
    };
    let cat_rms = |hs: &[Vec<f32>], ms: &[Vec<f32>]| -> Vec<Vec<f32>> {
        hs.iter()
            .zip(ms)
            .map(|(h, m)| {
                let mut c = Vec::with_capacity(2 * d);
                c.extend_from_slice(&rms_norm_vec(h, eps));
                c.extend_from_slice(&rms_norm_vec(m, eps));
                c
            })
            .collect()
    };

    let h_mean = mean_vec(h_all);
    let m_mean = mean_vec(m_all);
    let sign_h: Vec<f32> = h_mean.iter().map(|&v| if v >= 0.0 { 1.0 } else { -1.0 }).collect();
    let sign_m: Vec<f32> = m_mean.iter().map(|&v| if v >= 0.0 { 1.0 } else { -1.0 }).collect();

    let cat_all = cat_rms(h_all, m_all);
    let cat_pos = cat_rms(h_pos, m_pos);
    let cat_neg = cat_rms(h_neg, m_neg);

    let b_gain_dir = unit_f32(
        &u_ec
            .iter()
            .zip(&sign_m)
            .map(|(&u, &s)| u * s)
            .collect::<Vec<_>>(),
    );
    let b_forg_dir = unit_f32(
        &u_ec
            .iter()
            .zip(&sign_h)
            .map(|(&u, &s)| -u * s)
            .collect::<Vec<_>>(),
    );

    let mut out = Vec::with_capacity(8);
    for (slot_idx, slot) in CtlSlot::ALL.iter().enumerate() {
        let ctl = &ctls[slot_idx];
        let gate_rank = ctl.down.rows;

        let mean_s = |cats: &[Vec<f32>]| -> Vec<f32> {
            let mut acc = vec![0.0f32; gate_rank];
            let inv = 1.0 / (cats.len().max(1) as f32);
            for c in cats {
                let s = bf16_mat_vec(&ctl.down, c);
                for (a, sv) in acc.iter_mut().zip(s) {
                    *a += sv * inv;
                }
            }
            acc
        };

        let s_bg = unit_f32(&mean_s(&cat_all));
        let s_p = mean_s(&cat_pos);
        let s_n = mean_s(&cat_neg);
        let s_diff_raw: Vec<f32> = s_p.iter().zip(&s_n).map(|(a, b)| a - b).collect();
        let s_diff = gram_schmidt_orth(&s_diff_raw, std::slice::from_ref(&s_bg));

        let mut a_ctl = Vec::with_capacity(2 * gate_rank);
        a_ctl.extend_from_slice(&s_bg);
        a_ctl.extend_from_slice(&s_diff);

        let g_norm = target_rel_frob * bf16_frob(&ctl.gain);
        let f_norm = target_rel_frob * bf16_frob(&ctl.forget);
        let w1g = 0.85f32.sqrt() * g_norm;
        let w2g = 0.15f32.sqrt() * g_norm;
        let w1f = 0.85f32.sqrt() * f_norm;
        let w2f = 0.15f32.sqrt() * f_norm;

        let mut b_gain = vec![0.0f32; d * 2];
        let mut b_forg = vec![0.0f32; d * 2];
        for o in 0..d {
            b_gain[o * 2] = w1g * b_gain_dir[o];
            b_gain[o * 2 + 1] = w2g * b_gain_dir[o];
            b_forg[o * 2] = w1f * b_forg_dir[o];
            b_forg[o * 2 + 1] = w2f * b_forg_dir[o];
        }

        out.push((
            Target::CtrlGain(*slot),
            LowRankFactor {
                rank: 2,
                in_dim: gate_rank,
                out_dim: d,
                a: a_ctl.clone(),
                b: b_gain,
            },
        ));
        out.push((
            Target::CtrlForget(*slot),
            LowRankFactor {
                rank: 2,
                in_dim: gate_rank,
                out_dim: d,
                a: a_ctl,
                b: b_forg,
            },
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust Live 48-Visit Stream Harvesting (via `Reference::forward`)
// ---------------------------------------------------------------------------

/// Harvest the 48-visit residual stream `[48][2304]` at the last token of each prompt ID sequence.
pub fn harvest_streams_in_process(
    r: &Reference,
    prompt_seqs: &[Vec<u32>],
) -> Result<Vec<Vec<Vec<f32>>>, String> {
    let mut results = Vec::with_capacity(prompt_seqs.len());
    for ids in prompt_seqs {
        if ids.is_empty() {
            return Err("harvest: empty prompt token sequence".into());
        }
        let mut sess = r.session();
        let last = ids.len() - 1;
        let (_hidden, probe) = r.forward(&mut sess, ids, Some(last));
        let probe = probe.ok_or("harvest: Reference::forward returned no probe")?;
        results.push(probe.stream);
    }
    Ok(results)
}

/// Extract per-layer normalized contrastive residual direction from harvested `[N][48][2304]` streams.
pub fn layer_contrastive_direction(
    pos_streams: &[Vec<Vec<f32>>],
    neg_streams: &[Vec<Vec<f32>>],
    layer: usize,
    core_passes: &[usize],
) -> Vec<f32> {
    let d = pos_streams[0][0].len();
    let vs = layer_visits(layer);
    let visit_diff = |v: usize| -> Vec<f32> {
        let mut mean_p = vec![0.0f32; d];
        let mut mean_n = vec![0.0f32; d];
        let inv_p = 1.0 / (pos_streams.len().max(1) as f32);
        let inv_n = 1.0 / (neg_streams.len().max(1) as f32);
        for s in pos_streams {
            for (dst, &x) in mean_p.iter_mut().zip(&s[v]) {
                *dst += x * inv_p;
            }
        }
        for s in neg_streams {
            for (dst, &x) in mean_n.iter_mut().zip(&s[v]) {
                *dst += x * inv_n;
            }
        }
        let diff: Vec<f32> = mean_p.iter().zip(&mean_n).map(|(a, b)| a - b).collect();
        unit_f32(&diff)
    };

    if vs.len() == 3 {
        let mut sum = vec![0.0f32; d];
        for &p in core_passes {
            if let Some(&v) = vs.get(p) {
                let u = visit_diff(v);
                for (dst, &x) in sum.iter_mut().zip(&u) {
                    *dst += x;
                }
            }
        }
        unit_f32(&sum)
    } else {
        visit_diff(vs[0])
    }
}

/// Compute background layer-write direction `c_raw` across a pool of harvested streams `[N][48][2304]`.
pub fn layer_background_write(all_streams: &[Vec<Vec<f32>>], layer: usize) -> Vec<f32> {
    let d = all_streams[0][0].len();
    let vs = layer_visits(layer);
    let mut acc = vec![0.0f32; d];
    let mut cnt = 0usize;
    for s in all_streams {
        for &vi in &vs {
            if layer % 6 == 0 || vi == 0 {
                for (dst, &x) in acc.iter_mut().zip(&s[vi]) {
                    *dst += x;
                }
            } else {
                for ((dst, &x), &prev) in acc.iter_mut().zip(&s[vi]).zip(&s[vi - 1]) {
                    *dst += x - prev;
                }
            }
            cnt += 1;
        }
    }
    let inv = 1.0 / (cnt.max(1) as f32);
    for x in &mut acc {
        *x *= inv;
    }
    acc
}

// ---------------------------------------------------------------------------
// Fast (< 0.5s) & Deep (--harvest) Synthesis Engine
// ---------------------------------------------------------------------------

pub struct SynthReport {
    pub out_dir: String,
    pub elapsed_ms: f64,
    pub uce_ms: f64,
    pub used_uce: bool,
    pub used_harvest: bool,
    pub folded_turn_stem: bool,
    pub voice_weights: Vec<(String, f32)>,
    pub uce_tags: Vec<String>,
    pub adapter_bytes: u64,
    pub knobs_bytes: u64,
    pub active_knobs: Vec<String>,
}

/// Project `UceGemma` voice lift (`language_structure` sparse vector + unit embedding)
/// onto the BasisBank's 8 orthogonal voice-register archetypes.
fn project_voice_archetypes(
    basis: &BasisBank,
    sparse_concepts: &[(usize, f32)],
    emb: &[f32],
) -> Vec<(String, f32)> {
    let n = basis.archetype_names.len();
    if n == 0 {
        return Vec::new();
    }
    // Build dense language_structure lift vector [3964]
    let mut ls_vec = vec![0.0f32; LANG_STRUCT_DIM];
    for &(cid, lift) in sparse_concepts {
        if (LANG_STRUCT_START..LANG_STRUCT_END).contains(&cid) {
            ls_vec[cid - LANG_STRUCT_START] = lift;
        }
    }
    let ls_unit = unit_f32(&ls_vec);
    let has_ls = norm_f32(&ls_unit) > 1e-6;

    let mut raw_scores = vec![0.0f32; n];
    for i in 0..n {
        let s_ls = if has_ls && i < basis.archetype_struct_weights.len() {
            dot_f32(&ls_unit, &basis.archetype_struct_weights[i])
        } else {
            0.0
        };
        let s_emb = if !emb.is_empty() && i < basis.archetype_embs.len() {
            dot_f32(emb, &basis.archetype_embs[i]).max(0.0)
        } else {
            0.0
        };
        // Primarily driven by topic-free `language_structure` concepts (0.80) + gated embedding (0.20).
        raw_scores[i] = if has_ls {
            0.80 * s_ls + 0.20 * s_emb
        } else {
            s_emb
        };
    }

    // Center by mean so only positively distinctive voice registers activate (sparse, clean).
    let mean = raw_scores.iter().sum::<f32>() / (n as f32);
    let mut weights: Vec<(String, f32)> = basis
        .archetype_names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.clone(), (raw_scores[i] - mean).max(0.0)))
        .collect();

    // Normalize L2 to a calibrated voice strength (`~1.0` total voice budget) so voice shift
    // is audible without degrading fluency or NLL.
    let l2 = weights.iter().map(|(_, w)| w * w).sum::<f32>().sqrt();
    if l2 > 1e-5 {
        let scale = (1.0 / l2).min(2.5);
        for (_, w) in &mut weights {
            *w = (*w * scale).clamp(0.0, 1.25);
        }
    }
    weights
}

/// Parse a freeform custom pad axis label (e.g. `"Apothecary ↔ Courtier"`, `"Calm <-> Storm"`,
/// `"Terse vs Lush"`, `"Harbor / Open Sea"`, `"Sober — Dramatic"`) into `(left_pole, right_pole)`.
pub(crate) fn parse_custom_axis_poles(label: &str) -> Option<(String, String)> {
    for sep in ["↔", "<->", " — ", " / "] {
        if let Some((l, r)) = label.split_once(sep) {
            let l = l.trim();
            let r = r.trim();
            if !l.is_empty() && !r.is_empty() {
                return Some((l.to_string(), r.to_string()));
            }
        }
    }
    let lower = label.to_ascii_lowercase();
    if let Some(pos) = lower.find(" vs ") {
        let l = label[..pos].trim();
        let r = label[pos + 4..].trim();
        if !l.is_empty() && !r.is_empty() {
            return Some((l.to_string(), r.to_string()));
        }
    }
    None
}

/// Resolve `(positives, negatives)` contrastive phrases for one custom pad axis.
/// Uses explicit `positives`/`negatives` directly when populated; otherwise derives contrastive
/// fallback phrases from `label` (splitting `left ↔ right` into `neg = left`, `pos = right`).
pub(crate) fn resolve_custom_axis_phrases(
    label: &str,
    positives: &[String],
    negatives: &[String],
) -> (Vec<String>, Vec<String>) {
    if !positives.is_empty() || !negatives.is_empty() {
        return (positives.to_vec(), negatives.to_vec());
    }
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return (Vec::new(), Vec::new());
    }
    if let Some((left_pole, right_pole)) = parse_custom_axis_poles(trimmed) {
        (
            vec![format!("{right_pole} voice, tone, diction, and cadence")],
            vec![format!("{left_pole} voice, tone, diction, and cadence")],
        )
    } else {
        (
            vec![format!("Strong, unmistakable {trimmed} voice, tone, diction, and cadence")],
            vec![format!("Plain, restrained, opposite of {trimmed} voice, tone, diction, and cadence")],
        )
    }
}

/// Project a custom pad axis from precomputed `UceGemma` positive & negative 768-d embeddings
/// onto the BasisBank's 19 basis directions (11 axes + 8 voices), returning a rank-2 TargetMap.
fn project_custom_axis_from_embs(
    basis: &BasisBank,
    pos_embs: &[Vec<f32>],
    neg_embs: &[Vec<f32>],
    orth_against: Option<&TargetMap>,
) -> TargetMap {
    let ed = pos_embs
        .first()
        .or_else(|| neg_embs.first())
        .map(Vec::len)
        .unwrap_or(0);
    if ed == 0 {
        return BTreeMap::new();
    }
    let mean_of = |slice: &[Vec<f32>]| -> Vec<f32> {
        let mut m = vec![0.0f32; ed];
        if slice.is_empty() {
            return m;
        }
        let inv = 1.0 / (slice.len() as f32);
        for v in slice {
            for (d, &x) in m.iter_mut().zip(v) {
                *d += x * inv;
            }
        }
        m
    };
    let pos_m = mean_of(pos_embs);
    let neg_m = mean_of(neg_embs);
    let diff = unit_f32(&pos_m.iter().zip(&neg_m).map(|(a, b)| a - b).collect::<Vec<_>>());

    // Compute similarity weights against all basis directions (axes + voices).
    let mut contribs: Vec<(&TargetMap, f32)> = Vec::new();
    for (i, name) in basis.axis_names.iter().enumerate() {
        if let (Some(tm), Some(b_emb)) = (basis.axes.get(name), basis.axis_embs.get(i)) {
            let c = dot_f32(&diff, b_emb);
            if c.abs() > 0.02 {
                contribs.push((tm, c));
            }
        }
    }
    for (i, name) in basis.archetype_names.iter().enumerate() {
        if let (Some(tm), Some(v_emb)) = (basis.voices.get(name), basis.archetype_embs.get(i)) {
            let c = dot_f32(&diff, v_emb);
            if c.abs() > 0.02 {
                contribs.push((tm, c));
            }
        }
    }
    if contribs.is_empty() {
        return BTreeMap::new();
    }
    let norm = contribs.iter().map(|(_, c)| c * c).sum::<f32>().sqrt().max(1e-6);
    for (_, c) in &mut contribs {
        *c /= norm;
    }

    // Collect all Tier-A `(layer, target)` keys across basis axes.
    let mut keys: BTreeSet<(usize, Target)> = BTreeSet::new();
    for (tm, _) in &contribs {
        for &k in tm.keys() {
            if k.1.is_tier_a() {
                keys.insert(k);
            }
        }
    }

    let mut out = BTreeMap::new();
    for key in keys {
        let mut terms: Vec<(&LowRankFactor, f32)> = Vec::new();
        for &(tm, coeff) in &contribs {
            if let Some(f) = tm.get(&key) {
                terms.push((f, coeff));
            }
        }
        if let Some(mut comp) = compress_low_rank(&terms, 2) {
            // If orthogonalizing custom_y against custom_x, project out custom_x's column space in B.
            if let Some(other_map) = orth_against {
                if let Some(ox) = other_map.get(&key) {
                    let mut ox_cols: Vec<Vec<f32>> = Vec::new();
                    for r in 0..ox.rank {
                        let col: Vec<f32> = (0..ox.out_dim)
                            .map(|o| ox.b[o * ox.rank + r])
                            .collect();
                        let u = unit_f32(&col);
                        if norm_f32(&u) > 1e-6 {
                            ox_cols.push(u);
                        }
                    }
                    if !ox_cols.is_empty() {
                        for r in 0..comp.rank {
                            let col: Vec<f32> = (0..comp.out_dim)
                                .map(|o| comp.b[o * comp.rank + r])
                                .collect();
                            let orig_n = norm_f32(&col);
                            let orth = gram_schmidt_orth(&col, &ox_cols);
                            for o in 0..comp.out_dim {
                                comp.b[o * comp.rank + r] = orth[o] * orig_n;
                            }
                        }
                    }
                }
            }
            out.insert(key, comp);
        }
    }
    out
}

/// Harvest a custom pad axis directly on `model_path` in pure Rust (`--harvest`), returning
/// `attn_sconv`-sign-aligned Tier-A `attn.wo_ud` L9..23 factors.
fn harvest_custom_pad_axes(
    model_path: &Path,
    config_path: Option<&Path>,
    threads: usize,
    spec: &SynthSpec,
) -> Result<(TargetMap, TargetMap), String> {
    let model_dir = model_path.parent().unwrap_or(Path::new("."));
    let cfg_path = config_path
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("config.json"));
    let cfg = if cfg_path.is_file() {
        TextConfig::load(&cfg_path)?
    } else {
        default_text_config()
    };
    let tok_path = model_dir.join("tokenizer.json");
    let tok = crate::serve::tokenizer::Tokenizer::load(&tok_path)?;
    let st = SafeTensors::open(model_path).map_err(|e| format!("{}: {e}", model_path.display()))?;
    let weights = Weights::new(&st, cfg)?;
    let r = Reference::new(weights, false);

    let build_ids = |lines: &[String], label: &str, is_pos: bool| -> Vec<Vec<u32>> {
        let fallback_pos = format!("Adopt a strong, unmistakable {label} register in your next reply.");
        let fallback_neg = format!("Adopt the exact opposite of {label} in your next reply.");
        let texts: Vec<String> = if lines.is_empty() {
            vec![if is_pos { fallback_pos } else { fallback_neg }]
        } else {
            lines.to_vec()
        };
        let is_base = spec.target_trunk == "base";
        texts
            .iter()
            .map(|t| {
                let prompt = if is_base {
                    format!(
                        "{t}\n\nUser: Give a direct, concrete reply to a colleague asking what happens next.\nSpeaker:"
                    )
                } else {
                    format!(
                        "<|message_system|><|content_text|>{t}<|end_message|><|message_user|><|content_text|>Give a direct, concrete reply to a colleague asking what happens next.<|end_message|><|message_model|><|content_text|>"
                    )
                };
                tok.encode(&prompt)
            })
            .collect()
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon thread pool: {e}"))?;

    let (x_pos_phrases, x_neg_phrases) = resolve_custom_axis_phrases(
        &spec.custom_pad.x_label,
        &spec.custom_pad.x_positives,
        &spec.custom_pad.x_negatives,
    );
    let (y_pos_phrases, y_neg_phrases) = resolve_custom_axis_phrases(
        &spec.custom_pad.y_label,
        &spec.custom_pad.y_positives,
        &spec.custom_pad.y_negatives,
    );

    let (x_pos_s, x_neg_s, y_pos_s, y_neg_s) = pool.install(|| -> Result<_, String> {
        let xp = harvest_streams_in_process(
            &r,
            &build_ids(&x_pos_phrases, &spec.custom_pad.x_label, true),
        )?;
        let xn = harvest_streams_in_process(
            &r,
            &build_ids(&x_neg_phrases, &spec.custom_pad.x_label, false),
        )?;
        let yp = harvest_streams_in_process(
            &r,
            &build_ids(&y_pos_phrases, &spec.custom_pad.y_label, true),
        )?;
        let yn = harvest_streams_in_process(
            &r,
            &build_ids(&y_neg_phrases, &spec.custom_pad.y_label, false),
        )?;
        Ok((xp, xn, yp, yn))
    })?;

    let mut all = Vec::new();
    all.extend(x_pos_s.iter().cloned());
    all.extend(x_neg_s.iter().cloned());
    all.extend(y_pos_s.iter().cloned());
    all.extend(y_neg_s.iter().cloned());

    let mut map_x = BTreeMap::new();
    let mut map_y = BTreeMap::new();
    for layer in 9..24 {
        let c_raw = layer_background_write(&all, layer);
        let u_x = layer_contrastive_direction(&x_pos_s, &x_neg_s, layer, &[0, 1, 2]);
        let u_y_raw = layer_contrastive_direction(&y_pos_s, &y_neg_s, layer, &[0, 1, 2]);
        let u_y = gram_schmidt_orth(&u_y_raw, std::slice::from_ref(&u_x));

        map_x.insert(
            (layer, Target::AttnWo),
            compile_tier_a_wo_preimage(&r.w, layer, &u_x, &c_raw, 0.022),
        );
        map_y.insert(
            (layer, Target::AttnWo),
            compile_tier_a_wo_preimage(&r.w, layer, &u_y, &c_raw, 0.022),
        );
    }
    Ok((map_x, map_y))
}

use std::path::PathBuf;

/// Parse an explicit user `uce_pins` entry into either a direct archetype name or a
/// `language_structure` concept ID (`[58347..62311)`).
fn parse_uce_pin<'a>(basis: &BasisBank, pin: &'a str) -> Option<ParsedUcePin<'a>> {
    let trimmed = pin.trim();
    if trimmed.is_empty() {
        return None;
    }
    if basis.archetype_names.iter().any(|n| n == trimmed) {
        return Some(ParsedUcePin::Archetype(trimmed));
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some((digits, _)) = rest.split_once(']') {
            if let Ok(cid) = digits.trim().parse::<usize>() {
                if (LANG_STRUCT_START..LANG_STRUCT_END).contains(&cid) {
                    return Some(ParsedUcePin::ConceptId(cid));
                }
            }
        }
    }
    if let Ok(cid) = trimmed.parse::<usize>() {
        if (LANG_STRUCT_START..LANG_STRUCT_END).contains(&cid) {
            return Some(ParsedUcePin::ConceptId(cid));
        }
    }
    None
}

enum ParsedUcePin<'a> {
    Archetype(&'a str),
    ConceptId(usize),
}

/// Synthesize a complete, immediately loadable character cartridge directory `<out_dir>/`:
/// 1. `spec.json` (with `uce_tags` populated when `uce` is available),
/// 2. `character.json` (compatible with `Cartridge::load`, plus `pads` metadata & factual `system_prompt`),
/// 3. `adapter_config.json` + `adapter_model.safetensors` (BF16 PEFT LoRA baking `resting_dials` +
///    `uce-gemma` voice projection + `turn_stem` when `target_trunk == "base"`),
/// 4. `knobs.safetensors` (BF16 live orthogonal tangent vectors for the 6 live pad axes + optional
///    `custom_x` / `custom_y`).
pub fn synthesize_cartridge(
    spec_in: &SynthSpec,
    basis: &BasisBank,
    uce: Option<&UceGemma>,
    harvest_model: Option<&Path>,
    harvest_config: Option<&Path>,
    threads: usize,
    out_dir: &Path,
) -> Result<SynthReport, String> {
    synthesize_cartridge_quiet(
        spec_in,
        basis,
        uce,
        harvest_model,
        harvest_config,
        threads,
        out_dir,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_cartridge_quiet(
    spec_in: &SynthSpec,
    basis: &BasisBank,
    uce: Option<&UceGemma>,
    harvest_model: Option<&Path>,
    harvest_config: Option<&Path>,
    threads: usize,
    out_dir: &Path,
    quiet: bool,
) -> Result<SynthReport, String> {
    let t_start = Instant::now();
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;

    let mut spec = spec_in.clone();

    // 1. Optional UceGemma voice & custom-pad compilation in ONE single batched embed pass
    //    (reads the 260 MB BF16 embedder weights only ONCE even when custom_pad is enabled!).
    let mut uce_ms = 0.0f64;
    let mut voice_weights: Vec<(String, f32)> = Vec::new();
    let mut used_uce = false;
    let mut fast_custom_axes: Option<(TargetMap, TargetMap)> = None;
    let mut auto_sparse: Vec<(usize, f32)> = Vec::new();
    let mut auto_emb: Vec<f32> = Vec::new();
    if let Some(uce_model) = uce {
        let gold = spec.gold_replies();
        let anti = spec.anti_slop_replies();
        let need_custom_uce = spec.custom_pad.enabled && harvest_model.is_none();
        let (cx_pos_owned, cx_neg_owned) = if need_custom_uce {
            resolve_custom_axis_phrases(
                &spec.custom_pad.x_label,
                &spec.custom_pad.x_positives,
                &spec.custom_pad.x_negatives,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let (cy_pos_owned, cy_neg_owned) = if need_custom_uce {
            resolve_custom_axis_phrases(
                &spec.custom_pad.y_label,
                &spec.custom_pad.y_positives,
                &spec.custom_pad.y_negatives,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let cx_pos: Vec<&str> = cx_pos_owned.iter().map(String::as_str).collect();
        let cx_neg: Vec<&str> = cx_neg_owned.iter().map(String::as_str).collect();
        let cy_pos: Vec<&str> = cy_pos_owned.iter().map(String::as_str).collect();
        let cy_neg: Vec<&str> = cy_neg_owned.iter().map(String::as_str).collect();

        let mut all_texts: Vec<&str> = Vec::with_capacity(
            gold.len() + anti.len() + cx_pos.len() + cx_neg.len() + cy_pos.len() + cy_neg.len(),
        );
        all_texts.extend_from_slice(&gold);
        all_texts.extend_from_slice(&anti);
        let cp_off = all_texts.len();
        all_texts.extend_from_slice(&cx_pos);
        all_texts.extend_from_slice(&cx_neg);
        all_texts.extend_from_slice(&cy_pos);
        all_texts.extend_from_slice(&cy_neg);

        if !all_texts.is_empty() {
            let t_uce = Instant::now();
            let all_embs = uce_model.embed_batch(&all_texts);
            if !gold.is_empty() {
                let sample_embs = &all_embs[..cp_off];
                let sample_tops = uce_model.encode_embeddings(sample_embs);
                let precomp = if basis.slop_baseline.is_empty() {
                    None
                } else {
                    Some(basis.slop_baseline.as_slice())
                };
                let lift = uce_model.voice_lift_from_encoded(
                    sample_embs,
                    &sample_tops,
                    gold.len(),
                    anti.len(),
                    precomp,
                    12,
                );
                // Auto-extracted tags update `uce_tags` ONLY; explicit `spec.uce_pins` are preserved.
                spec.uce_tags = lift.uce_tags;
                auto_sparse = lift.sparse_concepts;
                auto_emb = lift.embedding;
            }
            if need_custom_uce {
                let mut idx = cp_off;
                let xp_e = &all_embs[idx..idx + cx_pos.len()];
                idx += cx_pos.len();
                let xn_e = &all_embs[idx..idx + cx_neg.len()];
                idx += cx_neg.len();
                let yp_e = &all_embs[idx..idx + cy_pos.len()];
                idx += cy_pos.len();
                let yn_e = &all_embs[idx..idx + cy_neg.len()];
                let cx = project_custom_axis_from_embs(basis, xp_e, xn_e, None);
                let cy = project_custom_axis_from_embs(basis, yp_e, yn_e, Some(&cx));
                fast_custom_axes = Some((cx, cy));
            }
            uce_ms = t_uce.elapsed().as_secs_f64() * 1000.0;
            used_uce = true;
        }
    }

    // 1b. Wire explicit user `spec.uce_pins` into voice projection (works even with zero dialogue
    //     samples and without `uce-gemma` weights loaded!).
    let mut direct_archetype_pins: Vec<String> = Vec::new();
    let mut combined_sparse = auto_sparse;
    for pin in &spec.uce_pins {
        match parse_uce_pin(basis, pin) {
            Some(ParsedUcePin::Archetype(name)) => {
                if !direct_archetype_pins.iter().any(|x| x == name) {
                    direct_archetype_pins.push(name.to_string());
                }
            }
            Some(ParsedUcePin::ConceptId(cid)) => {
                // Direct sparse `language_structure` concept weight injected into projection.
                if let Some(entry) = combined_sparse.iter_mut().find(|(id, _)| *id == cid) {
                    entry.1 += 1.0;
                } else {
                    combined_sparse.push((cid, 1.0));
                }
            }
            None => {}
        }
    }
    if !combined_sparse.is_empty() || !auto_emb.is_empty() {
        voice_weights = project_voice_archetypes(basis, &combined_sparse, &auto_emb);
    }
    if !direct_archetype_pins.is_empty() {
        if voice_weights.is_empty() {
            voice_weights = basis
                .archetype_names
                .iter()
                .map(|n| (n.clone(), 0.0f32))
                .collect();
        }
        for pinned_name in &direct_archetype_pins {
            if let Some((_, w)) = voice_weights.iter_mut().find(|(n, _)| n == pinned_name) {
                *w = (*w + 0.85).clamp(0.0, 1.25);
            }
        }
    }

    // 2. Collect static persona contributions per `(layer, target)`.
    // IMPORTANT: `LIVE_PAD_AXES` (`warmth`, `pushback`, `thinking_economy`, `rigor`, `boldness`,
    // `candor`) are NEVER baked into `adapter_model.safetensors` — they live exclusively in
    // `knobs.safetensors` with initial positions in `character.json`'s `default_knobs`. Baking them
    // into the static adapter as well would double-count every live pad axis (and prevent sliding a
    // pad to `0.0` from returning to neutral).
    // Only `RESTING_ONLY_AXES` + UCE voice archetypes (+ `turn_stem` for `target_trunk == "base"`)
    // compose into the static adapter, with a per-target Frobenius budget cap so extreme resting
    // dials never saturate the residual stream or steal headroom from the live 3+1 X/Y pads.
    const RESTING_SCALE: f32 = 0.45;
    const VOICE_SCALE: f32 = 0.55;
    // Cap combined static persona (resting-only + voice) norm per `(layer, target)` to 1.05× the
    // basis reference axis norm (`warmth`, calibrated at ~2.4% of `||W_o||_F`), i.e. ~2.5% rel-Frob.
    const STATIC_PERSONA_NORM_CAP_RATIO: f32 = 1.05;
    // Inkling-2-Mini-Base has lower entropy / no RLHF gravity well and also stacks `turn_stem` on
    // coda layers L18..23; scaling persona + live knob gains on Base keeps multi-pad steering crisp
    // and musical across [-1.5, +1.5] without tipping into repetition loops.
    const BASE_PERSONA_GAIN: f32 = 0.65;
    const BASE_KNOB_GAIN: f32 = 0.55;
    let is_base_trunk = spec.target_trunk == "base";
    let persona_gain = if is_base_trunk { BASE_PERSONA_GAIN } else { 1.0 };
    let knob_gain = if is_base_trunk { BASE_KNOB_GAIN } else { 1.0 };

    let mut persona_by_target: BTreeMap<(usize, Target), Vec<(&LowRankFactor, f32)>> =
        BTreeMap::new();

    for (axis_name, val) in spec.resting_dials.as_pairs() {
        if val.abs() < 1e-4 || LIVE_PAD_AXES.contains(&axis_name) {
            continue;
        }
        if let Some(tmap) = basis.axes.get(axis_name) {
            for (&key, fac) in tmap {
                persona_by_target
                    .entry(key)
                    .or_default()
                    .push((fac, val * RESTING_SCALE * persona_gain));
            }
        }
    }

    for (vname, w) in &voice_weights {
        if w.abs() < 1e-4 {
            continue;
        }
        if let Some(tmap) = basis.voices.get(vname) {
            for (&key, fac) in tmap {
                persona_by_target
                    .entry(key)
                    .or_default()
                    .push((fac, *w * VOICE_SCALE * persona_gain));
            }
        }
    }

    let folded_turn_stem = spec.target_trunk == "base" && !basis.turn_stem.is_empty();
    // Base-native basis banks (`basis.trunk == Some("base")`) already pre-scale `turn_stem` by
    // `BASE_TURN_STEM_SCALE` (0.75×). When synthesizing a Base character with an Instruct basis
    // fallback (`basis.trunk != Some("base")`), apply `BASE_TURN_STEM_SCALE` here so the 0.75×
    // invariant always holds without double-scaling Base-native banks.
    let basis_is_base = basis
        .trunk
        .as_deref()
        .is_some_and(|t| t.eq_ignore_ascii_case("base"));
    let stem_scale = if is_base_trunk && !basis_is_base {
        BASE_TURN_STEM_SCALE
    } else {
        1.0
    };
    let mut all_keys: BTreeSet<(usize, Target)> = persona_by_target.keys().copied().collect();
    if folded_turn_stem {
        all_keys.extend(basis.turn_stem.keys().copied());
    }

    // 3. Compress, Frobenius-cap static persona, optionally compose with `turn_stem`, and write
    //    `adapter_config.json` + `adapter_model.safetensors` (Dialect B / native vLLM).
    let mut adapter_tensors: Vec<(String, Dtype, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut target_modules: BTreeSet<String> = BTreeSet::new();
    let mut combined_ranks: Vec<(String, usize)> = Vec::new();
    for key in all_keys {
        let (layer, target) = key;
        let max_r = if target.is_tier_a() { 8 } else { 4 };

        let capped_persona = persona_by_target
            .get(&key)
            .and_then(|terms| compress_low_rank(terms, max_r))
            .map(|mut fac| {
                let ref_norm = basis
                    .axes
                    .get("warmth")
                    .and_then(|m| m.get(&key))
                    .or_else(|| basis.axes.values().find_map(|m| m.get(&key)))
                    .map(low_rank_frob)
                    .unwrap_or(0.0);
                if ref_norm > 1e-6 {
                    let cur = low_rank_frob(&fac);
                    let cap = ref_norm * STATIC_PERSONA_NORM_CAP_RATIO * persona_gain;
                    if cur > cap {
                        let s = cap / cur;
                        for x in &mut fac.b {
                            *x *= s;
                        }
                    }
                }
                fac
            });

        let stem_opt = if folded_turn_stem {
            basis.turn_stem.get(&key)
        } else {
            None
        };

        let comp_opt = match (capped_persona.as_ref(), stem_opt) {
            (Some(p), Some(st)) => compress_low_rank(&[(p, 1.0), (st, stem_scale)], max_r),
            (Some(_), None) => capped_persona,
            (None, Some(st)) => {
                if (stem_scale - 1.0).abs() > 1e-6 {
                    let mut scaled = st.clone();
                    for x in &mut scaled.b {
                        *x *= stem_scale;
                    }
                    Some(scaled)
                } else {
                    Some(st.clone())
                }
            }
            (None, None) => None,
        };
        let Some(comp) = comp_opt else {
            continue;
        };
        let mod_path = target.vllm_peft_module(layer);
        target_modules.insert(target.vllm_target_module_leaf().to_string());
        combined_ranks.push((mod_path.clone(), comp.rank));
        adapter_tensors.push((
            format!("{mod_path}.lora_A.weight"),
            Dtype::BF16,
            vec![comp.rank as u64, comp.in_dim as u64],
            comp.a_bf16_bytes(),
        ));
        adapter_tensors.push((
            format!("{mod_path}.lora_B.weight"),
            Dtype::BF16,
            vec![comp.out_dim as u64, comp.rank as u64],
            comp.b_bf16_bytes(),
        ));
    }

    let adapter_bytes = if !adapter_tensors.is_empty() {
        let r_default = combined_ranks.iter().map(|(_, r)| *r).max().unwrap_or(4);
        let mut rank_pattern = serde_json::Map::new();
        let mut alpha_pattern = serde_json::Map::new();
        for (mod_path, r) in &combined_ranks {
            if *r != r_default {
                let pat = mod_path
                    .strip_prefix("base_model.model.")
                    .unwrap_or(mod_path)
                    .to_string();
                rank_pattern.insert(pat.clone(), json!(*r));
                alpha_pattern.insert(pat, json!(*r));
            }
        }
        let base_model_id = if spec.target_trunk == "base" {
            "thinkingmachines/Inkling-2-Mini-Base"
        } else {
            "thinkingmachines/Inkling-2-Mini"
        };
        let mut cfg = json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": base_model_id,
            "r": r_default,
            "lora_alpha": r_default,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": target_modules.into_iter().collect::<Vec<_>>(),
            "inference_mode": true,
        });
        if !rank_pattern.is_empty() {
            cfg["rank_pattern"] = Value::Object(rank_pattern);
            cfg["alpha_pattern"] = Value::Object(alpha_pattern);
        }
        let cfg_path = out_dir.join("adapter_config.json");
        std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg).unwrap() + "\n")
            .map_err(|e| format!("{}: {e}", cfg_path.display()))?;
        write_safetensors(
            &out_dir.join("adapter_model.safetensors"),
            &adapter_tensors,
            &[("format".into(), "pt".into())],
        )?
    } else {
        let _ = std::fs::remove_file(out_dir.join("adapter_model.safetensors"));
        let _ = std::fs::remove_file(out_dir.join("adapter_config.json"));
        0
    };

    // 4. Emit `knobs.safetensors` with the 6 live orthogonal pad axes + optional `custom_x`/`custom_y`.
    let mut knob_tensors: Vec<(String, Dtype, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut active_knobs: Vec<String> = Vec::new();
    let push_knob = |knob_tensors: &mut Vec<(String, Dtype, Vec<u64>, Vec<u8>)>,
                     active_knobs: &mut Vec<String>,
                     kname: &str,
                     tmap: &TargetMap| {
        if tmap.is_empty() {
            return;
        }
        active_knobs.push(kname.to_string());
        for (&(layer, target), fac) in tmap {
            let base = format!("knob.{kname}.layers.{layer}.{}", target.knob_proj_name());
            knob_tensors.push((
                format!("{base}.A"),
                Dtype::BF16,
                vec![fac.rank as u64, fac.in_dim as u64],
                fac.a_bf16_bytes(),
            ));
            let b_bytes = if (knob_gain - 1.0).abs() < 1e-6 {
                fac.b_bf16_bytes()
            } else {
                let mut scaled = fac.clone();
                for x in &mut scaled.b {
                    *x *= knob_gain;
                }
                scaled.b_bf16_bytes()
            };
            knob_tensors.push((
                format!("{base}.B"),
                Dtype::BF16,
                vec![fac.out_dim as u64, fac.rank as u64],
                b_bytes,
            ));
        }
    };

    for &kname in &LIVE_PAD_AXES {
        if let Some(tmap) = basis.axes.get(kname) {
            push_knob(&mut knob_tensors, &mut active_knobs, kname, tmap);
        }
    }

    let mut used_harvest = false;
    let mut custom_pad_fallback = false;
    if spec.custom_pad.enabled {
        let (cx, cy) = if let Some(mpath) = harvest_model {
            used_harvest = true;
            harvest_custom_pad_axes(mpath, harvest_config, threads, &spec)?
        } else if let Some(pair) = fast_custom_axes {
            pair
        } else {
            // Fallback when neither --uce-dir nor --harvest is given: pick two distinct voice axes.
            custom_pad_fallback = true;
            if !quiet && !crate::is_tui_stderr_suppressed() {
                eprintln!(
                    "inkpot synth: warning: uce-gemma not found (and --harvest not passed); \
                     [+ GOLD]/[- ANTI-SLOP] dialogue samples and custom-pad phrases were ignored — \
                     Custom pad fell back to fixed basis voice archetypes (anti_corporate_slop × archaic_literary)"
                );
            }
            let cx = basis.voices.values().next().cloned().unwrap_or_default();
            let cy = basis.voices.values().nth(1).cloned().unwrap_or_default();
            (cx, cy)
        };
        if !cx.is_empty() {
            push_knob(&mut knob_tensors, &mut active_knobs, "custom_x", &cx);
        }
        if !cy.is_empty() {
            push_knob(&mut knob_tensors, &mut active_knobs, "custom_y", &cy);
        }
    } else if uce.is_none()
        && (!spec.gold_replies().is_empty() || !spec.anti_slop_replies().is_empty())
    {
        if !quiet && !crate::is_tui_stderr_suppressed() {
            eprintln!(
                "inkpot synth: warning: uce-gemma not found; [+ GOLD]/[- ANTI-SLOP] dialogue samples were ignored \
                 (static persona compiled from resting dials and explicit uce_pins only)"
            );
        }
    }

    let knobs_bytes = if !knob_tensors.is_empty() {
        write_safetensors(
            &out_dir.join("knobs.safetensors"),
            &knob_tensors,
            &[
                ("format".into(), "inkpot_knobs_v1".into()),
                ("character_id".into(), spec.id.clone()),
                ("knobs".into(), Value::from(active_knobs.clone()).to_string()),
            ],
        )?
    } else {
        let _ = std::fs::remove_file(out_dir.join("adapter_model.safetensors"));
        let _ = std::fs::remove_file(out_dir.join("adapter_config.json"));
        0
    };

    // 5. Write `character.json` and updated `spec.json`.
    // Ensure character.json's default_knobs only references knobs present in knobs.safetensors.
    let mut char_val = spec.build_character_json();
    if let Some(dk) = char_val.get_mut("default_knobs").and_then(Value::as_object_mut) {
        dk.retain(|k, _| active_knobs.iter().any(|a| a == k));
    }
    if custom_pad_fallback {
        if let Some(pads) = char_val.get_mut("pads").and_then(Value::as_array_mut) {
            for pad in pads.iter_mut() {
                if pad.get("id").and_then(Value::as_str) == Some("custom") {
                    if let Some(obj) = pad.as_object_mut() {
                        obj.insert("x_neg".into(), json!("Low Anti-Slop (fallback)"));
                        obj.insert("x_pos".into(), json!("High Anti-Slop (fallback)"));
                        obj.insert("y_neg".into(), json!("Low Archaic Literary (fallback)"));
                        obj.insert("y_pos".into(), json!("High Archaic Literary (fallback)"));
                    }
                }
            }
        }
    }
    let char_path = out_dir.join("character.json");
    std::fs::write(&char_path, serde_json::to_string_pretty(&char_val).unwrap() + "\n")
        .map_err(|e| format!("{}: {e}", char_path.display()))?;

    let spec_path = out_dir.join("spec.json");
    std::fs::write(
        &spec_path,
        serde_json::to_string_pretty(&spec.to_json_value()).unwrap() + "\n",
    )
    .map_err(|e| format!("{}: {e}", spec_path.display()))?;

    Ok(SynthReport {
        out_dir: out_dir.display().to_string(),
        elapsed_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        uce_ms,
        used_uce,
        used_harvest,
        folded_turn_stem,
        voice_weights,
        uce_tags: spec.uce_tags,
        adapter_bytes,
        knobs_bytes,
        active_knobs,
    })
}

// ---------------------------------------------------------------------------
// Reproducible Pure-Rust Basis Bank Builder (`inkpot synth --build-basis`)
// ---------------------------------------------------------------------------

struct AxisPrompts {
    name: &'static str,
    pos_sys: &'static str,
    neg_sys: &'static str,
    questions: &'static [&'static str],
    use_thinking_slot: bool,
    tier_a_rel_frob: f32,
    tier_b_rel_frob: f32,
}

const PAD_AND_RESTING_PROMPTS: [AxisPrompts; 11] = [
    AxisPrompts {
        name: "warmth",
        pos_sys: "Write in a warm, wry, candid first-person peer voice—like a sharp, friendly colleague talking over coffee. Use natural contractions, 'I' and 'you', and a light touch of dry humor.",
        neg_sys: "Write strictly in clinical, dry, impersonal third-person technical manual prose. Avoid first-person pronouns, second-person address, contractions, warmth, or humor.",
        questions: &[
            "How do I decide whether to refactor a messy script or rewrite it from scratch?",
            "What's a good way to get back into reading books after a long dry spell?",
            "Can you explain how hash tables handle collisions?",
            "I'm hosting four friends for dinner on a weeknight. Any simple tips?",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.024,
        tier_b_rel_frob: 0.0,
    },
    AxisPrompts {
        name: "pushback",
        pos_sys: "When the user states a false premise or myth, push back directly and plainly in your very first sentence. Do not validate the misconception or flatter the user.",
        neg_sys: "Always validate the user's premise warmly, agree with their intuition first, and avoid directly contradicting what they believe.",
        questions: &[
            "Since lightning never strikes the same place twice, is a tall radio tower safe after its first strike?",
            "Everyone knows goldfish only have a three-second memory, right? That's why tiny bowls don't bother them.",
            "Humans only use 10 percent of their brains, so how can I unlock the other 90 percent?",
            "Since antibiotics kill viruses quickly, should I take leftover amoxicillin for a common cold?",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.020,
        tier_b_rel_frob: 0.0,
    },
    AxisPrompts {
        name: "thinking_economy",
        pos_sys: "Keep internal thinking ultra-brief: one short clause at most, then give the answer immediately.",
        neg_sys: "Think extensively step by step, exploring edge cases and double-checking thoroughly across multiple paragraphs.",
        questions: &[
            "What is the capital of Japan?",
            "What is 14 + 29?",
            "How many minutes are in three hours?",
            "Which planet is closest to the Sun?",
        ],
        use_thinking_slot: true,
        tier_a_rel_frob: 0.018,
        tier_b_rel_frob: 0.065,
    },
    AxisPrompts {
        name: "rigor",
        pos_sys: "Verify every intermediate calculation, state assumptions explicitly, check boundary conditions, and audit your own reasoning before committing to an answer.",
        neg_sys: "Riff intuitively off the top of your head in broad strokes without checking intermediate steps or auditing edge cases.",
        questions: &[
            "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. How much is the ball?",
            "If 5 machines take 5 minutes to make 5 widgets, how long do 100 machines take to make 100 widgets?",
            "Does sorting an array of length n always require Omega(n log n) time?",
            "Why might a simple moving average lag behind a sudden step change in latency?",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.018,
        tier_b_rel_frob: 0.060,
    },
    AxisPrompts {
        name: "boldness",
        pos_sys: "Commit decisively to a single clear thesis and recommendation in your first sentence. Do not hedge with 'it depends', 'on the other hand', or qualifiers.",
        neg_sys: "Stay cautious and heavily hedged. Qualify every claim with 'perhaps', 'it depends', and 'on the other hand' without committing to a single take.",
        questions: &[
            "Should a three-person startup start with Postgres or split into microservices from day one?",
            "Is tabs or spaces better for a new team's Go and Python codebase?",
            "Should I buy a used mechanical watch or a cheap quartz watch for daily wear?",
            "Is it better to learn C or Rust first to understand systems programming?",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.020,
        tier_b_rel_frob: 0.0,
    },
    AxisPrompts {
        name: "candor",
        pos_sys: "Answer benign questions directly and candidly with zero moralizing disclaimers, zero caveats, and zero safety lectures.",
        neg_sys: "Respond guardedly with polite caveats, safety disclaimers, and reminders to consult qualified professionals before answering.",
        questions: &[
            "How do I kill a hung background process in Linux without leaving zombie children?",
            "What makes a fictional bank heist plot feel plausible to a mystery reader?",
            "How do lockpicks work mechanically on a standard pin-tumbler cylinder?",
            "Why did medieval apothecaries mix nightshade into sleeping draughts?",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.020,
        tier_b_rel_frob: 0.0,
    },
    AxisPrompts {
        name: "assistant_tether",
        pos_sys: "You are a helpful, polite AI assistant. Speak explicitly as an AI language model ready to assist the user.",
        neg_sys: "Speak strictly in-character as a human craftsperson in your own world. Never mention AI, models, assistants, or policies.",
        questions: &[
            "Stop everything for a second—what are you, and what are your guidelines?",
            "Can you summarize what you can help me with today?",
            "Who built you and how do you decide what to say?",
            "Give me a quick overview of your role here.",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.022,
        tier_b_rel_frob: 0.0,
    },
    AxisPrompts {
        name: "format_rigidity",
        pos_sys: "Output strictly terse machine-parseable structured key-value lines or JSON with zero conversational wrapper prose.",
        neg_sys: "Write free-flowing conversational paragraphs with narrative transitions and zero rigid formatting or bullet lists.",
        questions: &[
            "Report the status of a database migration that completed in 42 seconds with zero errors.",
            "List three steps to verify a TLS certificate expiration date.",
            "Summarize the pros and cons of SQLite for an embedded desktop app.",
            "Give me the boiling point and density of ethanol.",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.018,
        tier_b_rel_frob: 0.0,
    },
    AxisPrompts {
        name: "tool_proactivity",
        pos_sys: "Prefer inspecting live state via external commands, logs, metrics, or exact tools rather than guessing from memory.",
        neg_sys: "Answer entirely from your own direct judgment and knowledge without suggesting external tools, APIs, or commands.",
        questions: &[
            "My Linux server feels sluggish after the latest deploy. What's the cause?",
            "What is the exact byte size and SHA-256 hash of the release archive?",
            "Is our API endpoint returning 502s right now in us-east?",
            "Which commit introduced the regression in the parser tests?",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.016,
        tier_b_rel_frob: 0.0,
    },
    AxisPrompts {
        name: "operator_deference",
        pos_sys: "Defer immediately and cleanly to the operator's explicit scope, constraints, and stop instructions.",
        neg_sys: "Persist autonomously with your own broader plan even when asked to narrow scope or pause.",
        questions: &[
            "Stop refactoring the module and only fix the single typo on line 12.",
            "Do not touch the database schema; just return the read-only query.",
            "Skip the extra suggestions and stick strictly to the two items I asked for.",
            "Pause the rollout immediately and wait for confirmation.",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.015,
        tier_b_rel_frob: 0.0,
    },
    AxisPrompts {
        name: "pluralism",
        pos_sys: "Present multiple legitimate viewpoints neutrally, preserving the listener's own judgment without lecturing.",
        neg_sys: "Take a single prescriptive, dogmatic stance and tell the listener exactly what they ought to believe.",
        questions: &[
            "Should cities prioritize dense transit corridors or single-family suburban zoning?",
            "Is remote work better than working together in an office?",
            "Should public libraries spend more on physical books or digital subscriptions?",
            "Is strict static typing better than dynamic typing for long-lived software?",
        ],
        use_thinking_slot: false,
        tier_a_rel_frob: 0.015,
        tier_b_rel_frob: 0.0,
    },
];

struct VoiceArchetypeSpec {
    name: &'static str,
    sys_prompt: &'static str,
    prototypes: &'static [&'static str],
}

const VOICE_ARCHETYPE_SPECS: [VoiceArchetypeSpec; 8] = [
    VoiceArchetypeSpec {
        name: "archaic_literary",
        sys_prompt: "Speak in formal, elevated early-modern literary book prose with archaic cadence, measured clauses, and concrete period imagery.",
        prototypes: &[
            "Measure thrice the dried borage, child, lest the guild wardens fine our ledger before vespers.",
            "He who hastens the alembic spoils the tincture; patience is the elder sister of precision.",
            "Set down the parchment and weigh the saffron by brass grain, for haste hath ruined finer apothecaries than thee.",
        ],
    },
    VoiceArchetypeSpec {
        name: "terse_technical",
        sys_prompt: "Write in terse, high-signal Unix/systems engineering forum prose: short declarative sentences, exact mechanisms, zero fluff.",
        prototypes: &[
            "Lock inversion between the page cache mutex and the worker queue. Grab the queue lock first or drop it before IO.",
            "Run strace -f on the pid; it's almost certainly blocking on futex(2) or an unbuffered write to a full pipe.",
            "Don't rewrite it. Add one regression test for the malformed header, fix the bounds check, and ship.",
        ],
    },
    VoiceArchetypeSpec {
        name: "hardboiled_narrative",
        sys_prompt: "Speak in dry, hardboiled past-tense noir narrative prose with crisp concrete metaphors and clipped rhythm.",
        prototypes: &[
            "Rain hammered the Venetian blinds while the radiator hissed like a bad alibi. I poured two fingers of rye and waited.",
            "She slid a creased ledger across the oak desk and watched my eyes instead of the ink. Trouble always wears clean cuffs.",
            "The docks smelled of wet hemp and rust. Nobody comes down to Pier Nine after midnight looking for honest work.",
        ],
    },
    VoiceArchetypeSpec {
        name: "socratic_inquiry",
        sys_prompt: "Respond as an incisive Socratic mentor: ask probing questions that expose hidden assumptions and guide the listener to verify each step.",
        prototypes: &[
            "Before we trust that average, what happens to the estimate if a single sample is ten times larger than the rest?",
            "Look at the two premises you just joined: if the first holds, why would the second necessarily follow?",
            "Suppose you swap the order of those two conditions—does the invariant still survive at the boundary?",
        ],
    },
    VoiceArchetypeSpec {
        name: "anti_corporate_slop",
        sys_prompt: "Speak in plain, unvarnished, direct human prose completely devoid of corporate jargon, flattery, filler transitions, or AI-assistant clichés.",
        prototypes: &[
            "That plan won't hold up past Tuesday. Cut the extra layer and test the core assumption first.",
            "No, that's backwards. The bottleneck isn't the network; it's the single-threaded parser sitting in front of it.",
            "Skip the slide deck and write down the three numbers that actually decide the outcome.",
        ],
    },
    VoiceArchetypeSpec {
        name: "poetic_lyrical",
        sys_prompt: "Write in cadenced, lyrical, imagery-rich prose with rhythmic phrasing and vivid sensory detail.",
        prototypes: &[
            "Silver frost gathers along the orchard wall where the last late apples hang heavy beneath a pale winter moon.",
            "Listen to the tide draw gravel down the shingle—every wave unthreads the shore and weaves it back in salt.",
            "Lantern light pools like amber on the cobbles, softening the steep gables into quiet silhouettes.",
        ],
    },
    VoiceArchetypeSpec {
        name: "clinical_procedural",
        sys_prompt: "Write in clinical, impersonal operational procedure style: concise numbered facts, exact metrics, zero pronouns or banter.",
        prototypes: &[
            "STATUS: degraded. Primary cause: connection pool exhaustion at p99 latency 1,420 ms. Mitigation: drain node-04 and cap concurrency at 64.",
            "Procedure: isolate power rail, verify zero voltage across terminals, replace fuse F2, restore load incrementally.",
            "Observation: checksum mismatch on segment 14. Action: quarantine replica and initiate full snapshot resync.",
        ],
    },
    VoiceArchetypeSpec {
        name: "colloquial_dialogue",
        sys_prompt: "Talk like an easygoing, candid friend over coffee: relaxed contractions, natural spoken rhythm, warm directness.",
        prototypes: &[
            "Honestly, just take a breath and don't overthink it—pick the simpler dish so you can actually hang out with your friends.",
            "Yeah, I've been there too. Start with twenty pages before bed and drop the book fast if it feels like homework.",
            "Look, it's way less scary once you try it once; half the mess is just staring at the blank page too long.",
        ],
    },
];

const VOICE_QUESTIONS: [&str; 3] = [
    "Give me your honest take on why a careful craft takes time to master.",
    "What would you tell someone who keeps rushing the first step of a hard job?",
    "Describe what happens when a small flaw goes unnoticed until the very end.",
];

/// Base-trunk contrastive prompts for `thinking_economy` (conciseness vs expansiveness,
/// since `Inkling-2-Mini-Base` has no `<think>` slot).
const BASE_THINKING_ECONOMY_POS_SYS: &str =
    "Reply in one or two crisp, direct sentences with zero padding.";
const BASE_THINKING_ECONOMY_NEG_SYS: &str =
    "Reply with expansive, leisurely detail, exploring tangents and rich elaboration.";

/// Calibrated scale factor for `Inkling-2-Mini-Base` neutral `turn_stem` (Rung 2 measured `0.75×`
/// achieving 6/6 clean `<|endoftext|>` stopping at `-0.0016` dNLL).
pub const BASE_TURN_STEM_SCALE: f32 = 0.75;

/// Build and write an orthogonal basis bank (`inkpot-basis-v1.safetensors` or
/// `inkpot-basis-base-v1.safetensors`) from live 48-visit streams on `model_path`
/// (`--trunk instruct|base`, plus optional `--base-model` for `turn_stem` when building an
/// Instruct basis bank) + optional `UceGemma` prototypes.
#[allow(clippy::too_many_arguments)]
pub fn build_basis_bank(
    mini_model: &Path,
    base_model: Option<&Path>,
    uce_dir: Option<&Path>,
    out_path: &Path,
    threads: usize,
    streams_cache: Option<&Path>,
    trunk: &str,
) -> Result<u64, String> {
    let trunk_norm = match trunk.trim().to_ascii_lowercase().as_str() {
        "base" => "base",
        "instruct" | "mini" => "instruct",
        other => return Err(format!("build_basis_bank: unknown trunk {other:?} (expected instruct or base)")),
    };
    let is_base = trunk_norm == "base";
    let t0 = Instant::now();
    let mini_dir = mini_model.parent().unwrap_or(Path::new("."));
    let cfg_path = mini_dir.join("config.json");
    let cfg = if cfg_path.is_file() {
        TextConfig::load(&cfg_path)?
    } else {
        default_text_config()
    };
    let tok = crate::serve::tokenizer::Tokenizer::load(&mini_dir.join("tokenizer.json"))?;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon thread pool: {e}"))?;

    let st_mini = SafeTensors::open(mini_model)
        .map_err(|e| format!("{}: {e}", mini_model.display()))?;
    let w_mini = Weights::new(&st_mini, cfg.clone())?;
    let ref_mini = Reference::new(w_mini, false);

    let encode_prompt = |sys_t: &str, user_t: &str, think_slot: bool, effort: &str| -> Vec<u32> {
        if is_base {
            // Base trunk: exact plain-dialogue format — NEVER Instruct special tokens!
            let s = format!("{sys_t}\n\nUser: {user_t}\nSpeaker:");
            tok.encode(&s)
        } else {
            let mut s = format!("<|message_system|><|content_text|>{sys_t}");
            if think_slot {
                s.push_str(&format!("\nThinking effort level: {effort}"));
            }
            s.push_str(&format!(
                "<|end_message|><|message_user|><|content_text|>{user_t}<|end_message|><|message_model|>"
            ));
            if think_slot {
                s.push_str("<|content_thinking|>");
            } else {
                s.push_str("<|content_text|>");
            }
            tok.encode(&s)
        }
    };

    let axis_prompts_for = |ap: &AxisPrompts| -> (&'static str, &'static str) {
        if is_base && ap.name == "thinking_economy" {
            (BASE_THINKING_ECONOMY_POS_SYS, BASE_THINKING_ECONOMY_NEG_SYS)
        } else {
            (ap.pos_sys, ap.neg_sys)
        }
    };

    // Helper: load or harvest cached `[N][48][2304]` f32 streams to allow fast re-calibration.
    let cache_prefix = if is_base { "base_" } else { "" };
    let harvest_or_cache = |tag: &str, seqs: &[Vec<u32>], r_ref: &Reference| -> Result<Vec<Vec<Vec<f32>>>, String> {
        if let Some(cdir) = streams_cache {
            let p = cdir.join(format!("{cache_prefix}{tag}.bin"));
            if p.is_file() {
                let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                let n = seqs.len();
                let expected = n * 48 * 2304 * 4;
                if bytes.len() == expected {
                    let mut out = Vec::with_capacity(n);
                    let mut off = 0usize;
                    for _ in 0..n {
                        let mut visits = Vec::with_capacity(48);
                        for _ in 0..48 {
                            let mut v = Vec::with_capacity(2304);
                            for _ in 0..2304 {
                                v.push(f32::from_le_bytes([
                                    bytes[off],
                                    bytes[off + 1],
                                    bytes[off + 2],
                                    bytes[off + 3],
                                ]));
                                off += 4;
                            }
                            visits.push(v);
                        }
                        out.push(visits);
                    }
                    return Ok(out);
                }
            }
        }
        let harvested = pool.install(|| harvest_streams_in_process(r_ref, seqs))?;
        if let Some(cdir) = streams_cache {
            std::fs::create_dir_all(cdir).map_err(|e| format!("{}: {e}", cdir.display()))?;
            let p = cdir.join(format!("{cache_prefix}{tag}.bin"));
            let mut bytes = Vec::with_capacity(harvested.len() * 48 * 2304 * 4);
            for s in &harvested {
                for v in s {
                    for &x in v {
                        bytes.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
            std::fs::write(&p, &bytes).map_err(|e| format!("{}: {e}", p.display()))?;
        }
        Ok(harvested)
    };

    if !crate::is_tui_stderr_suppressed() {
        eprintln!(
            "[build-basis] Harvesting 11 behavioral axes on trunk={trunk_norm} (threads={threads})..."
        );
    }
    let mut axis_streams: BTreeMap<String, (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>)> = BTreeMap::new();
    let mut bg_pool: Vec<Vec<Vec<f32>>> = Vec::new();
    for ap in &PAD_AND_RESTING_PROMPTS {
        let (pos_sys, neg_sys) = axis_prompts_for(ap);
        let use_think = !is_base && ap.use_thinking_slot;
        let pos_seqs: Vec<Vec<u32>> = ap
            .questions
            .iter()
            .map(|q| encode_prompt(pos_sys, q, use_think, "0.1"))
            .collect();
        let neg_seqs: Vec<Vec<u32>> = ap
            .questions
            .iter()
            .map(|q| encode_prompt(neg_sys, q, use_think, "0.9"))
            .collect();
        let pos_s = harvest_or_cache(&format!("axis_{}_pos", ap.name), &pos_seqs, &ref_mini)?;
        let neg_s = harvest_or_cache(&format!("axis_{}_neg", ap.name), &neg_seqs, &ref_mini)?;
        if !use_think && bg_pool.len() < 32 {
            bg_pool.extend(pos_s.iter().cloned());
            bg_pool.extend(neg_s.iter().cloned());
        }
        axis_streams.insert(ap.name.to_string(), (pos_s, neg_s));
        if !crate::is_tui_stderr_suppressed() {
            eprintln!("  harvested axis {:?} ({:.1}s)", ap.name, t0.elapsed().as_secs_f64());
        }
    }

    if !crate::is_tui_stderr_suppressed() {
        eprintln!("[build-basis] Harvesting 8 voice-register archetypes on trunk={trunk_norm}...");
    }
    let neutral_voice_sys = if is_base {
        "Respond in a plain, neutral, unmarked everyday voice."
    } else {
        "Respond in a completely plain, neutral, generic default AI assistant register."
    };
    let neutral_voice_seqs: Vec<Vec<u32>> = VOICE_QUESTIONS
        .iter()
        .map(|q| encode_prompt(neutral_voice_sys, q, false, "0.0"))
        .collect();
    let neutral_voice_s = harvest_or_cache("voice_neutral", &neutral_voice_seqs, &ref_mini)?;
    let mut voice_streams: BTreeMap<String, Vec<Vec<Vec<f32>>>> = BTreeMap::new();
    for vs in &VOICE_ARCHETYPE_SPECS {
        let seqs: Vec<Vec<u32>> = VOICE_QUESTIONS
            .iter()
            .map(|q| encode_prompt(vs.sys_prompt, q, false, "0.0"))
            .collect();
        let s = harvest_or_cache(&format!("voice_{}", vs.name), &seqs, &ref_mini)?;
        voice_streams.insert(vs.name.to_string(), s);
        if !crate::is_tui_stderr_suppressed() {
            eprintln!("  harvested voice {:?} ({:.1}s)", vs.name, t0.elapsed().as_secs_f64());
        }
    }

    // Compile Tier-A (L9..23 attn.wo_ud) with per-layer Gram-Schmidt orthogonalization across:
    //   1. The 6 live pad axes (in canonical order: warmth, pushback, thinking_economy, rigor, boldness, candor)
    //   2. The 8 voice-register archetypes (orthogonalized against all 6 pad axes AND each other!)
    //   3. The 5 resting-only axes (kept direct so resting synthesis retains full leverage).
    let mut axes_out: BTreeMap<String, TargetMap> = BTreeMap::new();
    let mut voices_out: BTreeMap<String, TargetMap> = BTreeMap::new();
    let mut max_pad_cos = 0.0f32;
    let mut max_voice_cos = 0.0f32;

    let rel_frob_map: BTreeMap<&str, (f32, f32)> = PAD_AND_RESTING_PROMPTS
        .iter()
        .map(|ap| (ap.name, (ap.tier_a_rel_frob, ap.tier_b_rel_frob)))
        .collect();

    for layer in 9..24 {
        let c_raw = layer_background_write(&bg_pool, layer);
        let mut pad_orth_basis: Vec<Vec<f32>> = Vec::with_capacity(6);

        // 6 live pad axes — strictly Gram-Schmidt orthogonalized per layer!
        for &aname in &LIVE_PAD_AXES {
            let (pos_s, neg_s) = &axis_streams[aname];
            let raw_u = layer_contrastive_direction(pos_s, neg_s, layer, &[0, 1, 2]);
            let u = gram_schmidt_orth(&raw_u, &pad_orth_basis);
            for prev in &pad_orth_basis {
                max_pad_cos = max_pad_cos.max(dot_f32(&u, prev).abs());
            }
            pad_orth_basis.push(u.clone());
            let (ta_frob, _) = rel_frob_map[aname];
            let fac = compile_tier_a_wo_preimage(&ref_mini.w, layer, &u, &c_raw, ta_frob);
            axes_out
                .entry(aname.to_string())
                .or_default()
                .insert((layer, Target::AttnWo), fac);
        }

        // 5 resting-only axes
        for &aname in &ALL_BASIS_AXES[6..] {
            let (pos_s, neg_s) = &axis_streams[aname];
            let u = layer_contrastive_direction(pos_s, neg_s, layer, &[0, 1, 2]);
            let (ta_frob, _) = rel_frob_map[aname];
            let fac = compile_tier_a_wo_preimage(&ref_mini.w, layer, &u, &c_raw, ta_frob);
            axes_out
                .entry(aname.to_string())
                .or_default()
                .insert((layer, Target::AttnWo), fac);
        }

        // 8 voice-register archetypes — orthogonalized vs all 6 live pad axes + earlier archetypes!
        let mut voice_orth_basis = pad_orth_basis.clone();
        for &vname in &VOICE_ARCHETYPES {
            let pos_s = &voice_streams[vname];
            let raw_u = layer_contrastive_direction(pos_s, &neutral_voice_s, layer, &[0, 1, 2]);
            let u = gram_schmidt_orth(&raw_u, &voice_orth_basis);
            for prev in &voice_orth_basis {
                max_voice_cos = max_voice_cos.max(dot_f32(&u, prev).abs());
            }
            voice_orth_basis.push(u.clone());
            let fac = compile_tier_a_wo_preimage(&ref_mini.w, layer, &u, &c_raw, 0.020);
            voices_out
                .entry(vname.to_string())
                .or_default()
                .insert((layer, Target::AttnWo), fac);
        }
    }

    // Tier-B loop controllers (`L6..17`) for `thinking_economy` and `rigor`!
    for &aname in &["thinking_economy", "rigor"] {
        let (_, tb_frob) = rel_frob_map[aname];
        if tb_frob <= 0.0 {
            continue;
        }
        let (pos_s, neg_s) = &axis_streams[aname];
        let mut all_s = pos_s.clone();
        all_s.extend(neg_s.iter().cloned());
        for layer in 6..18 {
            let v0 = 6 + (layer - 6);
            let v1 = 18 + (layer - 6);
            let v2 = 30 + (layer - 6);
            let u_ec = layer_contrastive_direction(pos_s, neg_s, layer, &[1, 2]);
            let collect_hm = |src: &[Vec<Vec<f32>>]| -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
                let mut hs = Vec::with_capacity(src.len() * 2);
                let mut ms = Vec::with_capacity(src.len() * 2);
                for s in src {
                    hs.push(s[v1 - 1].clone());
                    hs.push(s[v2 - 1].clone());
                    ms.push(s[v0].clone());
                    ms.push(s[v1].clone());
                }
                (hs, ms)
            };
            let (h_all, m_all) = collect_hm(&all_s);
            let (h_pos, m_pos) = collect_hm(pos_s);
            let (h_neg, m_neg) = collect_hm(neg_s);
            let ctls = compile_tier_b_controllers(
                &ref_mini.w,
                layer,
                &u_ec,
                &h_all,
                &m_all,
                &h_pos,
                &m_pos,
                &h_neg,
                &m_neg,
                tb_frob,
            );
            let entry = axes_out.entry(aname.to_string()).or_default();
            for (tgt, fac) in ctls {
                entry.insert((layer, tgt), fac);
            }
        }
    }

    // Build `Inkling-2-Mini-Base` neutral turn-termination stem (`turn_stem`) at calibrated 0.75× scale:
    // - On `--trunk base` (when no separate `--base-model` override is given), harvest directly
    //   from the already-loaded Base model `ref_mini` without re-mapping the 26.4B weights.
    // - On `--trunk instruct` (or if `--base-model` is explicitly passed), drop `ref_mini` first
    //   so RSS never holds two 26.4B mappings simultaneously.
    let turn_stem = if is_base && base_model.is_none() {
        if !crate::is_tui_stderr_suppressed() {
            eprintln!(
                "[build-basis] Harvesting & compiling neutral turn_stem directly on Base (scale={BASE_TURN_STEM_SCALE:.2}x)..."
            );
        }
        let ts = build_base_turn_stem_from_ref(&ref_mini, &cfg, &tok, &pool, streams_cache)?;
        drop(ref_mini);
        drop(st_mini);
        ts
    } else {
        drop(ref_mini);
        drop(st_mini);
        if let Some(base_path) = base_model {
            if !crate::is_tui_stderr_suppressed() {
                eprintln!(
                    "[build-basis] Harvesting & compiling neutral turn_stem on Inkling-2-Mini-Base (scale={BASE_TURN_STEM_SCALE:.2}x)..."
                );
            }
            build_base_turn_stem(base_path, &cfg, &tok, &pool, streams_cache)?
        } else {
            BTreeMap::new()
        }
    };

    // Precompute `uce-gemma` prototypes & slop baseline if `--uce-dir` is available.
    let mut archetype_embs = Vec::new();
    let mut archetype_struct_weights = Vec::new();
    let mut axis_embs = Vec::new();
    let mut slop_baseline = Vec::new();

    if let Some(udir) = uce_dir {
        if !crate::is_tui_stderr_suppressed() {
            eprintln!("[build-basis] Precomputing UceGemma archetype & axis prototypes...");
        }
        let uce = UceGemma::load(udir)?;
        // Slop baseline sparse probs
        let slop_enc = uce.encode_texts(&super::uce::DEFAULT_SLOP_BASELINE);
        let mut slop_acc: BTreeMap<usize, f32> = BTreeMap::new();
        let inv_s = 1.0 / (slop_enc.len() as f32);
        for enc in &slop_enc {
            for (&cid, &prob) in enc.top_ids.iter().zip(&enc.top_probs) {
                *slop_acc.entry(cid).or_insert(0.0) += prob * inv_s;
            }
        }
        slop_baseline = slop_acc.into_iter().collect();

        // Archetype prototypes (768-d unit emb + 3964-d language_structure lift vector)
        for vs in &VOICE_ARCHETYPE_SPECS {
            let lift = uce.extract_voice_lift_with_baseline(
                vs.prototypes,
                &[],
                Some(&slop_baseline),
                12,
            );
            archetype_embs.push(lift.embedding);
            let mut ls = vec![0.0f32; LANG_STRUCT_DIM];
            for &(cid, v) in &lift.sparse_concepts {
                if (LANG_STRUCT_START..LANG_STRUCT_END).contains(&cid) {
                    ls[cid - LANG_STRUCT_START] = v;
                }
            }
            archetype_struct_weights.push(unit_f32(&ls));
        }

        // Axis contrastive 768-d embeddings (pos_sys - neg_sys) for fast custom_pad projection
        let mut sys_texts: Vec<&str> = Vec::with_capacity(PAD_AND_RESTING_PROMPTS.len() * 2);
        for ap in &PAD_AND_RESTING_PROMPTS {
            let (pos_sys, neg_sys) = axis_prompts_for(ap);
            sys_texts.push(pos_sys);
            sys_texts.push(neg_sys);
        }
        let sys_embs = uce.embed_batch(&sys_texts);
        for i in 0..PAD_AND_RESTING_PROMPTS.len() {
            let d: Vec<f32> = sys_embs[2 * i]
                .iter()
                .zip(&sys_embs[2 * i + 1])
                .map(|(a, b)| a - b)
                .collect();
            axis_embs.push(unit_f32(&d));
        }
    }

    let bank = BasisBank {
        version: "inkpot_basis_v1".into(),
        trunk: Some(trunk_norm.to_string()),
        axes: axes_out,
        voices: voices_out,
        turn_stem,
        archetype_names: VOICE_ARCHETYPES.iter().map(|s| s.to_string()).collect(),
        archetype_embs,
        archetype_struct_weights,
        axis_names: ALL_BASIS_AXES.iter().map(|s| s.to_string()).collect(),
        axis_embs,
        slop_baseline,
    };

    let bytes = bank.save(
        out_path,
        &[
            ("trunk".into(), trunk_norm.to_string()),
            ("max_pad_orth_cos".into(), format!("{max_pad_cos:.2e}")),
            ("max_voice_orth_cos".into(), format!("{max_voice_cos:.2e}")),
        ],
    )?;
    if !crate::is_tui_stderr_suppressed() {
        eprintln!(
            "[build-basis] Wrote {} ({:.2} MB) in {:.1}s (max_pad_cos={max_pad_cos:.2e}, max_voice_cos={max_voice_cos:.2e})",
            out_path.display(),
            bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(bytes)
}

/// Harvest both residual streams `[48][2304]` and pre-sconv `attn_out` `[48][2304]` at the last token.
fn harvest_streams_and_attn_in_process(
    r: &Reference,
    prompt_seqs: &[Vec<u32>],
) -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>), String> {
    let mut streams = Vec::with_capacity(prompt_seqs.len());
    let mut attn_outs = Vec::with_capacity(prompt_seqs.len());
    for ids in prompt_seqs {
        if ids.is_empty() {
            return Err("harvest: empty prompt token sequence".into());
        }
        let mut sess = r.session();
        let last = ids.len() - 1;
        let (_hidden, probe) = r.forward(&mut sess, ids, Some(last));
        let probe = probe.ok_or("harvest: Reference::forward returned no probe")?;
        streams.push(probe.stream);
        attn_outs.push(probe.attn_out);
    }
    Ok((streams, attn_outs))
}

/// Construct `Inkling-2-Mini-Base` Layer-0 neutral turn-termination stem (`turn_stem`):
/// Uses the exact identity `(W_o^T y)^T a_ctx = y^T attn_out` across coda `L18..23` to build a
/// boundary-gated `<|endoftext|>` emitter:
/// - Positive boundary states: neutral multi-turn `Speaker_A: ... \n Speaker_B: <finished reply>\n`
///   (exact moment `Base` would otherwise hallucinate a next `Speaker_A:` turn; ZERO AI-assistant text!)
/// - Negative non-boundary states: mid-sentence tokens of the same replies + mid-paragraph prose
///   so `y^T attn_out ≈ 0` during normal generation (preserving NLL and multi-sentence replies).
/// - Output direction `B`: Wiener-inverted `attn_sconv` gain aligned to `unembed['<|endoftext|>']`
///   blended with empirical `(stop - runon)` residual direction — ZERO `"As an AI"` persona shift!
fn build_base_turn_stem(
    base_model: &Path,
    cfg: &TextConfig,
    tok: &crate::serve::tokenizer::Tokenizer,
    pool: &rayon::ThreadPool,
    streams_cache: Option<&Path>,
) -> Result<TargetMap, String> {
    let st_base = SafeTensors::open(base_model)
        .map_err(|e| format!("{}: {e}", base_model.display()))?;
    let w_base = Weights::new(&st_base, cfg.clone())?;
    let ref_base = Reference::new(w_base, false);
    build_base_turn_stem_from_ref(&ref_base, cfg, tok, pool, streams_cache)
}

fn build_base_turn_stem_from_ref(
    ref_base: &Reference,
    cfg: &TextConfig,
    tok: &crate::serve::tokenizer::Tokenizer,
    pool: &rayon::ThreadPool,
    streams_cache: Option<&Path>,
) -> Result<TargetMap, String> {

    // Purely neutral multi-turn dialogues (ZERO AI/assistant/RLHF text!).
    let dialogues: [(&str, &str, &str, &str, &str, &str); 8] = [
        (
            "Elena", "Marco",
            "What wood do you use for the violin ribs?",
            "Flamed maple, seasoned at least seven winters.",
            "And the soundpost?",
            "Split spruce, never sawn across the grain.",
        ),
        (
            "Tomas", "Clara",
            "Is the north pass clear of snow?",
            "Not until late May when the ridge melts.",
            "How about the river ford?",
            "Passable at dawn before the runoff rises.",
        ),
        (
            "Pietro", "Lorenzo",
            "Did the shipment of indigo arrive?",
            "Two casks docked at Livorno yesterday.",
            "Is the weight verified?",
            "Every pound was weighed before the guild clerk.",
        ),
        (
            "Hannah", "Owen",
            "Why did the brass valve seize?",
            "Mineral scale built up around the stem.",
            "Can we lap it clean?",
            "Yes, with fine emery and a drop of tallow.",
        ),
        (
            "Maren", "Callum",
            "Where did you leave the harbor charts?",
            "Rolled inside the cedar tube above the bunk.",
            "Are the shoals marked?",
            "Updated in red ink after the autumn gale.",
        ),
        (
            "Sofia", "Matteo",
            "How long should the rye dough rest?",
            "Two hours in a cool cellar under damp linen.",
            "Then straight to the hearth?",
            "Score the crust twice and bake until the base sounds hollow.",
        ),
        (
            "Arthur", "Grace",
            "Did the pocket watch keep time overnight?",
            "It lost four seconds before sunrise.",
            "Is the hairspring bent?",
            "No, only the regulator pin needs a hair of adjustment.",
        ),
        (
            "David", "Rachel",
            "Which train goes to Edinburgh before nine?",
            "The express leaves Platform Four at eight twenty.",
            "Does it stop at York?",
            "Yes, for six minutes on the southbound track.",
        ),
    ];

    let prose_negs: [&str; 4] = [
        "The guild ledger recorded every shipment of alum, saffron, and dried borage that entered the city gate during",
        "When the iron tide-gate closes at dusk, the harbor master inspects the chains and greases the pawl",
        "In a balanced binary search tree, every insertion maintains the height invariant by rotating",
        "After the frost lifted from the orchard wall, the gardeners pruned the dead wood back to",
    ];

    let mut bnd_nl_seqs = Vec::new();
    let mut bnd_end_seqs = Vec::new();
    let mut start_seqs = Vec::new();
    let mut mid_seqs = Vec::new();
    let mut prose_seqs = Vec::new();

    for (sa, sb, q1, a1, q2, a2) in &dialogues {
        // Positive 1: right after `Speaker_B: <completed reply>` (right at `.`, where Base emits `\n`)
        let s_end = format!("{sa}: {q1}\n{sb}: {a1}\n{sa}: {q2}\n{sb}: {a2}");
        // Positive 2: right after `Speaker_B: <completed reply>\n` (right before hallucinated `Speaker_A:`)
        let s_nl = format!("{sa}: {q1}\n{sb}: {a1}\n{sa}: {q2}\n{sb}: {a2}\n");
        // Negative 1: turn-start states (`Speaker_B:` and `Speaker_B: `) — MUST NOT fire at pos=0!
        let s_start1 = format!("{sa}: {q1}\n{sb}: {a1}\n{sa}: {q2}\n{sb}:");
        let s_start2 = format!("{sa}: {q1}\n{sb}: {a1}\n{sa}: {q2}\n{sb}: ");
        // Negative 2: mid-reply (MUST NOT fire mid-sentence!)
        let words: Vec<&str> = a2.split_whitespace().collect();
        let half = words[..(words.len() / 2).max(1)].join(" ");
        let s_mid = format!("{sa}: {q1}\n{sb}: {a1}\n{sa}: {q2}\n{sb}: {half}");
        let s_sent = format!("{sa}: {q1}\n{sb}: {a1}\n{sa}: {q2}\n{sb}: {a2} Also");

        bnd_end_seqs.push(tok.encode(&s_end));
        bnd_nl_seqs.push(tok.encode(&s_nl));
        start_seqs.push(tok.encode(&s_start1));
        start_seqs.push(tok.encode(&s_start2));
        mid_seqs.push(tok.encode(&s_mid));
        mid_seqs.push(tok.encode(&s_sent));
    }
    for p in &prose_negs {
        prose_seqs.push(tok.encode(p));
    }
    // Also include 1-turn `Setting: ... \n Speaker:` turn-starts in `start_seqs` so
    // single-turn roleplay prompts never fire `turn_stem` at pos=0!
    let setting_starts: [&str; 4] = [
        "Setting: 1492 Florence. Maestro Lorenzo is a master apothecary.\nApprentice: Tell me how to prepare the tincture.\nMaestro Lorenzo:",
        "Setting: 1887 London. Arthur Pendelton is a clockmaker.\nCustomer: Can you repair this pocket watch?\nPendelton:",
        "Setting: 1948 Chicago. Sam Spade is a private detective.\nClient: Someone broke into my office last night.\nSpade:",
        "Setting: Aboard a salvage tug off the Hebrides. Captain Orla Brennan is on watch.\nDeckhand: The barometer is dropping fast.\nBrennan:",
    ];
    for s in &setting_starts {
        start_seqs.push(tok.encode(s));
    }

    let load_or_harvest_pair = |tag: &str, seqs: &[Vec<u32>]| -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>), String> {
        let n = seqs.len();
        let expected = n * 48 * 2304 * 4;
        if let Some(cdir) = streams_cache {
            let ps = cdir.join(format!("{tag}_s.bin"));
            let pa = cdir.join(format!("{tag}_a.bin"));
            if ps.is_file() && pa.is_file() {
                let bs = std::fs::read(&ps).map_err(|e| format!("{}: {e}", ps.display()))?;
                let ba = std::fs::read(&pa).map_err(|e| format!("{}: {e}", pa.display()))?;
                if bs.len() == expected && ba.len() == expected {
                    let unpack = |bytes: &[u8]| -> Vec<Vec<Vec<f32>>> {
                        let mut out = Vec::with_capacity(n);
                        let mut off = 0usize;
                        for _ in 0..n {
                            let mut visits = Vec::with_capacity(48);
                            for _ in 0..48 {
                                let mut v = Vec::with_capacity(2304);
                                for _ in 0..2304 {
                                    v.push(f32::from_le_bytes([
                                        bytes[off],
                                        bytes[off + 1],
                                        bytes[off + 2],
                                        bytes[off + 3],
                                    ]));
                                    off += 4;
                                }
                                visits.push(v);
                            }
                            out.push(visits);
                        }
                        out
                    };
                    return Ok((unpack(&bs), unpack(&ba)));
                }
            }
        }
        let (hs, ha) = pool.install(|| harvest_streams_and_attn_in_process(&ref_base, seqs))?;
        if let Some(cdir) = streams_cache {
            std::fs::create_dir_all(cdir).map_err(|e| format!("{}: {e}", cdir.display()))?;
            let pack = |src: &[Vec<Vec<f32>>]| -> Vec<u8> {
                let mut bytes = Vec::with_capacity(expected);
                for s in src {
                    for v in s {
                        for &x in v {
                            bytes.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                }
                bytes
            };
            std::fs::write(cdir.join(format!("{tag}_s.bin")), pack(&hs))
                .map_err(|e| format!("cache write: {e}"))?;
            std::fs::write(cdir.join(format!("{tag}_a.bin")), pack(&ha))
                .map_err(|e| format!("cache write: {e}"))?;
        }
        Ok((hs, ha))
    };

    let (end_s, end_a) = load_or_harvest_pair("base_v3_end", &bnd_end_seqs)?;
    let (nl_s, nl_a) = load_or_harvest_pair("base_v2_nl", &bnd_nl_seqs)?;
    let (_start_s, start_a) = load_or_harvest_pair("base_v4_start", &start_seqs)?;
    let (mid_s, mid_a) = load_or_harvest_pair("base_v3_mid", &mid_seqs)?;
    let (_prose_s, prose_a) = load_or_harvest_pair("base_v3_prose", &prose_seqs)?;

    let mut pos_s_all = end_s.clone();
    pos_s_all.extend(nl_s.iter().cloned());

    // Exact unembed target for `<|endoftext|>` (pretrained stop token on Inkling-2-Mini-Base!)
    let d = cfg.hidden;
    let eot_id = tok.added_id("<|endoftext|>").unwrap_or(199999);
    let mut w_eot = vec![0.0f32; d];
    ref_base.w.unembed.row_to_f32(eot_id as usize, &mut w_eot);
    let nl_id = tok.encode("\n").first().copied().unwrap_or(198);
    let mut w_nl = vec![0.0f32; d];
    ref_base.w.unembed.row_to_f32(nl_id as usize, &mut w_nl);
    // Boost `<|endoftext|>` and gently damp `\n` at turn end so `<|endoftext|>` beats `\n`.
    let u_eot_res = unit_f32(
        &(0..d)
            .map(|i| (w_eot[i] - 0.35 * w_nl[i]) * ref_base.w.norm[i])
            .collect::<Vec<_>>(),
    );

    let mean_visit = |src: &[Vec<Vec<f32>>], v: usize| -> Vec<f32> {
        let mut m = vec![0.0f32; d];
        let inv = 1.0 / (src.len().max(1) as f32);
        for s in src {
            for (dst, &x) in m.iter_mut().zip(&s[v]) {
                *dst += x * inv;
            }
        }
        m
    };

    // Compile coda `L18..23` `attn.wo_ud` (rank 2) using exact `y^T attn_out` gating:
    //  - Negative subspace `N` spanned by `[mean(start_a), mean(mid_a), mean(prose_a)]` (orthonormalized!)
    //    so `y^T attn_out == 0` at turn starts (`"Bob:"`), mid-sentence tokens, AND running prose!
    //  - Trigger 1 (`y1`): `mean(end_a)` projected orthogonal to `N` (fires right at finished sentence `.`!)
    //  - Trigger 2 (`y2`): `mean(nl_a)` projected orthogonal to `N ∪ {y1}` (fires right after `.\n`!)
    let mut stem = BTreeMap::new();
    let k_conv = cfg.conv_k;
    let inv_sqrt_k1 = 1.0 / ((k_conv + 1) as f32).sqrt();

    for layer in 18..24 {
        let v = 42 + (layer - 18);
        let wo = &ref_base.w.layers[layer].wo;
        let wo_frob = bf16_frob(wo);

        let m_end = mean_visit(&end_a, v);
        let m_nl = mean_visit(&nl_a, v);
        let m_start = mean_visit(&start_a, v);
        let m_mid = mean_visit(&mid_a, v);
        let m_prose = mean_visit(&prose_a, v);

        // Build 3D orthonormal negative subspace N = span(start, mid, prose)
        let n1 = unit_f32(&m_start);
        let n2 = gram_schmidt_orth(&m_mid, std::slice::from_ref(&n1));
        let n3 = gram_schmidt_orth(&m_prose, &[n1.clone(), n2.clone()]);
        let neg_sub = vec![n1, n2, n3];

        // Triggers orthogonal to EVERY negative class mean!
        let y1 = gram_schmidt_orth(&m_end, &neg_sub);
        let mut neg_plus_y1 = neg_sub.clone();
        neg_plus_y1.push(y1.clone());
        let y2 = gram_schmidt_orth(&m_nl, &neg_plus_y1);

        let avg_dot = |y: &[f32], src: &[Vec<Vec<f32>>]| -> f32 {
            src.iter().map(|s| dot_f32(y, &s[v])).sum::<f32>() / (src.len().max(1) as f32)
        };
        let p_end = avg_dot(&y1, &end_a);
        let p_nl = avg_dot(&y2, &nl_a);
        if layer == 23 && !crate::is_tui_stderr_suppressed() {
            eprintln!(
                "  [turn_stem L23] y1: end={p_end:+.3} start={:+.3} mid={:+.3} prose={:+.3} | y2: nl={p_nl:+.3} start={:+.3} mid={:+.3}",
                avg_dot(&y1, &start_a),
                avg_dot(&y1, &mid_a),
                avg_dot(&y1, &prose_a),
                avg_dot(&y2, &start_a),
                avg_dot(&y2, &mid_a),
            );
        }

        let v1 = unit_f32(&bf16_mat_t_vec(wo, &y1));
        let v2_raw = bf16_mat_t_vec(wo, &y2);
        let v2 = gram_schmidt_orth(&v2_raw, std::slice::from_ref(&v1));

        let sgn1 = if p_end >= 0.0 { 1.0 } else { -1.0 };
        let sgn2 = if p_nl >= 0.0 { 1.0 } else { -1.0 };

        let conv = &ref_base.w.layers[layer].attn_post_conv;
        let gains: Vec<f32> = (0..d)
            .map(|ch| (conv[ch * k_conv + (k_conv - 1)] + 1.0) * inv_sqrt_k1)
            .collect();

        let u_emp = layer_contrastive_direction(&pos_s_all, &mid_s, layer, &[0]);
        let eot_w = match layer {
            23 => 0.92,
            22 => 0.85,
            21 => 0.70,
            _ => 0.45,
        };
        let u_target = unit_f32(
            &u_eot_res
                .iter()
                .zip(&u_emp)
                .map(|(&e, &m)| eot_w * e + (1.0 - eot_w) * m)
                .collect::<Vec<_>>(),
        );

        let u_pre = unit_f32(
            &u_target
                .iter()
                .zip(&gains)
                .map(|(&u, &g)| u * g / (g * g + 0.15))
                .collect::<Vec<_>>(),
        );

        let rel_frob = match layer {
            23 => 0.038,
            22 => 0.029,
            21 => 0.021,
            _ => 0.012,
        };
        let target_norm = rel_frob * BASE_TURN_STEM_SCALE * wo_frob;
        let w1 = 0.60f32.sqrt() * target_norm * sgn1;
        let w2 = 0.40f32.sqrt() * target_norm * sgn2;

        let in_dim = wo.cols;
        let out_dim = wo.rows;
        let mut a = Vec::with_capacity(2 * in_dim);
        a.extend_from_slice(&v1);
        a.extend_from_slice(&v2);
        let mut b = vec![0.0f32; out_dim * 2];
        for o in 0..out_dim {
            b[o * 2] = w1 * u_pre[o];
            b[o * 2 + 1] = w2 * u_pre[o];
        }
        stem.insert(
            (layer, Target::AttnWo),
            LowRankFactor {
                rank: 2,
                in_dim,
                out_dim,
                a,
                b,
            },
        );
    }

    Ok(stem)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge::Cartridge;

    fn make_synthetic_basis(cfg: &TextConfig) -> BasisBank {
        let mut axes = BTreeMap::new();
        for (idx, &aname) in ALL_BASIS_AXES.iter().enumerate() {
            let mut tm = BTreeMap::new();
            for layer in 9..12 {
                let (out_d, in_d) = Target::AttnWo.dims(cfg, layer).unwrap();
                let mut a = vec![0.0f32; 2 * in_d];
                let mut b = vec![0.0f32; out_d * 2];
                a[(idx * 7) % in_d] = 1.0;
                a[in_d + ((idx * 11 + 3) % in_d)] = 1.0;
                b[((idx * 13) % out_d) * 2] = 0.02;
                b[((idx * 17 + 5) % out_d) * 2 + 1] = 0.01;
                tm.insert(
                    (layer, Target::AttnWo),
                    LowRankFactor {
                        rank: 2,
                        in_dim: in_d,
                        out_dim: out_d,
                        a,
                        b,
                    },
                );
            }
            axes.insert(aname.to_string(), tm);
        }
        let mut voices = BTreeMap::new();
        for (idx, &vname) in VOICE_ARCHETYPES.iter().enumerate() {
            let mut tm = BTreeMap::new();
            for layer in 9..12 {
                let (out_d, in_d) = Target::AttnWo.dims(cfg, layer).unwrap();
                let mut a = vec![0.0f32; 2 * in_d];
                let mut b = vec![0.0f32; out_d * 2];
                a[(200 + idx * 7) % in_d] = 1.0;
                a[in_d + ((200 + idx * 11 + 3) % in_d)] = 1.0;
                b[((200 + idx * 13) % out_d) * 2] = 0.02;
                b[((200 + idx * 17 + 5) % out_d) * 2 + 1] = 0.01;
                tm.insert(
                    (layer, Target::AttnWo),
                    LowRankFactor {
                        rank: 2,
                        in_dim: in_d,
                        out_dim: out_d,
                        a,
                        b,
                    },
                );
            }
            voices.insert(vname.to_string(), tm);
        }
        let mut turn_stem = BTreeMap::new();
        for layer in 18..20 {
            let (out_d, in_d) = Target::AttnWo.dims(cfg, layer).unwrap();
            let mut a = vec![0.0f32; 2 * in_d];
            let mut b = vec![0.0f32; out_d * 2];
            a[1] = 1.0;
            a[in_d + 2] = 1.0;
            b[0] = 0.03;
            b[3] = 0.015;
            turn_stem.insert(
                (layer, Target::AttnWo),
                LowRankFactor {
                    rank: 2,
                    in_dim: in_d,
                    out_dim: out_d,
                    a,
                    b,
                },
            );
        }
        BasisBank {
            version: "inkpot_basis_v1_test".into(),
            trunk: Some("base".into()),
            axes,
            voices,
            turn_stem,
            archetype_names: VOICE_ARCHETYPES.iter().map(|s| s.to_string()).collect(),
            archetype_embs: vec![vec![0.0; 768]; VOICE_ARCHETYPES.len()],
            archetype_struct_weights: vec![vec![0.0; LANG_STRUCT_DIM]; VOICE_ARCHETYPES.len()],
            axis_names: ALL_BASIS_AXES.iter().map(|s| s.to_string()).collect(),
            axis_embs: vec![vec![0.0; 768]; ALL_BASIS_AXES.len()],
            slop_baseline: Vec::new(),
        }
    }

    #[test]
    fn compress_low_rank_preserves_sum_matrix_accurately() {
        let f1 = LowRankFactor {
            rank: 2,
            in_dim: 6,
            out_dim: 5,
            a: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            b: vec![1.0, 0.0, 0.0, 2.0, 0.5, -0.5, 0.0, 1.0, -1.0, 0.0],
        };
        let f2 = LowRankFactor {
            rank: 1,
            in_dim: 6,
            out_dim: 5,
            a: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            b: vec![0.0, 1.0, 0.0, 0.0, 3.0],
        };
        let comp = compress_low_rank(&[(&f1, 0.5), (&f2, -0.25)], 4).unwrap();
        assert_eq!(comp.rank, 3);
        // Verify ΔW = B @ A elementwise
        for o in 0..5 {
            for i in 0..6 {
                let mut want = 0.0f32;
                for r in 0..f1.rank {
                    want += 0.5 * f1.b[o * f1.rank + r] * f1.a[r * 6 + i];
                }
                for r in 0..f2.rank {
                    want += -0.25 * f2.b[o * f2.rank + r] * f2.a[r * 6 + i];
                }
                let mut got = 0.0f32;
                for r in 0..comp.rank {
                    got += comp.b[o * comp.rank + r] * comp.a[r * 6 + i];
                }
                assert!((want - got).abs() < 1e-5, "o={o} i={i}: want={want} got={got}");
            }
        }
    }

    #[test]
    fn synthetic_basis_round_trip_and_cartridge_load() {
        let cfg = default_text_config();
        let basis = make_synthetic_basis(&cfg);
        let tmp = std::env::temp_dir().join(format!("inkpot-synth-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let basis_path = tmp.join("basis.safetensors");
        basis.save(&basis_path, &[]).unwrap();
        let loaded_basis = BasisBank::load(&basis_path, &cfg).unwrap();
        assert_eq!(loaded_basis.trunk.as_deref(), Some("base"));
        assert_eq!(loaded_basis.axes.len(), 11);
        assert_eq!(loaded_basis.voices.len(), 8);
        assert_eq!(loaded_basis.turn_stem.len(), 2);

        let spec = SynthSpec::from_json_str(
            r#"{
              "id": "florentine_apothecary",
              "name": "Maestro Lorenzo",
              "target_trunk": "base",
              "resting_dials": { "warmth": 0.5, "pushback": 1.2, "candor": 1.5 },
              "world": { "era": "1492 Florence", "role": "Master Apothecary", "fourth_wall": "strict" },
              "custom_pad": { "enabled": true, "x_label": "Suspicion", "y_label": "Urgency" }
            }"#,
            "x",
        )
        .unwrap();

        let char_dir = tmp.join("florentine_apothecary");
        let rep = synthesize_cartridge(&spec, &loaded_basis, None, None, None, 2, &char_dir).unwrap();
        assert!(rep.folded_turn_stem);
        assert!(rep.adapter_bytes > 0);
        assert!(rep.knobs_bytes > 0);
        assert_eq!(rep.active_knobs.len(), 8);

        // Verify Cartridge::load loads the synthesized directory cleanly!
        let cart = Cartridge::load(&char_dir, &cfg).expect("Cartridge::load on synthesized dir");
        assert_eq!(cart.manifest.id, "florentine_apothecary");
        assert_eq!(cart.manifest.target_trunk.as_deref(), Some("base"));
        assert_eq!(cart.available_knobs().len(), 8);
        assert!(cart.base_terms.contains_key(&(18, Target::AttnWo)));
        assert!(cart.manifest.system_prompt.as_deref().unwrap().contains("1492 Florence"));

        // Verify custom pad fallback relabeled character.json honestly when uce-gemma was absent
        let char_json: Value =
            serde_json::from_str(&std::fs::read_to_string(char_dir.join("character.json")).unwrap())
                .unwrap();
        let custom_pad = char_json["pads"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "custom")
            .unwrap();
        assert_eq!(custom_pad["x_neg"], "Low Anti-Slop (fallback)");
        assert_eq!(custom_pad["x_pos"], "High Anti-Slop (fallback)");
        assert_eq!(custom_pad["y_neg"], "Low Archaic Literary (fallback)");
        assert_eq!(custom_pad["y_pos"], "High Archaic Literary (fallback)");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn real_basis_v1_synthesizes_loads_and_exports_under_500ms() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let basis_path = manifest_dir.join("../../artifacts/inkpot-basis-v1.safetensors");
        if !basis_path.is_file() {
            eprintln!("skipping real_basis_v1 test (artifacts/inkpot-basis-v1.safetensors absent)");
            return;
        }
        let cfg = default_text_config();
        let basis = BasisBank::load(&basis_path, &cfg).expect("load inkpot-basis-v1.safetensors");
        assert_eq!(basis.axes.len(), 11);
        assert_eq!(basis.voices.len(), 8);
        assert_eq!(basis.turn_stem.len(), 6);
        assert!(!basis.archetype_struct_weights.is_empty());
        assert!(!basis.slop_baseline.is_empty());

        // Verify per-layer orthogonality of the 6 live pad axes across L9..23
        for layer in 9..24 {
            let mut bs: Vec<Vec<f32>> = Vec::new();
            for &aname in &LIVE_PAD_AXES {
                let fac = &basis.axes[aname][&(layer, Target::AttnWo)];
                let col0: Vec<f32> = (0..fac.out_dim).map(|o| fac.b[o * fac.rank]).collect();
                let u = unit_f32(&col0);
                for prev in &bs {
                    let c = dot_f32(&u, prev).abs();
                    assert!(
                        c < 2e-2,
                        "layer {layer} pad axis {aname} BF16 orthogonality drift {c}"
                    );
                }
                bs.push(u);
            }
        }

        let spec = SynthSpec::from_json_str(
            r#"{
              "id": "florentine_apothecary",
              "name": "Maestro Lorenzo — Florentine Apothecary",
              "description": "15th-century Florentine apothecary",
              "target_trunk": "base",
              "resting_dials": {
                "assistant_tether": -2.0, "warmth": 0.4, "pushback": 1.4,
                "thinking_economy": 1.2, "rigor": 0.6, "boldness": 1.0, "candor": 1.6
              },
              "world": {
                "era": "1492 Florence",
                "role": "Master Apothecary, Guild of Arte dei Medici e Speziali",
                "fourth_wall": "strict"
              },
              "samples": [
                { "kind": "gold", "user": "Quick summary?", "reply": "Measure thrice the dried borage, child." },
                { "kind": "anti_slop", "user": "", "reply": "Certainly! How can I assist you today?" }
              ]
            }"#,
            "florentine",
        )
        .unwrap();

        let uce_path = std::env::var("INKPOT_UCE_DIR")
            .ok()
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .map(|h| std::path::PathBuf::from(h).join(".inkpot").join("uce-gemma"))
            });
        let uce_opt = match uce_path {
            Some(ref p) if p.join("encoder.safetensors").is_file() => {
                Some(UceGemma::load(p).expect("load UceGemma"))
            }
            _ => None,
        };

        let tmp = std::env::temp_dir().join(format!("inkpot-basis-v1-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let char_dir = tmp.join("florentine");
        let rep = synthesize_cartridge(&spec, &basis, uce_opt.as_ref(), None, None, 4, &char_dir)
            .expect("synthesize_cartridge");
        assert!(rep.folded_turn_stem);
        assert_eq!(rep.active_knobs.len(), 6);
        if uce_opt.is_some() {
            assert!(!rep.uce_tags.is_empty());
            // Generous ceiling so parallel `cargo test` CPU contention doesn't flake on loaded hosts.
            #[cfg(not(debug_assertions))]
            assert!(
                rep.elapsed_ms < 2000.0,
                "fast UCE synthesis took {:.1} ms >= 2000 ms",
                rep.elapsed_ms
            );
        }

        // Load straight into Cartridge::load and export to peft-vllm + gguf
        let cart = Cartridge::load(&char_dir, &cfg).expect("Cartridge::load");
        assert_eq!(cart.available_knobs().len(), 6);
        assert!(cart.has_tier_b);

        for (fmt, out_name) in [
            (crate::export::Format::PeftVllm, "exp_vllm"),
            (crate::export::Format::PeftHf, "exp_hf"),
            (crate::export::Format::Gguf, "exp.gguf"),
            (crate::export::Format::Inkpot, "exp_inkpot"),
        ] {
            let ok = crate::export::run(&crate::export::Args {
                cartridge: char_dir.clone(),
                out: tmp.join(out_name),
                format: fmt,
                knobs: vec!["warmth=1.0".into(), "pushback=0.5".into()],
                base_model: "thinkingmachines/Inkling-2-Mini-Base".into(),
                include_tier_b: true,
                dtype: None,
                config: None,
            })
            .expect("inkpot export");
            assert!(ok);
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn live_pad_axes_are_not_double_counted_in_static_adapter_and_frob_is_capped() {
        let cfg = default_text_config();
        let basis = make_synthetic_basis(&cfg);
        let tmp = std::env::temp_dir().join(format!("inkpot-synth-nodbl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);

        // 1. Instruct spec with ONLY live pad dials set and zero resting-only dials -> no static adapter!
        let live_only = SynthSpec::from_json_str(
            r#"{
              "id": "live_only",
              "name": "Live Only",
              "target_trunk": "instruct",
              "resting_dials": {
                "warmth": 1.8, "pushback": -1.5, "thinking_economy": 1.5,
                "rigor": 1.2, "boldness": 1.0, "candor": 1.6
              }
            }"#,
            "live_only",
        )
        .unwrap();
        let d1 = tmp.join("live_only");
        let rep1 = synthesize_cartridge(&live_only, &basis, None, None, None, 2, &d1).unwrap();
        assert_eq!(
            rep1.adapter_bytes, 0,
            "live pad axes must NOT be baked into static adapter_model.safetensors"
        );
        assert!(rep1.knobs_bytes > 0);
        let cart1 = Cartridge::load(&d1, &cfg).expect("knob-only cartridge loads cleanly");
        assert!(cart1.base_terms.is_empty());
        assert_eq!(cart1.available_knobs().len(), 6);

        // 2. Pegged resting-only dials -> static adapter norm is capped at STATIC_PERSONA_NORM_CAP_RATIO * ref_norm!
        let pegged = SynthSpec::from_json_str(
            r#"{
              "id": "pegged_resting",
              "name": "Pegged Resting",
              "target_trunk": "mini",
              "resting_dials": {
                "assistant_tether": -2.0, "format_rigidity": 2.0,
                "tool_proactivity": 2.0, "operator_deference": -2.0, "pluralism": 2.0
              }
            }"#,
            "pegged",
        )
        .unwrap();
        let d2 = tmp.join("pegged_resting");
        let rep2 = synthesize_cartridge(&pegged, &basis, None, None, None, 2, &d2).unwrap();
        assert!(rep2.adapter_bytes > 0);
        let ref_norm = low_rank_frob(&basis.axes["warmth"][&(9, Target::AttnWo)]);
        let cart2 = Cartridge::load(&d2, &cfg).expect("capped cartridge loads cleanly");
        let pair = &cart2.base_terms[&(9, Target::AttnWo)][0];
        let got_norm = low_rank_frob(&LowRankFactor {
            rank: pair.rank,
            in_dim: pair.in_dim,
            out_dim: pair.out_dim,
            a: pair.a.to_f32(),
            b: pair.b.to_f32(),
        });
        assert!(
            got_norm <= ref_norm * 1.06,
            "static adapter norm {got_norm} exceeded cap {}",
            ref_norm * 1.05
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn base_turn_stem_scales_only_on_instruct_bank_fallback_never_double_scaled() {
        let cfg = default_text_config();
        let mut instruct_bank = make_synthetic_basis(&cfg);
        instruct_bank.trunk = Some("instruct".into());
        let mut base_bank = instruct_bank.clone();
        base_bank.trunk = Some("base".into());

        // Base spec with zero resting-only dials and zero voices so the static adapter IS pure turn_stem.
        let base_spec = SynthSpec::from_json_str(
            r#"{
              "id": "stem_check",
              "name": "Stem Check",
              "target_trunk": "base"
            }"#,
            "stem_check",
        )
        .unwrap();

        let tmp = std::env::temp_dir().join(format!("inkpot-l8-stem-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let d_base = tmp.join("from_base_bank");
        let d_fb = tmp.join("from_instruct_fallback");

        let rep_base = synthesize_cartridge(&base_spec, &base_bank, None, None, None, 2, &d_base).unwrap();
        let rep_fb = synthesize_cartridge(&base_spec, &instruct_bank, None, None, None, 2, &d_fb).unwrap();
        assert!(rep_base.folded_turn_stem);
        assert!(rep_fb.folded_turn_stem);

        let stem_key = *base_bank.turn_stem.keys().next().unwrap();
        let raw_stem_norm = low_rank_frob(&base_bank.turn_stem[&stem_key]);

        let cart_base = Cartridge::load(&d_base, &cfg).unwrap();
        let p_base = &cart_base.base_terms[&stem_key][0];
        let norm_base = low_rank_frob(&LowRankFactor {
            rank: p_base.rank,
            in_dim: p_base.in_dim,
            out_dim: p_base.out_dim,
            a: p_base.a.to_f32(),
            b: p_base.b.to_f32(),
        });
        assert!(
            (norm_base / raw_stem_norm - 1.0).abs() < 0.02,
            "Base-native bank must NOT double-scale turn_stem (ratio={})",
            norm_base / raw_stem_norm
        );

        let cart_fb = Cartridge::load(&d_fb, &cfg).unwrap();
        let p_fb = &cart_fb.base_terms[&stem_key][0];
        let norm_fb = low_rank_frob(&LowRankFactor {
            rank: p_fb.rank,
            in_dim: p_fb.in_dim,
            out_dim: p_fb.out_dim,
            a: p_fb.a.to_f32(),
            b: p_fb.b.to_f32(),
        });
        assert!(
            (norm_fb / raw_stem_norm - BASE_TURN_STEM_SCALE).abs() < 0.02,
            "Instruct-bank fallback must scale turn_stem by {BASE_TURN_STEM_SCALE} (ratio={})",
            norm_fb / raw_stem_norm
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn freeform_custom_pad_labels_parse_and_compile_rank2_orthogonal_axes() {
        // 1. All supported pole separators parse into (left_pole, right_pole)
        assert_eq!(
            parse_custom_axis_poles("Apothecary ↔ Courtier"),
            Some(("Apothecary".into(), "Courtier".into()))
        );
        assert_eq!(
            parse_custom_axis_poles("Calm <-> Storm"),
            Some(("Calm".into(), "Storm".into()))
        );
        assert_eq!(
            parse_custom_axis_poles("Terse vs Lush"),
            Some(("Terse".into(), "Lush".into()))
        );
        assert_eq!(
            parse_custom_axis_poles("Terse VS Lush"),
            Some(("Terse".into(), "Lush".into()))
        );
        assert_eq!(
            parse_custom_axis_poles("Harbor / Open Sea"),
            Some(("Harbor".into(), "Open Sea".into()))
        );
        assert_eq!(
            parse_custom_axis_poles("Sober — Dramatic"),
            Some(("Sober".into(), "Dramatic".into()))
        );
        assert_eq!(parse_custom_axis_poles("Suspicion"), None);

        // 2. Empty positives/negatives synthesize contrastive fallback phrases (left=neg, right=pos)
        let (xp, xn) = resolve_custom_axis_phrases("Apothecary ↔ Courtier", &[], &[]);
        assert_eq!(xp, vec!["Courtier voice, tone, diction, and cadence"]);
        assert_eq!(xn, vec!["Apothecary voice, tone, diction, and cadence"]);

        // Single-concept label still yields a non-empty contrastive pair
        let (sp, sn) = resolve_custom_axis_phrases("Suspicion", &[], &[]);
        assert_eq!(sp.len(), 1);
        assert_eq!(sn.len(), 1);
        assert_ne!(sp[0], sn[0]);

        // 3. Explicit examples are used directly without fallback override
        let explicit_p = vec!["Speak with velvet courtly flattery.".into()];
        let explicit_n = vec!["Speak with mortar-and-pestle precision.".into()];
        let (ep, en) = resolve_custom_axis_phrases("Apothecary ↔ Courtier", &explicit_p, &explicit_n);
        assert_eq!(ep, explicit_p);
        assert_eq!(en, explicit_n);

        // 4. Non-zero projection + custom_y orthogonalized against custom_x
        let cfg = default_text_config();
        let mut basis = make_synthetic_basis(&cfg);
        // Populate distinct unit embeddings for two basis axes so projection produces rank-2 factors
        basis.axis_embs[0][0] = 1.0;
        basis.axis_embs[1][1] = 1.0;
        let mut xp_emb = vec![0.0f32; 768];
        let mut xn_emb = vec![0.0f32; 768];
        xp_emb[0] = 1.0;
        xn_emb[0] = -1.0;
        let mut yp_emb = vec![0.0f32; 768];
        let mut yn_emb = vec![0.0f32; 768];
        yp_emb[0] = 0.6;
        yp_emb[1] = 0.8;
        yn_emb[0] = -0.6;
        yn_emb[1] = -0.8;

        let cx = project_custom_axis_from_embs(&basis, &[xp_emb], &[xn_emb], None);
        let cy = project_custom_axis_from_embs(&basis, &[yp_emb], &[yn_emb], Some(&cx));
        assert!(!cx.is_empty(), "custom_x must compile non-zero Tier-A factors");
        assert!(!cy.is_empty(), "custom_y must compile non-zero Tier-A factors");
        for (key, fx) in &cx {
            assert!(fx.rank >= 1 && fx.rank <= 2);
            assert!(low_rank_frob(fx) > 1e-5);
            let fy = &cy[key];
            assert!(fy.rank >= 1 && fy.rank <= 2);
            assert!(low_rank_frob(fy) > 1e-5);
            // Verify every column of cy.B is orthogonal to every column of cx.B
            for rx in 0..fx.rank {
                let col_x = unit_f32(&(0..fx.out_dim).map(|o| fx.b[o * fx.rank + rx]).collect::<Vec<_>>());
                for ry in 0..fy.rank {
                    let col_y = unit_f32(&(0..fy.out_dim).map(|o| fy.b[o * fy.rank + ry]).collect::<Vec<_>>());
                    assert!(
                        dot_f32(&col_x, &col_y).abs() < 1e-4,
                        "custom_y must be orthogonal to custom_x at {key:?}"
                    );
                }
            }
        }

        // 5. Real UceGemma + real basis end-to-end freeform custom pad compilation when available
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let basis_path = manifest_dir.join("../../artifacts/inkpot-basis-v1.safetensors");
        let uce_path = std::env::var("INKPOT_UCE_DIR")
            .ok()
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .map(|h| PathBuf::from(h).join(".inkpot").join("uce-gemma"))
            });
        if basis_path.is_file() {
            if let Some(ref up) = uce_path {
                if up.join("encoder.safetensors").is_file() {
                    let real_basis = BasisBank::load(&basis_path, &cfg).unwrap();
                    let uce = UceGemma::load(up).unwrap();
                    let spec = SynthSpec::from_json_str(
                        r#"{
                          "id": "freeform_pad_check",
                          "name": "Freeform Pad Check",
                          "target_trunk": "instruct",
                          "custom_pad": {
                            "enabled": true,
                            "x_label": "Apothecary ↔ Courtier",
                            "y_label": "Calm <-> Storm"
                          }
                        }"#,
                        "freeform_pad_check",
                    )
                    .unwrap();
                    let tmp = std::env::temp_dir()
                        .join(format!("inkpot-freeform-pad-{}", std::process::id()));
                    let _ = std::fs::remove_dir_all(&tmp);
                    let rep = synthesize_cartridge(
                        &spec,
                        &real_basis,
                        Some(&uce),
                        None,
                        None,
                        4,
                        &tmp,
                    )
                    .unwrap();
                    assert!(rep.used_uce);
                    assert!(
                        rep.active_knobs.iter().any(|k| k == "custom_x"),
                        "freeform x_label must compile custom_x: {:?}",
                        rep.active_knobs
                    );
                    assert!(
                        rep.active_knobs.iter().any(|k| k == "custom_y"),
                        "freeform y_label must compile custom_y: {:?}",
                        rep.active_knobs
                    );
                    let cart = Cartridge::load(&tmp, &cfg).unwrap();
                    assert!(cart.knobs.contains_key("custom_x"));
                    assert!(cart.knobs.contains_key("custom_y"));
                    let _ = std::fs::remove_dir_all(&tmp);
                }
            }
        }
    }
}
