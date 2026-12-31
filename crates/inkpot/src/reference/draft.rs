//! S0: the bundled drafter of Inkling 2 Mini (`mtp.safetensors`, omlx's "DSpark") on the CPU, forward
//! only: its block forward over the taps of a teacher-forced run (`reference::taps`) and the greedy
//! Markov chain of 7 drafts at every anchor. Nothing the reference serves reads it; `inkpot ref
//! --draft` is its only caller.
//!
//! Ported from upstream `jundot/omlx` (Apache-2.0), `src/omlx/`:
//! - `patches/inkling2/dspark.py`: the modules (123-172), `mix_rmsnorm` (111-120), the RNN Markov head
//!   (175-284: `fold` 209-237, `prepare_block` 239-252, `apply_step_logits` 258-284), `bind` (306-326:
//!   alpha = bf16(softmax(fuse_weight)), the target's normalised embedding and LM head);
//! - `speculative/dflash/drafter.py` `_draft_batched` (596-898): the context window (`ring_slots` =
//!   window − 1 = 1,023 for EVERY layer, 201-204, 724-726), the block (the anchor's embedding and 7 rows
//!   of `mask_embed`, 674-700), queries and block keys roped at m + j (704-712, 804-805), context keys
//!   at their absolute position (781), the non-causal mask (749-752), the three pre-norm layers
//!   (754-835), `norm(h)[:, 1:]` and the target head (847-850);
//! - `speculative/dflash/selection.py` `select_markov` (41-77): greedy, `prev` = the previous DRAFT.
//!
//! Deliberate differences, none of which omlx's own text calls part of the model: arithmetic is f32
//! throughout and the taps are the reference's f32 rows (omlx holds context and activations in BF16,
//! `dspark.py:302`); omlx's 8-bit re-quantisation of the layers (`dspark.py:335-353`) is not ported;
//! the Markov fold `lm_head @ hidden_out` is kept in f32 (omlx rounds it to BF16, 232-233); RoPE angles
//! are formed in f64. alpha keeps omlx's BF16 rounding (a weight, not an activation).

use std::path::Path;

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::formats::{bf16_to_f32, f32_to_bf16};
use crate::safetensors::{Dtype, SafeTensors};

use super::forward::Reference;
use super::ops::{dot, matmul, matmul_rows, rms_weighted, sigmoid, softcap};
use super::taps::{self, Taps};
use super::weights::Bf16Mat;

/// `config.json` `mtp_config` (and the two text_config values the head uses).
#[derive(Clone, Debug)]
pub struct DraftConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub eps: f32,
    pub theta: f64,
    pub rank: usize,
    /// The trained block: the anchor and block − 1 mask rows (`dspark.py:364-367`).
    pub block: usize,
    /// `sliding_window_size`; omlx attends the newest window − 1 committed positions.
    pub sliding_window: usize,
    pub target_layer_ids: Vec<usize>,
    pub local_layer_ids: Vec<usize>,
}

impl DraftConfig {
    pub fn from_json(text: &str) -> Result<DraftConfig, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("config.json: {e}"))?;
        let m = &v["mtp_config"];
        if !m.is_object() {
            return Err("config.json has no mtp_config".into());
        }
        let n = |k: &str| m[k].as_u64().map(|x| x as usize).ok_or(format!("mtp_config.{k} missing"));
        let ids = |k: &str| -> Vec<usize> { m[k].as_array().map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect()).unwrap_or_default() };
        if m["markov_head_type"].as_str() != Some("rnn_hidden") {
            return Err(format!("mtp_config.markov_head_type {:?}: only rnn_hidden is ported", m["markov_head_type"]));
        }
        if m["q_bias"].as_bool() == Some(true) || m["o_bias"].as_bool() == Some(true) {
            return Err("mtp_config: projection biases are not ported (omlx refuses them too)".into());
        }
        Ok(DraftConfig {
            hidden: n("hidden_size")?,
            layers: n("num_hidden_layers")?,
            heads: n("num_attention_heads")?,
            kv_heads: n("num_key_value_heads")?,
            head_dim: n("head_dim")?,
            inter: n("intermediate_size")?,
            eps: m["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
            theta: m["rope_theta"].as_f64().unwrap_or(1e6),
            rank: n("markov_rank")?,
            block: n("block_size")?,
            sliding_window: n("sliding_window_size")?,
            target_layer_ids: ids("target_layer_ids"),
            local_layer_ids: ids("local_layer_ids"),
        })
    }

    /// Drafts a block proposes: its mask rows.
    pub fn k(&self) -> usize {
        self.block - 1
    }
}

struct DLayer<'a> {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    dflare_norm: Vec<f32>,
    q: Bf16Mat<'a>,
    k: Bf16Mat<'a>,
    v: Bf16Mat<'a>,
    o: Bf16Mat<'a>,
    k_ctx: Bf16Mat<'a>,
    v_ctx: Bf16Mat<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    k_norm_ctx: Vec<f32>,
    gate: Bf16Mat<'a>,
    up: Bf16Mat<'a>,
    down: Bf16Mat<'a>,
}

pub struct Drafter<'a> {
    pub cfg: DraftConfig,
    layers: Vec<DLayer<'a>>,
    norm: Vec<f32>,
    mask_embed: Vec<f32>,
    /// One row a drafter layer, then the Markov head's: bf16(softmax_f32(fuse_weight[row])).
    pub alpha: Vec<Vec<f32>>,
    w1: Bf16Mat<'a>,
    rnn: Bf16Mat<'a>,
    rnn_bias: Vec<f32>,
    markov_norm: Vec<f32>,
    /// `lm_head @ hidden_out` ([vocab][rank], f32) and `lm_head @ hidden_out.bias` ([vocab]), over the
    /// target's unpadded vocabulary (omlx masks the rest with −inf, `dspark.py:194-199, 282-283`).
    fold: Vec<f32>,
    fold_bias: Vec<f32>,
    pub vocab: usize,
    pub softcap: f32,
    pub sha256: String,
}

fn tensor<'a>(st: &'a SafeTensors, name: &str, shape: &[usize]) -> Result<&'a [u16], String> {
    let t = st.header.get(name).ok_or(format!("mtp: tensor {name} is not in the file"))?;
    let s: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
    if t.dtype != Dtype::BF16 || s != shape {
        return Err(format!("mtp: {name}: {} {:?}, expected BF16 {shape:?}", t.dtype, t.shape));
    }
    // SAFETY: u16 has no invalid bit patterns; the prefix/suffix check rejects misalignment.
    let (pre, data, post) = unsafe { st.bytes(t).align_to::<u16>() };
    if !pre.is_empty() || !post.is_empty() {
        return Err(format!("mtp: {name}: not 2-byte aligned in the file"));
    }
    Ok(data)
}

fn mat<'a>(st: &'a SafeTensors, name: &str, rows: usize, cols: usize) -> Result<Bf16Mat<'a>, String> {
    Ok(Bf16Mat { data: tensor(st, name, &[rows, cols])?, rows, cols })
}

fn vector(st: &SafeTensors, name: &str, n: usize) -> Result<Vec<f32>, String> {
    Ok(tensor(st, name, &[n])?.iter().map(|&b| bf16_to_f32(b)).collect())
}

/// The target's LM head on rows of `hidden`, raw (no softcap), over the unpadded vocabulary: what
/// `Reference::logits` computes before its softcap, the same kernels (unrounded).
pub fn head_raw(rf: &Reference, x: &[f32], t: usize) -> Vec<f32> {
    let c = &rf.w.cfg;
    let u = &rf.w.unembed;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
    return super::kernels::bf16(u, c.unpadded_vocab, x, t);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable"))))]
    matmul_rows(c.unpadded_vocab, c.hidden, x, t, |r, buf| u.row_to_f32(r, buf))
}

/// `nn.RoPE(head_dim, traditional=False, base=theta)` (rotate-half: element i pairs with i + head_dim/2,
/// frequency theta^(−2i/head_dim)) on every head of one row at position `pos`. Angles in f64.
pub fn rope(x: &mut [f32], pos: usize, head_dim: usize, theta: f64) {
    let half = head_dim / 2;
    for i in 0..half {
        let ang = pos as f64 * theta.powf(-(2.0 * i as f64) / head_dim as f64);
        let (s, c) = (ang.sin() as f32, ang.cos() as f32);
        for h in x.chunks_exact_mut(head_dim) {
            let (a, b) = (h[i], h[i + half]);
            h[i] = a * c - b * s;
            h[i + half] = a * s + b * c;
        }
    }
}

/// `mix_rmsnorm` (`dspark.py:111-120`): Σ_k alpha_k · tap_k in f32 (k in slot order), then RMSNorm with
/// `w`, for every row of `taps` (`[rows][4][hidden]`).
fn mix_rmsnorm(taps: &[f32], alpha: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let n = taps.len() / (taps::SLOTS * d);
    let mut mixed = vec![0f32; n * d];
    mixed.par_chunks_mut(d).enumerate().for_each(|(p, out)| {
        let r = &taps[p * taps::SLOTS * d..(p + 1) * taps::SLOTS * d];
        for (i, o) in out.iter_mut().enumerate() {
            let mut s = alpha[0] * r[i];
            for k in 1..taps::SLOTS {
                s += alpha[k] * r[k * d + i];
            }
            *o = s;
        }
    });
    rms_weighted(&mixed, w, eps, false, false)
}

/// The drafter's view of one teacher-forced text: each layer's context keys (k_norm_ctx, roped at their
/// position) and values for every fed position, and the Markov head's f_rnn for every position.
pub struct Context {
    pub n: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    f_rnn: Vec<f32>,
}

/// What a block proposes at one anchor: the 7 free-running drafts, each one's softmax probability over
/// its step's softcapped logits, and the top-2 margin of those logits.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub d: Vec<u32>,
    pub q: Vec<f32>,
    pub margin: Vec<f32>,
}

/// The oracle dump of one anchor (`--draft-oracle`): every intermediate the transcription compares.
pub struct AnchorTrace {
    pub m: usize,
    /// The block's input rows (`[block][hidden]`): the anchor's normalised embedding, then mask_embed.
    pub input: Vec<f32>,
    /// Each layer's output (`[block][hidden]`).
    pub layers: Vec<Vec<f32>>,
    /// `norm(h)[1:]` (`[k][hidden]`), the base logits (`[k][vocab]`, raw), the step logits (`[k][vocab]`,
    /// softcapped, after the Markov bias).
    pub hidden: Vec<f32>,
    pub base: Vec<f32>,
    pub steps: Vec<f32>,
}

impl<'a> Drafter<'a> {
    /// Load `mtp.safetensors` (every tensor checked by name, dtype and shape) and fold the target's head
    /// into the Markov head's latent projection (`dspark.py:209-237`, in f32).
    pub fn load(st: &'a SafeTensors, cfg: DraftConfig, rf: &Reference, path: &Path) -> Result<Drafter<'a>, String> {
        let tc = &rf.w.cfg;
        let (h, nh, nkv, hd, it, r) = (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.inter, cfg.rank);
        if h != tc.hidden {
            return Err(format!("mtp: hidden {h}, the target's {}", tc.hidden));
        }
        let want: Vec<usize> = taps::INKLING2_TAP_VISITS.iter().copied().chain([tc.visits().len()]).collect();
        if cfg.target_layer_ids != want {
            return Err(format!("mtp: target_layer_ids {:?}; the taps are {want:?}", cfg.target_layer_ids));
        }
        let mut layers = Vec::new();
        for l in 0..cfg.layers {
            let p = format!("layers.{l}.");
            let a = format!("{p}self_attn.");
            layers.push(DLayer {
                input_norm: vector(st, &format!("{p}input_layernorm.weight"), h)?,
                post_norm: vector(st, &format!("{p}post_attention_layernorm.weight"), h)?,
                dflare_norm: vector(st, &format!("{p}dflare_norm.weight"), h)?,
                q: mat(st, &format!("{a}q_proj.weight"), nh * hd, h)?,
                k: mat(st, &format!("{a}k_proj.weight"), nkv * hd, h)?,
                v: mat(st, &format!("{a}v_proj.weight"), nkv * hd, h)?,
                o: mat(st, &format!("{a}o_proj.weight"), h, nh * hd)?,
                k_ctx: mat(st, &format!("{a}k_proj_ctx.weight"), nkv * hd, h)?,
                v_ctx: mat(st, &format!("{a}v_proj_ctx.weight"), nkv * hd, h)?,
                q_norm: vector(st, &format!("{a}q_norm.weight"), hd)?,
                k_norm: vector(st, &format!("{a}k_norm.weight"), hd)?,
                k_norm_ctx: vector(st, &format!("{a}k_norm_ctx.weight"), hd)?,
                gate: mat(st, &format!("{p}mlp.gate_proj.weight"), it, h)?,
                up: mat(st, &format!("{p}mlp.up_proj.weight"), it, h)?,
                down: mat(st, &format!("{p}mlp.down_proj.weight"), h, it)?,
            });
        }
        let nt = cfg.target_layer_ids.len();
        let fw = tensor(st, "fuse_weight", &[cfg.layers + 1, nt])?;
        // bind (dspark.py:312-314): softmax in f32 over each row, then cast to BF16.
        let alpha = fw
            .chunks_exact(nt)
            .map(|row| {
                let x: Vec<f32> = row.iter().map(|&b| bf16_to_f32(b)).collect();
                let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = x.iter().map(|v| (v - mx).exp()).collect();
                let s: f32 = e.iter().sum();
                e.iter().map(|v| bf16_to_f32(f32_to_bf16(v / s))).collect()
            })
            .collect();
        let vocab = tc.unpadded_vocab;
        let hidden_out = mat(st, "markov_head.hidden_out.weight", h, r)?;
        let hidden_out_bias = vector(st, "markov_head.hidden_out.bias", h)?;
        // The fold: token j < rank is column j of hidden_out, token rank its bias; the head's rows dot
        // them (the reference's head kernel), giving [rank + 1][vocab], transposed to [vocab][rank].
        let ho = hidden_out.to_f32();
        let mut x = vec![0f32; (r + 1) * h];
        for j in 0..r {
            for i in 0..h {
                x[j * h + i] = ho[i * r + j];
            }
        }
        x[r * h..].copy_from_slice(&hidden_out_bias);
        let y = head_raw(rf, &x, r + 1);
        let mut fold = vec![0f32; vocab * r];
        fold.par_chunks_mut(r).enumerate().for_each(|(v, out)| {
            for (j, o) in out.iter_mut().enumerate() {
                *o = y[j * vocab + v];
            }
        });
        let fold_bias = y[r * vocab..].to_vec();
        let sha256 = crate::pack::sha256::digest(&std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?);
        Ok(Drafter {
            layers,
            norm: vector(st, "norm.weight", h)?,
            mask_embed: vector(st, "mask_embed", h)?,
            alpha,
            w1: mat(st, "markov_head.markov_w1.weight", tc.vocab, r)?,
            rnn: mat(st, "markov_head.rnn_proj.weight", 3 * r, 2 * r + 2 * h)?,
            rnn_bias: vector(st, "markov_head.rnn_proj.bias", 3 * r)?,
            markov_norm: vector(st, "markov_head.dflare_norm.weight", h)?,
            fold,
            fold_bias,
            vocab,
            softcap: tc.final_softcap,
            sha256,
            cfg,
        })
    }

    /// Every layer's context K/V and the Markov head's f_rnn for every row of `taps`
    /// (`DraftAttention.project_context_kv`, `drafter.py:771-781`; `prepare_block`).
    pub fn context(&self, taps: &Taps) -> Context {
        let c = &self.cfg;
        let n = taps.rows();
        let (hd, kvd) = (c.head_dim, c.kv_heads * c.head_dim);
        let (mut ks, mut vs) = (Vec::new(), Vec::new());
        for (l, ly) in self.layers.iter().enumerate() {
            let mixed = mix_rmsnorm(&taps.data, &self.alpha[l], &ly.dflare_norm, c.eps);
            let k = matmul(&ly.k_ctx, &mixed, n);
            let mut k = rms_weighted(&k, &ly.k_norm_ctx, c.eps, false, false);
            k.par_chunks_mut(kvd).enumerate().for_each(|(p, row)| rope(row, p, hd, c.theta));
            ks.push(k);
            vs.push(matmul(&ly.v_ctx, &mixed, n));
        }
        let f_rnn = mix_rmsnorm(&taps.data, &self.alpha[c.layers], &self.markov_norm, c.eps);
        Context { n, k: ks, v: vs, f_rnn }
    }

    /// An empty context, for incremental `context_extend`.
    pub fn context_empty(&self) -> Context {
        let l = self.cfg.layers;
        Context { n: 0, k: vec![Vec::new(); l], v: vec![Vec::new(); l], f_rnn: Vec::new() }
    }

    /// Build `context` piece by piece: the rows of `taps` are positions `cx.n .. cx.n + rows`,
    /// appended to `cx` (keys roped at their absolute position). Pieces in order give `context`
    /// of the whole text bit for bit.
    pub fn context_extend(&self, cx: &mut Context, taps: &Taps) {
        let c = &self.cfg;
        let (n, first) = (taps.rows(), cx.n);
        let (hd, kvd) = (c.head_dim, c.kv_heads * c.head_dim);
        for (l, ly) in self.layers.iter().enumerate() {
            let mixed = mix_rmsnorm(&taps.data, &self.alpha[l], &ly.dflare_norm, c.eps);
            let k = matmul(&ly.k_ctx, &mixed, n);
            let mut k = rms_weighted(&k, &ly.k_norm_ctx, c.eps, false, false);
            k.par_chunks_mut(kvd).enumerate().for_each(|(p, row)| rope(row, first + p, hd, c.theta));
            cx.k[l].extend_from_slice(&k);
            cx.v[l].extend_from_slice(&matmul(&ly.v_ctx, &mixed, n));
        }
        cx.f_rnn.extend_from_slice(&mix_rmsnorm(&taps.data, &self.alpha[c.layers], &self.markov_norm, c.eps));
        cx.n += n;
    }

    /// The Markov fold (`[vocab][rank]`, f32) and its bias (`[vocab]`) as `load` made them.
    pub fn fold(&self) -> (&[f32], &[f32]) {
        (&self.fold, &self.fold_bias)
    }

    /// The block forward and the Markov chain at each anchor m of `anchors` (the committed text is
    /// seq[0..m], its taps the context; the anchor is seq[m], not yet fed). `window`: attend the newest
    /// `window` committed positions (omlx: 1,023), or all of them. Anchors are independent rows, so a
    /// batch gives each anchor the bits it gets alone. `trace`: anchors whose intermediates to keep.
    pub fn propose(&self, rf: &Reference, cx: &Context, seq: &[u32], anchors: &[usize], window: Option<usize>, trace: &[usize]) -> (Vec<Proposal>, Vec<AnchorTrace>) {
        let c = &self.cfg;
        let (d, b, k, a_n) = (c.hidden, c.block, c.k(), anchors.len());
        let (nh, nkv, hd) = (c.heads, c.kv_heads, c.head_dim);
        let (qd, kvd, rows) = (nh * hd, nkv * hd, a_n * b);
        assert!(anchors.iter().all(|&m| m < seq.len() && m <= cx.n), "anchors past the text or the taps");
        let traced: Vec<(usize, usize)> = anchors.iter().enumerate().filter(|(_, m)| trace.contains(m)).map(|(i, &m)| (i, m)).collect();
        let mut traces: Vec<AnchorTrace> = traced.iter().map(|&(_, m)| AnchorTrace { m, input: vec![], layers: vec![], hidden: vec![], base: vec![], steps: vec![] }).collect();
        let keep = |x: &[f32], i: usize, n: usize, w: usize| x[i * n * w..(i + 1) * n * w].to_vec();

        // The block rows (drafter.py:674-700): the anchor's normalised embedding, then mask_embed.
        let emb = rf.embed(&anchors.iter().map(|&m| seq[m]).collect::<Vec<u32>>());
        let mut h = vec![0f32; rows * d];
        for (i, row) in h.chunks_exact_mut(d).enumerate() {
            row.copy_from_slice(if i % b == 0 { &emb[(i / b) * d..(i / b + 1) * d] } else { &self.mask_embed });
        }
        for (t, &(i, _)) in traces.iter_mut().zip(&traced) {
            t.input = keep(&h, i, b, d);
        }
        let scale = (hd as f32).powf(-0.5);
        let group = nh / nkv;
        for (l, ly) in self.layers.iter().enumerate() {
            // Attention (drafter.py:761-822).
            let x = rms_weighted(&h, &ly.input_norm, c.eps, false, false);
            let q = rms_weighted(&matmul(&ly.q, &x, rows), &ly.q_norm, c.eps, false, false);
            let kb = rms_weighted(&matmul(&ly.k, &x, rows), &ly.k_norm, c.eps, false, false);
            let vb = matmul(&ly.v, &x, rows);
            let (mut q, mut kb) = (q, kb);
            q.par_chunks_mut(qd).enumerate().for_each(|(i, r)| rope(r, anchors[i / b] + i % b, hd, c.theta));
            kb.par_chunks_mut(kvd).enumerate().for_each(|(i, r)| rope(r, anchors[i / b] + i % b, hd, c.theta));
            let (ck, cv) = (&cx.k[l], &cx.v[l]);
            // One task an (anchor, head): every block row of that head over the anchor's context window
            // and all block rows (non-causal), GQA head → kv head head / group, no sink.
            let att: Vec<Vec<f32>> = (0..a_n * nh)
                .into_par_iter()
                .map(|task| {
                    let (ai, hh) = (task / nh, task % nh);
                    let kh = hh / group;
                    let m = anchors[ai];
                    let lo = window.map_or(0, |w| m.saturating_sub(w));
                    let nk = m - lo + b;
                    let key = |j: usize| -> &[f32] {
                        if j < m - lo {
                            &ck[(lo + j) * kvd + kh * hd..(lo + j) * kvd + (kh + 1) * hd]
                        } else {
                            let r = ai * b + j - (m - lo);
                            &kb[r * kvd + kh * hd..r * kvd + (kh + 1) * hd]
                        }
                    };
                    let val = |j: usize| -> &[f32] {
                        if j < m - lo {
                            &cv[(lo + j) * kvd + kh * hd..(lo + j) * kvd + (kh + 1) * hd]
                        } else {
                            let r = ai * b + j - (m - lo);
                            &vb[r * kvd + kh * hd..r * kvd + (kh + 1) * hd]
                        }
                    };
                    let mut out = vec![0f32; b * hd];
                    let mut s = vec![0f32; nk];
                    for qi in 0..b {
                        let qr = &q[(ai * b + qi) * qd + hh * hd..(ai * b + qi) * qd + (hh + 1) * hd];
                        let mut mx = f32::NEG_INFINITY;
                        for (j, sj) in s.iter_mut().enumerate() {
                            *sj = dot(qr, key(j)) * scale;
                            mx = mx.max(*sj);
                        }
                        let mut sum = 0f32;
                        for sj in s.iter_mut() {
                            *sj = (*sj - mx).exp();
                            sum += *sj;
                        }
                        let o = &mut out[qi * hd..(qi + 1) * hd];
                        for (j, &sj) in s.iter().enumerate() {
                            let w = sj / sum;
                            for (ov, &vv) in o.iter_mut().zip(val(j)) {
                                *ov = w.mul_add(vv, *ov);
                            }
                        }
                    }
                    out
                })
                .collect();
            let mut ao = vec![0f32; rows * qd];
            for (task, o) in att.iter().enumerate() {
                let (ai, hh) = (task / nh, task % nh);
                for qi in 0..b {
                    let r = ai * b + qi;
                    ao[r * qd + hh * hd..r * qd + (hh + 1) * hd].copy_from_slice(&o[qi * hd..(qi + 1) * hd]);
                }
            }
            let o = matmul(&ly.o, &ao, rows);
            h.par_iter_mut().zip(o.par_iter()).for_each(|(a, b)| *a += b);
            // The MLP (dspark.py:153-161): down(silu(gate(x)) · up(x)).
            let x = rms_weighted(&h, &ly.post_norm, c.eps, false, false);
            let (g, u) = (matmul(&ly.gate, &x, rows), matmul(&ly.up, &x, rows));
            let act: Vec<f32> = g.par_iter().zip(u.par_iter()).map(|(&g, &u)| g * sigmoid(g) * u).collect();
            let y = matmul(&ly.down, &act, rows);
            h.par_iter_mut().zip(y.par_iter()).for_each(|(a, b)| *a += b);
            for (t, &(i, _)) in traces.iter_mut().zip(&traced) {
                t.layers.push(keep(&h, i, b, d));
            }
        }
        // norm(h)[:, 1:] and the target's head (drafter.py:847-850): raw logits of the k mask rows.
        let hn = rms_weighted(&h, &self.norm, c.eps, false, false);
        let mut dh = Vec::with_capacity(a_n * k * d);
        for ai in 0..a_n {
            dh.extend_from_slice(&hn[(ai * b + 1) * d..(ai * b + b) * d]);
        }
        let base = head_raw(rf, &dh, a_n * k);
        let v = self.vocab;
        for (t, &(i, _)) in traces.iter_mut().zip(&traced) {
            t.hidden = keep(&dh, i, k, d);
            t.base = keep(&base, i, k, v);
        }

        // The Markov chain (selection.py:41-77, dspark.py:239-284), all anchors a step at a time.
        let (r, w5) = (c.rank, 2 * c.rank + 2 * d);
        let mut state = vec![0f32; a_n * r];
        let mut prev: Vec<u32> = anchors.iter().map(|&m| seq[m]).collect();
        let mut props: Vec<Proposal> = (0..a_n).map(|_| Proposal { d: vec![], q: vec![], margin: vec![] }).collect();
        let mut w1row = vec![0f32; r];
        for s in 0..k {
            let mut inp = vec![0f32; a_n * w5];
            for ai in 0..a_n {
                let row = &mut inp[ai * w5..(ai + 1) * w5];
                row[..r].copy_from_slice(&state[ai * r..(ai + 1) * r]);
                self.w1.row_to_f32(prev[ai] as usize, &mut w1row);
                row[r..2 * r].copy_from_slice(&w1row);
                row[2 * r..2 * r + d].copy_from_slice(&dh[(ai * k + s) * d..(ai * k + s + 1) * d]);
                // f_rnn: the newest committed position's taps (m − 1); none before the first.
                let m = anchors[ai];
                if m > 0 {
                    row[2 * r + d..].copy_from_slice(&cx.f_rnn[(m - 1) * d..m * d]);
                }
            }
            let proj = matmul(&self.rnn, &inp, a_n);
            let mut latent = vec![0f32; a_n * r];
            for ai in 0..a_n {
                let p: Vec<f32> = proj[ai * 3 * r..(ai + 1) * 3 * r].iter().zip(&self.rnn_bias).map(|(a, b)| a + b).collect();
                for j in 0..r {
                    let gate = sigmoid(p[j]);
                    let st = &mut state[ai * r + j];
                    *st = gate * *st + (1.0 - gate) * p[r + j].tanh();
                    latent[ai * r + j] = p[2 * r + j].tanh();
                }
            }
            let bias = matmul_rows(v, r, &latent, a_n, |row, buf| buf.copy_from_slice(&self.fold[row * r..(row + 1) * r]));
            let cap = self.softcap;
            let picked: Vec<(u32, f32, f32, Option<Vec<f32>>)> = (0..a_n)
                .into_par_iter()
                .map(|ai| {
                    let bl = &base[(ai * k + s) * v..(ai * k + s + 1) * v];
                    let mb = &bias[ai * v..(ai + 1) * v];
                    let lg: Vec<f32> = (0..v).map(|i| softcap(bl[i] + (mb[i] + self.fold_bias[i]), cap)).collect();
                    let ((i1, v1), (_, v2)) = super::cmd::top2(&lg);
                    let z: f64 = lg.iter().map(|&x| ((x - v1) as f64).exp()).sum();
                    let keep = traced.iter().any(|&(i, _)| i == ai).then(|| lg.clone());
                    (i1 as u32, (1.0 / z) as f32, v1 - v2, keep)
                })
                .collect();
            for (ai, (id, q, mg, lg)) in picked.into_iter().enumerate() {
                props[ai].d.push(id);
                props[ai].q.push(q);
                props[ai].margin.push(mg);
                prev[ai] = id;
                if let (Some(lg), Some(ti)) = (lg, traced.iter().position(|&(i, _)| i == ai)) {
                    traces[ti].steps.extend(lg);
                }
            }
        }
        (props, traces)
    }

    pub fn summary(&self) -> Value {
        let c = &self.cfg;
        json!({"layers": c.layers, "heads": c.heads, "kv_heads": c.kv_heads, "head_dim": c.head_dim, "inter": c.inter,
            "rank": c.rank, "block": c.block, "sliding_window": c.sliding_window, "target_layer_ids": c.target_layer_ids,
            "local_layer_ids": c.local_layer_ids, "rope_theta": c.theta, "eps": c.eps, "alpha": self.alpha, "sha256": self.sha256})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rotate-half, not interleaved: element i pairs with i + 64 at frequency theta^(−i/64); position 0
    /// is the identity; a rotation keeps the norm; the score of two roped vectors depends only on the
    /// distance of their positions.
    #[test]
    fn rope_is_rotate_half() {
        let hd = 128;
        let mut x = vec![0f32; hd];
        x[0] = 1.0;
        let mut y = x.clone();
        rope(&mut y, 0, hd, 1e6);
        assert_eq!(x, y);
        rope(&mut y, 1, hd, 1e6);
        // Frequency 1 for i = 0: (cos 1, …, sin 1 at 64).
        assert!((y[0] - 1f32.cos()).abs() < 1e-6 && (y[64] - 1f32.sin()).abs() < 1e-6, "{} {}", y[0], y[64]);
        assert!(y.iter().enumerate().all(|(i, &v)| i == 0 || i == 64 || v == 0.0), "only the pair (0, 64) moves");
        let mut z = vec![0f32; hd];
        z[1] = 1.0;
        rope(&mut z, 7, hd, 1e6);
        let f = 7.0 * 1e6f64.powf(-2.0 / 128.0);
        assert!((z[1] - f.cos() as f32).abs() < 1e-6 && (z[65] - f.sin() as f32).abs() < 1e-6);
        let a: Vec<f32> = (0..hd).map(|i| ((i * 7 % 11) as f32 - 5.0) / 3.0).collect();
        let bv: Vec<f32> = (0..hd).map(|i| ((i * 5 % 13) as f32 - 6.0) / 4.0).collect();
        let score = |pa: usize, pb: usize| {
            let (mut x, mut y) = (a.clone(), bv.clone());
            rope(&mut x, pa, hd, 1e6);
            rope(&mut y, pb, hd, 1e6);
            dot(&x, &y)
        };
        assert!((score(10, 3) - score(107, 100)).abs() < 1e-3);
    }

    #[test]
    fn context_in_pieces_is_the_whole() {
        let (h, hd, l) = (8usize, 4usize, 2usize);
        let mut s = 1u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
                })
                .collect()
        };
        let mats: Vec<Vec<u16>> = (0..2 * l)
            .map(|_| rnd(hd * h).into_iter().map(f32_to_bf16).collect())
            .collect();
        let norms: Vec<Vec<f32>> = (0..2 * l + 1).map(|_| rnd(h)).collect();
        let kn: Vec<Vec<f32>> = (0..l).map(|_| rnd(hd)).collect();
        let empty = || Bf16Mat { data: &[], rows: 0, cols: 0 };
        let layers: Vec<DLayer> = (0..l)
            .map(|i| DLayer {
                input_norm: vec![],
                post_norm: vec![],
                dflare_norm: norms[i].clone(),
                q: empty(),
                k: empty(),
                v: empty(),
                o: empty(),
                k_ctx: Bf16Mat { data: &mats[2 * i], rows: hd, cols: h },
                v_ctx: Bf16Mat { data: &mats[2 * i + 1], rows: hd, cols: h },
                q_norm: vec![],
                k_norm: vec![],
                k_norm_ctx: kn[i].clone(),
                gate: empty(),
                up: empty(),
                down: empty(),
            })
            .collect();
        let cfg = DraftConfig {
            hidden: h,
            layers: l,
            heads: 1,
            kv_heads: 1,
            head_dim: hd,
            inter: 0,
            eps: 1e-6,
            theta: 1e6,
            rank: 0,
            block: 8,
            sliding_window: 4,
            target_layer_ids: vec![],
            local_layer_ids: vec![0],
        };
        let dr = Drafter {
            cfg,
            layers,
            norm: vec![],
            mask_embed: vec![],
            alpha: vec![vec![0.5, 0.25, 0.125, 0.125], vec![0.25, 0.25, 0.25, 0.25], vec![0.1, 0.2, 0.3, 0.4]],
            w1: empty(),
            rnn: empty(),
            rnn_bias: vec![],
            markov_norm: norms[2 * l].clone(),
            fold: vec![],
            fold_bias: vec![],
            vocab: 0,
            softcap: 30.0,
            sha256: String::new(),
        };
        let n = 11;
        let mut all = Taps::new([1, 2, 3], h);
        all.data = rnd(n * taps::SLOTS * h).iter().map(|x| x * 3.0).collect();
        let whole = dr.context(&all);
        let mut cx = dr.context_empty();
        let w = taps::SLOTS * h;
        for (a, b) in [(0, 3), (3, 4), (4, 11)] {
            let mut t = Taps::new([1, 2, 3], h);
            t.data = all.data[a * w..b * w].to_vec();
            dr.context_extend(&mut cx, &t);
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        assert_eq!(cx.n, whole.n);
        for i in 0..l {
            assert_eq!(bits(&cx.k[i]), bits(&whole.k[i]), "layer {i} keys");
            assert_eq!(bits(&cx.v[i]), bits(&whole.v[i]), "layer {i} values");
        }
        assert_eq!(bits(&cx.f_rnn), bits(&whole.f_rnn));
        // The keys are roped at their absolute positions: a piece alone (from 0) differs past position 0.
        let mut t = Taps::new([1, 2, 3], h);
        t.data = all.data[4 * w..11 * w].to_vec();
        assert_ne!(bits(&dr.context(&t).k[0][hd..]), bits(&whole.k[0][4 * hd + hd..]));
    }

    #[test]
    fn mix_is_the_weighted_sum_then_the_norm() {
        let d = 4;
        let taps: Vec<f32> = (0..2 * 4 * d).map(|i| i as f32).collect();
        let alpha = [0.5, 0.25, 0.125, 0.125];
        let w = vec![1.0; d];
        let y = mix_rmsnorm(&taps, &alpha, &w, 0.0);
        let row0: Vec<f32> = (0..d).map(|i| 0.5 * i as f32 + 0.25 * (4 + i) as f32 + 0.125 * (8 + i) as f32 + 0.125 * (12 + i) as f32).collect();
        let n = (row0.iter().map(|x| x * x).sum::<f32>() / d as f32).sqrt();
        for i in 0..d {
            assert!((y[i] - row0[i] / n).abs() < 1e-6);
        }
    }
}
