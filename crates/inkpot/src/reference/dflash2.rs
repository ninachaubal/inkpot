//! DFlash2 draft (`incoai/Inkling-2-Mini-DFlash2`, revision 4f9088e, Apache-2.0) on the CPU reference: its
//! context path, its block of the anchor and 7 mask rows through 5 layers, the target's head (RAW, no softcap), the
//! candidate selector and its greedy chain of 7. f32 throughout on the checkpoint's BF16 weights (widened exactly, as
//! `Bf16Mat` is everywhere in the reference); no BF16 rounding, no 4-bit projections.
//!
//! Read only: nothing here changes a bit of the reference's output. It calls the reference's public products
//! (`ops::matmul`, the same AVX-512 or portable kernel `Reference::logits` reaches, `ops::rms_weighted`, `ops::dot`) and
//! takes the block rows from `Reference::embed`.
//!
//! Ported with attribution (Apache-2.0) from Splash (`https://github.com/incoai/splash`, commit `63603d4`; `S/` below)
//! and cross-read against SGLang's `python/sglang/srt/models/dflash.py` (commit `a299048`; `G/`). Every step names its
//! source lines; where they differ, Splash's reading is taken.

use rayon::prelude::*;
use serde_json::{Value, json};

/// The driver, `inkpot ref-dflash2` (a file of its own beside this one).
#[path = "dflash2_cmd.rs"]
pub mod cmd;

use crate::formats::bf16_to_f32;
use crate::safetensors::{Dtype, SafeTensors};

use super::ops::{dot, matmul, rms_weighted, sigmoid, softcap};
use super::weights::Bf16Mat;

/// The convolution's stages (prepare, finish) and taps (the row, the row before): `S/.../draft.metal:14-16`
/// (`static_assert(SPLASH_DRAFT_CONVOLUTION_STAGES == 2 && Taps == 2)`).
const STAGES: usize = 2;
const TAPS: usize = 2;

/// `D/config.json`, the fields the forward reads; anything the port does not implement is refused.
#[derive(Clone, Debug)]
pub struct DraftConfig {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub theta: f64,
    /// Rows a block: the anchor and block − 1 mask rows (`dflash_config.block_size`).
    pub block: usize,
    /// Channels a dynamic convolution weight is shared by (`conv_group_size`).
    pub conv_group: usize,
    pub rank: usize,
    pub top_k: usize,
    pub softcap: f32,
    pub mask_token: u32,
    /// Rows of the codebooks (201,024: the head's padded storage).
    pub vocab: usize,
    pub target_layer_ids: Vec<usize>,
    /// The ring (`sliding_window`, 2,048): a row at position p sees context positions >= p − (window − 1)
    /// (`S/runtime/metal/kernels/decode/draft.metal:196-198, 264-277`).
    pub window: usize,
}

impl DraftConfig {
    pub fn from_json(s: &str) -> Result<DraftConfig, String> {
        let v: Value = serde_json::from_str(s).map_err(|e| format!("draft config: {e}"))?;
        let dc = &v["dflash_config"];
        let need = |ok: bool, what: &str| if ok { Ok(()) } else { Err(format!("draft config: {what}; this port does not implement it")) };
        need(v["architectures"] == json!(["DFlash2DraftModel"]), "architectures is not [\"DFlash2DraftModel\"]")?;
        need(v["hidden_act"] == "silu", "hidden_act is not silu")?;
        need(v["attention_bias"] == false, "attention_bias is not false")?;
        need(v["is_causal"] == false, "is_causal is not false")?;
        need(v["tie_word_embeddings"] == false, "tie_word_embeddings is not false")?;
        need(v["rope_parameters"]["rope_type"] == "default", "rope_parameters.rope_type is not default")?;
        need(dc["conv_kernel_size"] == TAPS as u64, "conv_kernel_size is not 2")?;
        need(dc["selector_softcap_mode"] == "after_correction", "selector_softcap_mode is not after_correction")?;
        let u = |x: &Value, k: &str| x[k].as_u64().map(|n| n as usize).ok_or(format!("draft config: no {k}"));
        let f = |x: &Value, k: &str| x[k].as_f64().ok_or(format!("draft config: no {k}"));
        let layers = u(&v, "num_hidden_layers")?;
        let types = v["layer_types"].as_array().ok_or("draft config: no layer_types")?;
        need(types.len() == layers && types.iter().all(|t| t == "sliding_attention"), "layer_types are not all sliding_attention")?;
        let c = DraftConfig {
            layers,
            hidden: u(&v, "hidden_size")?,
            intermediate: u(&v, "intermediate_size")?,
            heads: u(&v, "num_attention_heads")?,
            kv_heads: u(&v, "num_key_value_heads")?,
            head_dim: u(&v, "head_dim")?,
            eps: f(&v, "rms_norm_eps")? as f32,
            theta: f(&v["rope_parameters"], "rope_theta")?,
            block: u(dc, "block_size")?,
            conv_group: u(dc, "conv_group_size")?,
            rank: u(dc, "selector_rank")?,
            top_k: u(dc, "selector_top_k")?,
            softcap: f(dc, "final_logit_softcapping")? as f32,
            mask_token: u(dc, "mask_token_id")? as u32,
            vocab: u(&v, "vocab_size")?,
            target_layer_ids: dc["target_layer_ids"]
                .as_array()
                .ok_or("draft config: no target_layer_ids")?
                .iter()
                .map(|x| x.as_u64().map(|n| n as usize).ok_or("draft config: bad target_layer_ids".to_string()))
                .collect::<Result<_, _>>()?,
            window: u(&v, "sliding_window")?,
        };
        need(c.hidden % c.conv_group == 0, "hidden_size is not a multiple of conv_group_size")?;
        need(c.heads % c.kv_heads == 0 && c.head_dim % 2 == 0, "heads / kv heads / head_dim")?;
        need(c.block >= 2 && c.top_k >= 1 && c.window >= 2, "block_size, selector_top_k or sliding_window")?;
        Ok(c)
    }

    /// The dynamic kernel's width a row: stages × taps × groups (576).
    pub fn dyn_width(&self) -> usize {
        STAGES * TAPS * (self.hidden / self.conv_group)
    }

    /// Every tensor the checkpoint must hold, with its shape (all BF16): 15 a layer and 6 more
    /// (`S/runtime/model/DraftCheckpoint.cpp:58-94`).
    pub fn tensors(&self) -> Vec<(String, Vec<usize>)> {
        let (h, i, q, kv, hd, dw) = (self.hidden, self.intermediate, self.heads * self.head_dim, self.kv_heads * self.head_dim, self.head_dim, self.dyn_width());
        let mut t = Vec::new();
        for l in 0..self.layers {
            let p = |n: &str| format!("layers.{l}.{n}");
            t.push((p("input_layernorm.weight"), vec![h]));
            t.push((p("attention_conv.base_kernel"), vec![STAGES, TAPS, h]));
            t.push((p("attention_conv.kernel_projection.weight"), vec![dw, h]));
            t.push((p("self_attn.q_proj.weight"), vec![q, h]));
            t.push((p("self_attn.k_proj.weight"), vec![kv, h]));
            t.push((p("self_attn.v_proj.weight"), vec![kv, h]));
            t.push((p("self_attn.q_norm.weight"), vec![hd]));
            t.push((p("self_attn.k_norm.weight"), vec![hd]));
            t.push((p("self_attn.o_proj.weight"), vec![h, q]));
            t.push((p("post_attention_layernorm.weight"), vec![h]));
            t.push((p("mlp_conv.base_kernel"), vec![STAGES, TAPS, h]));
            t.push((p("mlp_conv.kernel_projection.weight"), vec![dw, h]));
            t.push((p("mlp.gate_proj.weight"), vec![i, h]));
            t.push((p("mlp.up_proj.weight"), vec![i, h]));
            t.push((p("mlp.down_proj.weight"), vec![h, i]));
        }
        t.push(("fc.weight".into(), vec![h, self.target_layer_ids.len() * h]));
        t.push(("hidden_norm.weight".into(), vec![h]));
        t.push(("norm.weight".into(), vec![h]));
        t.push(("candidate_selector.hidden_projection.weight".into(), vec![self.rank, h]));
        t.push(("candidate_selector.predecessor_codebook".into(), vec![self.vocab, self.rank]));
        t.push(("candidate_selector.successor_codebook".into(), vec![self.vocab, self.rank]));
        t
    }
}

pub struct DraftLayer<'a> {
    pub input_norm: Vec<f32>,
    /// [stage][tap][hidden].
    pub attn_base: Vec<f32>,
    /// [stages · taps · groups][hidden].
    pub attn_dyn: Bf16Mat<'a>,
    pub wq: Bf16Mat<'a>,
    pub wk: Bf16Mat<'a>,
    pub wv: Bf16Mat<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub wo: Bf16Mat<'a>,
    pub post_norm: Vec<f32>,
    pub mlp_base: Vec<f32>,
    pub mlp_dyn: Bf16Mat<'a>,
    pub gate: Bf16Mat<'a>,
    pub up: Bf16Mat<'a>,
    pub down: Bf16Mat<'a>,
}

pub struct Draft<'a> {
    pub cfg: DraftConfig,
    pub layers: Vec<DraftLayer<'a>>,
    pub fc: Bf16Mat<'a>,
    pub hidden_norm: Vec<f32>,
    pub norm: Vec<f32>,
    pub sel_proj: Bf16Mat<'a>,
    /// A and B, [vocab][rank], read a row at a time (never widened whole).
    pub pred: Bf16Mat<'a>,
    pub succ: Bf16Mat<'a>,
    /// θ^(−i / (head_dim / 2)), i = 0 … head_dim/2 − 1 (`S/runtime/model/RuntimeArenas.hpp:497-500`).
    pub inv_freq: Vec<f32>,
}

/// Per layer, the context's keys (normed and roped at their absolute positions) and raw values, [position][kv
/// heads × head_dim], for positions 0 … len − 1.
pub struct Context {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub len: usize,
}

/// One anchor's proposal: the chain of block − 1 drafts and what produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub ids: Vec<u32>,
    /// The temperature-1 softmax over the top_k capped scores given the chosen predecessor, at the chosen candidate.
    pub q: Vec<f32>,
    /// Per proposal position p: the top_k candidates of U_p (value descending, lower id first) and their raw U.
    pub cand: Vec<u32>,
    pub unary: Vec<f32>,
    /// Per p: H_p = hidden_projection · h[p + 1].
    pub sel: Vec<f32>,
    /// Per p: the capped scores S_p(d_p, ·) of the walk (d_0 the anchor).
    pub path: Vec<f32>,
    /// With the padding check: proposal positions where a head row past the valid ids would have entered the top_k.
    pub pad_hits: usize,
}

/// A named intermediate of the block forward (trace of a one-anchor call: the oracle comparison).
pub type Trace = Vec<(String, Vec<f32>)>;

impl<'a> Draft<'a> {
    /// Opens the checkpoint's tensors as views of the mapped file, refusing any other set of tensors, any other
    /// dtype or shape (`S/runtime/model/DraftCheckpoint.cpp:47-51`: every tensor BF16 at exactly these shapes).
    pub fn new(st: &'a SafeTensors, cfg: DraftConfig) -> Result<Draft<'a>, String> {
        let want = cfg.tensors();
        let names: std::collections::HashSet<&str> = want.iter().map(|(n, _)| n.as_str()).collect();
        if let Some(t) = st.header.tensors.iter().find(|t| !names.contains(t.name.as_str())) {
            return Err(format!("draft checkpoint: tensor {} is not one of the draft's {}", t.name, want.len()));
        }
        for (n, shape) in &want {
            let t = st.header.get(n).ok_or(format!("draft checkpoint: tensor {n} is missing"))?;
            let s: Vec<usize> = t.shape.iter().map(|&d| d as usize).collect();
            if t.dtype != Dtype::BF16 || &s != shape {
                return Err(format!("draft checkpoint: {n} is {} {:?}, expected BF16 {shape:?}", t.dtype, t.shape));
            }
        }
        let mat = |n: &str| -> Result<Bf16Mat<'a>, String> {
            let t = st.header.get(n).unwrap();
            let (rows, cols) = (t.shape[0] as usize, t.shape[1..].iter().product::<u64>() as usize);
            // SAFETY: u16 has no invalid bit patterns; the prefix/suffix check rejects misalignment.
            let (pre, data, post) = unsafe { st.bytes(t).align_to::<u16>() };
            if !pre.is_empty() || !post.is_empty() {
                return Err(format!("draft checkpoint: {n} is not 2-byte aligned in the file"));
            }
            Ok(Bf16Mat { data, rows, cols })
        };
        let vec = |n: &str| -> Result<Vec<f32>, String> { Ok(mat(n)?.data.iter().map(|&b| bf16_to_f32(b)).collect()) };
        let layers = (0..cfg.layers)
            .map(|l| {
                let p = |n: &str| format!("layers.{l}.{n}");
                Ok(DraftLayer {
                    input_norm: vec(&p("input_layernorm.weight"))?,
                    attn_base: vec(&p("attention_conv.base_kernel"))?,
                    attn_dyn: mat(&p("attention_conv.kernel_projection.weight"))?,
                    wq: mat(&p("self_attn.q_proj.weight"))?,
                    wk: mat(&p("self_attn.k_proj.weight"))?,
                    wv: mat(&p("self_attn.v_proj.weight"))?,
                    q_norm: vec(&p("self_attn.q_norm.weight"))?,
                    k_norm: vec(&p("self_attn.k_norm.weight"))?,
                    wo: mat(&p("self_attn.o_proj.weight"))?,
                    post_norm: vec(&p("post_attention_layernorm.weight"))?,
                    mlp_base: vec(&p("mlp_conv.base_kernel"))?,
                    mlp_dyn: mat(&p("mlp_conv.kernel_projection.weight"))?,
                    gate: mat(&p("mlp.gate_proj.weight"))?,
                    up: mat(&p("mlp.up_proj.weight"))?,
                    down: mat(&p("mlp.down_proj.weight"))?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        // inv_freq_i = θ^(−i / pairs): Splash forms it in f32 with std::pow (RuntimeArenas.hpp:497-500); here in f64,
        // rounded once to f32 (the oracle does the same, so the two agree bit for bit; it may differ from Splash's by an
        // ulp).
        let pairs = cfg.head_dim / 2;
        let inv_freq = (0..pairs).map(|i| cfg.theta.powf(-(i as f64) / pairs as f64) as f32).collect();
        Ok(Draft {
            layers,
            fc: mat("fc.weight")?,
            hidden_norm: vec("hidden_norm.weight")?,
            norm: vec("norm.weight")?,
            sel_proj: mat("candidate_selector.hidden_projection.weight")?,
            pred: mat("candidate_selector.predecessor_codebook")?,
            succ: mat("candidate_selector.successor_codebook")?,
            inv_freq,
            cfg,
        })
    }

    fn rms(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        // x · rsqrt(mean(x²) + eps) · w, weight w (not 1 + w): S/runtime/metal/kernels/shared/normalization.metal:70;
        // G/ use_gemma_norm false. The reference's own f32 RMSNorm, row by row over rows of w.len().
        rms_weighted(x, w, self.cfg.eps, false, false)
    }

    /// Rotate-half RoPE over the whole head, pairs (i, i + head_dim/2), at `pos[row]`:
    /// first·cos − second·sin, second·cos + first·sin (`S/.../draft.metal:95-102`, `draft_context_kv.h:33-40`; G/ neox
    /// style, full rotary_dim). The angle is position × inv_freq in f32 (`S/.../shared/rope.metal:95-98`); its cos and
    /// sin are taken in f64 and rounded to f32.
    pub fn rope(&self, x: &mut [f32], heads: usize, pos: &[usize]) {
        let hd = self.cfg.head_dim;
        let half = hd / 2;
        x.par_chunks_mut(heads * hd).zip(pos.par_iter()).for_each(|(row, &p)| {
            let (mut c, mut s) = (vec![0f32; half], vec![0f32; half]);
            for i in 0..half {
                let angle = p as f32 * self.inv_freq[i];
                c[i] = (angle as f64).cos() as f32;
                s[i] = (angle as f64).sin() as f32;
            }
            for v in row.chunks_exact_mut(hd) {
                for i in 0..half {
                    let (a, b) = (v[i], v[i + half]);
                    v[i] = a * c[i] - b * s[i];
                    v[i + half] = b * c[i] + a * s[i];
                }
            }
        });
    }

    pub fn context_new(&self) -> Context {
        Context { k: vec![Vec::new(); self.cfg.layers], v: vec![Vec::new(); self.cfg.layers], len: 0 }
    }

    /// The context path for the next positions (ctx.len …): `taps` is rows × [tap 5 | tap 23 | tap 41 | tap 48]
    /// (target_layer_ids order). c = RMSNorm(fc · taps) ⊙ hidden_norm (`S/runtime/model/DFlashDraft.cpp:196-199,
    /// 389-396`; G/:1356-1382 `project_target_hidden`). Per layer k = k_proj · c, v = v_proj · c, with no
    /// input_layernorm and no convolution (`DFlashDraft.cpp:405-419`; G/:1351-1354 `prepare_context_hidden_for_kv`
    /// returns ctx_hidden unchanged); keys RMSNorm₁₂₈ ⊙ k_norm then RoPE at the absolute position, values raw
    /// (`S/runtime/metal/kernels/common/draft_context_kv.h:15-42`).
    pub fn context_push(&self, ctx: &mut Context, taps: &[f32]) {
        let c = &self.cfg;
        let n = taps.len() / self.fc.cols;
        assert_eq!(taps.len(), n * self.fc.cols, "taps are rows of {}", self.fc.cols);
        if n == 0 {
            return;
        }
        let x = self.rms(&matmul(&self.fc, taps, n), &self.hidden_norm);
        let pos: Vec<usize> = (ctx.len..ctx.len + n).collect();
        for (l, layer) in self.layers.iter().enumerate() {
            let mut k = self.rms(&matmul(&layer.wk, &x, n), &layer.k_norm);
            self.rope(&mut k, c.kv_heads, &pos);
            ctx.k[l].extend_from_slice(&k);
            ctx.v[l].extend_from_slice(&matmul(&layer.wv, &x, n));
        }
        ctx.len += n;
    }

    /// The fc projection alone (a diagnostic for the oracle): RMSNorm(fc · taps) ⊙ hidden_norm.
    pub fn project(&self, taps: &[f32]) -> Vec<f32> {
        self.rms(&matmul(&self.fc, taps, taps.len() / self.fc.cols), &self.hidden_norm)
    }

    /// CONV (`S/runtime/metal/kernels/decode/draft.metal:7-43`; G/:906-921 `_grouped_conv`): along the block's rows
    /// only, row r of each block of `block` rows,
    /// out[r][c] = u[r][c]·(W[s][0][c] + d[r][(2s+0)·G + g]) + u[r−1][c]·(W[s][1][c] + d[r][(2s+1)·G + g]) (+ res[r][c]),
    /// g = c / conv_group, the second term only for r > 0, both taps from row r's OWN dynamic weights; in that order of
    /// additions.
    pub fn conv(&self, stage: usize, u: &[f32], d: &[f32], base: &[f32], res: Option<&[f32]>) -> Vec<f32> {
        let c = &self.cfg;
        let (h, groups, dw) = (c.hidden, c.hidden / c.conv_group, c.dyn_width());
        let mut out = vec![0f32; u.len()];
        out.par_chunks_mut(h).enumerate().for_each(|(row, o)| {
            let r = row % c.block;
            let dr = &d[row * dw..(row + 1) * dw];
            let (w0, w1) = (&base[(stage * TAPS) * h..][..h], &base[(stage * TAPS + 1) * h..][..h]);
            let (d0, d1) = (&dr[(stage * TAPS) * groups..][..groups], &dr[(stage * TAPS + 1) * groups..][..groups]);
            let cur = &u[row * h..(row + 1) * h];
            for ch in 0..h {
                let g = ch / c.conv_group;
                let mut v = cur[ch] * (w0[ch] + d0[g]);
                if r > 0 {
                    v += u[(row - 1) * h + ch] * (w1[ch] + d1[g]);
                }
                if let Some(res) = res {
                    v += res[row * h + ch];
                }
                o[ch] = v;
            }
        });
        out
    }

    /// The block's attention (`S/.../draft.metal:186-472`): for each block (anchor index a, committed length m) and
    /// query head h (KV head h / (heads / kv_heads), `:466-467`), block row r at position m + r scores the context
    /// positions [max(0, m + r − (window − 1)), m) and ALL `block` rows of its own block (non-causal: `:371-374`;
    /// config is_causal false; G/:328-333 ENCODER_ONLY), scale 1/√head_dim (`:278`), one softmax, no sink, no softcap.
    pub fn attention(&self, q: &[f32], k: &[f32], v: &[f32], ms: &[usize], ck: &[f32], cv: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (hq, hkv, hd, b) = (c.heads, c.kv_heads, c.head_dim, c.block);
        let (kvd, per) = (hkv * hd, hq / hkv);
        let scale = 1.0 / (hd as f32).sqrt();
        let outs: Vec<Vec<f32>> = (0..ms.len() * hq)
            .into_par_iter()
            .map(|task| {
                let (a, h) = (task / hq, task % hq);
                let (j, m) = (h / per, ms[a]);
                assert!(ck.len() >= m * kvd, "the context holds {} positions, the anchor needs {m}", ck.len() / kvd);
                let mut out = vec![0f32; b * hd];
                let mut s = Vec::with_capacity(c.window + b);
                for r in 0..b {
                    let qv = &q[((a * b + r) * hq + h) * hd..][..hd];
                    // (clamped at m: only a ring shorter than the block, as in the tests, starts a row past m)
                    let lo = (m + r).saturating_sub(c.window - 1).min(m);
                    s.clear();
                    for p in lo..m {
                        s.push(dot(qv, &ck[p * kvd + j * hd..][..hd]) * scale);
                    }
                    for i in 0..b {
                        s.push(dot(qv, &k[((a * b + i) * hkv + j) * hd..][..hd]) * scale);
                    }
                    let mx = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for x in s.iter_mut() {
                        *x = (*x - mx).exp();
                        sum += *x;
                    }
                    let o = &mut out[r * hd..(r + 1) * hd];
                    for (i, p) in (lo..m).enumerate() {
                        let (w, vv) = (s[i], &cv[p * kvd + j * hd..][..hd]);
                        for e in 0..hd {
                            o[e] += w * vv[e];
                        }
                    }
                    for i in 0..b {
                        let (w, vv) = (s[m - lo + i], &v[((a * b + i) * hkv + j) * hd..][..hd]);
                        for e in 0..hd {
                            o[e] += w * vv[e];
                        }
                    }
                    for e in o.iter_mut() {
                        *e /= sum;
                    }
                }
                out
            })
            .collect();
        let mut att = vec![0f32; ms.len() * b * hq * hd];
        for (task, o) in outs.iter().enumerate() {
            let (a, h) = (task / hq, task % hq);
            for r in 0..b {
                att[((a * b + r) * hq + h) * hd..][..hd].copy_from_slice(&o[r * hd..(r + 1) * hd]);
            }
        }
        att
    }

    /// The 5 layers over the blocks of `x0` (anchors × block rows × hidden: each block the anchor's row and the mask
    /// rows), block a at committed length ms[a] (row r at position ms[a] + r), its context ctx positions < ms[a]. Then
    /// the draft's own final norm. Returns h (the same shape). `S/runtime/model/DFlashDraft.cpp:275-352`; G/:1091-1154,
    /// 1424-1479 agree. With `trace`, every sublayer's output of every row is recorded (one-anchor calls).
    pub fn block(&self, x0: &[f32], ms: &[usize], ctx: &Context, mut trace: Option<&mut Trace>) -> Vec<f32> {
        let c = &self.cfg;
        let rows = ms.len() * c.block;
        assert_eq!(x0.len(), rows * c.hidden);
        let pos: Vec<usize> = (0..rows).map(|i| ms[i / c.block] + i % c.block).collect();
        let mut x = x0.to_vec();
        for (li, l) in self.layers.iter().enumerate() {
            let n = self.rms(&x, &l.input_norm); //                                   DFlashDraft.cpp:280-282
            let d = matmul(&l.attn_dyn, &n, rows); // no bias, no activation         :283-286
            let a = self.conv(0, &n, &d, &l.attn_base, None); // "Prepare"            :287-291
            let mut q = self.rms(&matmul(&l.wq, &a, rows), &l.q_norm); //            :292-293; draft.metal:84-104
            let mut k = self.rms(&matmul(&l.wk, &a, rows), &l.k_norm);
            let v = matmul(&l.wv, &a, rows);
            self.rope(&mut q, c.heads, &pos);
            self.rope(&mut k, c.kv_heads, &pos);
            let att = self.attention(&q, &k, &v, ms, &ctx.k[li], &ctx.v[li]); //     :300-305
            let o = matmul(&l.wo, &att, rows); //                                      :306-307
            let x1 = self.conv(1, &o, &d, &l.attn_base, Some(&x)); // "Residual"      :308-312
            let n2 = self.rms(&x1, &l.post_norm); //                                   :314-316
            let d2 = matmul(&l.mlp_dyn, &n2, rows); //                                 :317-320
            let bb = self.conv(0, &n2, &d2, &l.mlp_base, None); //                     :321-325
            let (g, u) = (matmul(&l.gate, &bb, rows), matmul(&l.up, &bb, rows)); //   :326-333, silu(gate) ⊙ up
            let act: Vec<f32> = g.par_iter().zip(u.par_iter()).with_min_len(4096).map(|(&g, &u)| g * sigmoid(g) * u).collect();
            let f = matmul(&l.down, &act, rows);
            let x2 = self.conv(1, &f, &d2, &l.mlp_base, Some(&x1)); //                 :334-338
            if let Some(t) = trace.as_deref_mut() {
                for (name, val) in [("n", &n), ("d", &d), ("a", &a), ("q", &q), ("k", &k), ("v", &v), ("att", &att), ("o", &o), ("x_attn", &x1), ("n2", &n2), ("d2", &d2), ("b", &bb), ("f", &f), ("x_mlp", &x2)] {
                    t.push((format!("l{li}.{name}"), val.clone()));
                }
            }
            x = x2;
        }
        let h = self.rms(&x, &self.norm); // the draft's own final norm, DFlashDraft.cpp:350-352
        if let Some(t) = trace {
            t.push(("h".into(), h.clone()));
        }
        h
    }

    /// The head and the selector for blocks' final hidden rows `h` (anchors × block × hidden): U_p = head · h[p + 1],
    /// RAW (no softcap: "the softcap waits for the selector's edges", DFlashDraft.cpp:356-360), over the head's first
    /// `valid` rows (`S/.../sampling.metal:1114-1116`; row 0, the anchor, unused: DraftSelector.cpp:106-107,
    /// sampling.metal:1122); its top_k by value descending, lower id first on ties (`sampling.metal:1050-1052`);
    /// H_p = hidden_projection · h[p + 1] (DFlashDraft.cpp:361-364); edges and the greedy chain (`chain`).
    /// `head` is the target's `unembed` (all its rows: `pad_check` also scores the rows past `valid`).
    pub fn propose(&self, head: &Bf16Mat, valid: usize, h: &[f32], anchors: &[u32], pad_check: bool) -> Vec<Proposal> {
        let c = &self.cfg;
        let (d, np, k) = (c.hidden, c.block - 1, c.top_k);
        let n = anchors.len();
        assert_eq!(h.len(), n * c.block * d);
        assert!(valid <= head.rows && head.cols == d);
        let mut hp = Vec::with_capacity(n * np * d);
        for a in 0..n {
            hp.extend_from_slice(&h[(a * c.block + 1) * d..(a + 1) * c.block * d]);
        }
        let rows = n * np;
        // The same product `Reference::logits` takes before its softcap: `ops::matmul` reaches `kernels::bf16` (or
        // `matmul_rows` on the portable build) over the first `valid` rows.
        let vhead = Bf16Mat { data: &head.data[..valid * d], rows: valid, cols: d };
        let u = matmul(&vhead, &hp, rows);
        let top: Vec<(Vec<u32>, Vec<f32>)> = u.par_chunks_exact(valid).map(|r| top_k(r, k)).collect();
        drop(u);
        let pad: Vec<usize> = if pad_check && head.rows > valid {
            let phead = Bf16Mat { data: &head.data[valid * d..head.rows * d], rows: head.rows - valid, cols: d };
            let up = matmul(&phead, &hp, rows);
            let npad = head.rows - valid;
            (0..rows).map(|r| up[r * npad..(r + 1) * npad].iter().any(|&x| x > top[r].1[k - 1]) as usize).collect()
        } else {
            vec![0; rows]
        };
        let sel = matmul(&self.sel_proj, &hp, rows);
        (0..n)
            .into_par_iter()
            .map(|a| {
                let t = &top[a * np..(a + 1) * np];
                let cand: Vec<u32> = t.iter().flat_map(|x| x.0.iter().copied()).collect();
                let unary: Vec<f32> = t.iter().flat_map(|x| x.1.iter().copied()).collect();
                let s = &sel[a * np * c.rank..(a + 1) * np * c.rank];
                let (ids, q, path) = self.chain(anchors[a], &cand, &unary, s);
                Proposal { ids, q, cand, unary, sel: s.to_vec(), path, pad_hits: pad[a * np..(a + 1) * np].iter().sum() }
            })
            .collect()
    }

    /// The edges and the greedy walk. edge_p(a, b) = Σ_r A[a][r]·H_p[r]·B[b][r] (`S/.../sampling.metal:1316-1350`;
    /// G/:1745-1767 `_score_edges`), a the anchor for p = 0, else the previous choice; S_p = cap·tanh((U_p + edge)/cap),
    /// capped ONCE after the correction (`sampling.metal:1658-1659`; D/sglang_inkling_dflash2.py `after_correction`);
    /// d_{p+1} = the highest S_p, the lower candidate index on ties (`:1673-1681`, strict >); q = softmax(S_p) at it,
    /// temperature 1 (`:1661-1671`). A left-to-right walk on the previous choice only: no beam, no Viterbi.
    pub fn chain(&self, anchor: u32, cand: &[u32], unary: &[f32], sel: &[f32]) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let (k, rank) = (c.top_k, c.rank);
        let np = cand.len() / k;
        let (mut ids, mut qs, mut path) = (Vec::new(), Vec::new(), Vec::new());
        let (mut arow, mut brow) = (vec![0f32; rank], vec![0f32; rank]);
        let mut pred = anchor;
        for p in 0..np {
            self.pred.row_to_f32(pred as usize, &mut arow);
            let ah: Vec<f32> = arow.iter().zip(&sel[p * rank..(p + 1) * rank]).map(|(a, h)| a * h).collect();
            let mut s = vec![0f32; k];
            for i in 0..k {
                self.succ.row_to_f32(cand[p * k + i] as usize, &mut brow);
                s[i] = softcap(unary[p * k + i] + dot(&ah, &brow), c.softcap);
            }
            let mut best = 0;
            for i in 1..k {
                if s[i] > s[best] {
                    best = i;
                }
            }
            let mut mass = 0f32;
            let w: Vec<f32> = s.iter().map(|&x| (x - s[best]).exp()).collect();
            for &x in &w {
                mass += x;
            }
            pred = cand[p * k + best];
            ids.push(pred);
            qs.push(w[best] / mass);
            path.extend_from_slice(&s);
        }
        (ids, qs, path)
    }
}

/// The k largest of a row by (value descending, index ascending): a strict > admits a later index, so the lower index
/// keeps its place on a tie (`S/.../sampling.metal:1050-1052` `top_beats`).
pub fn top_k(row: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let (mut ids, mut vals) = (vec![u32::MAX; k], vec![f32::NEG_INFINITY; k]);
    for (i, &x) in row.iter().enumerate() {
        if x > vals[k - 1] {
            let mut j = k - 1;
            while j > 0 && x > vals[j - 1] {
                vals[j] = vals[j - 1];
                ids[j] = ids[j - 1];
                j -= 1;
            }
            vals[j] = x;
            ids[j] = i as u32;
        }
    }
    (ids, vals)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::safetensors::tests::build_aligned;

    /// A draft in miniature for the tiny target (hidden 64): 2 layers, 4 heads on 2 KV heads of 16, groups of 16 (4
    /// groups), a ring of 6 (5 context positions visible), rank 8, the top 16 of the tiny head's 37 ids.
    pub(crate) const TINY_DRAFT: &str = r#"{"architectures":["DFlash2DraftModel"],"attention_bias":false,
        "dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"final_logit_softcapping":30.0,
        "mask_token_id":36,"selector_rank":8,"selector_softcap_mode":"after_correction","selector_top_k":16,
        "target_layer_ids":[5,23,41,48]},"head_dim":16,"hidden_act":"silu","hidden_size":64,"intermediate_size":32,
        "is_causal":false,"layer_types":["sliding_attention","sliding_attention"],"num_attention_heads":4,
        "num_hidden_layers":2,"num_key_value_heads":2,"rms_norm_eps":1e-06,
        "rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},"sliding_window":6,
        "tie_word_embeddings":false,"use_sliding_window":true,"vocab_size":40}"#;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self, a: f32) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) as u32 as f32 / (1u64 << 31) as f32 * 2.0 - 1.0) * a
        }
    }

    /// The synthetic checkpoint of a draft config: every tensor random but well-scaled; `edit` may change a tensor's
    /// values (name, index → value) before it is written.
    pub(crate) fn draft_image(cfg: &DraftConfig, seed: u64, edit: &dyn Fn(&str, usize, f32) -> f32) -> Vec<u8> {
        let mut r = Rng(seed);
        let wa = 1.0 / (cfg.hidden as f32).sqrt() * 1.7;
        let t: Vec<(String, Vec<u64>, Vec<u8>)> = cfg
            .tensors()
            .into_iter()
            .map(|(n, s)| {
                let len: usize = s.iter().product();
                let norm = n.ends_with("norm.weight") || n.ends_with("layernorm.weight");
                let bytes = (0..len)
                    .flat_map(|i| {
                        let v = if norm {
                            1.0 + r.f(0.2)
                        } else if n.ends_with("base_kernel") {
                            // [stage][tap][hidden]: tap 0 near 1, tap 1 near 0.3.
                            (if (i / cfg.hidden) % 2 == 0 { 1.0 } else { 0.3 }) + r.f(0.2)
                        } else if n.contains("codebook") {
                            r.f(0.5)
                        } else {
                            r.f(wa)
                        };
                        crate::formats::f32_to_bf16(edit(&n, i, v)).to_le_bytes()
                    })
                    .collect();
                (n, s.iter().map(|&x| x as u64).collect(), bytes)
            })
            .collect();
        let refs: Vec<(&str, &str, &[u64], Vec<u8>)> = t.iter().map(|(n, s, b)| (n.as_str(), "BF16", s.as_slice(), b.clone())).collect();
        build_aligned(&refs, 2)
    }

    pub(crate) fn with_draft<R>(img: Vec<u8>, f: impl FnOnce(&SafeTensors) -> R) -> R {
        let path = std::env::temp_dir().join(format!("inkpot-draft2-{}-{:?}.safetensors", std::process::id(), std::thread::current().id()));
        std::fs::write(&path, img).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        let out = f(&st);
        drop(st);
        std::fs::remove_file(&path).unwrap();
        out
    }

    fn cfg() -> DraftConfig {
        DraftConfig::from_json(TINY_DRAFT).unwrap()
    }

    fn rand(seed: u64, n: usize, a: f32) -> Vec<f32> {
        let mut r = Rng(seed);
        (0..n).map(|_| r.f(a)).collect()
    }

    #[test]
    fn the_real_config_reads_and_names_81_tensors() {
        let real = r#"{"architectures":["DFlash2DraftModel"],"attention_bias":false,"dflash_config":{"block_size":8,
            "conv_group_size":16,"conv_kernel_size":2,"final_logit_softcapping":30.0,"mask_token_id":200056,
            "selector_rank":256,"selector_softcap_mode":"after_correction","selector_top_k":16,
            "target_layer_ids":[5,23,41,48]},"head_dim":128,"hidden_act":"silu","hidden_size":2304,
            "intermediate_size":6912,"is_causal":false,"layer_types":["sliding_attention","sliding_attention",
            "sliding_attention","sliding_attention","sliding_attention"],"num_attention_heads":32,"num_hidden_layers":5,
            "num_key_value_heads":8,"rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},
            "sliding_window":2048,"tie_word_embeddings":false,"use_sliding_window":true,"vocab_size":201024}"#;
        let c = DraftConfig::from_json(real).unwrap();
        let t = c.tensors();
        assert_eq!(t.len(), 81);
        assert_eq!(c.dyn_width(), 576);
        let params: usize = t.iter().map(|(_, s)| s.iter().product::<usize>()).sum();
        assert_eq!(params, 494_983_424); // the header's count (the brief: 5 × 74,046,208 + 124,752,384)
        assert!(DraftConfig::from_json(&real.replace("after_correction", "before_correction")).is_err());
        assert!(DraftConfig::from_json(&real.replace(r#""is_causal":false"#, r#""is_causal":true"#)).is_err());
    }

    #[test]
    fn the_loader_refuses_another_checkpoint() {
        let c = cfg();
        with_draft(draft_image(&c, 1, &|_, _, v| v), |st| assert!(Draft::new(st, c.clone()).is_ok()));
        // A tensor missing, one extra, one of another shape, one of another dtype.
        let mut t: Vec<(String, Vec<u64>, Vec<u8>)> =
            c.tensors().into_iter().map(|(n, s)| (n, s.iter().map(|&x| x as u64).collect::<Vec<_>>(), vec![0u8; 2 * s.iter().product::<usize>()])).collect();
        let build = |t: &Vec<(String, Vec<u64>, Vec<u8>)>, dt: &str| {
            let refs: Vec<(&str, &str, &[u64], Vec<u8>)> =
                t.iter().map(|(n, s, b)| (n.as_str(), if n == "norm.weight" { dt } else { "BF16" }, s.as_slice(), b.clone())).collect();
            build_aligned(&refs, 2)
        };
        with_draft(build(&t, "F16"), |st| assert!(Draft::new(st, c.clone()).err().unwrap().contains("norm.weight")));
        let last = t.pop().unwrap();
        with_draft(build(&t, "BF16"), |st| assert!(Draft::new(st, c.clone()).err().unwrap().contains("missing")));
        t.push(last);
        t.push(("mask_embedding".into(), vec![64], vec![0u8; 128]));
        with_draft(build(&t, "BF16"), |st| assert!(Draft::new(st, c.clone()).err().unwrap().contains("mask_embedding")));
        t.pop();
        t[0].1 = vec![65];
        t[0].2 = vec![0u8; 130];
        with_draft(build(&t, "BF16"), |st| assert!(Draft::new(st, c.clone()).err().unwrap().contains("input_layernorm")));
    }

    /// RoPE is rotate-half with pairs (i, i + head_dim/2) at θ = 1e4: a unit vector at index i lands on (cos, sin) of
    /// position × θ^(−i/8) at indices i and i + 8 (head_dim 16), at positions 0, 1 and 1,000.
    #[test]
    fn rope_is_rotate_half_at_theta_1e4() {
        let c = cfg();
        with_draft(draft_image(&c, 1, &|_, _, v| v), |st| {
            let d = Draft::new(st, c.clone()).unwrap();
            for (i, want_f) in [(0usize, 1.0f64), (1, 1e4f64.powf(-1.0 / 8.0)), (7, 1e4f64.powf(-7.0 / 8.0))] {
                assert!((d.inv_freq[i] as f64 - want_f).abs() < 1e-7 * want_f.max(1e-3));
                for p in [0usize, 1, 1000] {
                    let mut x = vec![0f32; 16];
                    x[i] = 1.0;
                    d.rope(&mut x, 1, &[p]);
                    let ang = (p as f32 * d.inv_freq[i]) as f64;
                    assert_eq!(x[i], ang.cos() as f32, "i {i} p {p}");
                    assert_eq!(x[i + 8], ang.sin() as f32);
                    assert!(x.iter().enumerate().all(|(j, &v)| j == i || j == i + 8 || v == 0.0));
                    // The second of the pair goes to (−sin, cos).
                    let mut y = vec![0f32; 16];
                    y[i + 8] = 1.0;
                    d.rope(&mut y, 1, &[p]);
                    assert_eq!((y[i], y[i + 8]), (-(ang.sin() as f32), ang.cos() as f32));
                }
            }
            assert_eq!(d.inv_freq[0], 1.0);
        });
    }

    /// With base_kernel [[1, 0], [1, 0]] and a zero kernel_projection (SGLang's init, G/:957-958) both convolutions
    /// are the identity (finish adds the residual); the convolution is causal by exactly one row inside a block.
    #[test]
    fn conv_identity_and_one_row_causal() {
        let c = cfg();
        with_draft(draft_image(&c, 1, &|_, _, v| v), |st| {
            let d = Draft::new(st, c.clone()).unwrap();
            let (h, rows) = (c.hidden, 2 * c.block);
            let u = rand(3, rows * h, 1.0);
            let res = rand(4, rows * h, 1.0);
            let zero = vec![0f32; rows * c.dyn_width()];
            let mut base = vec![0f32; STAGES * TAPS * h];
            for s in 0..STAGES {
                base[(s * TAPS) * h..(s * TAPS + 1) * h].fill(1.0);
            }
            assert_eq!(d.conv(0, &u, &zero, &base, None), u);
            let sum: Vec<f32> = u.iter().zip(&res).map(|(a, b)| a + b).collect();
            assert_eq!(d.conv(1, &u, &zero, &base, Some(&res)), sum);
            // Causal by one row, within the block only: change row 5 of block 0 and row 0 of block 1.
            let dyn_w = rand(5, rows * c.dyn_width(), 0.5);
            let l = &d.layers[0];
            let a = d.conv(0, &u, &dyn_w, &l.attn_base, None);
            let mut u2 = u.clone();
            for ch in 0..h {
                u2[5 * h + ch] += 1.0;
                u2[8 * h + ch] += 1.0;
            }
            let b = d.conv(0, &u2, &dyn_w, &l.attn_base, None);
            let same = |r: usize| a[r * h..(r + 1) * h] == b[r * h..(r + 1) * h];
            assert!((0..5).all(same) && !same(5) && !same(6) && same(7));
            assert!(!same(8) && !same(9) && (10..16).all(same));
            // Each row's own dynamic weights: changing row 6's changes row 6 alone.
            let mut dw2 = dyn_w.clone();
            dw2[6 * c.dyn_width() + c.dyn_width() / 4] += 1.0; // stage 0, tap 1, group 0
            let e = d.conv(0, &u, &dw2, &l.attn_base, None);
            assert!((0..16).all(|r| (r == 6) != (a[r * h..(r + 1) * h] == e[r * h..(r + 1) * h])));
        });
    }

    fn setup(d: &Draft, positions: usize) -> Context {
        let mut ctx = d.context_new();
        d.context_push(&mut ctx, &rand(11, positions * d.fc.cols, 1.5));
        ctx
    }

    /// Inside the block nothing is causal (the last mask row reaches the anchor's output); a row sees the context's
    /// newest window − 1 positions before its own and nothing at or past m.
    #[test]
    fn the_block_is_non_causal_and_the_window_holds() {
        let c = cfg();
        with_draft(draft_image(&c, 1, &|_, _, v| v), |st| {
            let d = Draft::new(st, c.clone()).unwrap();
            let ctx = setup(&d, 20);
            let x0 = rand(12, c.block * c.hidden, 1.0);
            let m = 12;
            let h0 = d.block(&x0, &[m], &ctx, None);
            let mut x1 = x0.clone();
            x1[7 * c.hidden] += 1.0;
            let h1 = d.block(&x1, &[m], &ctx, None);
            assert_ne!(h0[..c.hidden], h1[..c.hidden], "row 0 does not see row 7");
            // Positions at and past m: invisible (the context here holds 20).
            let short = setup(&d, 12);
            assert_eq!(d.block(&x0, &[m], &short, None), h0);
            // The window (ring of 6, 5 visible): row r sees [m + r − 5, m). Position m − 6 is seen by no row; m − 5 by
            // row 0 alone.
            let mut ctx2 = setup(&d, 20);
            let kvd = c.kv_heads * c.head_dim;
            for l in 0..c.layers {
                for e in 0..kvd {
                    ctx2.v[l][(m - 6) * kvd + e] += 5.0;
                }
            }
            assert_eq!(d.block(&x0, &[m], &ctx2, None), h0, "position m − 6 is outside every row's window");
            let mut ctx3 = setup(&d, 20);
            for e in 0..kvd {
                ctx3.v[0][(m - 5) * kvd + e] += 5.0;
            }
            // Only row 0 attends position m − 5 in layer 0; through layer 1's attention every row then changes, so look
            // at layer 0's attention output in the trace.
            let (mut t0, mut t3) = (Trace::new(), Trace::new());
            d.block(&x0, &[m], &ctx, Some(&mut t0));
            d.block(&x0, &[m], &ctx3, Some(&mut t3));
            let att = |t: &Trace| t.iter().find(|x| x.0 == "l0.att").unwrap().1.clone();
            let w = c.heads * c.head_dim;
            let (a0, a3) = (att(&t0), att(&t3));
            assert!(a0[..w] != a3[..w]);
            assert!((1..c.block).all(|r| a0[r * w..(r + 1) * w] == a3[r * w..(r + 1) * w]));
        });
    }

    /// Anchors batched as rows of one GEMM give the same bits as one at a time; the chain stays inside the valid ids.
    #[test]
    fn batched_anchors_equal_one_at_a_time() {
        let c = cfg();
        with_draft(draft_image(&c, 1, &|_, _, v| v), |st| {
            let d = Draft::new(st, c.clone()).unwrap();
            let ctx = setup(&d, 20);
            let ms = [0usize, 3, 12, 19];
            let x0 = rand(13, ms.len() * c.block * c.hidden, 1.0);
            let head_data: Vec<u16> = rand(14, 40 * c.hidden, 0.4).iter().map(|&v| crate::formats::f32_to_bf16(v)).collect();
            let head = Bf16Mat { data: &head_data, rows: 40, cols: c.hidden };
            let anchors = [3u32, 17, 5, 36];
            let hb = d.block(&x0, &ms, &ctx, None);
            let pb = d.propose(&head, 37, &hb, &anchors, true);
            let w = c.block * c.hidden;
            for (i, &m) in ms.iter().enumerate() {
                let h1 = d.block(&x0[i * w..(i + 1) * w], &[m], &ctx, None);
                assert_eq!(h1, hb[i * w..(i + 1) * w], "anchor {i}");
                let p1 = d.propose(&head, 37, &h1, &anchors[i..i + 1], true);
                assert_eq!(p1[0], pb[i]);
                assert_eq!(p1[0].ids.len(), 7);
                assert!(p1[0].ids.iter().all(|&t| t < 37));
                assert!(p1[0].q.iter().all(|&q| q > 0.0 && q <= 1.0));
                // Every draft is one of its position's candidates, and the best of the walk's scores.
                for p in 0..7 {
                    let cands = &p1[0].cand[p * 16..(p + 1) * 16];
                    let s = &p1[0].path[p * 16..(p + 1) * 16];
                    let best = (0..16).fold(0, |b, j| if s[j] > s[b] { j } else { b });
                    assert_eq!(cands[best], p1[0].ids[p]);
                    // The candidates are U's top 16, descending.
                    let u = &p1[0].unary[p * 16..(p + 1) * 16];
                    assert!(u.windows(2).all(|x| x[0] >= x[1]));
                }
            }
            // A padding row with a huge logit is counted, never proposed.
            let mut hd2 = head_data.clone();
            for e in 0..c.hidden {
                hd2[38 * c.hidden + e] = crate::formats::f32_to_bf16(if hb[c.hidden + e] > 0.0 { 1.0 } else { -1.0 });
            }
            let head2 = Bf16Mat { data: &hd2, rows: 40, cols: c.hidden };
            let p2 = d.propose(&head2, 37, &hb[..w], &anchors[..1], true);
            assert!(p2[0].pad_hits >= 1);
            assert!(p2[0].ids.iter().all(|&t| t < 37));
        });
    }

    #[test]
    fn top_k_orders_by_value_then_lower_id() {
        let row = [1.0f32, 5.0, 3.0, 5.0, -1.0, 3.0, 7.0];
        let (ids, vals) = top_k(&row, 4);
        assert_eq!(ids, vec![6, 1, 3, 2]);
        assert_eq!(vals, vec![7.0, 5.0, 5.0, 3.0]);
    }
}
