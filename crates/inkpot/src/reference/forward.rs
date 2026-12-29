//! The forward pass of Inkling 2 Mini on the CPU: token ids in, the head's input and logits out.
//!
//! Ported from mlx-lm `models/inkling2/model.py` (`TextModel._run_loop`, `TextModel.__call__`,
//! `Model.__call__`) and `layers.py` (`DecoderLayer`, `SlidingDecoderLayer`, `FullDecoderLayer`,
//! `Attention`, `MessageGate`, `SparseMoeBlock`), MIT, Copyright © 2026 Apple Inc. docs/MODEL.md is
//! the same thing in prose. Arithmetic is f32. With `round`, values are rounded to BF16 wherever the
//! reference holds them in BF16 (marked `rb`), so a bug and rounding can be told apart.

use std::collections::HashMap;
use std::sync::Mutex;

use rayon::prelude::*;

use crate::cartridge::{ActiveAdapter, CtlSlot, Target, apply_cpu};
use crate::routes::Routes;

use super::attn_diag::AttnDiag;
use super::ops::*;
use super::taps::Taps;
use super::weights::{Bf16Mat, Controller, KvConv, Layer, Weights};

pub struct Reference<'a> {
    pub w: Weights<'a>,
    pub round: bool,
    /// Diagnostics only (`--round oracle`): emulate the oracle's prefill attention kernel (IEEE half
    /// q, k, v and probabilities) when a chunk has more than one token.
    pub oracle_attention: bool,
    /// Diagnostics only: (visit index, position) → the experts to use there instead of the router's
    /// choice (weights still from this router's scores). Empty in a normal run.
    pub force_routes: HashMap<(usize, usize), Vec<usize>>,
    /// When set, every visit's chosen experts at every position are recorded here
    /// (`--dump-routes`), so another run can be forced to them.
    pub route_log: Option<Mutex<Routes>>,
    /// L1-measure (`--attn-diag`): the full visits' attention hands its sampled rows to this.
    pub attn_diag: Option<AttnDiag>,
    /// L1-measure (`--attn-tiled`, with the diagnostic only): `ops::attention_tiled` for every
    /// visit, bit-identical to `ops::attention` and much faster on long prompts.
    pub attn_tiled: bool,
    /// K2 (a test's view): when set, every full visit records (visit, position, τ's bits) of every
    /// row it scales. Only read by tests; `None` in a run.
    pub tau_log: Option<Mutex<Vec<(usize, usize, u32)>>>,
    /// Active low-rank character cartridge + live knobs (None = zero overhead, bit-identical).
    pub adapter: Option<ActiveAdapter<'a>>,
    e4m3: [f32; 256],
}

/// What one visit keeps between calls: its keys and values, and the last K−1 inputs of its four
/// short convolutions (K, V, after attention, after the MLP).
#[derive(Clone)]
pub struct VisitState {
    pub kv: KvCache,
    pub conv: [Vec<f32>; 4],
}

/// A sequence in progress: one state per visit (48), and the next position.
#[derive(Clone)]
pub struct Session {
    pub visits: Vec<VisitState>,
    pub pos: usize,
    /// K2: the full visits take τ at `pos + tau_offset` instead of `pos`; nothing else sees it. 0 from
    /// `session()` (a normal run); only a cartridge's own run sets it (`paste::Cartridge::compute`), so
    /// its τ is the one of the positions the span will hold in the prompt it is pasted into.
    pub tau_offset: usize,
    /// S0/S0b: when set, every forward appends the drafters' four taps of each position it feeds
    /// (`reference::taps`). `None` from `session()`: nothing is copied.
    pub taps: Option<Taps>,
}

impl Session {
    /// (bytes held, bytes allocated) by the KV caches of all visits.
    pub fn kv_bytes(&self) -> (usize, usize) {
        self.visits.iter().map(|v| v.kv.bytes()).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    }
}

/// What a visit hands back: its output and, for probes, some of its intermediates (t × …).
pub struct VisitOut {
    pub out: Vec<f32>,
    pub router_logits: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub moe_in: Vec<f32>,
    pub moe_out: Vec<f32>,
}

/// The residual stream at one position of a chunk, after each visit.
pub struct Probe {
    pub index: usize,
    pub embed: Vec<f32>,
    pub stream: Vec<Vec<f32>>,
    /// Per visit: (layer, pass, block states held after it, whether messages were mixed in).
    pub visits: Vec<(usize, usize, usize, bool)>,
    /// Per visit: the router's ten best experts by score + bias, as (expert, score + bias, score);
    /// the first `top_k` are the chosen ones.
    pub routes: Vec<Vec<(usize, f32, f32)>>,
    /// Per visit: the attention block's output (o_proj, before the post-attention convolution),
    /// the MoE's input and its output.
    pub attn_out: Vec<Vec<f32>>,
    pub moe_in: Vec<Vec<f32>>,
    pub moe_out: Vec<Vec<f32>>,
    pub final_hidden: Vec<f32>,
}

/// R2: a() and b(), side by side on x86-64 AVX-512 builds (`rayon::join`), one after the other
/// elsewhere (as before). Each computes what it computed; nothing they share is written.
#[inline]
fn both<A: FnOnce() -> RA + Send, B: FnOnce() -> RB + Send, RA: Send, RB: Send>(a: A, b: B) -> (RA, RB) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
    return rayon::join(a, b);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable"))))]
    (a(), b())
}

fn row(x: &[f32], i: usize, d: usize) -> Vec<f32> {
    x[i * d..(i + 1) * d].to_vec()
}

/// Rows j of a t × n × d array, as t × d.
fn take(x: &[f32], t: usize, n: usize, j: usize, d: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * d);
    for k in 0..t {
        out.extend_from_slice(&x[(k * n + j) * d..(k * n + j + 1) * d]);
    }
    out
}

impl<'a> Reference<'a> {
    pub fn new(w: Weights<'a>, round: bool) -> Reference<'a> {
        Reference {
            w,
            round,
            oracle_attention: false,
            force_routes: HashMap::new(),
            route_log: None,
            attn_diag: None,
            attn_tiled: false,
            tau_log: None,
            adapter: None,
            e4m3: crate::formats::e4m3_table(),
        }
    }

    pub fn session(&self) -> Session {
        let c = &self.w.cfg;
        let k1 = c.conv_k - 1;
        let visits = c
            .visits()
            .iter()
            .map(|v| {
                let l = &self.w.layers[v.layer];
                let kvd = l.kv_heads * l.head_dim;
                VisitState {
                    kv: KvCache::new(kvd, l.sliding.then_some(c.window)),
                    conv: [vec![0.0; k1 * kvd], vec![0.0; k1 * kvd], vec![0.0; k1 * c.hidden], vec![0.0; k1 * c.hidden]],
                }
            })
            .collect();
        Session { visits, pos: 0, tau_offset: 0, taps: None }
    }

    fn mm_target(&self, w: &Bf16Mat, x: &[f32], t: usize, layer: usize, target: Target) -> Vec<f32> {
        let mut y = matmul(w, x, t);
        if let Some(ad) = &self.adapter {
            let terms = ad.terms(layer, target);
            if !terms.is_empty() {
                apply_cpu(terms, x, &mut y, t);
            }
        }
        rb(self.round, &mut y);
        y
    }

    /// `TextModel.embed`: the BF16 row, then `embed_norm` (an RMSNorm on BF16 input).
    pub fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let c = &self.w.cfg;
        let d = c.hidden;
        let mut x = vec![0f32; tokens.len() * d];
        for (k, &tok) in tokens.iter().enumerate() {
            self.w.embed.row_to_f32(tok as usize, &mut x[k * d..(k + 1) * d]);
        }
        let mut y = rms_weighted(&x, &self.w.embed_norm, c.eps, true, self.round);
        rb(self.round, &mut y);
        y
    }

    /// `MessageGate`: (1 − tanh(F·s)) · h + tanh(G·s) · m, s = down([rms(h), rms(m)]).
    pub fn gate(&self, g: &Controller, h: &[f32], m: &[f32]) -> Vec<f32> {
        self.gate_at(g, h, m, None)
    }

    fn gate_at(&self, g: &Controller, h: &[f32], m: &[f32], loc: Option<(usize, CtlSlot)>) -> Vec<f32> {
        let c = &self.w.cfg;
        let d = c.hidden;
        let t = h.len() / d;
        let (nh, nm) = (rms_unweighted(h, d, c.eps), rms_unweighted(m, d, c.eps));
        let mut cat = Vec::with_capacity(2 * t * d);
        for k in 0..t {
            cat.extend_from_slice(&nh[k * d..(k + 1) * d]);
            cat.extend_from_slice(&nm[k * d..(k + 1) * d]);
        }
        rb(self.round, &mut cat); // astype(down_proj.weight.dtype)
        let mut s = matmul(&g.down, &cat, t);
        if let (Some(ad), Some((layer, slot))) = (&self.adapter, loc) {
            let terms = ad.terms(layer, Target::CtrlDown(slot));
            if !terms.is_empty() {
                apply_cpu(terms, &cat, &mut s, t);
            }
        }
        rb(self.round, &mut s);
        // forget and gain are f32 in the reference (cast at load, exact): no rounding.
        let mut f = matmul(&g.forget, &s, t);
        let mut gn = matmul(&g.gain, &s, t);
        if let (Some(ad), Some((layer, slot))) = (&self.adapter, loc) {
            let ft = ad.terms(layer, Target::CtrlForget(slot));
            if !ft.is_empty() {
                apply_cpu(ft, &s, &mut f, t);
            }
            let gt = ad.terms(layer, Target::CtrlGain(slot));
            if !gt.is_empty() {
                apply_cpu(gt, &s, &mut gn, t);
            }
        }
        // R2: element by element, in parallel (the same expression for each; 2 tanh an element).
        (0..t * d).into_par_iter().with_min_len(512).map(|i| (1.0 - f[i].tanh()) * h[i] + gn[i].tanh() * m[i]).collect()
    }

    /// `SparseMoeBlock`: route, run the chosen experts (decoded row by row from the file), and sum
    /// their outputs weighted by the routing weights. Returns the output and the router logits.
    /// `vi`, `pos0`: the visit and the chunk's first position, for `force_routes`.
    pub fn moe(&self, l: &Layer, x: &[f32], vi: usize, pos0: usize) -> (Vec<f32>, Vec<f32>) {
        let c = &self.w.cfg;
        let (d, t, ne, k, inter) = (c.hidden, x.len() / c.hidden, c.n_experts, c.top_k, c.intermediate);
        let rd = self.round;
        let mut logits = matmul(&l.router, x, t); // f32 router, f32 logits
        if let Some(ad) = &self.adapter {
            let terms = ad.terms(l.index, Target::MlpRouter);
            if !terms.is_empty() {
                apply_cpu(terms, x, &mut logits, t);
            }
        }
        let routes: Vec<Vec<(usize, f32)>> = (0..t)
            .map(|i| {
                let lg = &logits[i * ne..(i + 1) * ne];
                match self.force_routes.get(&(vi, pos0 + i)) {
                    Some(experts) => route_forced(lg, experts, c.route_scale),
                    None => route(lg, &l.router_bias, k, c.route_scale),
                }
            })
            .collect();
        if let (Some(log), true) = (&self.route_log, vi != usize::MAX) {
            let mut log = log.lock().unwrap();
            for (i, r) in routes.iter().enumerate() {
                log.record(vi, pos0 + i, &r.iter().map(|x| x.0).collect::<Vec<_>>());
            }
        }
        let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for (i, r) in routes.iter().enumerate() {
            for (s, &(e, _)) in r.iter().enumerate() {
                by_expert[e].push((i, s));
            }
        }
        let used: Vec<usize> = (0..ne).filter(|&e| !by_expert[e].is_empty()).collect();
        let outs: Vec<Vec<f32>> = used
            .par_iter()
            .map(|&e| {
                let toks = &by_expert[e];
                let n = toks.len();
                let mut xe = Vec::with_capacity(n * d);
                for &(i, _) in toks {
                    xe.extend_from_slice(&x[i * d..(i + 1) * d]);
                }
                // w13's rows alternate gate, up (`gate_up[..., 0::2]`, `[..., 1::2]`).
                let mut gu = matmul_expert(&l.w13, e, &xe, n, &self.e4m3);
                rb(rd, &mut gu);
                let mut act = vec![0f32; n * inter];
                for i in 0..n {
                    for j in 0..inter {
                        let (g, u) = (gu[i * 2 * inter + 2 * j], gu[i * 2 * inter + 2 * j + 1]);
                        act[i * inter + j] = softcapped_swiglu(g, u, c.gate_softcap, c.up_softcap);
                    }
                }
                rb(rd, &mut act);
                let mut down = matmul_expert(&l.w2, e, &act, n, &self.e4m3);
                rb(rd, &mut down);
                down
            })
            .collect();
        // Where each (token, rank)'s expert output is: (index in `used`, row of that expert's output).
        let mut slot = vec![(0usize, 0usize); t * k];
        for (u, &e) in used.iter().enumerate() {
            for (j, &(i, s)) in by_expert[e].iter().enumerate() {
                slot[i * k + s] = (u, j);
            }
        }
        // R2: token by token in parallel, each token's sum in rank order as before (no copies).
        let mut out = vec![0f32; t * d];
        out.par_chunks_mut(d).enumerate().for_each(|(i, oi)| {
            for (s, &(_, wt)) in routes[i].iter().enumerate() {
                let (u, j) = slot[i * k + s];
                let src = &outs[u][j * d..(j + 1) * d];
                for (o, &v) in oi.iter_mut().zip(src) {
                    *o += v * wt;
                }
            }
        });
        rb(rd, &mut out);
        (out, logits)
    }

    /// 1 + α · ln(max((pos + 1) / n_floor, 1)): the full-attention layers' query and bias scale.
    pub fn tau(&self, pos: usize) -> f32 {
        let c = &self.w.cfg;
        1.0 + c.log_alpha * ((pos as f32 + 1.0) / c.log_n_floor).max(1.0).ln()
    }

    /// One `DecoderLayer.__call__` over a chunk of t tokens at positions pos0.. . `h` is the stream
    /// (t × hidden), `blocks` the block states so far (each t × hidden), `msgs` the loop messages
    /// (t × 4 × hidden: q, k, v, mlp) on passes 2.. of the core. A full visit takes τ at tau0.. (pos0..
    /// but in a cartridge's own run, `Session::tau_offset`).
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        l: &Layer,
        st: &mut VisitState,
        h: &[f32],
        blocks: &mut Vec<Vec<f32>>,
        msgs: Option<&[f32]>,
        vi: usize,
        pos0: usize,
        tau0: usize,
    ) -> VisitOut {
        let c = &self.w.cfg;
        let (d, rd, kc) = (c.hidden, self.round, c.conv_k);
        let t = h.len() / d;
        let msg = |j: usize| take(msgs.unwrap(), t, 4, j, d);
        let ctl = || l.controllers.as_ref().expect("loop messages reach only core layers");

        // The block's partial state, normalized, and the attention input mixed over depth.
        let n_in = rms_unweighted(h, d, c.eps);
        let att = l.attn_query.as_ref().map(|q| {
            let mut src: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
            src.push(&n_in);
            depth_mix(&src, q, t, d)
        });
        // Without a depth mix (layer 0) the input is the BF16 stream itself.
        let bf16_in = att.is_none() && msgs.is_none();
        let norm = |x: &[f32], w: &[f32]| {
            let mut y = rms_weighted(x, w, c.eps, bf16_in, rd);
            rb(rd, &mut y);
            y
        };
        let (sq, sk, sv) = if l.sliding {
            let base = att.clone().unwrap_or_else(|| h.to_vec());
            match msgs {
                None => {
                    let s = norm(&base, &l.input_norms[0]);
                    (s.clone(), s.clone(), s)
                }
                Some(_) => {
                    let one = |j: usize| norm(&self.gate_at(&ctl()[j], &base, &msg(j), Some((l.index, CtlSlot::ALL[j]))), &l.input_norms[0]);
                    let (a, (b, c)) = both(|| one(0), || both(|| one(1), || one(2)));
                    (a, b, c)
                }
            }
        } else {
            let mut ins: Vec<Vec<f32>> = match &att {
                Some(a) => (0..3).map(|j| take(a, t, 3, j, d)).collect(),
                None => vec![h.to_vec(); 3],
            };
            if msgs.is_some() {
                let one = |j: usize| self.gate_at(&ctl()[j], &ins[j], &msg(j), Some((l.index, CtlSlot::ALL[j])));
                let (a, (b, c)) = both(|| one(0), || both(|| one(1), || one(2)));
                ins = vec![a, b, c];
            }
            (norm(&ins[0], &l.input_norms[0]), norm(&ins[1], &l.input_norms[1]), norm(&ins[2], &l.input_norms[2]))
        };

        // Attention.
        let (hq, hkv, hd, rl) = (l.heads, l.kv_heads, l.head_dim, l.rel_len);
        let kvd = hkv * hd;
        let conv = |kind: &KvConv, x: &[f32], src: &[f32], state: &mut Vec<f32>, conv_target: Target| match kind {
            KvConv::Static(w) => short_conv(x, state, w, kvd, kc, rd),
            KvConv::Dynamic { static_w, proj } => {
                let dynw = self.mm_target(proj, src, t, l.index, conv_target);
                dynamic_conv(x, &dynw, state, static_w, kvd, kc, hkv, rd)
            }
        };
        let [s_k, s_v, s_attn, s_mlp] = &mut st.conv;
        // q, r, the gate and the sinks from sq; k and v (with their convolutions) from sk and sv: in this
        // order, side by side on x86-64 AVX-512 builds (`both`).
        let (((mut q, mut r), (gate, sinks)), (mut k, v)) = both(
            || {
                both(
                    || both(|| self.mm_target(&l.wq, &sq, t, l.index, Target::AttnWq), || self.mm_target(&l.wr, &sq, t, l.index, Target::AttnWr)),
                    || both(|| self.mm_target(&l.wgate, &sq, t, l.index, Target::AttnGate), || self.mm_target(&l.wsink, &sq, t, l.index, Target::AttnSink)),
                )
            },
            || {
                both(
                    || conv(&l.k_conv, &self.mm_target(&l.wk, &sk, t, l.index, Target::AttnWk), &sk, s_k, Target::AttnKConvProj),
                    || conv(&l.v_conv, &self.mm_target(&l.wv, &sv, t, l.index, Target::AttnWv), &sv, s_v, Target::AttnVConvProj),
                )
            },
        );
        l2_clip(&mut q, hd, Some(&l.q_clip), c.qk_clip, rd);
        l2_clip(&mut k, hd, None, c.qk_clip, rd);
        let mut v = rms_unweighted(&v, hd, c.eps);
        rb(rd, &mut v);
        l2_clip(&mut r, c.d_rel, Some(&l.rel_clip), c.rel_clip, rd);
        if !l.sliding {
            for i in 0..t {
                let tau = self.tau(tau0 + i);
                if let Some(log) = &self.tau_log {
                    log.lock().unwrap().push((vi, pos0 + i, tau.to_bits()));
                }
                for x in &mut q[i * hq * hd..(i + 1) * hq * hd] {
                    *x *= tau;
                }
                for x in &mut r[i * hq * c.d_rel..(i + 1) * hq * c.d_rel] {
                    *x *= tau;
                }
            }
            rb(rd, &mut q);
            rb(rd, &mut r);
        }
        // The relative bias table of each query and head: r (d_rel) · proj (d_rel × R).
        let bias = bias_table(&r, &l.rel_proj.to_f32(), c.d_rel, rl, rd);
        assert_eq!(st.kv.next_pos(), pos0, "the KV cache is not at this chunk's position");
        st.kv.append(&k, &v);
        let half = self.oracle_attention && t > 1;
        let window = l.sliding.then_some(c.window);
        let diag = self.attn_diag.as_ref().filter(|_| !l.sliding).map(|dg| dg.visit(vi, l.index, c.visits()[vi].pass));
        let t_attn = self.attn_diag.as_ref().map(|_| std::time::Instant::now());
        let mut a = if self.attn_tiled {
            assert!(!half, "--attn-tiled has no --round oracle");
            attention_tiled(&q, &st.kv, &bias, &sinks, pos0, hq, hkv, hd, rl, window, diag.as_ref())
        } else {
            attention(&q, &st.kv, &bias, &sinks, pos0, hq, hkv, hd, rl, window, half, diag.as_ref())
        };
        if let (Some(dg), Some(t0)) = (&self.attn_diag, t_attn) {
            dg.time_attention(!l.sliding, t0.elapsed().as_nanos() as u64);
        }
        rb(rd, &mut a);
        a.par_iter_mut().zip(gate.par_iter()).with_min_len(4096).for_each(|(x, &g)| *x *= sigmoid(g));
        rb(rd, &mut a);
        let attn_out = self.mm_target(&l.wo, &a, t, l.index, Target::AttnWo);
        let o = short_conv(&attn_out, s_attn, &l.attn_post_conv, d, kc, rd);

        // A block boundary starts a new residual stream from the attention output; the old one is
        // kept, normalized, as a block state.
        let resid: Vec<f32> = if l.index % c.block == 0 {
            blocks.push(n_in);
            o
        } else {
            h.par_iter().zip(o.par_iter()).with_min_len(4096).map(|(a, b)| a + b).collect()
        };

        // The MLP: its input mixed over depth, then (core passes 2..) the mlp message.
        let n2 = rms_unweighted(&resid, d, c.eps);
        let mut src: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        src.push(&n2);
        let mut m = depth_mix(&src, &l.mlp_query, t, d);
        if msgs.is_some() {
            m = self.gate_at(&ctl()[3], &m, &msg(3), Some((l.index, CtlSlot::Mlp)));
        }
        let mut x = rms_weighted(&m, &l.mlp_norm, c.eps, false, rd);
        rb(rd, &mut x);
        let (moe_out, router_logits) = self.moe(l, &x, vi, pos0);
        let y = short_conv(&moe_out, s_mlp, &l.mlp_post_conv, d, kc, rd);
        let mut out: Vec<f32> = resid.par_iter().zip(y.par_iter()).with_min_len(4096).map(|(a, b)| a + b).collect();
        rb(rd, &mut out);
        st.kv.trim();
        VisitOut { out, router_logits, attn_out, moe_in: x, moe_out }
    }

    /// The head's input: the final depth mix over all block states and the stream, then `norm`.
    pub fn final_hidden(&self, h: &[f32], blocks: &[Vec<f32>]) -> Vec<f32> {
        let c = &self.w.cfg;
        let (d, t) = (c.hidden, h.len() / c.hidden);
        let n = rms_unweighted(h, d, c.eps);
        let mut src: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        src.push(&n);
        let f = depth_mix(&src, &self.w.final_query, t, d);
        let mut y = rms_weighted(&f, &self.w.norm, c.eps, false, self.round);
        rb(self.round, &mut y);
        y
    }

    /// Logits (softcapped, unpadded) for rows of the head's input.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let c = &self.w.cfg;
        let t = hidden.len() / c.hidden;
        let u = &self.w.unembed;
        // Rows past unpadded_vocab are padding the reference slices off; they are not computed.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
        let mut y = super::kernels::bf16(u, c.unpadded_vocab, hidden, t);
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable"))))]
        let mut y = matmul_rows(c.unpadded_vocab, c.hidden, hidden, t, |r, buf| u.row_to_f32(r, buf));
        rb(self.round, &mut y);
        for v in &mut y {
            *v = softcap(*v, c.final_softcap);
        }
        y
    }

    /// Run `tokens` (the next positions of `s`) through the 48 visits. Returns the head's input for
    /// each token, and the stream at chunk row `probe` if asked.
    pub fn forward(&self, s: &mut Session, tokens: &[u32], probe: Option<usize>) -> (Vec<f32>, Option<Probe>) {
        // R2 (x86-64 AVX-512 build): on a thread of the pool, so the forward's many parallel loops start
        // from inside it (a one-token step has some 20 a visit) instead of each waking it from outside.
        // Which thread runs the forward changes no arithmetic.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", not(feature = "ref-portable")))]
        if rayon::current_thread_index().is_none() {
            return rayon::scope(|_| self.forward_pass(s, tokens, probe));
        }
        self.forward_pass(s, tokens, probe)
    }

    fn forward_pass(&self, s: &mut Session, tokens: &[u32], probe: Option<usize>) -> (Vec<f32>, Option<Probe>) {
        let c = &self.w.cfg;
        let (d, t, pos0) = (c.hidden, tokens.len(), s.pos);
        let tau0 = pos0 + s.tau_offset;
        let mut pr = probe.map(|index| Probe {
            index,
            embed: vec![],
            stream: vec![],
            visits: vec![],
            routes: vec![],
            attn_out: vec![],
            moe_in: vec![],
            moe_out: vec![],
            final_hidden: vec![],
        });
        let mut h = self.embed(tokens);
        if let Some(p) = &mut pr {
            p.embed = row(&h, p.index, d);
        }
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut vi = 0;
        // The taps (S0/S0b): room for this chunk's rows; each tapped visit's input is copied as it
        // is handed to the visit, `fin` after the final norm. Only reads.
        let mut taps = s.taps.take();
        let tap0 = taps.as_mut().map_or(0, |tp| {
            assert!(tp.hidden == d && tp.visits.iter().all(|&v| v < c.visits().len()), "taps {:?} of width {}", tp.visits, tp.hidden);
            tp.grow(t)
        });
        let mut step = |layer: usize, pass: usize, h: &[f32], blocks: &mut Vec<Vec<f32>>, msgs: Option<&[f32]>| {
            if let Some(tp) = &mut taps {
                if let Some(slot) = tp.slot_of(vi) {
                    tp.put(tap0, slot, h);
                }
            }
            let l = &self.w.layers[layer];
            let v = self.visit(l, &mut s.visits[vi], h, blocks, msgs, vi, pos0, tau0);
            let (out, logits) = (v.out, v.router_logits);
            if let Some(p) = &mut pr {
                p.stream.push(row(&out, p.index, d));
                p.attn_out.push(row(&v.attn_out, p.index, d));
                p.moe_in.push(row(&v.moe_in, p.index, d));
                p.moe_out.push(row(&v.moe_out, p.index, d));
                p.visits.push((layer, pass, blocks.len(), msgs.is_some()));
                let ne = c.n_experts;
                let lg = &logits[p.index * ne..(p.index + 1) * ne];
                let mut r: Vec<(usize, f32, f32)> =
                    lg.iter().enumerate().map(|(e, &x)| (e, sigmoid(x) + l.router_bias[e], sigmoid(x))).collect();
                r.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                r.truncate(10);
                p.routes.push(r);
            }
            vi += 1;
            out
        };
        for layer in 0..c.core_start {
            h = step(layer, 0, &h, &mut blocks, None);
        }
        let prelude = (h.clone(), blocks.clone());
        for pass in 0..c.passes {
            // Passes 2..: the bank is the block states the previous pass added after its first
            // (`block_states[len(prelude) + 1:]`) and its normalized output; the pass restarts
            // from the prelude's output.
            let bank = (pass > 0).then(|| {
                let b = blocks[prelude.1.len() + 1..].to_vec();
                (b, rms_unweighted(&h, d, c.eps))
            });
            if pass > 0 {
                (h, blocks) = prelude.clone();
            }
            for (i, layer) in (c.core_start..c.core_end).enumerate() {
                let msgs = bank.as_ref().map(|(b, partial)| {
                    let mut src: Vec<&[f32]> = b.iter().map(Vec::as_slice).collect();
                    src.push(partial);
                    depth_mix(&src, &self.w.message_queries[i], t, d)
                });
                h = step(layer, pass, &h, &mut blocks, msgs.as_deref());
            }
        }
        for layer in c.core_end..c.n_layers {
            h = step(layer, 0, &h, &mut blocks, None);
        }
        let fin = self.final_hidden(&h, &blocks);
        if let Some(p) = &mut pr {
            p.final_hidden = row(&fin, p.index, d);
        }
        if let Some(tp) = &mut taps {
            tp.put(tap0, 3, &fin);
        }
        s.taps = taps;
        s.pos += t;
        (fin, pr)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::config::TextConfig;
    use super::super::weights::Weights;
    use super::*;
    use crate::safetensors::SafeTensors;
    use crate::safetensors::tests::build_aligned;

    /// A seven-layer model with the real one's structure in miniature: layers 1, 3 and 6 full
    /// attention, block size 2 (boundaries 0, 2, 4, 6), a core of layers 2..6 run three times
    /// (15 visits), a window of 6, a full-attention bias extent of 8, the log scale from position 3,
    /// NVFP4 experts on layers 0–5 and MXFP8 on layer 6.
    pub(crate) const TINY: &str = r#"{"text_config":{"hidden_size":64,"num_hidden_layers":7,
        "vocab_size":40,"unpadded_vocab_size":37,"num_attention_heads":4,"num_key_value_heads":2,
        "head_dim":16,"d_rel":4,"rel_extent":8,"log_scaling_n_floor":4,"log_scaling_alpha":0.1,
        "rms_norm_eps":1e-06,"qk_l2_clip_threshold":5.0,"rel_l2_clip_threshold":2.0,
        "local_layer_ids":[0,2,4,5],"sconv_kernel_size":4,"final_logit_softcapping":30.0,
        "swa_head_dim":16,"swa_num_attention_heads":4,"swa_num_key_value_heads":2,
        "sliding_window_size":6,"n_layers_per_attn_res_block":2,"n_routed_experts":8,
        "num_experts_per_tok":2,"intermediate_size":32,"mlp_gate_softcap":4.0,"mlp_up_softcap":25.0,
        "route_scale":8.0,"loop_config":{"core_start":2,"core_end":6,"num_passes":3,"gate_rank":8}}}"#;

    /// M3: the tiny model at the real model's widths where the pack's kernels care: hidden 2304
    /// (rows of two full blocks and a 256-weight one), controller rank 64 (down projections of 4608
    /// in quarters of 1152; forget and gain rows of 64). The rest is TINY's.
    pub(crate) fn mid_config() -> String {
        TINY.replace(r#""hidden_size":64"#, r#""hidden_size":2304"#).replace(r#""gate_rank":8"#, r#""gate_rank":64"#)
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        /// Uniform in [-a, a).
        fn f(&mut self, a: f32) -> f32 {
            (self.next() as f32 / (1u64 << 31) as f32 * 2.0 - 1.0) * a
        }
    }

    fn bf16(r: &mut Rng, n: usize, a: f32) -> Vec<u8> {
        (0..n).flat_map(|_| crate::formats::f32_to_bf16(r.f(a)).to_le_bytes()).collect()
    }
    fn f32s(r: &mut Rng, n: usize, a: f32, base: f32) -> Vec<u8> {
        (0..n).flat_map(|_| (base + r.f(a)).to_le_bytes()).collect()
    }

    /// A safetensors image with every tensor the forward reads, random but well-scaled.
    pub(crate) fn tiny_model() -> Vec<u8> {
        tiny_model_of(TINY)
    }

    /// The synthetic model of a config (`TINY`, `mid_config()`).
    pub(crate) fn tiny_model_of(json: &str) -> Vec<u8> {
        let c = TextConfig::from_json(json).unwrap();
        let mut r = Rng(7);
        let (d, e, inter, k) = (c.hidden as u64, c.n_experts as u64, c.intermediate as u64, c.conv_k as u64);
        let mut t: Vec<(String, &str, Vec<u64>, Vec<u8>)> = Vec::new();
        let bf = |t: &mut Vec<(String, &str, Vec<u64>, Vec<u8>)>, r: &mut Rng, n: String, s: Vec<u64>, a: f32| {
            let len = s.iter().product::<u64>() as usize;
            t.push((n, "BF16", s, bf16(r, len, a)));
        };
        let wa = 1.0 / (d as f32).sqrt() * 1.7;
        bf(&mut t, &mut r, "model.llm.embed.weight".into(), vec![c.vocab as u64, d], 1.0);
        bf(&mut t, &mut r, "model.llm.unembed.weight".into(), vec![c.vocab as u64, d], wa * 4.0);
        for n in ["model.llm.embed_norm.weight", "model.llm.norm.weight"] {
            let len = d as usize;
            t.push((n.into(), "BF16", vec![d], (0..len).flat_map(|_| crate::formats::f32_to_bf16(1.0 + r.f(0.2)).to_le_bytes()).collect()));
        }
        t.push(("model.llm.attn_res.output_query".into(), "F32", vec![d], f32s(&mut r, d as usize, 1.0, 0.0)));
        let nc = c.n_core() as u64;
        t.push(("model.llm.middle_cycle_cross_pass_queries".into(), "F32", vec![2 * nc, d], f32s(&mut r, (2 * nc * d) as usize, 1.0, 0.0)));
        t.push(("model.llm.middle_cycle_cross_pass_kv_queries".into(), "F32", vec![2 * nc, d], f32s(&mut r, (2 * nc * d) as usize, 1.0, 0.0)));
        for i in 0..c.n_layers {
            let p = format!("model.llm.layers.{i}.");
            let (hq, hkv, hd) = c.attn_dims(i);
            let (hq, hkv, hd) = (hq as u64, hkv as u64, hd as u64);
            let rl = c.rel_len(i) as u64;
            if i > 0 {
                let s = if c.local[i] { vec![d] } else { vec![3, d] };
                let len = s.iter().product::<u64>() as usize;
                t.push((format!("model.llm.attn_res.attn_queries.{}", i - 1), "F32", s, f32s(&mut r, len, 1.0, 0.0)));
            }
            t.push((format!("model.llm.attn_res.mlp_queries.{i}"), "F32", vec![d], f32s(&mut r, d as usize, 1.0, 0.0)));
            let norms: Vec<String> = if c.local[i] {
                vec![format!("{p}attn_norm.weight")]
            } else {
                ["q", "k", "v"].iter().map(|x| format!("{p}{x}_input_norm.weight")).collect()
            };
            for n in norms.into_iter().chain([format!("{p}mlp_norm.weight")]) {
                t.push((n, "BF16", vec![d], (0..d).flat_map(|_| crate::formats::f32_to_bf16(1.0 + r.f(0.2)).to_le_bytes()).collect()));
            }
            bf(&mut t, &mut r, format!("{p}attn.wq_du.weight"), vec![hq * hd, d], wa);
            bf(&mut t, &mut r, format!("{p}attn.wk_dv.weight"), vec![hkv * hd, d], wa);
            bf(&mut t, &mut r, format!("{p}attn.wv_dv.weight"), vec![hkv * hd, d], wa);
            bf(&mut t, &mut r, format!("{p}attn.wr_du.weight"), vec![hq * c.d_rel as u64, d], wa);
            bf(&mut t, &mut r, format!("{p}attn.wo_ud.weight"), vec![d, hq * hd], wa);
            bf(&mut t, &mut r, format!("{p}attn.gate_attn.weight"), vec![hq * hd, d], wa);
            bf(&mut t, &mut r, format!("{p}attn.attn_sink_proj.weight"), vec![hq, d], wa);
            t.push((format!("{p}attn.q_l2_clip.scale"), "BF16", vec![hq, hd], bf16(&mut r, (hq * hd) as usize, 2.0)));
            t.push((format!("{p}attn.rel_l2_clip.scale"), "BF16", vec![hq, c.d_rel as u64], bf16(&mut r, (hq * c.d_rel as u64) as usize, 2.0)));
            bf(&mut t, &mut r, format!("{p}attn.rel_logits_proj.proj"), vec![c.d_rel as u64, rl], 1.0);
            for w in ["k", "v"] {
                if c.local[i] {
                    bf(&mut t, &mut r, format!("{p}attn.{w}_sconv.weight"), vec![hkv * hd, 1, k], 0.6);
                } else {
                    bf(&mut t, &mut r, format!("{p}attn.{w}_sconv.static_w"), vec![k, hkv * hd], 0.6);
                    bf(&mut t, &mut r, format!("{p}attn.{w}_sconv.weight_proj"), vec![hkv * k, d], wa);
                }
            }
            bf(&mut t, &mut r, format!("{p}attn_sconv.weight"), vec![d, 1, k], 0.6);
            bf(&mut t, &mut r, format!("{p}mlp_sconv.weight"), vec![d, 1, k], 0.6);
            bf(&mut t, &mut r, format!("{p}mlp.gate.weight"), vec![e, d], wa * 2.0);
            t.push((format!("{p}mlp.gate.bias"), "F32", vec![e], f32s(&mut r, e as usize, 0.1, 0.0)));
            let x = format!("{p}mlp.experts.");
            for (w, rows, cols) in [("w13", 2 * inter, d), ("w2", d, inter)] {
                if i < 6 {
                    t.push((format!("{x}{w}_weight"), "U8", vec![e, rows, cols / 2], (0..e * rows * cols / 2).map(|_| r.next() as u8).collect()));
                    // E4M3 scales from 0x28 (0.125) to 0x37 (0.94).
                    t.push((format!("{x}{w}_weight_scale"), "F8_E4M3", vec![e, rows, cols / 16], (0..e * rows * cols / 16).map(|_| 0x28 + (r.next() % 16) as u8).collect()));
                    t.push((format!("{x}{w}_weight_amax"), "F32", vec![e], f32s(&mut r, e as usize, 0.2, 0.6)));
                    t.push((format!("{x}{w}_weight_outer_scale_denominator"), "F32", vec![1], 2688f32.to_le_bytes().to_vec()));
                } else {
                    // E4M3 values with |v| ≤ 0.875 (exponent < 7), E8M0 scales near 2^-2.
                    t.push((format!("{x}{w}_weight"), "F8_E4M3", vec![e, rows, cols], (0..e * rows * cols).map(|_| (r.next() as u8) & 0xB7).collect()));
                    t.push((format!("{x}{w}_weight_scale"), "U8", vec![e, rows, cols / 32], (0..e * rows * cols / 32).map(|_| 124 + (r.next() % 3) as u8).collect()));
                }
            }
            if c.in_core(i) {
                for n in ["attn", "k", "v", "mlp"] {
                    let rank = c.gate_rank as u64;
                    bf(&mut t, &mut r, format!("{p}controllers.{n}.down_weight"), vec![rank, 2 * d], wa);
                    bf(&mut t, &mut r, format!("{p}controllers.{n}.forget_weight"), vec![d, rank], 0.3);
                    bf(&mut t, &mut r, format!("{p}controllers.{n}.gain_weight"), vec![d, rank], 0.3);
                }
            }
        }
        let refs: Vec<(&str, &str, &[u64], Vec<u8>)> = t.iter().map(|(n, dt, s, b)| (n.as_str(), *dt, s.as_slice(), b.clone())).collect();
        build_aligned(&refs, 16)
    }

    pub(crate) fn with_tiny<R>(f: impl FnOnce(&SafeTensors, TextConfig) -> R) -> R {
        let path = std::env::temp_dir().join(format!("inkpot-tiny-{}-{:?}.safetensors", std::process::id(), std::thread::current().id()));
        std::fs::write(&path, tiny_model()).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        let out = f(&st, TextConfig::from_json(TINY).unwrap());
        drop(st);
        std::fs::remove_file(&path).unwrap();
        out
    }

    const TOKENS: [u32; 20] = [3, 17, 5, 36, 0, 22, 9, 9, 14, 30, 1, 2, 27, 8, 33, 19, 4, 11, 25, 6];

    fn run_chunks(rf: &Reference, sizes: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let mut s = rf.session();
        let mut hid = Vec::new();
        let mut at = 0;
        for &n in sizes {
            hid.extend(rf.forward(&mut s, &TOKENS[at..at + n], None).0);
            at += n;
        }
        assert_eq!(at, TOKENS.len());
        let logits = rf.logits(&hid);
        (hid, logits)
    }

    /// The state is right if one chunk, three chunks and one token at a time agree bit for bit
    /// (sliding windows trimmed, the bias beyond its extent, the log scale, the convolutions, the
    /// loop's messages).
    #[test]
    fn prefill_chunks_and_decode_agree_bit_for_bit() {
        with_tiny(|st, cfg| {
            for round in [false, true] {
                let rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), round);
                let (h1, l1) = run_chunks(&rf, &[20]);
                let (h2, l2) = run_chunks(&rf, &[7, 7, 6]);
                let (h3, l3) = run_chunks(&rf, &[1; 20]);
                assert!(h1.iter().all(|x| x.is_finite()) && l1.iter().all(|x| x.is_finite()));
                assert_eq!(h1, h2, "round {round}");
                assert_eq!(h1, h3, "round {round}");
                assert_eq!(l1, l3, "round {round}");
                assert_eq!(l1, l2);
                assert_eq!(l1.len(), 20 * 37);
                assert!(l1.iter().all(|x| x.abs() < 30.0));
                // Not constant: the model distinguishes positions.
                assert!(l1[..37] != l1[37..74]);
            }
        });
    }

    #[test]
    fn rounding_mode_holds_bf16_values_and_differs_slightly() {
        with_tiny(|st, cfg| {
            let f = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            let b = Reference::new(Weights::new(st, cfg).unwrap(), true);
            let (mut sf, mut sb) = (f.session(), b.session());
            let (hf, pf) = f.forward(&mut sf, &TOKENS, Some(19));
            let (hb, pb) = b.forward(&mut sb, &TOKENS, Some(19));
            let (pf, pb) = (pf.unwrap(), pb.unwrap());
            assert_eq!(pb.stream.len(), 15);
            for v in pb.stream.iter().flatten().chain(&pb.embed).chain(&hb) {
                assert_eq!(*v, crate::formats::round_bf16(*v));
            }
            let diff = hf.iter().zip(&hb).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let scale = hf.iter().map(|a| a.abs()).fold(0f32, f32::max);
            assert!(diff > 0.0 && diff < 0.2 * scale, "{diff} vs {scale}");
            // The visit table: layer, pass, block states after, messages.
            let v: Vec<(usize, usize, usize, bool)> = pf.visits.clone();
            assert_eq!(v[0], (0, 0, 1, false));
            assert_eq!(v[1], (1, 0, 1, false));
            assert_eq!(v[2], (2, 0, 2, false));
            assert_eq!(v[4], (4, 0, 3, false));
            assert_eq!(v[6], (2, 1, 2, true));
            assert_eq!(v[13], (5, 2, 3, true));
            assert_eq!(v[14], (6, 0, 4, false));
        });
    }

    /// Routes dumped from one run and forced on the next give the same result bit for bit; forcing
    /// other experts changes it.
    #[test]
    fn dumped_routes_forced_back_reproduce_the_run() {
        with_tiny(|st, cfg| {
            let mut rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf.route_log = Some(Mutex::new(Routes::default()));
            let (h1, l1) = run_chunks(&rf, &[7, 7, 6]);
            let routes = rf.route_log.take().unwrap().into_inner().unwrap();
            assert_eq!(routes.by_pos.len(), 20);
            assert!(routes.by_pos.values().all(|v| v.len() == 15 && v.iter().all(|e| e.len() == 2)));
            let back = Routes::from_json(&routes.to_json("test", 15, 2), 15, 2).unwrap();
            rf.force_routes = back.to_map(None);
            let (h2, l2) = run_chunks(&rf, &[20]);
            assert_eq!(h1, h2);
            assert_eq!(l1, l2);
            // Another expert at one visit and position changes the result.
            let e = routes.by_pos[&10][3].clone();
            let other = (0..8).find(|x| !e.contains(x)).unwrap();
            rf.force_routes.insert((3, 10), vec![e[0], other]);
            let (h3, _) = run_chunks(&rf, &[20]);
            assert_ne!(h1, h3);
        });
    }

    /// `--attn-tiled` with `--attn-diag` (every position sampled) against the reference: the same
    /// hidden states and logits bit for bit, in other chunks too.
    #[test]
    fn the_tiled_loop_and_the_diagnostic_change_nothing() {
        with_tiny(|st, cfg| {
            let mut rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            let (h1, l1) = run_chunks(&rf, &[20]);
            for (tiled, sizes) in [(false, vec![20]), (true, vec![7, 7, 6]), (true, vec![1; 20])] {
                let l = &rf.w.layers[1];
                let dg = AttnDiag::new(Box::new(std::io::sink()), "tiny", cfg.visits().len(), 20, 20, 1, 4, 0, l.rel_len, l.heads, l.kv_heads, l.head_dim);
                rf.attn_diag = Some(dg);
                rf.attn_tiled = tiled;
                let (h2, l2) = run_chunks(&rf, &sizes);
                let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&h1), bits(&h2), "tiled {tiled} {sizes:?}");
                assert_eq!(bits(&l1), bits(&l2));
                // 3 full visits (layers 1, 3 and 6; 3 core passes of layer 3) = 5, 20 positions, 4 heads.
                let meta = rf.attn_diag.take().unwrap().finish().unwrap();
                assert_eq!(meta["head_records"], 5 * 20 * 4, "{meta}");
                assert_eq!(meta["pending_left"], 0);
            }
        });
    }

    /// S0/S0b: a forward with the taps on gives the same bits as one with them off (hidden states and
    /// logits), in one chunk, three and one token at a time, rounded or not; the taps themselves do not
    /// depend on the chunking; slots 0-2 are the probe's `stream[v - 1]` (the input of visit v) and slot 3
    /// the head's input. The tiny model has 15 visits: its taps are visits 1 (the prelude's last), 7
    /// (pass 1) and 13 (pass 2's last), as 5, 23 and 41 are the real model's.
    #[test]
    fn the_taps_change_nothing_and_are_the_visits_inputs() {
        with_tiny(|st, cfg| {
            let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let vis = [1, 7, 13];
            for round in [false, true] {
                let rf = Reference::new(Weights::new(st, cfg.clone()).unwrap(), round);
                let mut first: Option<Vec<f32>> = None;
                for sizes in [vec![20], vec![7, 7, 6], vec![1; 20]] {
                    let (h0, l0) = run_chunks(&rf, &sizes);
                    let mut s = rf.session();
                    s.taps = Some(Taps::new(vis, cfg.hidden));
                    let (mut h1, mut at) = (Vec::new(), 0);
                    for &n in &sizes {
                        h1.extend(rf.forward(&mut s, &TOKENS[at..at + n], None).0);
                        at += n;
                    }
                    let l1 = rf.logits(&h1);
                    assert_eq!(bits(&h0), bits(&h1), "round {round} {sizes:?}");
                    assert_eq!(bits(&l0), bits(&l1), "round {round} {sizes:?}");
                    let tp = s.taps.as_ref().unwrap();
                    assert_eq!(tp.rows(), 20);
                    for i in 0..20 {
                        assert_eq!(bits(tp.tap(i, 3)), bits(&h1[i * cfg.hidden..(i + 1) * cfg.hidden]));
                    }
                    match &first {
                        None => first = Some(tp.data.clone()),
                        Some(f) => assert_eq!(bits(f), bits(&tp.data), "round {round} {sizes:?}"),
                    }
                }
                // The probe's row: slots 0-2 = stream[v - 1], slot 3 = final_hidden.
                let mut s = rf.session();
                s.taps = Some(Taps::new(vis, cfg.hidden));
                let (_, p) = rf.forward(&mut s, &TOKENS, Some(12));
                let (p, tp) = (p.unwrap(), s.taps.take().unwrap());
                for (slot, &v) in vis.iter().enumerate() {
                    assert_eq!(bits(tp.tap(12, slot)), bits(&p.stream[v - 1]), "slot {slot}");
                    assert_ne!(bits(tp.tap(12, slot)), bits(tp.tap(11, slot)));
                }
                assert_eq!(bits(tp.tap(12, 3)), bits(&p.final_hidden));
                assert_eq!(bits(&tp.data), bits(first.as_ref().unwrap()));
            }
        });
    }

    /// R2: every logit (and the head's input) of the tiny models (TINY and the real widths of
    /// `mid_config`), unrounded and rounded, in one chunk, three and one token at a time, by bits against
    /// `fixtures/r2-tiny-logits.json`, which today's portable path writes (`INKPOT_WRITE_R2_FIXTURE=1
    /// cargo test --release --features ref-portable tiny_models_logits`): so x86-64 AVX-512 kernels
    /// and the portable path give the same bits. Linux x86-64 only (the fixture is that platform's; the
    /// Mac's libm may round tanh and exp otherwise, and its reference is its own ruler).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn tiny_models_logits_are_the_portable_paths() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/r2-tiny-logits.json");
        let fnv = |x: &[f32]| x.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
        let mut got = serde_json::Map::new();
        for (name, json) in [("tiny", TINY.to_string()), ("mid", mid_config())] {
            let p = std::env::temp_dir().join(format!("inkpot-r2-{name}-{}.safetensors", std::process::id()));
            std::fs::write(&p, tiny_model_of(&json)).unwrap();
            let st = SafeTensors::open(&p).unwrap();
            let cfg = TextConfig::from_json(&json).unwrap();
            for round in [false, true] {
                let rf = Reference::new(Weights::new(&st, cfg.clone()).unwrap(), round);
                for sizes in [vec![20], vec![7, 7, 6], vec![1; 20]] {
                    let (h, l) = run_chunks(&rf, &sizes);
                    assert!(l.iter().all(|x| x.is_finite()));
                    let key = format!("{name} round {round} chunks {sizes:?}");
                    got.insert(key, serde_json::json!({"logits": l.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "hidden_fnv64": format!("{:016x}", fnv(&h))}));
                }
            }
            drop(st);
            std::fs::remove_file(&p).unwrap();
        }
        if std::env::var("INKPOT_WRITE_R2_FIXTURE").is_ok() {
            assert!(cfg!(feature = "ref-portable"), "the fixture is written by the portable path (--features ref-portable)");
            std::fs::write(&path, serde_json::to_string(&serde_json::Value::Object(got)).unwrap()).unwrap();
            return;
        }
        let want: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(want.as_object().unwrap().len(), got.len());
        for (k, v) in &got {
            assert_eq!(&want[k]["hidden_fnv64"], &v["hidden_fnv64"], "{k}: the head's input");
            assert_eq!(&want[k]["logits"], &v["logits"], "{k}: the logits");
        }
    }

    #[test]
    fn tau_is_one_until_the_floor() {
        with_tiny(|st, cfg| {
            let rf = Reference::new(Weights::new(st, cfg).unwrap(), false);
            assert_eq!(rf.tau(0), 1.0);
            assert_eq!(rf.tau(3), 1.0); // (3 + 1) / 4 = 1
            assert!((rf.tau(7) - (1.0 + 0.1 * 2f32.ln())).abs() < 1e-6);
        });
    }

    /// Bake an `ActiveAdapter` into an `Edit` (BF16 replacements `bf16(W_base + sum_j s_j B_j A_j)`).
    fn bake_adapter_to_edit(st: &SafeTensors, ad: &ActiveAdapter<'_>) -> super::super::edit::Edit {
        use super::super::edit::{Edit, Replacement};
        use crate::formats::{bf16_to_f32, f32_to_bf16};
        use std::collections::{BTreeMap, HashMap};
        use std::path::PathBuf;

        let mut replace = HashMap::new();
        let all_targets = [
            Target::AttnWq,
            Target::AttnWk,
            Target::AttnWv,
            Target::AttnWr,
            Target::AttnWo,
            Target::AttnGate,
            Target::AttnSink,
            Target::AttnKConvProj,
            Target::AttnVConvProj,
            Target::CtrlDown(CtlSlot::Attn),
            Target::CtrlDown(CtlSlot::K),
            Target::CtrlDown(CtlSlot::V),
            Target::CtrlDown(CtlSlot::Mlp),
            Target::CtrlForget(CtlSlot::Attn),
            Target::CtrlForget(CtlSlot::K),
            Target::CtrlForget(CtlSlot::V),
            Target::CtrlForget(CtlSlot::Mlp),
            Target::CtrlGain(CtlSlot::Attn),
            Target::CtrlGain(CtlSlot::K),
            Target::CtrlGain(CtlSlot::V),
            Target::CtrlGain(CtlSlot::Mlp),
            Target::MlpRouter,
        ];
        for layer in 0..ad.layers.len() {
            for &target in &all_targets {
                let terms = ad.terms(layer, target);
                if terms.is_empty() {
                    continue;
                }
                let name = target.native_tensor_name(layer);
                let info = st.header.get(&name).unwrap();
                let raw = st.bytes(info);
                let mut w: Vec<f32> = raw
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect();
                for term in terms {
                    let p = term.pair;
                    let a = p.a.to_f32();
                    let b = p.b.to_f32();
                    for o in 0..p.out_dim {
                        for k in 0..p.in_dim {
                            let mut acc = 0f32;
                            for r in 0..p.rank {
                                acc += b[o * p.rank + r] * a[r * p.in_dim + k];
                            }
                            w[o * p.in_dim + k] += term.scale * acc;
                        }
                    }
                }
                let u16s: Vec<u16> = w.iter().map(|&x| f32_to_bf16(x)).collect();
                let bytes: Vec<u8> = u16s.iter().flat_map(|x| x.to_le_bytes()).collect();
                replace.insert(
                    name,
                    Replacement {
                        dtype: info.dtype,
                        shape: info.shape.clone(),
                        bytes: Vec::leak(bytes),
                        bf16: Some(Vec::leak(u16s)),
                        file: "baked".into(),
                    },
                );
            }
        }
        Edit {
            label: "baked".into(),
            kind: "weight".into(),
            spec: PathBuf::new(),
            replace,
            gate_delete: BTreeMap::new(),
            passes: None,
        }
    }

    #[test]
    fn cartridge_zero_scale_is_bit_identical_and_all_12_targets_match_baked_edit() {
        use std::collections::BTreeMap;
        with_tiny(|st, cfg| {
            // 1. Base unmodified logits
            let plain = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            let (h_base, l_base) = run_chunks(&plain, &[20]);

            // 2. Zero-multiplier cartridge (knobs only, all 0.0) -> bit-identical!
            let mut cart_zero = crate::cartridge::synthetic_all_targets_cartridge(&cfg);
            cart_zero.base_terms.clear();
            let act_zero = cart_zero
                .activate(&BTreeMap::from([("warmth".into(), 0.0), ("economy".into(), 0.0)]))
                .unwrap();
            assert!(act_zero.is_empty() && act_zero.variant_key == 0);
            let mut rf_zero = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf_zero.adapter = Some(act_zero);
            let (h_zero, l_zero) = run_chunks(&rf_zero, &[20]);
            assert_eq!(h_zero, h_base);
            assert_eq!(l_zero, l_base);

            // 3. Full all-12-targets cartridge + active knobs:
            //    (a) prefill chunks [20], [7,7,6], and 1-token decode [1;20] agree bit-for-bit!
            //    (b) matches baked BF16 --edit with forced routes within BF16 rounding!
            let cart = crate::cartridge::synthetic_all_targets_cartridge(&cfg);
            let act = cart
                .activate(&BTreeMap::from([("warmth".into(), 1.0), ("economy".into(), 0.75)]))
                .unwrap();
            let mut rf_ad = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
            rf_ad.route_log = Some(Mutex::new(Routes::default()));
            rf_ad.adapter = Some(act.clone());
            let (h1, l1) = run_chunks(&rf_ad, &[20]);
            let routes = rf_ad.route_log.take().unwrap().into_inner().unwrap();
            let (h2, l2) = run_chunks(&rf_ad, &[7, 7, 6]);
            let (h3, l3) = run_chunks(&rf_ad, &[1; 20]);
            assert_eq!(h1, h2, "chunked prefill vs single chunk");
            assert_eq!(h1, h3, "1-tok decode vs single chunk");
            assert_eq!(l1, l2);
            assert_eq!(l1, l3);
            assert_ne!(l1, l_base, "active cartridge must move logits");

            // Compare against baked BF16 --edit (with forced routes so BF16 weight quantization doesn't flip a boundary route)
            let baked = bake_adapter_to_edit(st, &act);
            let mut rf_baked = Reference::new(Weights::with_edit(st, cfg.clone(), &baked).unwrap(), false);
            rf_baked.force_routes = routes.to_map(None);
            let (_, l_baked) = run_chunks(&rf_baked, &[20]);
            let diff_l2: f32 = l1.iter().zip(&l_baked).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
            let move_l2: f32 = l1.iter().zip(&l_base).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
            assert!(move_l2 > 1.0, "cartridge move too small: {move_l2}");
            assert!(
                diff_l2 < 0.1 * move_l2,
                "runtime low-rank vs baked BF16 edit diverged: diff_l2={diff_l2}, move_l2={move_l2}"
            );

            // 4. Each of the 12 target families individually:
            //    (a) moves logits vs base on the real weights,
            //    (b) with W_base replaced by 0 and rank-1 integer/dyadic A, B (so B@A is exact in BF16),
            //        runtime side-path matches baked --edit to < 1e-4 across all 20 positions!
            let full_l = (0..cfg.n_layers).find(|&l| !cfg.local[l]).unwrap();
            let core_l = cfg.core_start;
            let individual: [(usize, Target); 12] = [
                (0, Target::AttnWq),
                (0, Target::AttnWk),
                (0, Target::AttnWv),
                (0, Target::AttnWr),
                (0, Target::AttnWo),
                (0, Target::AttnGate),
                (0, Target::AttnSink),
                (full_l, Target::AttnKConvProj),
                (core_l, Target::CtrlDown(CtlSlot::Attn)),
                (core_l, Target::CtrlForget(CtlSlot::K)),
                (core_l, Target::CtrlGain(CtlSlot::Mlp)),
                (core_l, Target::MlpRouter),
            ];
            for (layer, target) in individual {
                // (a) Real weights: moves logits
                let mut single = crate::cartridge::Cartridge {
                    manifest: cart.manifest.clone(),
                    source_path: cart.source_path.clone(),
                    peft_meta: None,
                    base_terms: BTreeMap::from([(
                        (layer, target),
                        cart.base_terms[&(layer, target)].clone(),
                    )]),
                    knobs: BTreeMap::new(),
                    knobs_metadata: vec![],
                    has_tier_b: target.is_tier_b(),
                    n_layers: cfg.n_layers,
                };
                single.manifest.default_knobs.clear();
                let ad1 = single.activate(&BTreeMap::new()).unwrap();
                let mut r1 = Reference::new(Weights::new(st, cfg.clone()).unwrap(), false);
                r1.adapter = Some(ad1);
                let (_, la) = run_chunks(&r1, &[20]);
                let mv = la.iter().zip(&l_base).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(mv > 1e-6, "target {target:?} at layer {layer} did not move logits (mv={mv})");

                // (b) Exact BF16 algebraic equivalence (W_base = 0, rank-1 dyadic A & B -> B@A exact in BF16!)
                let (out_d, in_d) = target.dims(&cfg, layer).unwrap();
                let a_vals: Vec<f32> = (0..in_d).map(|c| if c % 2 == 0 { 0.25 } else { -0.25 }).collect();
                let b_vals: Vec<f32> = (0..out_d).map(|o| if o % 3 == 0 { 0.5 } else { -0.25 }).collect();
                let pair = crate::cartridge::LoraPair {
                    a: crate::cartridge::FactorData::F32(a_vals.clone()),
                    b: crate::cartridge::FactorData::F32(b_vals.clone()),
                    rank: 1,
                    in_dim: in_d,
                    out_dim: out_d,
                    base_scale: 1.0,
                    peft_scale: 1.0,
                };
                let mut exact_cart = single.clone();
                exact_cart.base_terms = BTreeMap::from([((layer, target), vec![pair])]);
                let exact_ad = exact_cart.activate(&BTreeMap::new()).unwrap();

                let tname = target.native_tensor_name(layer);
                let info = st.header.get(&tname).unwrap();
                let zeros_u16 = vec![0u16; info.numel() as usize];
                let zeros_b = vec![0u8; info.nbytes() as usize];
                let zero_edit = super::super::edit::Edit {
                    label: "zero".into(),
                    kind: "weight".into(),
                    spec: std::path::PathBuf::new(),
                    replace: HashMap::from([(
                        tname.clone(),
                        super::super::edit::Replacement {
                            dtype: info.dtype,
                            shape: info.shape.clone(),
                            bytes: Vec::leak(zeros_b),
                            bf16: Some(Vec::leak(zeros_u16)),
                            file: "zero".into(),
                        },
                    )]),
                    gate_delete: BTreeMap::new(),
                    passes: None,
                };
                // Baked: W = 0 + B@A (exact in BF16: every entry is +-0.125 or +-0.0625!)
                let mut baked_u16 = Vec::with_capacity(out_d * in_d);
                for o in 0..out_d {
                    for c in 0..in_d {
                        baked_u16.push(crate::formats::f32_to_bf16(b_vals[o] * a_vals[c]));
                    }
                }
                let baked_b: Vec<u8> = baked_u16.iter().flat_map(|x| x.to_le_bytes()).collect();
                let baked_edit = super::super::edit::Edit {
                    label: "exact_baked".into(),
                    kind: "weight".into(),
                    spec: std::path::PathBuf::new(),
                    replace: HashMap::from([(
                        tname,
                        super::super::edit::Replacement {
                            dtype: info.dtype,
                            shape: info.shape.clone(),
                            bytes: Vec::leak(baked_b),
                            bf16: Some(Vec::leak(baked_u16)),
                            file: "exact_baked".into(),
                        },
                    )]),
                    gate_delete: BTreeMap::new(),
                    passes: None,
                };
                let mut r_rt = Reference::new(Weights::with_edit(st, cfg.clone(), &zero_edit).unwrap(), false);
                r_rt.route_log = Some(Mutex::new(Routes::default()));
                r_rt.adapter = Some(exact_ad);
                let (_, l_rt) = run_chunks(&r_rt, &[20]);
                let rt_routes = r_rt.route_log.take().unwrap().into_inner().unwrap();

                let mut r_bk = Reference::new(Weights::with_edit(st, cfg.clone(), &baked_edit).unwrap(), false);
                r_bk.force_routes = rt_routes.to_map(None);
                let (_, l_bk) = run_chunks(&r_bk, &[20]);
                let exact_diff = l_rt.iter().zip(&l_bk).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                assert!(
                    exact_diff < 1e-4,
                    "target {target:?} at layer {layer}: exact runtime vs baked max_diff={exact_diff}"
                );
            }
        });
    }
}
