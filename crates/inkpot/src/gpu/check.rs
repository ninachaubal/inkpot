//! Kernel by kernel against the CPU reference (DESIGN.md Rulers 1). After a
//! token, every kernel's inputs are read back from the arena (nothing in it is overwritten within a
//! token) and the reference's own op (`reference::ops`, `Reference::gate`, …) is run on those same
//! inputs; its result is compared with the kernel's output. Because the inputs are the GPU's, a
//! difference is that kernel's alone, not drift from the kernels before it.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use super::engine::{Engine, Session};
use crate::reference::forward::Reference;
use crate::reference::ops::{
    KvCache, attention, bias_table, depth_mix, dynamic_conv, l2_clip, matmul, matmul_expert, rms_unweighted, rms_weighted,
    route, route_forced, short_conv, sigmoid, softcapped_swiglu,
};
use crate::reference::weights::{ExpertFormat, KvConv};

/// |gpu − cpu| over a kernel's output.
#[derive(Clone, Copy, Debug, Default)]
pub struct Diff {
    pub max_abs: f64,
    /// max |cpu|: the scale `max_abs` is relative to.
    pub max_ref: f64,
    /// ‖gpu − cpu‖₂ / ‖cpu‖₂.
    pub rel_l2: f64,
    pub n: usize,
}

pub fn diff(gpu: &[f32], cpu: &[f32]) -> Diff {
    assert_eq!(gpu.len(), cpu.len(), "a check compares outputs of different lengths");
    let (mut ma, mut mr, mut dd, mut rr) = (0f64, 0f64, 0f64, 0f64);
    for (&g, &c) in gpu.iter().zip(cpu) {
        let (g, c) = (g as f64, c as f64);
        let e = (g - c).abs();
        ma = if e.is_nan() { f64::INFINITY } else { ma.max(e) };
        mr = mr.max(c.abs());
        dd += (g - c) * (g - c);
        rr += c * c;
    }
    Diff { max_abs: ma, max_ref: mr, rel_l2: if rr > 0.0 { (dd / rr).sqrt() } else if dd > 0.0 { f64::INFINITY } else { 0.0 }, n: gpu.len() }
}

#[derive(Default)]
struct Agg {
    visits: usize,
    worst_abs: f64,
    worst_abs_ref: f64,
    worst_abs_visit: Option<usize>,
    worst_rel_max: f64,
    worst_rel_l2: f64,
    worst_rel_l2_visit: Option<usize>,
}

#[derive(Default)]
pub struct Checks {
    agg: BTreeMap<(String, String), Agg>,
    rows: Vec<Value>,
    /// Exact checks (routing ids, argmax): (name, visit, equal, detail).
    exact: Vec<Value>,
}

impl Checks {
    fn add(&mut self, kernel: &str, kind: &str, visit: Option<usize>, gpu: &[f32], cpu: &[f32]) -> Diff {
        let d = diff(gpu, cpu);
        let a = self.agg.entry((kernel.to_string(), kind.to_string())).or_default();
        a.visits += 1;
        if d.max_abs > a.worst_abs || a.worst_abs_visit.is_none() {
            a.worst_abs = d.max_abs;
            a.worst_abs_ref = d.max_ref;
            a.worst_abs_visit = visit;
        }
        a.worst_rel_max = a.worst_rel_max.max(if d.max_ref > 0.0 { d.max_abs / d.max_ref } else { d.max_abs });
        if d.rel_l2 > a.worst_rel_l2 || a.worst_rel_l2_visit.is_none() {
            a.worst_rel_l2 = d.rel_l2;
            a.worst_rel_l2_visit = visit;
        }
        self.rows.push(json!({"kernel": kernel, "kind": kind, "visit": visit.map(|v| v + 1), "max_abs": d.max_abs,
            "max_ref": d.max_ref, "rel_l2": d.rel_l2, "n": d.n}));
        d
    }

    fn exact(&mut self, name: &str, visit: Option<usize>, equal: bool, detail: Value) {
        self.exact.push(json!({"check": name, "visit": visit.map(|v| v + 1), "equal": equal, "detail": detail}));
    }

    pub fn to_json(&self) -> Value {
        let kernels: Vec<Value> = self
            .agg
            .iter()
            .map(|((k, kind), a)| {
                json!({"kernel": k, "kind": kind, "checked": a.visits, "max_abs": a.worst_abs, "max_ref_at_max_abs": a.worst_abs_ref,
                    "max_abs_visit": a.worst_abs_visit.map(|v| v + 1), "max_rel": a.worst_rel_max, "max_rel_l2": a.worst_rel_l2,
                    "max_rel_l2_visit": a.worst_rel_l2_visit.map(|v| v + 1)})
            })
            .collect();
        let exact_ok = self.exact.iter().filter(|e| e["equal"].as_bool() == Some(true)).count();
        json!({"kernels": kernels, "exact_checks": self.exact.len(), "exact_equal": exact_ok, "exact": self.exact, "per_visit": self.rows})
    }

    /// (kernel, kind, worst rel_l2) for a summary print.
    pub fn summary(&self) -> Vec<(String, String, f64, f64, f64)> {
        self.agg.iter().map(|((k, kind), a)| (k.clone(), kind.clone(), a.worst_abs, a.worst_rel_max, a.worst_rel_l2)).collect()
    }

    pub fn exact_failures(&self) -> usize {
        self.exact.iter().filter(|e| e["equal"].as_bool() != Some(true)).count()
    }
}

/// Check every kernel of the token just run (at position `s.pos − 1`, token `token`), and the head
/// if it ran.
pub fn check_token(eng: &Engine, rf: &Reference, s: &Session, token: u32, head: bool) -> Result<Checks, String> {
    let c = &eng.cfg;
    let d = c.hidden;
    let pos = s.pos.checked_sub(1).ok_or("no token has run")?;
    let par = pos % 2;
    let e4 = crate::formats::e4m3_table();
    let rd = |off: u32, n: usize| eng.read(off, n).to_vec();
    let mut ck = Checks::default();
    let pl = &eng.plan;
    ck.add("embedding", "", None, &rd(pl.emb, d), &rf.embed(&[token]));
    for p in &pl.partials {
        ck.add("rms (bank partial)", "", Some(p.before), &rd(p.dst, d), &rms_unweighted(&rd(p.src, d), d, c.eps));
    }
    for (vi, vs) in pl.visits.iter().enumerate() {
        let l = &rf.w.layers[vs.layer];
        let v = Some(vi);
        let kind = if vs.sliding { "sliding" } else { "full" };
        let fmt = match l.w13.format {
            ExpertFormat::Nvfp4 => "NVFP4",
            ExpertFormat::Mxfp8 => "MXFP8",
        };
        let (hq, hkv, hd) = c.attn_dims(vs.layer);
        let kvd = hkv * hd;
        let rl = c.rel_len(vs.layer);
        let window = vs.sliding.then_some(c.window);

        let h_in = rd(vs.h_in, d);
        let n_in = rd(vs.n_in, d);
        ck.add("rms (visit input)", "", v, &n_in, &rms_unweighted(&h_in, d, c.eps));
        let blocks: Vec<Vec<f32>> = vs.blocks.iter().map(|&b| rd(b, d)).collect();
        if let Some(att) = vs.att {
            let nq = if vs.sliding { 1 } else { 3 };
            let mut src: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
            src.push(&n_in);
            let q = l.attn_query.as_ref().ok_or("a depth-mix slot on a layer without queries")?;
            ck.add("depth mix (attention input)", kind, v, &rd(att, nq * d), &depth_mix(&src, q, 1, d));
        }
        let bases: Vec<Vec<f32>> = match (vs.att, vs.sliding) {
            (None, _) => vec![h_in.clone(); 3],
            (Some(x), true) => vec![rd(x, d); 3],
            (Some(x), false) => (0..3).map(|j| rd(x + (j * d) as u32, d)).collect(),
        };
        let msg = vs.msgs.as_ref().map(|m| rd(m.m, 4 * d));
        if let (Some(m), Some(msg)) = (&vs.msgs, &msg) {
            let bank: Vec<Vec<f32>> = m.bank.iter().map(|&b| rd(b, d)).collect();
            let src: Vec<&[f32]> = bank.iter().map(Vec::as_slice).collect();
            ck.add("depth mix (messages)", "", v, msg, &depth_mix(&src, &rf.w.message_queries[m.core], 1, d));
            let ctl = l.controllers.as_ref().ok_or("messages on a layer without controllers")?;
            for j in 0..3 {
                let cs = &vs.ctl[j];
                let cat = rd(cs.cat, 2 * d);
                ck.add("controller down (rank 64)", "", v, &rd(cs.s, c.gate_rank), &matmul(&ctl[j].down, &cat, 1));
                ck.add("controller (q, k, v)", kind, v, &rd(cs.out, d), &rf.gate(&ctl[j], &bases[j], &msg[j * d..(j + 1) * d]));
            }
        }
        // The attention input norms.
        let s_in: Vec<Vec<f32>> = vs.s.iter().map(|&x| rd(x, d)).collect();
        let outs = [vs.xq, vs.xk, vs.xv];
        let n_norms = if vs.sliding && vs.msgs.is_none() { 1 } else { 3 };
        for j in 0..n_norms {
            let w = if vs.sliding { &l.input_norms[0] } else { &l.input_norms[j] };
            ck.add("attention input norm", kind, v, &rd(outs[j], d), &rms_weighted(&s_in[j], w, c.eps, false, false));
        }
        let (xq, xk, xv) = (rd(vs.xq, d), rd(vs.xk, d), rd(vs.xv, d));
        // The projections (BF16 in place).
        ck.add("q projection", kind, v, &rd(vs.q, hq * hd), &matmul(&l.wq, &xq, 1));
        ck.add("r projection", kind, v, &rd(vs.r, hq * c.d_rel), &matmul(&l.wr, &xq, 1));
        ck.add("gate projection", kind, v, &rd(vs.gate, hq * hd), &matmul(&l.wgate, &xq, 1));
        ck.add("sink projection", kind, v, &rd(vs.sinks, hq), &matmul(&l.wsink, &xq, 1));
        let k_raw = rd(vs.k, kvd);
        let v_raw = rd(vs.v, kvd);
        ck.add("k projection", kind, v, &k_raw, &matmul(&l.wk, &xk, 1));
        ck.add("v projection", kind, v, &v_raw, &matmul(&l.wv, &xv, 1));
        // The k and v convolutions, from the state this token read; and the state it wrote.
        for (j, conv, raw, src, dynw, out) in [(0, &l.k_conv, &k_raw, &xk, vs.dynk, vs.kconv), (1, &l.v_conv, &v_raw, &xv, vs.dynv, vs.vconv)] {
            let name = if j == 0 { "k convolution" } else { "v convolution" };
            let mut st = s.conv_state(vi, j, par).to_vec();
            match conv {
                KvConv::Static(w) => {
                    let y = short_conv(raw, &mut st, w, kvd, c.conv_k, false);
                    ck.add(name, "static (sliding)", v, &rd(out, kvd), &y);
                }
                KvConv::Dynamic { static_w, proj } => {
                    let dg = rd(dynw, hkv * c.conv_k);
                    ck.add("dynamic-conv taps projection", "full", v, &dg, &matmul(proj, src, 1));
                    let y = dynamic_conv(raw, &dg, &mut st, static_w, kvd, c.conv_k, hkv, false);
                    ck.add(name, "dynamic (full)", v, &rd(out, kvd), &y);
                }
            }
            ck.add("convolution state", "k, v", v, s.conv_state(vi, j, 1 - par), &st);
        }
        // Clips, the value norm, τ; k and v as written to the KV ring.
        let tau = if vs.sliding { 1.0 } else { rf.tau(pos) };
        let mut q = rd(vs.q, hq * hd);
        l2_clip(&mut q, hd, Some(&l.q_clip), c.qk_clip, false);
        let mut r = rd(vs.r, hq * c.d_rel);
        l2_clip(&mut r, c.d_rel, Some(&l.rel_clip), c.rel_clip, false);
        if !vs.sliding {
            q.iter_mut().for_each(|x| *x *= tau);
            r.iter_mut().for_each(|x| *x *= tau);
        }
        ck.add("q clip (and τ)", kind, v, &rd(vs.qc, hq * hd), &q);
        ck.add("r clip (and τ)", kind, v, &rd(vs.rc, hq * c.d_rel), &r);
        let mut k = rd(vs.kconv, kvd);
        l2_clip(&mut k, hd, None, c.qk_clip, false);
        let (kg, vg) = s.kv_row(vi, pos);
        ck.add("k clip (into the KV cache)", kind, v, &kg, &k);
        ck.add("v norm (into the KV cache)", kind, v, &vg, &rms_unweighted(&rd(vs.vconv, kvd), hd, c.eps));
        // The relative bias, attention over the GPU's own cache, the gate, o.
        let rc = rd(vs.rc, hq * c.d_rel);
        let bias = rd(vs.bias, hq * rl);
        ck.add("relative bias table", kind, v, &bias, &bias_table(&rc, &l.rel_proj.to_f32(), c.d_rel, rl, false));
        let lo = window.map_or(0, |w| (pos + 1).saturating_sub(w));
        let mut kv = KvCache::new(kvd, None);
        kv.first = lo;
        for j in lo..=pos {
            let (kj, vj) = s.kv_row(vi, j);
            kv.append(&kj, &vj);
        }
        let sinks = rd(vs.sinks, hq);
        let att = rd(vs.attn, hq * hd);
        ck.add("attention (scores, softmax with sink, values)", kind, v, &att, &attention(&rd(vs.qc, hq * hd), &kv, &bias, &sinks, pos, hq, hkv, hd, rl, window, false, None));
        let gate = rd(vs.gate, hq * hd);
        let gated: Vec<f32> = att.iter().zip(&gate).map(|(a, g)| a * sigmoid(*g)).collect();
        let gated_g = rd(vs.gated, hq * hd);
        ck.add("attention output gate", kind, v, &gated_g, &gated);
        let o = rd(vs.o, d);
        ck.add("o projection", kind, v, &o, &matmul(&l.wo, &gated_g, 1));
        let mut st = s.conv_state(vi, 2, par).to_vec();
        let oc = rd(vs.oconv, d);
        ck.add("post-attention convolution", "", v, &oc, &short_conv(&o, &mut st, &l.attn_post_conv, d, c.conv_k, false));
        ck.add("convolution state", "after attention, after MoE", v, s.conv_state(vi, 2, 1 - par), &st);
        let resid = rd(vs.resid, d);
        if !vs.boundary {
            ck.add("residual add", "", v, &resid, &h_in.iter().zip(&oc).map(|(a, b)| a + b).collect::<Vec<f32>>());
        }
        // The MLP input.
        let n2 = rd(vs.n2, d);
        ck.add("rms (residual)", "", v, &n2, &rms_unweighted(&resid, d, c.eps));
        let blocks_after: Vec<Vec<f32>> = vs.blocks_after.iter().map(|&b| rd(b, d)).collect();
        let mut src: Vec<&[f32]> = blocks_after.iter().map(Vec::as_slice).collect();
        src.push(&n2);
        let mixm = rd(vs.mixm, d);
        ck.add("depth mix (MLP input)", "", v, &mixm, &depth_mix(&src, &l.mlp_query, 1, d));
        if let (Some(cs), Some(msg)) = (&vs.mlp_ctl, &msg) {
            let ctl = l.controllers.as_ref().ok_or("messages on a layer without controllers")?;
            ck.add("controller down (rank 64)", "", v, &rd(cs.s, c.gate_rank), &matmul(&ctl[3].down, &rd(cs.cat, 2 * d), 1));
            ck.add("controller (mlp)", "", v, &rd(cs.out, d), &rf.gate(&ctl[3], &mixm, &msg[3 * d..]));
        }
        let x = rd(vs.x, d);
        ck.add("MLP norm", "", v, &x, &rms_weighted(&rd(vs.mlp_in, d), &l.mlp_norm, c.eps, false, false));
        // The router and the routing.
        let logits = rd(vs.logits, c.n_experts);
        ck.add("router logits (f32)", "", v, &logits, &matmul(&l.router, &x, 1));
        let ids = eng.chosen(vi);
        let wts = rd(vs.wts, c.top_k);
        let want = match s.forced.get(&(vi, pos)) {
            Some(f) => route_forced(&logits, f, c.route_scale),
            None => route(&logits, &l.router_bias, c.top_k, c.route_scale),
        };
        let want_ids: Vec<usize> = want.iter().map(|x| x.0).collect();
        let want_w: Vec<f32> = want.iter().map(|x| x.1).collect();
        ck.exact("routing: the experts (rank order)", v, ids == want_ids, json!({"gpu": ids, "reference": want_ids}));
        ck.add("routing weights", "", v, &wts, &want_w);
        // The experts, decoded in the kernels; their activation; the combination.
        let (inter, k8) = (c.intermediate, c.top_k);
        let gu = rd(vs.gu, k8 * 2 * inter);
        let act = rd(vs.act, k8 * inter);
        let down = rd(vs.down, k8 * d);
        for (slot, &e) in ids.iter().enumerate() {
            let g = &gu[slot * 2 * inter..(slot + 1) * 2 * inter];
            ck.add("experts w13 (gate, up)", fmt, v, g, &matmul_expert(&l.w13, e, &x, 1, &e4));
            let want_act: Vec<f32> = (0..inter).map(|j| softcapped_swiglu(g[2 * j], g[2 * j + 1], c.gate_softcap, c.up_softcap)).collect();
            let a = &act[slot * inter..(slot + 1) * inter];
            ck.add("experts activation", fmt, v, a, &want_act);
            ck.add("experts w2 (down)", fmt, v, &down[slot * d..(slot + 1) * d], &matmul_expert(&l.w2, e, a, 1, &e4));
        }
        let mut moe = vec![0f32; d];
        for slot in 0..k8 {
            for (o, &x) in moe.iter_mut().zip(&down[slot * d..(slot + 1) * d]) {
                *o += x * wts[slot];
            }
        }
        let moe_g = rd(vs.moe, d);
        ck.add("experts combination", fmt, v, &moe_g, &moe);
        let mut st = s.conv_state(vi, 3, par).to_vec();
        let y = short_conv(&moe_g, &mut st, &l.mlp_post_conv, d, c.conv_k, false);
        let yg = rd(vs.y, d);
        ck.add("post-MoE convolution", "", v, &yg, &y);
        ck.add("convolution state", "after attention, after MoE", v, s.conv_state(vi, 3, 1 - par), &st);
        ck.add("residual add", "", v, &rd(vs.out, d), &resid.iter().zip(&yg).map(|(a, b)| a + b).collect::<Vec<f32>>());
    }
    if head {
        let h = &pl.head;
        let n = rd(h.n, d);
        ck.add("head: rms", "", None, &n, &rms_unweighted(&rd(h.h, d), d, c.eps));
        let blocks: Vec<Vec<f32>> = h.blocks.iter().map(|&b| rd(b, d)).collect();
        let mut src: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
        src.push(&n);
        let f = rd(h.f, d);
        ck.add("head: depth mix", "", None, &f, &depth_mix(&src, &rf.w.final_query, 1, d));
        let y = rd(h.y, d);
        ck.add("head: norm", "", None, &y, &rms_weighted(&f, &rf.w.norm, c.eps, false, false));
        let lg = eng.logits().to_vec();
        let want = rf.logits(&y);
        ck.add("head: unembed and soft cap", "", None, &lg, &want);
        let am = |l: &[f32]| crate::reference::cmd::top2(l).0;
        let gi = eng.read_ints(h.argmax, 1)[0];
        let (ci, cv) = am(&lg);
        ck.exact("head: argmax (GPU kernel vs CPU over the GPU's logits)", None, gi as usize == ci, json!({"gpu": gi, "cpu": ci, "value": cv}));
        let (ri, _) = am(&want);
        ck.exact("head: argmax of the reference's logits", None, ri == ci, json!({"gpu_logits": ci, "reference_logits": ri}));
    }
    Ok(ck)
}
