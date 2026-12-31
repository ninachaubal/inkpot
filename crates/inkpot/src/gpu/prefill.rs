//! Batched prefill (M2): a chunk of positions through each visit at once (shaders/prefill.metal).
//! Each weight is read once per chunk: the dense projections are GEMMs over the chunk's rows, the
//! experts are grouped so each chosen expert's matrices are read once for all the rows that routed
//! to it, attention runs over the chunk and the cached keys, and the head only on the rows whose
//! logits are wanted.
//!
//! The state it leaves is the decode path's, in the decode path's layout: the chunk's keys and
//! values go into the same KV rings (after its attention, from a staging block), and the four
//! short-convolution states into the parity the next position reads. So a session can be prefilled
//! in chunks and then decoded token by token (`Engine::step`), or the other way round.
//!
//! The arena is compact: a slot is a block of `rows` (the chunk, rounded up to 32) rows, and a
//! visit's intermediates share scratch with every other visit's. Only what later visits read is
//! kept: the embedding, the block states, the prelude's output, the bank partials and the stream
//! (two blocks, alternating). Within a visit the attention half and the MoE half share scratch too.

use std::collections::BTreeMap;
use std::ops::Range;
use std::time::Instant;

use super::engine::{ARG_CHUNK, Engine, Group, NONE, RPG, Rec, Session, TPG, rsqrt_div};
use super::weights::{Conv, Ctl, T};
use crate::metal::{self, Buffer, Gpu, Library, Pipeline};
use crate::reference::config::TextConfig;
use crate::reference::weights::ExpertFormat;

/// The off-by-default prefill kernels on the tensor ops (G1, INKPOT_PF_TENSOR), appended to the engine's source.
pub(super) const PF_TENSOR_SOURCE: &str = include_str!("../shaders/pf_tensor.metal");

/// Threads of the matrix kernels (GEMM, experts, attention): four simdgroups.
const GT: usize = 128;
/// The dense GEMM's tile (shaders/prefill.metal pf_gemm_bf16).
const GM: usize = 64;
const GN: usize = 64;
/// An expert tile: rows (assignments) and matrix rows (EM, EN).
const EM: usize = 32;
const EN: usize = 128;
/// Query rows per attention threadgroup (AQ).
const AQ: usize = 32;

pub struct PfKernels {
    embed: Pipeline,
    norm: Pipeline,
    mix: Pipeline,
    gate: Pipeline,
    conv: Pipeline,
    dyn_conv: Pipeline,
    conv_state: Pipeline,
    rows: Pipeline,
    commit: Pipeline,
    route: Pipeline,
    combine: Pipeline,
    group: Pipeline,
    gemm: Pipeline,
    w13_nv: Pipeline,
    w13_mx: Pipeline,
    w2_nv: Pipeline,
    w2_mx: Pipeline,
    attn128: Pipeline,
    attn16: Pipeline,
    // M3: the packed twins (shaders/pack.metal).
    embed_px: Pipeline,
    gemm_px: Pipeline,
    bias16: Pipeline,
    group_par: Pipeline,
    mix_q: Pipeline,
    /// INKPOT_PF_TENSOR (off by default; shaders/pf_tensor.metal): 1 the dense GEMMs on the tensor ops
    /// with relaxed precision, 2 those and the experts' tiles relaxed (both OUTPUT-CHANGING, measurements
    /// for the eval gate), 3 the experts' tiles on the tensor ops at f32 (summation order only); T2: 4, 2's
    /// dense GEMMs and the experts' tiles on 16-bit operands (W exact in BF16, X half), 6, 4 with the dense
    /// GEMMs on half X (both OUTPUT-CHANGING). Under --pack the dense GEMMs read a coded W through px_stage.
    tmm: Option<Pipeline>,
    /// w13 NVFP4, w13 MXFP8, w2 NVFP4, w2 MXFP8 on the tensor ops (modes 2, 3, 4, 6).
    exp_t: Option<[Pipeline; 4]>,
    /// Modes 4 and 6: 32-row w13 tensor kernels (`t4`), used when a chunk has `t <= 32` rows so no expert
    /// tile can exceed 32 assignments (bit-identical to `t8`, avoiding 4 idle simdgroups and a second group pass).
    exp_w13_t4: Option<[Pipeline; 2]>,
    /// Their K step (a matrix's columns must be a multiple of it): 32.
    exp_gk: usize,
    /// Assignments a tile holds and threads a tile (EM, GT; mode 9: 64, 256).
    exp_bm: usize,
    exp_threads: usize,
    /// T2 mode 6: the dense GEMMs on half X (pf_x16 converts it, pf_gemm_tmh multiplies; 1-D grid, M fastest).
    x16: Option<(Pipeline, Pipeline)>,
    /// T2, modes 1 and 2 under --pack: px_stage decodes a coded W back to BF16 into the prefill arena's
    /// staging buffer, and pf_gemm_tmm reads it there (the same bits as the BF16 weights in place).
    stage: Option<Pipeline>,
    /// INKPOT_PF_TENSOR as read ("" when unset), for the logs.
    pub(crate) mode: String,
    /// (pipeline address, name) of each, for the per-kernel profile.
    names: Vec<(usize, &'static str)>,
}

impl PfKernels {
    /// `mode`: INKPOT_PF_TENSOR's value ("" = off).
    pub fn new(gpu: &Gpu, lib: &Library, mode: &str) -> Result<PfKernels, String> {
        let names = std::cell::RefCell::new(Vec::new());
        let p = |n: &'static str, threads: usize| -> Result<Pipeline, String> {
            let pl = gpu.pipeline(lib, n)?;
            names.borrow_mut().push((objc2::rc::Retained::as_ptr(&pl) as *const () as usize, n));
            let (max, width) = metal::pipeline_limits(&pl);
            if width != 32 || max < threads {
                return Err(format!("kernel {n}: simd width {width}, at most {max} threads per group; it needs 32 and {threads}"));
            }
            Ok(pl)
        };
        let mut k = PfKernels {
            embed: p("pf_embed", TPG)?,
            norm: p("pf_rms_norm", TPG)?,
            mix: p("pf_depth_mix", TPG)?,
            gate: p("pf_gate", TPG)?,
            conv: p("pf_conv", TPG)?,
            dyn_conv: p("pf_dyn_conv", TPG)?,
            conv_state: p("pf_conv_state", TPG)?,
            rows: p("pf_rows_op", TPG)?,
            commit: p("pf_kv_commit", TPG)?,
            route: p("pf_route_topk", 32)?,
            combine: p("pf_moe_combine", TPG)?,
            group: p("pf_moe_group", 128)?,
            gemm: p("pf_gemm_bf16", GT)?,
            w13_nv: p("pf_w13_nvfp4", GT)?,
            w13_mx: p("pf_w13_mxfp8", GT)?,
            w2_nv: p("pf_w2_nvfp4", GT)?,
            w2_mx: p("pf_w2_mxfp8", GT)?,
            attn128: p("pf_attention_128", GT)?,
            attn16: p("pf_attention_16", GT)?,
            embed_px: p("pf_embed_px", TPG)?,
            gemm_px: p("pf_gemm_px", GT)?,
            bias16: p("pf_bias16", TPG)?,
            group_par: p("pf_moe_group_par", 1024)?,
            mix_q: p("pf_depth_mix_q", TPG)?,
            tmm: None,
            exp_t: None,
            exp_w13_t4: None,
            stage: None,
            exp_gk: 32,
            exp_bm: EM,
            exp_threads: GT,
            x16: None,
            mode: mode.to_string(),
            names: names.take(),
        };
        let mode = k.mode.clone();
        if !mode.is_empty() {
            let tn = std::cell::RefCell::new(Vec::new());
            let tp = |n: &'static str| -> Result<Pipeline, String> {
                let pl = gpu.pipeline(lib, n)?;
                tn.borrow_mut().push((objc2::rc::Retained::as_ptr(&pl) as *const () as usize, n));
                Ok(pl)
            };
            match mode.as_str() {
                "1" => {
                    k.tmm = Some(tp("pf_gemm_tmm")?);
                    k.stage = Some(tp("px_stage")?);
                }
                "2" => {
                    k.tmm = Some(tp("pf_gemm_tmm")?);
                    k.stage = Some(tp("px_stage")?);
                    k.exp_t = Some([tp("pf_w13_nvfp4_tr")?, tp("pf_w13_mxfp8_tr")?, tp("pf_w2_nvfp4_tr")?, tp("pf_w2_mxfp8_tr")?]);
                }
                "3" => k.exp_t = Some([tp("pf_w13_nvfp4_tx")?, tp("pf_w13_mxfp8_tx")?, tp("pf_w2_nvfp4_tx")?, tp("pf_w2_mxfp8_tx")?]),
                // T2: 4, 2's dense GEMMs (staged under --pack) and the experts' tiles on 16-bit operands (W exact in
                // BF16 with gs on the accumulator, X half; pf_tensor.metal experts_db / experts_xd); 6, 4 with the dense
                // GEMMs on half X over a 1-D grid (pf_x16, pf_gemm_tmh).
                "4" | "6" => {
                    k.tmm = Some(tp("pf_gemm_tmm")?);
                    k.stage = Some(tp("px_stage")?);
                    // w13 on tiles of 64 assignments on 8 simdgroups, w2 on tiles of 32 (the assignments grouped again):
                    // the same bits as 32-row tiles for both (60/60 test dumps), w13 10 % faster.
                    k.exp_t = Some([tp("pf_w13_nvfp4_t8")?, tp("pf_w13_mxfp8_t8")?, tp("pf_w2_nvfp4_t4")?, tp("pf_w2_mxfp8_t4")?]);
                    k.exp_w13_t4 = Some([tp("pf_w13_nvfp4_t4")?, tp("pf_w13_mxfp8_t4")?]);
                    (k.exp_gk, k.exp_bm, k.exp_threads) = (32, 64, 256);
                    if mode == "6" {
                        k.x16 = Some((tp("pf_x16")?, tp("pf_gemm_tmh")?));
                    }
                }
                m => return Err(format!("INKPOT_PF_TENSOR={m}: 1, 2, 3, 4 or 6")),
            }
            k.names.extend(tn.take());
        }
        Ok(k)
    }

    /// Whether the dense GEMMs run on the tensor ops (INKPOT_PF_TENSOR 1 and 2): pf_gemm_tmm reads BF16 W in place.
    pub(crate) fn tensor_gemm(&self) -> bool {
        self.tmm.is_some()
    }

    /// Whether those GEMMs can read a coded W (--pack): through px_stage and the staging buffer.
    pub(crate) fn tensor_gemm_staged(&self) -> bool {
        self.tmm.is_some() && self.stage.is_some()
    }
}

// ---------------------------------------------------------------------------------------------
// Kernel parameters: #[repr(C)], field for field the structs in the shaders (all 4-byte fields).

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedP {
    d: u32,
    tok: u32,
    out: u32,
    eps: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct NormP {
    d: u32,
    eps: f32,
    weighted: u32,
    src: [u32; 4],
    dst: [u32; 4],
    ss: [u32; 4],
    ds: [u32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct MixP {
    n: u32,
    d: u32,
    out: u32,
    ostride: u32,
    scale: f32,
    src: [u32; 8],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct GateP {
    d: u32,
    rows: u32,
    x: u32,
    xs: u32,
    m: u32,
    ms: u32,
    f: u32,
    g: u32,
    out: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct ConvP {
    c: u32,
    rows: u32,
    x: u32,
    y: u32,
    s_in: u32,
    resid: u32,
    sum: u32,
    has_resid: u32,
    div: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct DynP {
    c: u32,
    heads: u32,
    rows: u32,
    x: u32,
    dynw: u32,
    y: u32,
    s_in: u32,
    div: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct StateP {
    c: u32,
    rows: u32,
    x: u32,
    s_in: u32,
    s_out: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct RowsP {
    rows: u32,
    d: u32,
    heads: u32,
    src: u32,
    dst: u32,
    mode: u32,
    has_scale: u32,
    tau: u32,
    kv_round: u32,
    thr: f32,
    eps: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CommitP {
    kvd: u32,
    rows: u32,
    t0: u32,
    pos0: u32,
    cap: u32,
    kc: u32,
    vc: u32,
    kbase: u32,
    vbase: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct RouteP {
    ne: u32,
    k: u32,
    logits: u32,
    wts: u32,
    ids: u32,
    forced: u32,
    route_scale: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CombP {
    d: u32,
    k: u32,
    rows: u32,
    down: u32,
    wts: u32,
    out: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct GroupP {
    n: u32,
    ne: u32,
    bm: u32,
    ids: u32,
    list: u32,
    tiles: u32,
    ntiles_at: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct GemmP {
    m: u32,
    n: u32,
    k: u32,
    x: u32,
    ldx: u32,
    y: u32,
    ldy: u32,
    cap: f32,
}
/// pf_gemm_px's: the GEMM's, and the coded matrix's segment.
#[repr(C)]
#[derive(Clone, Copy)]
struct GemmPx {
    g: GemmP,
    seg: u32,
}
/// pf_x16's (shaders/pf_tensor.metal, T2 mode 6).
#[repr(C)]
#[derive(Clone, Copy)]
struct X16P {
    m: u32,
    k: u32,
    x: u32,
    ldx: u32,
}
/// px_stage's (shaders/pf_tensor.metal): rows row0.. of a coded rows' × cols matrix in segments of seg.
#[repr(C)]
#[derive(Clone, Copy)]
struct StageP {
    rows: u32,
    cols: u32,
    seg: u32,
    row0: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct ExpP {
    rows: u32,
    cols: u32,
    inter: u32,
    k: u32,
    x: u32,
    act: u32,
    down: u32,
    list: u32,
    tiles: u32,
    ntiles_at: u32,
    gc: f32,
    uc: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct AttnP {
    heads: u32,
    group: u32,
    kvd: u32,
    r_len: u32,
    window: u32,
    rows: u32,
    pos0: u32,
    cap: u32,
    q: u32,
    bias: u32,
    sinks: u32,
    gate: u32,
    gated: u32,
    kc: u32,
    vc: u32,
    kbase: u32,
    vbase: u32,
    scale: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct ArgP {
    n: u32,
    src: u32,
    chunk: u32,
    pv: u32,
    pi: u32,
    out: u32,
    outv: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct BiasP {
    heads: u32,
    drel: u32,
    r_len: u32,
    r: u32,
    out: u32,
}

// ---------------------------------------------------------------------------------------------
// The plan.

/// A controller's blocks: [rms(x), rms(m)] (2d), down (rank), forget, gain, out.
#[derive(Clone, Debug)]
pub struct PfCtl {
    pub cat: u32,
    pub s: u32,
    pub f: u32,
    pub g: u32,
    pub out: u32,
}

/// One visit's blocks (offsets of `rows`-row blocks in the prefill arena; `ids`/`forced` in its
/// integer buffer, rows × top_k each).
#[derive(Clone, Debug)]
pub struct PfVisit {
    pub layer: usize,
    pub pass: usize,
    pub sliding: bool,
    pub boundary: bool,
    pub h_in: u32,
    pub blocks: Vec<u32>,
    pub blocks_after: Vec<u32>,
    pub n_in: u32,
    pub att: Option<u32>,
    /// Passes 2..: the bank's sources, the four messages (rows × 4d) and the core layer's index.
    pub msgs: Option<(Vec<u32>, u32, usize)>,
    pub ctl: Vec<PfCtl>,
    pub mlp_ctl: Option<PfCtl>,
    /// The attention norms' inputs: (offset, row stride).
    pub s: [(u32, u32); 3],
    pub xq: u32,
    pub xk: u32,
    pub xv: u32,
    pub q: u32,
    pub r: u32,
    pub gate: u32,
    pub sinks: u32,
    pub k: u32,
    pub v: u32,
    pub dynk: u32,
    pub dynv: u32,
    pub kconv: u32,
    pub vconv: u32,
    pub qc: u32,
    pub rc: u32,
    /// The chunk's keys (after the clip) and values (after the norm), committed to the ring after
    /// attention.
    pub kc: u32,
    pub vc: u32,
    pub bias: u32,
    pub gated: u32,
    pub o: u32,
    pub oconv: u32,
    pub resid: u32,
    pub n2: u32,
    pub mixm: u32,
    pub mlp_in: u32,
    pub x: u32,
    pub logits: u32,
    pub wts: u32,
    pub act: u32,
    pub down: u32,
    pub moe: u32,
    pub y: u32,
    pub out: u32,
    pub ids: u32,
    pub forced: u32,
}

#[derive(Clone, Debug)]
pub struct PfHead {
    /// Rows the head can run on in one chunk.
    pub rows: usize,
    pub n: u32,
    pub f: u32,
    pub y: u32,
    pub logits: u32,
    /// Row stride of the logits (the unpadded vocabulary, rounded up to 4).
    pub ld: usize,
    pub pv: u32,
    pub pi: u32,
    pub parts: usize,
    pub argmax: u32,
    pub argmax_v: u32,
}

#[derive(Clone, Debug)]
pub struct PfPlan {
    /// Positions a chunk holds, and the rows a block has (the chunk rounded up to 32).
    pub chunk: usize,
    pub rows: usize,
    pub tokens: u32,
    pub emb: u32,
    pub tau: u32,
    pub visits: Vec<PfVisit>,
    /// Before visit `.0`: partial `.2` = rms(`.1`).
    pub partials: Vec<(usize, u32, u32)>,
    pub head_h: u32,
    pub head_blocks: Vec<u32>,
    pub head: PfHead,
    /// P1: scratch buffer for low-rank side-paths `A @ x` (`rows * LORA_MAX_RANK` floats).
    pub lora_tmp: u32,
    pub list: u32,
    pub tiles: u32,
    pub ntiles: u32,
    pub max_tiles: usize,
    pub arena_floats: usize,
    pub persistent_floats: usize,
    pub ints: usize,
}

/// Two bump allocators: blocks kept for the whole chunk from 0, and scratch from `s0`.
struct Two {
    rows: usize,
    p: usize,
    s0: usize,
    s: usize,
    smax: usize,
}

impl Two {
    fn size(&self, n: usize, rows: usize) -> usize {
        (rows * n).div_ceil(4) * 4
    }
    fn per(&mut self, n: usize) -> u32 {
        self.per_rows(n, self.rows)
    }
    fn per_rows(&mut self, n: usize, rows: usize) -> u32 {
        let o = self.p;
        self.p += self.size(n, rows);
        u32::try_from(o).expect("the prefill arena outgrew u32 offsets")
    }
    fn tmp(&mut self, n: usize) -> u32 {
        let o = self.s;
        self.s += self.size(n, self.rows);
        self.smax = self.smax.max(self.s);
        u32::try_from(o).expect("the prefill arena outgrew u32 offsets")
    }
}

impl PfPlan {
    /// The plan for chunks of up to `chunk` positions, with the head on up to `head_rows` rows.
    pub fn new(c: &TextConfig, chunk: usize, head_rows: usize) -> PfPlan {
        let first = Self::walk(c, chunk, head_rows, 0);
        Self::walk(c, chunk, head_rows, first.persistent_floats)
    }

    fn walk(c: &TextConfig, chunk: usize, head_rows: usize, s0: usize) -> PfPlan {
        let d = c.hidden;
        let rows = chunk.div_ceil(AQ) * AQ;
        let mut a = Two { rows, p: 0, s0, s: s0, smax: s0 };
        let mut ints = 0usize;
        let mut take_ints = |n: usize| {
            let o = ints;
            ints += n;
            o as u32
        };
        let tokens = take_ints(rows);
        let emb = a.per(d);
        let tau = a.per(1);
        let stream = [a.per(d), a.per(d)];
        let prelude_out = a.per(d);
        let kk = c.top_k;
        let mut visits = Vec::new();
        let mut partials = Vec::new();
        let n_visits = c.visits().len();
        let ids_base = take_ints(2 * n_visits * rows * kk);
        let mut visit = |a: &mut Two, layer: usize, pass: usize, h_in: u32, blocks: &mut Vec<u32>, bank: Option<(Vec<u32>, usize)>, last_prelude: bool| -> u32 {
            let vi = visits.len();
            a.s = a.s0;
            let sliding = c.local[layer];
            let (hq, hkv, hd) = c.attn_dims(layer);
            let kvd = hkv * hd;
            let r_len = c.rel_len(layer);
            let boundary = layer % c.block == 0;
            let blocks_before = blocks.clone();
            // Live through the visit: the messages, o, the post-attention conv and the residual.
            let msgs = bank.map(|(b, core)| (b, a.tmp(4 * d), core));
            let o = a.tmp(d);
            let oconv = a.tmp(d);
            let resid = if boundary { oconv } else { a.tmp(d) };
            let n_in = if boundary { a.per(d) } else { a.tmp(d) };
            let live = a.s;
            // The attention half.
            let nq = if sliding { 1 } else { 3 };
            let att = (layer > 0).then(|| a.tmp(nq * d));
            let du = d as u32;
            let bases = match (att, sliding) {
                (None, _) => [(h_in, du); 3],
                (Some(x), true) => [(x, du); 3],
                (Some(x), false) => [(x, 3 * du), (x + du, 3 * du), (x + 2 * du, 3 * du)],
            };
            let ctl_slots = |a: &mut Two| PfCtl { cat: a.tmp(2 * d), s: a.tmp(c.gate_rank), f: a.tmp(d), g: a.tmp(d), out: a.tmp(d) };
            let (ctl, s) = if msgs.is_some() {
                let ctl: Vec<PfCtl> = (0..3).map(|_| ctl_slots(a)).collect();
                let s = [(ctl[0].out, du), (ctl[1].out, du), (ctl[2].out, du)];
                (ctl, s)
            } else {
                (vec![], bases)
            };
            let xq = a.tmp(d);
            let (xk, xv) = if sliding && msgs.is_none() { (xq, xq) } else { (a.tmp(d), a.tmp(d)) };
            let q = a.tmp(hq * hd);
            let r = a.tmp(hq * c.d_rel);
            let gate = a.tmp(hq * hd);
            let sinks = a.tmp(hq);
            let k = a.tmp(kvd);
            let v = a.tmp(kvd);
            let (dynk, dynv) = if sliding { (NONE, NONE) } else { (a.tmp(hkv * c.conv_k), a.tmp(hkv * c.conv_k)) };
            let kconv = a.tmp(kvd);
            let vconv = a.tmp(kvd);
            let qc = a.tmp(hq * hd);
            let rc = a.tmp(hq * c.d_rel);
            let kc = a.tmp(kvd);
            let vc = a.tmp(kvd);
            let bias = a.tmp(hq * r_len);
            let gated = a.tmp(hq * hd);
            if boundary {
                blocks.push(n_in);
            }
            let blocks_after = blocks.clone();
            // The MoE half reuses the attention half's scratch.
            a.s = live;
            let n2 = a.tmp(d);
            let mixm = a.tmp(d);
            let mlp_ctl = msgs.as_ref().map(|_| ctl_slots(a));
            let mlp_in = mlp_ctl.as_ref().map_or(mixm, |m| m.out);
            let x = a.tmp(d);
            let logits = a.tmp(c.n_experts);
            let wts = a.tmp(kk);
            let act = a.tmp(kk * c.intermediate);
            let down = a.tmp(kk * d);
            let moe = a.tmp(d);
            let y = a.tmp(d);
            let out = if last_prelude {
                prelude_out
            } else if h_in == stream[0] {
                stream[1]
            } else {
                stream[0]
            };
            let ids = ids_base + (2 * vi * rows * kk) as u32;
            let forced = ids + (rows * kk) as u32;
            visits.push(PfVisit {
                layer, pass, sliding, boundary, h_in, blocks: blocks_before, blocks_after, n_in, att, msgs, ctl, mlp_ctl, s, xq, xk, xv,
                q, r, gate, sinks, k, v, dynk, dynv, kconv, vconv, qc, rc, kc, vc, bias, gated, o, oconv, resid, n2, mixm, mlp_in, x,
                logits, wts, act, down, moe, y, out, ids, forced,
            });
            out
        };
        let mut blocks: Vec<u32> = Vec::new();
        let mut h = emb;
        for layer in 0..c.core_start {
            h = visit(&mut a, layer, 0, h, &mut blocks, None, layer + 1 == c.core_start);
        }
        let prelude = (h, blocks.clone());
        let mut vi = c.core_start;
        for pass in 0..c.passes {
            let bank = (pass > 0).then(|| {
                let b = blocks[prelude.1.len() + 1..].to_vec();
                let dst = a.per(d);
                partials.push((vi, h, dst));
                (b, dst)
            });
            if pass > 0 {
                (h, blocks) = prelude.clone();
            }
            for (i, layer) in (c.core_start..c.core_end).enumerate() {
                let b = bank.as_ref().map(|(b, partial)| {
                    let mut src = b.clone();
                    src.push(*partial);
                    (src, i)
                });
                h = visit(&mut a, layer, pass, h, &mut blocks, b, false);
                vi += 1;
            }
        }
        for layer in c.core_end..c.n_layers {
            h = visit(&mut a, layer, 0, h, &mut blocks, None, false);
        }
        let ld = c.unpadded_vocab.div_ceil(4) * 4;
        let parts = c.unpadded_vocab.div_ceil(ARG_CHUNK);
        let head = PfHead {
            rows: head_rows,
            n: a.per_rows(d, head_rows),
            f: a.per_rows(d, head_rows),
            y: a.per_rows(d, head_rows),
            logits: a.per_rows(ld, head_rows),
            ld,
            pv: a.per_rows(parts, 1),
            pi: take_ints(parts),
            parts,
            argmax: take_ints(4),
            argmax_v: a.per_rows(4, 1),
        };
        let lora_tmp = a.per(super::cartridge::LORA_MAX_RANK);
        let max_tiles = (rows * kk).div_ceil(EM) + c.n_experts;
        let list = take_ints(rows * kk);
        let tiles = take_ints(3 * max_tiles);
        let ntiles = take_ints(4);
        let persistent_floats = a.p;
        // Guarantee taps final-hidden scratch (3 * rows * hidden) fits even for small chunk sizes.
        let taps_scratch = persistent_floats + 3 * ((rows * c.hidden).div_ceil(4) * 4);
        PfPlan {
            chunk,
            rows,
            tokens,
            emb,
            tau,
            visits,
            partials,
            head_h: h,
            head_blocks: blocks,
            head,
            lora_tmp,
            list,
            tiles,
            ntiles,
            max_tiles,
            arena_floats: a.smax.max(taps_scratch),
            persistent_floats,
            ints,
        }
    }
}

/// A prefill arena for chunks of up to `plan.chunk` positions.
pub struct Prefill {
    pub plan: PfPlan,
    pub arena: Buffer,
    pub ints: Buffer,
    /// T2: INKPOT_PF_TENSOR 1 or 2 under --pack, the BF16 staging buffer of the coded dense weights
    /// (`stage_bytes`: the largest one a visit reads; the head goes through it in slices of rows).
    pub stage: Option<Buffer>,
    pub stage_bytes: usize,
    /// T2 mode 6: the half copy of the current GEMM's X (rows × the widest K), and which X it holds: (offset,
    /// row stride, rows, K, the recorder's dispatch count after the GEMM that used it). Valid only for the very
    /// next dispatch, so a GEMM that follows one on the same X uses it again.
    pub x16: Option<Buffer>,
    pub x16_bytes: usize,
    pub x16_at: std::cell::Cell<Option<(u32, usize, usize, usize, usize)>>,
    /// The server's prefillers only: a head of one row (the prompt's last position) by the decode GEMV, not the
    /// GEMM. Off by default, so a row's logits do not depend on how many head rows its chunk has (the GEMV sums
    /// in another order than the GEMM); the server's head is always that one row, so it is consistent.
    pub head_gemv: bool,
}

impl Prefill {
    pub fn bytes(&self) -> usize {
        self.plan.arena_floats * 4 + self.plan.ints * 4 + self.stage_bytes + self.x16_bytes
    }
}

/// What one chunk cost.
#[derive(Clone, Debug, Default)]
pub struct PfStats {
    pub rows: usize,
    pub wall_s: f64,
    pub encode_s: f64,
    pub gpu_s: f64,
    pub command_buffers: usize,
    pub dispatches: usize,
    /// Profile mode: GPU seconds per kernel group.
    pub group_gpu_s: BTreeMap<Group, f64>,
    /// The argmax of the last head row (ties to the lower index) and its logit.
    pub argmax: Option<(u32, f32)>,
    /// Per-kernel profile (INKPOT_PROFILE_KERNELS=1 with profile): GPU seconds and dispatches by name.
    pub kernel_gpu_s: BTreeMap<String, (f64, usize)>,
}

impl Engine<'_> {
    /// A prefill arena for chunks of up to `chunk` positions, the head on up to `head_rows` rows.
    pub fn prefiller(&self, chunk: usize, head_rows: usize) -> Result<Prefill, String> {
        if chunk == 0 || head_rows == 0 {
            return Err("the prefill chunk and its head rows must be at least 1".into());
        }
        let c = &self.cfg;
        for l in 0..c.n_layers {
            let (_, _, hd) = c.attn_dims(l);
            if hd != 128 && hd != 16 {
                return Err(format!("the prefill attention kernel has head sizes 128 and 16, layer {l} has {hd}"));
            }
        }
        let plan = PfPlan::new(c, chunk, head_rows);
        let arena = self.gpu.buffer(plan.arena_floats * 4)?;
        let ints = self.gpu.buffer(plan.ints * 4)?;
        metal::buffer_slice_mut::<f32>(&arena, plan.arena_floats).fill(0.0);
        let stage_bytes = if self.pk.tensor_gemm_staged() && self.pack.is_some() { self.stage_len() } else { 0 };
        let stage = if stage_bytes > 0 { Some(self.gpu.buffer(stage_bytes)?) } else { None };
        // the widest dense K: the controllers' down projection reads [rms(x), rms(m)], 2d
        let x16_bytes = if self.pk.x16.is_some() { plan.rows * (2 * c.hidden).max(c.attn_dims(0).0 * c.attn_dims(0).2).max(4608) * 2 } else { 0 };
        let x16 = if x16_bytes > 0 { Some(self.gpu.buffer(x16_bytes)?) } else { None };
        Ok(Prefill { plan, arena, ints, stage, stage_bytes, x16, x16_bytes, x16_at: std::cell::Cell::new(None), head_gemv: false })
    }

    /// The staging buffer's bytes: the largest coded matrix a visit's GEMMs read, as BF16, and at
    /// least 64 rows of the head's (which is staged in slices of rows).
    fn stage_len(&self) -> usize {
        let w = &self.w;
        let mut ts: Vec<&T> = Vec::new();
        for l in &w.layers {
            ts.extend([&l.wq, &l.wk, &l.wv, &l.wr, &l.wo, &l.wgate, &l.wsink, &l.router]);
            for conv in [&l.k_conv, &l.v_conv] {
                if let Conv::Dynamic { proj, .. } = conv {
                    ts.push(proj);
                }
            }
            if let Some(cs) = &l.controllers {
                for ctl in cs {
                    ts.extend([&ctl.down, &ctl.forget, &ctl.gain]);
                }
            }
        }
        let most = ts.iter().filter_map(|t| t.px).map(|p| p.rows * p.cols * 2).max().unwrap_or(0);
        let head = w.unembed.px.map_or(0, |p| p.cols * 2 * GN);
        most.max(head).div_ceil(16) * 16
    }

    /// Run `tokens` (at most a chunk) at positions `s.pos..` through the 48 visits, leaving the KV
    /// and convolution state as decoding them one by one would; the head (and the argmax of its last
    /// row) on the chunk rows `head`.
    pub fn prefill(&self, pf: &Prefill, s: &mut Session, tokens: &[u32], head: Option<Range<usize>>, profile: bool) -> Result<PfStats, String> {
        self.prefill_with_adapter(pf, s, tokens, head, profile, None)
    }

    /// As `prefill`, with an optional active low-rank character cartridge / live knobs.
    pub fn prefill_with_adapter(
        &self,
        pf: &Prefill,
        s: &mut Session,
        tokens: &[u32],
        head: Option<Range<usize>>,
        profile: bool,
        adapter: Option<&super::cartridge::GpuActiveAdapter>,
    ) -> Result<PfStats, String> {
        let c = &self.cfg;
        let pl = &pf.plan;
        let t = tokens.len();
        if t == 0 || t > pl.chunk {
            return Err(format!("a prefill chunk of {t} positions (the arena holds {})", pl.chunk));
        }
        if s.pos + t > s.max_ctx {
            return Err(format!("positions {}..{} are past the session's {}", s.pos, s.pos + t, s.max_ctx));
        }
        if let Some(h) = &head {
            if h.is_empty() || h.end > t || h.len() > pl.head.rows {
                return Err(format!("head rows {h:?} of a chunk of {t} (at most {} rows)", pl.head.rows));
            }
        }
        let t0 = Instant::now();
        let ints = metal::buffer_slice_mut::<u32>(&pf.ints, pl.ints);
        for (i, &tok) in tokens.iter().enumerate() {
            if tok as usize >= c.vocab {
                return Err(format!("token {tok} is outside the vocabulary"));
            }
            ints[pl.tokens as usize + i] = tok;
        }
        let k = c.top_k;
        for (vi, v) in pl.visits.iter().enumerate() {
            for i in 0..t {
                let f = v.forced as usize + i * k;
                match s.forced.get(&(vi, s.pos + i)) {
                    Some(e) => {
                        if e.len() != k || e.iter().any(|&x| x >= c.n_experts) {
                            return Err(format!("forced routes at visit {vi}, position {}: {e:?}", s.pos + i));
                        }
                        for (j, &x) in e.iter().enumerate() {
                            ints[f + j] = x as u32;
                        }
                    }
                    None => ints[f] = NONE,
                }
            }
        }
        let tau = metal::buffer_slice_mut::<f32>(&pf.arena, pl.tau as usize + t);
        for i in 0..t {
            tau[pl.tau as usize + i] = self.tau(s.pos + i);
        }
        let mut rec = Rec::new(&self.gpu.queue, profile);
        self.pf_encode(&mut rec, pf, s, t, head.clone(), adapter)?;
        let encode_s = t0.elapsed().as_secs_f64();
        let kernels = rec.take_kernels();
        let (times, cbs, dispatches, _, _) = rec.finish()?;
        let mut kernel_gpu_s: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        if kernels.len() == times.len() {
            for (k, t) in kernels.iter().zip(&times) {
                let name = self.pk.names.iter().chain(&self.kernel_names).find(|x| x.0 == *k).map_or("?", |x| x.1);
                let e = kernel_gpu_s.entry(name.to_string()).or_default();
                e.0 += t.1;
                e.1 += 1;
            }
        }
        let mut st = PfStats {
            rows: t,
            wall_s: t0.elapsed().as_secs_f64(),
            encode_s,
            gpu_s: times.iter().map(|x| x.1).sum(),
            command_buffers: cbs,
            dispatches,
            kernel_gpu_s,
            ..Default::default()
        };
        if profile {
            for (g, x) in times {
                *st.group_gpu_s.entry(g).or_default() += x;
            }
        }
        if head.is_some() {
            let i = metal::buffer_slice::<u32>(&pf.ints, pl.ints)[pl.head.argmax as usize];
            st.argmax = Some((i, metal::buffer_slice::<f32>(&pf.arena, pl.arena_floats)[pl.head.argmax_v as usize]));
        }
        s.pos += t;
        Ok(st)
    }

    /// The softcapped logits (unpadded) of head row `i` (0 = the first row of the last chunk's head).
    pub fn pf_logits<'p>(&self, pf: &'p Prefill, i: usize) -> &'p [f32] {
        let h = &pf.plan.head;
        assert!(i < h.rows);
        let o = h.logits as usize + i * h.ld;
        &metal::buffer_slice::<f32>(&pf.arena, o + self.cfg.unpadded_vocab)[o..]
    }

    /// The experts chosen at visit `vi` for chunk row `t` of the last chunk, in rank order.
    pub fn pf_chosen(&self, pf: &Prefill, vi: usize, t: usize) -> Vec<usize> {
        let k = self.cfg.top_k;
        let o = pf.plan.visits[vi].ids as usize + t * k;
        metal::buffer_slice::<u32>(&pf.ints, o + k)[o..].iter().map(|&e| e as usize).collect()
    }

    // -----------------------------------------------------------------------------------------

    #[allow(clippy::type_complexity)]
    fn pf_norm(&self, rec: &mut Rec, pf: &Prefill, jobs: &[(u32, u32, u32, u32, Option<&T>)], rows: usize, group: Group) -> Result<(), String> {
        assert!(!jobs.is_empty() && jobs.len() <= 4);
        let mut p = NormP { d: self.cfg.hidden as u32, eps: self.cfg.eps, weighted: 0, src: [0; 4], dst: [0; 4], ss: [0; 4], ds: [0; 4] };
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &pf.arena, 0)];
        let mut bytes = 0;
        for j in 0..4 {
            match jobs.get(j) {
                Some(&(src, ss, dst, ds, w)) => {
                    (p.src[j], p.ss[j], p.dst[j], p.ds[j]) = (src, ss, dst, ds);
                    match w {
                        Some(t) => {
                            p.weighted |= 1 << j;
                            let (b, o) = self.wb(t);
                            binds.push((2 + j, b, o));
                            bytes += t.bytes;
                        }
                        None => binds.push((2 + j, &self.dummy, 0)),
                    }
                }
                None => binds.push((2 + j, &self.dummy, 0)),
            }
        }
        rec.go2(group, &self.pk.norm, &p, &binds, (jobs.len(), rows), TPG, bytes)
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_mix(&self, rec: &mut Rec, pf: &Prefill, sources: &[u32], queries: &[T], out: u32, rows: usize, group: Group) -> Result<(), String> {
        assert!(!sources.is_empty() && sources.len() <= 8 && !queries.is_empty() && queries.len() <= 4);
        let d = self.cfg.hidden;
        let mut p = MixP { n: sources.len() as u32, d: d as u32, out, ostride: (queries.len() * d) as u32, scale: (d as f32).powf(-0.5), src: [0; 8] };
        p.src[..sources.len()].copy_from_slice(sources);
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &pf.arena, 0)];
        for j in 0..4 {
            let (b, o) = self.wb(&queries[j.min(queries.len() - 1)]);
            binds.push((2 + j, b, o));
        }
        if queries.len() > 1 {
            return rec.go2(group, &self.pk.mix_q, &p, &binds, (1, rows), TPG, queries.iter().map(|q| q.bytes).sum());
        }
        rec.go2(group, &self.pk.mix, &p, &binds, (queries.len(), rows), TPG, queries.iter().map(|q| q.bytes).sum())
    }

    /// Y (m × n, row stride ldy) = X (m × k, row stride ldx) · Wᵀ, W = n × k BF16 in place.
    #[allow(clippy::too_many_arguments)]
    fn pf_gemm(&self, rec: &mut Rec, pf: &Prefill, group: Group, w: &T, n: usize, k: usize, x: (u32, usize), y: (u32, usize), m: usize, cap: f32) -> Result<(), String> {
        self.pf_gemm_bound(rec, pf, group, w, self.wb(w), n, k, x, y, m, cap)
    }

    /// pf_gemm with W's buffer and offset given.
    #[allow(clippy::too_many_arguments)]
    fn pf_gemm_bound(&self, rec: &mut Rec, pf: &Prefill, group: Group, w: &T, (b, o): (&Buffer, usize), n: usize, k: usize, x: (u32, usize), y: (u32, usize), m: usize, cap: f32) -> Result<(), String> {
        assert!(x.0 % 4 == 0 && x.1 % 4 == 0, "gemm input rows must be 16-byte aligned");
        if group == Group::Head && m == 1 && pf.head_gemv {
            let gp = super::engine::GemvP { rows: n as u32, cols: k as u32, x: x.0, y: y.0, cap };
            if let Some(px) = w.px {
                if px.cols == k && px.seg == k && n <= px.rows {
                    let bytes = (px.payload as f64 * n as f64 / px.rows as f64) as usize;
                    return rec.go(group, &self.k.gemv_px, &gp, &[(1, &pf.arena, 0), (2, b, o)], n.div_ceil(8), TPG, bytes);
                }
            } else if k % 8 == 0 && n * k * 2 <= w.bytes {
                return rec.go(group, &self.k.gemv, &gp, &[(1, &pf.arena, 0), (2, b, o)], n.div_ceil(8), TPG, n * k * 2);
            }
        }
        let p = GemmP { m: m as u32, n: n as u32, k: k as u32, x: x.0, ldx: x.1 as u32, y: y.0, ldy: y.1 as u32, cap };
        // T2 mode 6: X as half (converted once for the GEMMs that read it in a row), pf_gemm_tmh on a 1-D grid.
        let x16 = match (&self.pk.x16, &pf.x16) {
            (Some(pl), Some(hb)) if k % 64 == 0 && m * k * 2 <= pf.x16_bytes => Some((pl, hb)),
            _ => None,
        };
        let tmh = |rec: &mut Rec, wb: (&Buffer, usize), ns: usize, y0: u32| -> Result<(), String> {
            let ((cv, gm), hb) = x16.unwrap();
            let key = (x.0, x.1, m, k);
            let fresh = matches!(pf.x16_at.get(), Some(a) if (a.0, a.1, a.2, a.3) == key && a.4 == rec.dispatched());
            if !fresh {
                let cp = X16P { m: m as u32, k: k as u32, x: x.0, ldx: x.1 as u32 };
                rec.go(group, cv, &cp, &[(1, &pf.arena, 0), (2, hb, 0)], (m * k / 4).div_ceil(TPG), TPG, 0)?;
            }
            let ps = GemmP { n: ns as u32, y: y0, ..p };
            rec.go2(group, gm, &ps, &[(1, &pf.arena, 0), (2, wb.0, wb.1), (3, hb, 0)], (m.div_ceil(GM) * ns.div_ceil(GN), 1), GT, 0)?;
            pf.x16_at.set(Some((key.0, key.1, key.2, key.3, rec.dispatched())));
            Ok(())
        };
        if let Some(px) = w.px {
            if let (Some(tmm), Some(stage), Some(sb)) = (&self.pk.tmm, &self.pk.stage, &pf.stage) {
                if k % 32 == 0 && px.cols == k && n <= px.rows && px.seg % 8 == 0 {
                    // T2: W's rows decoded back to BF16 in the staging buffer, a slice of whole 64-row N tiles at a
                    // time, each slice's GEMM on them (its output columns in place): pf_gemm_tmm's bits as on W in place.
                    let step = if n * k * 2 <= pf.stage_bytes { n } else { (pf.stage_bytes / (k * 2)) / GN * GN };
                    if step == 0 {
                        return Err(format!("pf_gemm: a staging buffer of {} B for a {n} × {k} matrix", pf.stage_bytes));
                    }
                    let nb = px.cols.div_ceil(px.seg) * px.seg.div_ceil(1024);
                    let mut n0 = 0;
                    while n0 < n {
                        let ns = step.min(n - n0);
                        let sp = StageP { rows: ns as u32, cols: k as u32, seg: px.seg as u32, row0: n0 as u32 };
                        let bytes = (px.payload as f64 * ns as f64 / px.rows as f64) as usize;
                        rec.go(group, stage, &sp, &[(1, sb, 0), (2, b, o)], (ns * nb).div_ceil(8), TPG, bytes)?;
                        if x16.is_some() {
                            // the conversion of X is kept across the staging dispatch: it does not touch the arena
                            if let Some(a) = pf.x16_at.get() {
                                if a.4 + 1 == rec.dispatched() {
                                    pf.x16_at.set(Some((a.0, a.1, a.2, a.3, a.4 + 1)));
                                }
                            }
                            tmh(rec, (sb, 0), ns, y.0 + n0 as u32)?;
                            n0 += ns;
                            continue;
                        }
                        let ps = GemmP { n: ns as u32, y: y.0 + n0 as u32, ..p };
                        rec.go2(group, tmm, &ps, &[(1, &pf.arena, 0), (2, sb, 0)], (m.div_ceil(GM), ns.div_ceil(GN)), GT, 0)?;
                        n0 += ns;
                    }
                    return Ok(());
                }
            }
            // A K step must lie in one block of each row: segments of whole steps, or one step.
            if px.cols != k || n > px.rows || !(px.seg % 32 == 0 || k <= 32) {
                return Err(format!("pf_gemm_px: {n} × {k} on a coded {}×{} in segments of {}", px.rows, px.cols, px.seg));
            }
            let bytes = (px.payload as f64 * n as f64 / px.rows as f64) as usize;
            return rec.go2(group, &self.pk.gemm_px, &GemmPx { g: p, seg: px.seg as u32 }, &[(1, &pf.arena, 0), (2, b, o)], (m.div_ceil(GM), n.div_ceil(GN)), GT, bytes);
        }
        assert!(k % 8 == 0 && n * k * 2 <= w.bytes, "gemm {n} × {k} on a tensor of {} bytes", w.bytes);
        if x16.is_some() && self.pk.tmm.is_some() {
            return tmh(rec, (b, o), n, y.0);
        }
        let pl = match &self.pk.tmm {
            Some(t) if k % 32 == 0 => t,
            _ => &self.pk.gemm,
        };
        rec.go2(group, pl, &p, &[(1, &pf.arena, 0), (2, b, o)], (m.div_ceil(GM), n.div_ceil(GN)), GT, n * k * 2)
    }

    /// `MessageGate` over rows: [rms(x), rms(m)] → down → forget, gain → (1 − tanh f) · x + tanh g · m.
    #[allow(clippy::too_many_arguments)]
    fn pf_controller(
        &self,
        rec: &mut Rec,
        pf: &Prefill,
        ctl: &Ctl,
        x: (u32, u32),
        m: (u32, u32),
        s: &PfCtl,
        rows: usize,
        layer: usize,
        slot: crate::cartridge::CtlSlot,
        adapter: Option<&super::cartridge::GpuActiveAdapter>,
    ) -> Result<(), String> {
        let (d, rank) = (self.cfg.hidden, self.cfg.gate_rank);
        let du = d as u32;
        let tmp = pf.plan.lora_tmp;
        self.pf_norm(rec, pf, &[(x.0, x.1, s.cat, 2 * du, None), (m.0, m.1, s.cat + du, 2 * du, None)], rows, Group::Other)?;
        self.pf_gemm(rec, pf, Group::Other, &ctl.down, rank, 2 * d, (s.cat, 2 * d), (s.s, rank), rows, 0.0)?;
        self.lora_add_rows(rec, &pf.arena, tmp, adapter, layer, crate::cartridge::Target::CtrlDown(slot), s.cat, 2 * d, s.s, rank, rows, Group::Other)?;
        self.pf_gemm(rec, pf, Group::Other, &ctl.forget, d, rank, (s.s, rank), (s.f, d), rows, 0.0)?;
        self.lora_add_rows(rec, &pf.arena, tmp, adapter, layer, crate::cartridge::Target::CtrlForget(slot), s.s, rank, s.f, d, rows, Group::Other)?;
        self.pf_gemm(rec, pf, Group::Other, &ctl.gain, d, rank, (s.s, rank), (s.g, d), rows, 0.0)?;
        self.lora_add_rows(rec, &pf.arena, tmp, adapter, layer, crate::cartridge::Target::CtrlGain(slot), s.s, rank, s.g, d, rows, Group::Other)?;
        let p = GateP { d: du, rows: rows as u32, x: x.0, xs: x.1, m: m.0, ms: m.1, f: s.f, g: s.g, out: s.out };
        rec.go(Group::Other, &self.pk.gate, &p, &[(1, &pf.arena, 0)], (rows * d).div_ceil(TPG), TPG, 0)
    }

    /// A short convolution over the chunk (state j of visit `vi`), then its state advanced.
    #[allow(clippy::too_many_arguments)]
    fn pf_short_conv(&self, rec: &mut Rec, pf: &Prefill, s: &Session, vi: usize, j: usize, taps: &T, x: u32, y: u32, resid: Option<(u32, u32)>, rows: usize) -> Result<(), String> {
        let ch = s.conv_c[vi][j];
        let (s_in, _) = self.pf_parities(s, vi, j, rows);
        let (r, sum) = resid.unwrap_or((0, 0));
        let p = ConvP { c: ch as u32, rows: rows as u32, x, y, s_in, resid: r, sum, has_resid: resid.is_some() as u32, div: rsqrt_div(self.cfg.conv_k + 1) };
        let (b, o) = self.wb(taps);
        rec.go(Group::Other, &self.pk.conv, &p, &[(1, &pf.arena, 0), (2, b, o), (9, &s.conv, 0)], (rows * ch).div_ceil(TPG), TPG, taps.bytes)?;
        self.pf_conv_state(rec, pf, s, vi, j, x, rows)
    }

    fn pf_parities(&self, s: &Session, vi: usize, j: usize, rows: usize) -> (u32, u32) {
        let ch = s.conv_c[vi][j];
        let base = s.conv_at[vi][j];
        (base + ((s.pos % 2) * 3 * ch) as u32, base + (((s.pos + rows) % 2) * 3 * ch) as u32)
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_conv_state(&self, rec: &mut Rec, pf: &Prefill, s: &Session, vi: usize, j: usize, x: u32, rows: usize) -> Result<(), String> {
        let ch = s.conv_c[vi][j];
        let (s_in, s_out) = self.pf_parities(s, vi, j, rows);
        let p = StateP { c: ch as u32, rows: rows as u32, x, s_in, s_out };
        rec.go(Group::Other, &self.pk.conv_state, &p, &[(1, &pf.arena, 0), (9, &s.conv, 0)], ch.div_ceil(TPG), TPG, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_rows_op(&self, rec: &mut Rec, pf: &Prefill, rows: usize, heads: usize, d: usize, src: u32, dst: u32, mode: u32, scale: Option<&T>, thr: f32, tau: u32, kv: bool) -> Result<(), String> {
        let kv_round = if kv { self.kv_round } else { 0 };
        let p = RowsP { rows: rows as u32, d: d as u32, heads: heads as u32, src, dst, mode, has_scale: scale.is_some() as u32, tau, kv_round, thr, eps: self.cfg.eps };
        let (sb, so) = scale.map_or((&self.dummy, 0), |t| self.wb(t));
        rec.go(Group::Other, &self.pk.rows, &p, &[(1, &pf.arena, 0), (2, sb, so)], rows.div_ceil(RPG), TPG, scale.map_or(0, |t| t.bytes))
    }

    fn pf_encode(&self, rec: &mut Rec, pf: &Prefill, s: &Session, t: usize, head: Option<Range<usize>>, adapter: Option<&super::cartridge::GpuActiveAdapter>) -> Result<(), String> {
        let c = &self.cfg;
        let w = &self.w;
        let pl = &pf.plan;
        let d = c.hidden;
        let du = d as u32;
        let (eb, eo) = self.wb(&w.embed);
        let (nb, no) = self.wb(&w.embed_norm);
        let p = EmbedP { d: du, tok: pl.tokens, out: pl.emb, eps: c.eps };
        let (embed, row_bytes) = self.embed_kernel(&self.pk.embed, &self.pk.embed_px)?;
        rec.go(Group::Other, embed, &p, &[(1, &pf.arena, 0), (2, eb, eo), (3, nb, no), (8, &pf.ints, 0)], t, TPG, t * (row_bytes + d * 2))?;
        for (vi, v) in pl.visits.iter().enumerate() {
            for &(_, src, dst) in pl.partials.iter().filter(|x| x.0 == vi) {
                self.pf_norm(rec, pf, &[(src, du, dst, du, None)], t, Group::Other)?;
            }
            // S1c: the h handed to a tapped visit, before a later visit overwrites its stream block.
            if let (Some(tp), Some(slot)) = (&s.taps, crate::reference::taps::INKLING2_TAP_VISITS.iter().position(|&x| x == vi)) {
                self.taps_copy(rec, &pf.arena, tp, s.pos, t, d, &[(v.h_in, slot)])?;
            }
            self.pf_visit(rec, pf, s, vi, v, t, adapter)?;
        }
        if let Some(hr) = head {
            let h = &pl.head;
            let n = hr.len();
            let off = |b: u32| b + (hr.start * d) as u32;
            self.pf_norm(rec, pf, &[(off(pl.head_h), du, h.n, du, None)], n, Group::Head)?;
            let mut src: Vec<u32> = pl.head_blocks.iter().map(|&b| off(b)).collect();
            src.push(h.n);
            self.pf_mix(rec, pf, &src, std::slice::from_ref(&w.final_query), h.f, n, Group::Head)?;
            self.pf_norm(rec, pf, &[(h.f, du, h.y, du, Some(&w.norm))], n, Group::Head)?;
            self.pf_gemm(rec, pf, Group::Head, &w.unembed, c.unpadded_vocab, d, (h.y, d), (h.logits, h.ld), n, c.final_softcap)?;
            let last = h.logits + ((n - 1) * h.ld) as u32;
            let p = ArgP { n: c.unpadded_vocab as u32, src: last, chunk: ARG_CHUNK as u32, pv: h.pv, pi: h.pi, out: h.argmax, outv: h.argmax_v };
            rec.go(Group::Head, &self.k.arg_part, &p, &[(1, &pf.arena, 0), (8, &pf.ints, 0)], h.parts, TPG, 0)?;
            let p = ArgP { n: h.parts as u32, ..p };
            rec.go(Group::Head, &self.k.arg_final, &p, &[(1, &pf.arena, 0), (8, &pf.ints, 0)], 1, TPG, 0)?;
        }
        // S1c: the final hidden of every row for the taps, as the head forms it, in the scratch the visits are
        // done with (from `persistent_floats`).
        if let Some(tp) = &s.taps {
            let size = (pl.rows * d).div_ceil(4) * 4;
            let sc = pl.persistent_floats;
            if sc + 3 * size > pl.arena_floats {
                return Err("the prefill arena's scratch is too small for the taps' final hidden".into());
            }
            let (xn, xf, xy) = (sc as u32, (sc + size) as u32, (sc + 2 * size) as u32);
            self.pf_norm(rec, pf, &[(pl.head_h, du, xn, du, None)], t, Group::Head)?;
            let mut src = pl.head_blocks.clone();
            src.push(xn);
            self.pf_mix(rec, pf, &src, std::slice::from_ref(&w.final_query), xf, t, Group::Head)?;
            self.pf_norm(rec, pf, &[(xf, du, xy, du, Some(&w.norm))], t, Group::Head)?;
            self.taps_copy(rec, &pf.arena, tp, s.pos, t, d, &[(xy, 3)])?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_visit(&self, rec: &mut Rec, pf: &Prefill, s: &Session, vi: usize, v: &PfVisit, t: usize, adapter: Option<&super::cartridge::GpuActiveAdapter>) -> Result<(), String> {
        let c = &self.cfg;
        let l = &self.w.layers[v.layer];
        let pl = &pf.plan;
        let d = c.hidden;
        let du = d as u32;
        let (hq, hkv, hd) = c.attn_dims(v.layer);
        let kvd = hkv * hd;
        let r_len = c.rel_len(v.layer);
        let a = &pf.arena;
        let o = Group::Other;

        // The block's partial state, and the attention input mixed over depth.
        self.pf_norm(rec, pf, &[(v.h_in, du, v.n_in, du, None)], t, o)?;
        if let Some(att) = v.att {
            let mut src = v.blocks.clone();
            src.push(v.n_in);
            self.pf_mix(rec, pf, &src, &l.attn_query, att, t, o)?;
        }
        // Passes 2..: the messages, and the q, k, v controllers.
        let bases = match (v.att, v.sliding) {
            (None, _) => [(v.h_in, du); 3],
            (Some(x), true) => [(x, du); 3],
            (Some(x), false) => [(x, 3 * du), (x + du, 3 * du), (x + 2 * du, 3 * du)],
        };
        if let Some((bank, m, core)) = &v.msgs {
            self.pf_mix(rec, pf, bank, &self.w.message_queries[*core], *m, t, o)?;
            let ctl = l.controllers.as_ref().ok_or("messages reach only core layers")?;
            for j in 0..3 {
                self.pf_controller(rec, pf, &ctl[j], bases[j], (*m + j as u32 * du, 4 * du), &v.ctl[j], t, v.layer, crate::cartridge::CtlSlot::ALL[j], adapter)?;
            }
        }
        // The attention norms.
        if v.sliding && v.msgs.is_none() {
            self.pf_norm(rec, pf, &[(v.s[0].0, v.s[0].1, v.xq, du, Some(&l.input_norms[0]))], t, o)?;
        } else {
            let wn = |j: usize| if v.sliding { &l.input_norms[0] } else { &l.input_norms[j] };
            let outs = [v.xq, v.xk, v.xv];
            let jobs: Vec<(u32, u32, u32, u32, Option<&T>)> = (0..3).map(|j| (v.s[j].0, v.s[j].1, outs[j], du, Some(wn(j)))).collect();
            self.pf_norm(rec, pf, &jobs, t, o)?;
        }
        // The projections.
        let aw = Group::AttnWeights;
        let tmp = pl.lora_tmp;
        use crate::cartridge::Target;
        self.pf_gemm(rec, pf, aw, &l.wq, hq * hd, d, (v.xq, d), (v.q, hq * hd), t, 0.0)?;
        self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::AttnWq, v.xq, d, v.q, hq * hd, t, aw)?;
        self.pf_gemm(rec, pf, aw, &l.wr, hq * c.d_rel, d, (v.xq, d), (v.r, hq * c.d_rel), t, 0.0)?;
        self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::AttnWr, v.xq, d, v.r, hq * c.d_rel, t, aw)?;
        self.pf_gemm(rec, pf, aw, &l.wgate, hq * hd, d, (v.xq, d), (v.gate, hq * hd), t, 0.0)?;
        self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::AttnGate, v.xq, d, v.gate, hq * hd, t, aw)?;
        self.pf_gemm(rec, pf, aw, &l.wsink, hq, d, (v.xq, d), (v.sinks, hq), t, 0.0)?;
        self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::AttnSink, v.xq, d, v.sinks, hq, t, aw)?;
        self.pf_gemm(rec, pf, aw, &l.wk, kvd, d, (v.xk, d), (v.k, kvd), t, 0.0)?;
        self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::AttnWk, v.xk, d, v.k, kvd, t, aw)?;
        if let Conv::Dynamic { proj, .. } = &l.k_conv {
            self.pf_gemm(rec, pf, aw, proj, hkv * c.conv_k, d, (v.xk, d), (v.dynk, hkv * c.conv_k), t, 0.0)?;
            self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::AttnKConvProj, v.xk, d, v.dynk, hkv * c.conv_k, t, aw)?;
        }
        self.pf_gemm(rec, pf, aw, &l.wv, kvd, d, (v.xv, d), (v.v, kvd), t, 0.0)?;
        self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::AttnWv, v.xv, d, v.v, kvd, t, aw)?;
        if let Conv::Dynamic { proj, .. } = &l.v_conv {
            self.pf_gemm(rec, pf, aw, proj, hkv * c.conv_k, d, (v.xv, d), (v.dynv, hkv * c.conv_k), t, 0.0)?;
            self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::AttnVConvProj, v.xv, d, v.dynv, hkv * c.conv_k, t, aw)?;
        }
        // The k and v short convolutions.
        for (j, conv, x, dynw, y) in [(0, &l.k_conv, v.k, v.dynk, v.kconv), (1, &l.v_conv, v.v, v.dynv, v.vconv)] {
            match conv {
                Conv::Static(taps) => self.pf_short_conv(rec, pf, s, vi, j, taps, x, y, None, t)?,
                Conv::Dynamic { static_w, .. } => {
                    let (s_in, _) = self.pf_parities(s, vi, j, t);
                    let p = DynP { c: kvd as u32, heads: hkv as u32, rows: t as u32, x, dynw, y, s_in, div: rsqrt_div(2 * c.conv_k + 1) };
                    let (b, bo) = self.wb(static_w);
                    rec.go(o, &self.pk.dyn_conv, &p, &[(1, a, 0), (2, b, bo), (9, &s.conv, 0)], (t * kvd).div_ceil(TPG), TPG, static_w.bytes)?;
                    self.pf_conv_state(rec, pf, s, vi, j, x, t)?;
                }
            }
        }
        // Clips, the value norm, τ per position on full layers.
        let tau = if v.sliding { NONE } else { pl.tau };
        self.pf_rows_op(rec, pf, t * hq, hq, hd, v.q, v.qc, 0, Some(&l.q_clip), c.qk_clip, tau, false)?;
        self.pf_rows_op(rec, pf, t * hkv, hkv, hd, v.kconv, v.kc, 0, None, c.qk_clip, NONE, true)?;
        self.pf_rows_op(rec, pf, t * hkv, hkv, hd, v.vconv, v.vc, 1, None, 0.0, NONE, true)?;
        self.pf_rows_op(rec, pf, t * hq, hq, c.d_rel, v.r, v.rc, 0, Some(&l.rel_clip), c.rel_clip, tau, false)?;
        // The relative bias tables (the decode kernel, over t × heads rows), attention, the ring.
        let p = BiasP { heads: (t * hq) as u32, drel: c.d_rel as u32, r_len: r_len as u32, r: v.rc, out: v.bias };
        let (b, bo) = self.wb(&l.rel_proj);
        if c.d_rel == 16 && r_len % 4 == 0 {
            rec.go(o, &self.pk.bias16, &p, &[(1, a, 0), (2, b, bo)], (t * hq * r_len / 4).div_ceil(TPG), TPG, l.rel_proj.bytes)?;
        } else {
            rec.go(o, &self.k.bias, &p, &[(1, a, 0), (2, b, bo)], (t * hq * r_len).div_ceil(TPG), TPG, l.rel_proj.bytes)?;
        }
        let kva = s.kv_at[vi];
        let p = AttnP {
            heads: hq as u32,
            group: (hq / hkv) as u32,
            kvd: kvd as u32,
            r_len: r_len as u32,
            window: kva.window.map_or(0, |w| w as u32),
            rows: t as u32,
            pos0: s.pos as u32,
            cap: kva.cap as u32,
            q: v.qc,
            bias: v.bias,
            sinks: v.sinks,
            gate: v.gate,
            gated: v.gated,
            kc: v.kc,
            vc: v.vc,
            kbase: kva.k,
            vbase: kva.v,
            scale: (hd as f32).powf(-0.5),
        };
        let attn = if hd == 128 { &self.pk.attn128 } else { &self.pk.attn16 };
        let keys = (s.pos + t).min(kva.window.unwrap_or(usize::MAX) + t);
        let gqa_tpg = GT * (hq / hkv);
        let (attn_grid, attn_tpg) = if gqa_tpg <= metal::pipeline_limits(attn).0 {
            ((t.div_ceil(AQ), hkv), gqa_tpg)
        } else {
            ((t.div_ceil(AQ), hq), GT)
        };
        rec.go2(Group::AttnCore, attn, &p, &[(1, a, 0), (10, &s.kv, 0)], attn_grid, attn_tpg, 2 * keys * kvd * self.kv.bytes())?;
        let t_from = t.saturating_sub(kva.cap);
        let p = CommitP { kvd: kvd as u32, rows: t as u32, t0: t_from as u32, pos0: s.pos as u32, cap: kva.cap as u32, kc: v.kc, vc: v.vc, kbase: kva.k, vbase: kva.v };
        rec.go(o, &self.pk.commit, &p, &[(1, a, 0), (10, &s.kv, 0)], ((t - t_from) * kvd).div_ceil(TPG), TPG, 0)?;
        self.pf_gemm(rec, pf, aw, &l.wo, d, hq * hd, (v.gated, hq * hd), (v.o, d), t, 0.0)?;
        self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::AttnWo, v.gated, hq * hd, v.o, d, t, aw)?;
        // The post-attention convolution; the residual (restarted at a block boundary).
        let resid = (!v.boundary).then_some((v.h_in, v.resid));
        self.pf_short_conv(rec, pf, s, vi, 2, &l.attn_post_conv, v.o, v.oconv, resid, t)?;
        // The MLP input: mixed over depth, the mlp controller on passes 2.., the norm.
        self.pf_norm(rec, pf, &[(v.resid, du, v.n2, du, None)], t, o)?;
        let mut src = v.blocks_after.clone();
        src.push(v.n2);
        self.pf_mix(rec, pf, &src, std::slice::from_ref(&l.mlp_query), v.mixm, t, o)?;
        if let (Some((_, m, _)), Some(cs)) = (&v.msgs, &v.mlp_ctl) {
            let ctl = l.controllers.as_ref().ok_or("messages reach only core layers")?;
            self.pf_controller(rec, pf, &ctl[3], (v.mixm, du), (*m + 3 * du, 4 * du), cs, t, v.layer, crate::cartridge::CtlSlot::Mlp, adapter)?;
        }
        self.pf_norm(rec, pf, &[(v.mlp_in, du, v.x, du, Some(&l.mlp_norm))], t, o)?;
        // The MoE: router, top-8 per row, the assignments grouped by expert, each expert's matrices
        // read once for its rows, the combination in rank order.
        let ex = Group::Experts;
        let k = c.top_k;
        self.pf_gemm(rec, pf, ex, &l.router, c.n_experts, d, (v.x, d), (v.logits, c.n_experts), t, 0.0)?;
        self.lora_add_rows(rec, a, tmp, adapter, v.layer, Target::MlpRouter, v.x, d, v.logits, c.n_experts, t, ex)?;
        let p = RouteP { ne: c.n_experts as u32, k: k as u32, logits: v.logits, wts: v.wts, ids: v.ids, forced: v.forced, route_scale: c.route_scale };
        let (b, bo) = self.wb(&l.router_bias);
        rec.go(ex, &self.pk.route, &p, &[(1, a, 0), (2, b, bo), (8, &pf.ints, 0)], t, 32, l.router_bias.bytes)?;
        // The assignments grouped by expert in tiles of up to bm (w13's; T2 modes 4 and 6 group them again at EM for
        // w2: the list's order is the same for every bm, only the tiles differ).
        let group = |rec: &mut Rec, bm: usize| -> Result<usize, String> {
            let p = GroupP { n: (t * k) as u32, ne: c.n_experts as u32, bm: bm as u32, ids: v.ids, list: pl.list, tiles: pl.tiles, ntiles_at: pl.ntiles };
            if c.n_experts <= 128 {
                rec.go(ex, &self.pk.group_par, &p, &[(8, &pf.ints, 0)], 1, 1024, 0)?;
            } else {
                rec.go(ex, &self.pk.group, &p, &[(8, &pf.ints, 0)], 1, 128, 0)?;
            }
            Ok(((t * k).div_ceil(bm) + c.n_experts).min(pl.max_tiles))
        };
        let use_w13_t4 = t <= EM && self.pk.exp_w13_t4.is_some();
        let bm13 = if self.pk.exp_t.is_some() && !use_w13_t4 { self.pk.exp_bm } else { EM };
        let mut tiles = group(rec, bm13)?;
        let inter = c.intermediate;
        for (w2, m, rows, cols) in [(false, &l.w13, 2 * inter, d), (true, &l.w2, d, inter)] {
            if w2 && bm13 != EM {
                tiles = group(rec, EM)?;
            }
            let p = ExpP {
                rows: rows as u32,
                cols: cols as u32,
                inter: inter as u32,
                k: k as u32,
                x: v.x,
                act: v.act,
                down: v.down,
                list: pl.list,
                tiles: pl.tiles,
                ntiles_at: pl.ntiles,
                gc: c.gate_softcap,
                uc: c.up_softcap,
            };
            let (db, dof) = self.wb(&m.data);
            let (sb, sof) = self.wb(&m.scales);
            let (pipe, gsb) = match (m.format, w2) {
                (ExpertFormat::Nvfp4, false) => (&self.pk.w13_nv, (&self.w.gs, m.gs as usize * 4)),
                (ExpertFormat::Mxfp8, false) => (&self.pk.w13_mx, (&self.dummy, 0)),
                (ExpertFormat::Nvfp4, true) => (&self.pk.w2_nv, (&self.w.gs, m.gs as usize * 4)),
                (ExpertFormat::Mxfp8, true) => (&self.pk.w2_mx, (&self.dummy, 0)),
            };
            let mx = usize::from(m.format == ExpertFormat::Mxfp8);
            let pipe = match &self.pk.exp_t {
                Some(_) if cols % self.pk.exp_gk != 0 => {
                    return Err(format!("INKPOT_PF_TENSOR={}: the experts' tiles step K by {}, a matrix has {cols} columns", self.pk.mode, self.pk.exp_gk));
                }
                Some(_) if !w2 && use_w13_t4 => &self.pk.exp_w13_t4.as_ref().unwrap()[mx],
                Some(et) => &et[usize::from(w2) * 2 + mx],
                None => pipe,
            };
            let threads = if self.pk.exp_t.is_some() && !w2 && !use_w13_t4 { self.pk.exp_threads } else { GT };
            rec.go2(ex, pipe, &p, &[(1, a, 0), (2, db, dof), (3, sb, sof), (4, gsb.0, gsb.1), (8, &pf.ints, 0)], (rows.div_ceil(EN), tiles), threads, 0)?;
        }
        let p = CombP { d: du, k: k as u32, rows: t as u32, down: v.down, wts: v.wts, out: v.moe };
        rec.go(ex, &self.pk.combine, &p, &[(1, a, 0)], (t * d).div_ceil(TPG), TPG, 0)?;
        // The convolution after the MoE, and the stream out of the visit.
        self.pf_short_conv(rec, pf, s, vi, 3, &l.mlp_post_conv, v.moe, v.y, Some((v.resid, v.out)), t)
    }
}

impl Engine<'_> {
    /// Tests: one prefill GEMM on given data (no model): Y = X · Wᵀ, W n × k BF16 bits, X m × k.
    pub fn pf_gemm_on_gpu(&self, wbits: &[u16], n: usize, k: usize, x: &[f32], m: usize, cap: f32) -> Result<Vec<f32>, String> {
        let wb = self.gpu.buffer(wbits.len() * 2)?;
        metal::buffer_slice_mut::<u16>(&wb, wbits.len()).copy_from_slice(wbits);
        let yo = (m * k).div_ceil(4) * 4;
        let arena = self.gpu.buffer(4 * (yo + m * n + 4))?;
        metal::buffer_slice_mut::<f32>(&arena, m * k).copy_from_slice(x);
        let p = GemmP { m: m as u32, n: n as u32, k: k as u32, x: 0, ldx: k as u32, y: yo as u32, ldy: n as u32, cap };
        let mut rec = Rec::new(&self.gpu.queue, false);
        rec.go2(Group::Other, &self.pk.gemm, &p, &[(1, &arena, 0), (2, &wb, 0)], (m.div_ceil(GM), n.div_ceil(GN)), GT, 0)?;
        rec.finish()?;
        Ok(metal::buffer_slice::<f32>(&arena, yo + m * n)[yo..].to_vec())
    }

    /// Tests: one prefill GEMM over a coded region (`pack::region_words`), Y = X · Wᵀ.
    #[allow(clippy::too_many_arguments)]
    pub fn pf_gemm_px_on_gpu(&self, region: &[u32], n: usize, k: usize, seg: usize, x: &[f32], m: usize, cap: f32) -> Result<Vec<f32>, String> {
        let wb = self.gpu.buffer(region.len() * 4)?;
        metal::buffer_slice_mut::<u32>(&wb, region.len()).copy_from_slice(region);
        let yo = (m * k).div_ceil(4) * 4;
        let arena = self.gpu.buffer(4 * (yo + m * n + 4))?;
        metal::buffer_slice_mut::<f32>(&arena, m * k).copy_from_slice(x);
        let p = GemmP { m: m as u32, n: n as u32, k: k as u32, x: 0, ldx: k as u32, y: yo as u32, ldy: n as u32, cap };
        let mut rec = Rec::new(&self.gpu.queue, false);
        rec.go2(Group::Other, &self.pk.gemm_px, &GemmPx { g: p, seg: seg as u32 }, &[(1, &arena, 0), (2, &wb, 0)], (m.div_ceil(GM), n.div_ceil(GN)), GT, 0)?;
        rec.finish()?;
        Ok(metal::buffer_slice::<f32>(&arena, yo + m * n)[yo..].to_vec())
    }

    /// Tests (T2; an engine of INKPOT_PF_TENSOR 1 or 2): rows row0..row0 + n of a coded region decoded by px_stage.
    #[allow(clippy::too_many_arguments)]
    pub fn px_stage_on_gpu(&self, region: &[u32], cols: usize, seg: usize, row0: usize, n: usize) -> Result<Vec<u16>, String> {
        let stage = self.pk.stage.as_ref().ok_or("px_stage is compiled under INKPOT_PF_TENSOR 1 and 2")?;
        let rb = self.gpu.buffer(region.len() * 4)?;
        metal::buffer_slice_mut::<u32>(&rb, region.len()).copy_from_slice(region);
        let ob = self.gpu.buffer(n * cols * 2)?;
        metal::buffer_slice_mut::<u16>(&ob, n * cols).fill(0xDEAD);
        let p = StageP { rows: n as u32, cols: cols as u32, seg: seg as u32, row0: row0 as u32 };
        let mut rec = Rec::new(&self.gpu.queue, false);
        rec.go(Group::Other, stage, &p, &[(1, &ob, 0), (2, &rb, 0)], (n * region[3] as usize).div_ceil(8), TPG, 0)?;
        rec.finish()?;
        Ok(metal::buffer_slice::<u16>(&ob, n * cols).to_vec())
    }

    /// Tests (T2; an engine of INKPOT_PF_TENSOR 1 or 2): pf_gemm_tmm, Y = X · Wᵀ (m × n), on W's BF16 bits in place
    /// (`coded` None), or through pf_gemm's staged path on W coded (`region`, `seg`) with a staging buffer of
    /// `stage_rows` rows (so the head's slices are exercised).
    #[allow(clippy::too_many_arguments)]
    pub fn pf_gemm_tmm_on_gpu(&self, wbits: &[u16], coded: Option<(&[u32], usize, usize)>, n: usize, k: usize, x: &[f32], m: usize, cap: f32) -> Result<Vec<f32>, String> {
        let tmm = self.pk.tmm.as_ref().ok_or("pf_gemm_tmm is compiled under INKPOT_PF_TENSOR 1 and 2")?;
        let yo = (m * k).div_ceil(4) * 4;
        let arena = self.gpu.buffer(4 * (yo + m * n + 4))?;
        metal::buffer_slice_mut::<f32>(&arena, m * k).copy_from_slice(x);
        let p = GemmP { m: m as u32, n: n as u32, k: k as u32, x: 0, ldx: k as u32, y: yo as u32, ldy: n as u32, cap };
        let mut rec = Rec::new(&self.gpu.queue, false);
        let keep;
        match coded {
            None => {
                keep = self.gpu.buffer(wbits.len() * 2)?;
                metal::buffer_slice_mut::<u16>(&keep, wbits.len()).copy_from_slice(wbits);
                rec.go2(Group::Other, tmm, &p, &[(1, &arena, 0), (2, &keep, 0)], (m.div_ceil(GM), n.div_ceil(GN)), GT, 0)?;
            }
            Some((region, seg, stage_rows)) => {
                keep = self.gpu.buffer(region.len() * 4)?;
                metal::buffer_slice_mut::<u32>(&keep, region.len()).copy_from_slice(region);
                let stage_bytes = stage_rows * k * 2;
                let pf = Prefill {
                    plan: PfPlan::new(&self.cfg, 32, 1),
                    arena: arena.clone(),
                    ints: self.gpu.buffer(64)?,
                    stage: Some(self.gpu.buffer(stage_bytes)?),
                    stage_bytes,
                    x16: None,
                    x16_bytes: 0,
                    x16_at: std::cell::Cell::new(None),
                    head_gemv: false,
                };
                let w = T { buf: 0, off: 0, bytes: region.len() * 4, px: Some(super::weights::Px { rows: n, cols: k, seg, payload: region.len() * 4 }) };
                self.pf_gemm_bound(&mut rec, &pf, Group::Other, &w, (&keep, 0), n, k, (0, k), (yo as u32, n), m, cap)?;
            }
        }
        rec.finish()?;
        Ok(metal::buffer_slice::<f32>(&arena, yo + m * n)[yo..].to_vec())
    }

    /// Tests: the embedding rows of the last chunk.
    pub fn pf_embedding(&self, pf: &Prefill, t: usize) -> Vec<f32> {
        let d = self.cfg.hidden;
        let o = pf.plan.emb as usize + t * d;
        metal::buffer_slice::<f32>(&pf.arena, o + d)[o..].to_vec()
    }
}
