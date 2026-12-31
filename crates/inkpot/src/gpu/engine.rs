//! The forward pass on the GPU, one token at a time: `Reference::forward` (crates/inkpot/src/
//! reference/forward.rs, docs/MODEL.md) dispatch by dispatch, with our kernels
//! (shaders/inkpot.metal) and f32 activations.
//!
//! Layout. Every intermediate of every visit has its own slot in one arena buffer (f32), planned
//! once (`Plan`): nothing is overwritten within a token, so after a token every kernel's input and
//! output can be read back and checked against the CPU reference's op (`gpu::check`), and the stream
//! after each of the 48 visits is simply `visits[i].out`. Per-visit state lives in two more buffers
//! (`Session`): the KV caches (f32; a ring of `window` positions on sliding visits) and the four
//! short-convolution states, in two parities (position p reads parity p % 2 and writes the other, so
//! the state a token read is still there after it).
//!
//! A token is ONE command buffer, one serial compute encoder: the embedding (from the token id in
//! the integer buffer), the 48 visits, the head and a GPU argmax. Routing (top-8) runs on the GPU and
//! the expert kernels read the chosen ids from the integer buffer, so the CPU waits once per token,
//! for the argmax or the logits. `profile` splits the token into one command buffer per run of
//! dispatches of the same kernel group and reads each one's GPU time.

use std::collections::BTreeMap;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLMathMode,
};

use super::weights::{Conv, Ctl, GpuWeights, T};
use crate::metal::{self, Buffer, Gpu, Pipeline};
use crate::reference::config::TextConfig;
use crate::reference::weights::{ExpertFormat, Weights};
use crate::routes::RouteMap;
use crate::safetensors::SafeTensors;

pub(crate) const SOURCE: &str = concat!(
    include_str!("../shaders/inkpot.metal"),
    include_str!("../shaders/prefill.metal"),
    include_str!("../shaders/fused.metal"),
    include_str!("../shaders/pack.metal"),
    include_str!("../shaders/rows.metal"),
    include_str!("../shaders/taps.metal"),
    include_str!("../shaders/lora.metal")
);
/// Threads per threadgroup for every kernel but `route_topk` (one simdgroup).
pub(crate) const TPG: usize = 256;
/// Rows (simdgroups) per threadgroup for the row kernels.
pub(crate) const RPG: usize = TPG / 32;
/// argmax partial chunk.
pub(crate) const ARG_CHUNK: usize = 1024;
pub(crate) const NONE: u32 = u32::MAX;
/// Decode attention: keys a threadgroup takes (at most ATTN_SPLITS threadgroups a head).
const ATTN_KEYS: usize = 256;
const ATTN_SPLITS: usize = 64;

/// The kernel groups profiled for GPU time and bytes read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Group {
    /// q, r, gate, sink, k, v (and the full layers' dynamic-conv) projections, and o.
    AttnWeights,
    /// The router, top-8, the experts' w13 and w2, the combination.
    Experts,
    /// The final mix and norm, the head GEMV (with the soft cap) and the argmax.
    Head,
    /// The attention kernel over the KV cache.
    AttnCore,
    /// Everything else: the embedding, norms, depth mixes, controllers, convolutions, clips, bias.
    Other,
}

impl Group {
    pub const ALL: [Group; 5] = [Group::AttnWeights, Group::Experts, Group::Head, Group::AttnCore, Group::Other];
    pub fn name(self) -> &'static str {
        match self {
            Group::AttnWeights => "attention weights",
            Group::Experts => "experts",
            Group::Head => "head",
            Group::AttnCore => "attention core over KV",
            Group::Other => "everything else",
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Kernel parameters: #[repr(C)], field for field the structs in inkpot.metal (all 4-byte fields).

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
}
#[repr(C)]
#[derive(Clone, Copy)]
struct MixP {
    n: u32,
    d: u32,
    out: u32,
    scale: f32,
    src: [u32; 8],
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct GemvP {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) cap: f32,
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
struct W13P {
    rows: u32,
    cols: u32,
    inter: u32,
    k: u32,
    x: u32,
    gu: u32,
    act: u32,
    ids: u32,
    gc: f32,
    uc: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct W2P {
    rows: u32,
    cols: u32,
    k: u32,
    act: u32,
    down: u32,
    out: u32,
    ids: u32,
    wts: u32,
    conv: u32,
    y: u32,
    s_in: u32,
    s_out: u32,
    resid: u32,
    sum: u32,
    div: f32,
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
struct NormGemvP {
    d: u32,
    rows: u32,
    src: u32,
    x: u32,
    y: u32,
    eps: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct AttnDP {
    heads: u32,
    group: u32,
    d: u32,
    kvd: u32,
    r_len: u32,
    pos: u32,
    lo: u32,
    cap: u32,
    q: u32,
    bias: u32,
    sinks: u32,
    gate: u32,
    out: u32,
    gated: u32,
    kbase: u32,
    vbase: u32,
    nsplit: u32,
    keys_per: u32,
    part: u32,
    scale: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct GemvMP {
    cols: u32,
    n: u32,
    start: [u32; 9],
    rows: [u32; 8],
    src: [u32; 8],
    x: [u32; 8],
    y: [u32; 8],
    wsel: [u32; 8],
    eps: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct AttnRowsP {
    hq: u32,
    hkv: u32,
    hd: u32,
    drel: u32,
    r_len: u32,
    dynamic: u32,
    k: u32,
    v: u32,
    kconv: u32,
    vconv: u32,
    dynk: u32,
    dynv: u32,
    ks_in: u32,
    ks_out: u32,
    vs_in: u32,
    vs_out: u32,
    kv_k: u32,
    kv_v: u32,
    q: u32,
    qc: u32,
    r: u32,
    rc: u32,
    kv_round: u32,
    thr_qk: f32,
    thr_r: f32,
    tau: f32,
    eps: f32,
    div: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CtlDownP {
    d: u32,
    rank: u32,
    jobs: u32,
    x: [u32; 3],
    m: [u32; 3],
    cat: [u32; 3],
    s: [u32; 3],
    eps: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CtlOutP {
    d: u32,
    rank: u32,
    jobs: u32,
    tgs: u32,
    s: [u32; 3],
    f: [u32; 3],
    g: [u32; 3],
    x: [u32; 3],
    m: [u32; 3],
    out: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct MixNP {
    n: u32,
    d: u32,
    out: u32,
    h: u32,
    nout: u32,
    scale: f32,
    eps: f32,
    src: [u32; 8],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct GemvConvP {
    rows: u32,
    cols: u32,
    x: u32,
    y: u32,
    yc: u32,
    s_in: u32,
    s_out: u32,
    resid: u32,
    sum: u32,
    has_resid: u32,
    div: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct DecP {
    n: u32,
    gs: f32,
}
/// M3: the packed kernels' parameters that differ from their twins' (the twins' plus which jobs'
/// matrices are coded).
#[repr(C)]
#[derive(Clone, Copy)]
struct GemvMPx {
    m: GemvMP,
    packed: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CtlDownPx {
    m: CtlDownP,
    packed: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct CtlOutPx {
    m: CtlOutP,
    packed: u32,
}
/// S1c: `taps_copy`'s parameters (shaders/taps.metal).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct TapsP {
    pub(crate) d: u32,
    pub(crate) jobs: u32,
    pub(crate) ring: u32,
    pub(crate) pos0: u32,
    pub(crate) stride: u32,
    pub(crate) src: [u32; 4],
    pub(crate) slot: [u32; 4],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct PxDecP {
    rows: u32,
    cols: u32,
    seg: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct LoraAP {
    rows: u32,
    rank: u32,
    in_dim: u32,
    x: u32,
    ldx: u32,
    tmp: u32,
    tmp_stride: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct LoraBP {
    rows: u32,
    rank: u32,
    out_dim: u32,
    tmp: u32,
    tmp_stride: u32,
    y: u32,
    ldy: u32,
    scale: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Gate1P {
    d: u32,
    x: u32,
    m: u32,
    f: u32,
    g: u32,
    out: u32,
}

pub(crate) struct Kernels {
    embed: Pipeline,
    rms_norm: Pipeline,
    depth_mix: Pipeline,
    pub(super) gemv: Pipeline,
    route: Pipeline,
    w13_nv: Pipeline,
    w13_mx: Pipeline,
    w2_nv: Pipeline,
    w2_mx: Pipeline,
    pub(crate) bias: Pipeline,
    bias16: Pipeline,
    pub(crate) arg_part: Pipeline,
    pub(crate) arg_final: Pipeline,
    dec_nv: Pipeline,
    dec_mx: Pipeline,
    gemv_multi: Pipeline,
    attn_rows: Pipeline,
    ctl_down: Pipeline,
    ctl_out: Pipeline,
    mix_n: Pipeline,
    gemv_conv: Pipeline,
    attn_split: Pipeline,
    attn_gqa: Pipeline,
    attn_gqa0: Pipeline,
    attn_merge: Pipeline,
    attn_merge0: Pipeline,
    norm_gemv: Pipeline,
    // M3: the packed twins (shaders/pack.metal).
    pub(super) gemv_px: Pipeline,
    gemv_multi_px: Pipeline,
    ctl_down_px: Pipeline,
    ctl_out_px: Pipeline,
    gemv_conv_px: Pipeline,
    norm_gemv_px: Pipeline,
    embed_px: Pipeline,
    px_decode: Pipeline,
    /// S1c: the taps copy (shaders/taps.metal).
    pub(crate) taps_copy: Pipeline,
    /// P1: runtime low-rank cartridge & live-knob kernels (shaders/lora.metal).
    lora_a_bf16: Pipeline,
    lora_a_f32: Pipeline,
    lora_b_bf16: Pipeline,
    lora_b_f32: Pipeline,
    short_conv_resid_1: Pipeline,
    gate_combine_1: Pipeline,
    /// B1: the B-row kernels (`gpu::rows`).
    pub(crate) rows: super::rows::RowKernels,
}

// ---------------------------------------------------------------------------------------------
// The arena plan.

/// Float offsets of a controller's intermediates: [rms(x), rms(m)], down (rank), forget, gain, out.
#[derive(Clone, Debug)]
pub struct CtlSlots {
    pub cat: u32,
    pub s: u32,
    pub f: u32,
    pub g: u32,
    pub out: u32,
}

#[derive(Clone, Debug)]
pub struct MsgSlots {
    /// The bank: the previous pass's block state(s), then its normalized output.
    pub bank: Vec<u32>,
    /// The four messages (q, k, v, mlp), 4 × hidden.
    pub m: u32,
    /// Which core layer (0-based in the core): the message queries' row.
    pub core: usize,
}

/// Every slot of one visit (float offsets into the arena; `ids`/`forced` into the integer buffer).
#[derive(Clone, Debug)]
pub struct VisitSlots {
    pub layer: usize,
    pub pass: usize,
    pub sliding: bool,
    pub boundary: bool,
    pub h_in: u32,
    /// The block states the attention mix sees (before this visit's own push).
    pub blocks: Vec<u32>,
    /// The block states the MLP mix sees (after it).
    pub blocks_after: Vec<u32>,
    pub n_in: u32,
    pub att: Option<u32>,
    pub msgs: Option<MsgSlots>,
    /// The q, k, v controllers' slots on message visits (then the inputs of the norms are their
    /// outputs), and the mlp controller's.
    pub ctl: Vec<CtlSlots>,
    pub mlp_ctl: Option<CtlSlots>,
    /// The inputs of the three attention norms.
    pub s: [u32; 3],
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
    pub bias: u32,
    pub attn: u32,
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
    pub gu: u32,
    pub act: u32,
    pub down: u32,
    pub moe: u32,
    pub y: u32,
    pub out: u32,
    pub ids: u32,
    pub forced: u32,
}

#[derive(Clone, Debug)]
pub struct HeadSlots {
    pub h: u32,
    pub blocks: Vec<u32>,
    pub n: u32,
    pub f: u32,
    pub y: u32,
    pub logits: u32,
    pub pv: u32,
    pub pi: u32,
    pub parts: usize,
    pub argmax: u32,
    pub argmax_v: u32,
}

/// A pass's bank partial: before visit `before`, partial = rms(src) (the previous pass's output).
#[derive(Clone, Debug)]
pub struct Partial {
    pub before: usize,
    pub src: u32,
    pub dst: u32,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub emb: u32,
    pub visits: Vec<VisitSlots>,
    pub partials: Vec<Partial>,
    pub head: HeadSlots,
    pub token: u32,
    /// Decode attention's split partials (m, l, acc) per head and split, shared by every visit.
    pub attn_part: u32,
    /// P1: scratch buffer for low-rank side-paths `A @ x` (up to `LORA_MAX_RANK` floats).
    pub lora_tmp: u32,
    pub arena_floats: usize,
    pub ints: usize,
}

struct Alloc(usize);

impl Alloc {
    /// `len` floats, rounded up to 4 so every slot is 16-byte aligned (float4 loads).
    fn take(&mut self, len: usize) -> u32 {
        let o = self.0;
        self.0 += len.div_ceil(4) * 4;
        u32::try_from(o).expect("the arena outgrew u32 offsets")
    }
}

impl Plan {
    /// Walk the visits as `Reference::forward` does, giving every intermediate a slot and tracking
    /// the block states (pushed at layers l % block == 0; passes 2.. restart from the prelude's
    /// output and block list, with the bank as their messages' sources).
    pub fn new(c: &TextConfig) -> Plan {
        let d = c.hidden;
        let mut a = Alloc(0);
        let mut ints = 0usize;
        let token = ints as u32;
        ints += 4;
        let emb = a.take(d);
        let mut visits = Vec::new();
        let mut partials = Vec::new();
        let mut visit = |a: &mut Alloc, ints: &mut usize, layer: usize, pass: usize, h_in: u32, blocks: &mut Vec<u32>, msgs: Option<MsgSlots>| -> u32 {
            let sliding = c.local[layer];
            let (hq, hkv, hd) = c.attn_dims(layer);
            let kvd = hkv * hd;
            let r_len = c.rel_len(layer);
            let boundary = layer % c.block == 0;
            let blocks_before = blocks.clone();
            let n_in = a.take(d);
            let nq = if sliding { 1 } else { 3 };
            let att = (layer > 0).then(|| a.take(nq * d));
            let bases = match (att, sliding) {
                (None, _) => [h_in; 3],
                (Some(x), true) => [x; 3],
                (Some(x), false) => [x, x + d as u32, x + 2 * d as u32],
            };
            let ctl_slots = |a: &mut Alloc| CtlSlots { cat: a.take(2 * d), s: a.take(c.gate_rank), f: a.take(d), g: a.take(d), out: a.take(d) };
            let (ctl, s) = if msgs.is_some() {
                let ctl: Vec<CtlSlots> = (0..3).map(|_| ctl_slots(a)).collect();
                let s = [ctl[0].out, ctl[1].out, ctl[2].out];
                (ctl, s)
            } else {
                (vec![], bases)
            };
            // One norm when the three inputs are the same vector (sliding, no messages).
            let xq = a.take(d);
            let (xk, xv) = if sliding && msgs.is_none() { (xq, xq) } else { (a.take(d), a.take(d)) };
            let q = a.take(hq * hd);
            let r = a.take(hq * c.d_rel);
            let gate = a.take(hq * hd);
            let sinks = a.take(hq);
            let k = a.take(kvd);
            let v = a.take(kvd);
            let (dynk, dynv) = if sliding { (NONE, NONE) } else { (a.take(hkv * c.conv_k), a.take(hkv * c.conv_k)) };
            let kconv = a.take(kvd);
            let vconv = a.take(kvd);
            let qc = a.take(hq * hd);
            let rc = a.take(hq * c.d_rel);
            let bias = a.take(hq * r_len);
            let attn = a.take(hq * hd);
            let gated = a.take(hq * hd);
            let o = a.take(d);
            let oconv = a.take(d);
            let resid = if boundary { oconv } else { a.take(d) };
            if boundary {
                blocks.push(n_in);
            }
            let blocks_after = blocks.clone();
            let n2 = a.take(d);
            let mixm = a.take(d);
            let mlp_ctl = msgs.as_ref().map(|_| ctl_slots(a));
            let mlp_in = mlp_ctl.as_ref().map_or(mixm, |m| m.out);
            let x = a.take(d);
            let logits = a.take(c.n_experts);
            let wts = a.take(c.top_k);
            let gu = a.take(c.top_k * 2 * c.intermediate);
            let act = a.take(c.top_k * c.intermediate);
            let down = a.take(c.top_k * d);
            let moe = a.take(d);
            let y = a.take(d);
            let out = a.take(d);
            let ids = *ints as u32;
            let forced = ids + c.top_k as u32;
            *ints += 2 * c.top_k;
            visits.push(VisitSlots {
                layer, pass, sliding, boundary, h_in, blocks: blocks_before, blocks_after, n_in, att, msgs, ctl, mlp_ctl, s,
                xq, xk, xv, q, r, gate, sinks, k, v, dynk, dynv, kconv, vconv, qc, rc, bias, attn, gated, o, oconv, resid, n2,
                mixm, mlp_in, x, logits, wts, gu, act, down, moe, y, out, ids, forced,
            });
            out
        };
        let mut blocks: Vec<u32> = Vec::new();
        let mut h = emb;
        let mut vi = 0;
        for layer in 0..c.core_start {
            h = visit(&mut a, &mut ints, layer, 0, h, &mut blocks, None);
            vi += 1;
        }
        let prelude = (h, blocks.clone());
        for pass in 0..c.passes {
            let bank = (pass > 0).then(|| {
                let b = blocks[prelude.1.len() + 1..].to_vec();
                let dst = a.take(d);
                partials.push(Partial { before: vi, src: h, dst });
                (b, dst)
            });
            if pass > 0 {
                (h, blocks) = prelude.clone();
            }
            for (i, layer) in (c.core_start..c.core_end).enumerate() {
                let msgs = bank.as_ref().map(|(b, partial)| {
                    let mut src = b.clone();
                    src.push(*partial);
                    MsgSlots { bank: src, m: a.take(4 * d), core: i }
                });
                h = visit(&mut a, &mut ints, layer, pass, h, &mut blocks, msgs);
                vi += 1;
            }
        }
        for layer in c.core_end..c.n_layers {
            h = visit(&mut a, &mut ints, layer, 0, h, &mut blocks, None);
        }
        let parts = c.unpadded_vocab.div_ceil(ARG_CHUNK);
        let head = HeadSlots {
            h,
            blocks,
            n: a.take(d),
            f: a.take(d),
            y: a.take(d),
            logits: a.take(c.unpadded_vocab),
            pv: a.take(parts),
            pi: {
                let o = ints as u32;
                ints += parts;
                o
            },
            parts,
            argmax: {
                let o = ints as u32;
                ints += 4;
                o
            },
            argmax_v: a.take(4),
        };
        let hq_max = (0..c.n_layers).map(|l| c.attn_dims(l).0 * (c.attn_dims(l).2 + 2)).max().unwrap_or(0);
        let attn_part = a.take(ATTN_SPLITS * hq_max);
        let lora_tmp = a.take(super::cartridge::LORA_MAX_RANK);
        Plan { emb, visits, partials, head, token, attn_part, lora_tmp, arena_floats: a.0, ints }
    }
}

// ---------------------------------------------------------------------------------------------
// Per-sequence state.

/// What the KV cache stores (M5, `--kv`): f32, or IEEE half (half the bytes, and half the attention
/// core's traffic; M2 measured the rounding at 767 of 768 teacher-forced positions, as f32). With half
/// storage, keys and values are rounded to half where they are made (decode `attn_rows`, prefill
/// `pf_rows_op`), so a chunk's own rows, read from the arena, equal what the ring returns later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F32,
    Half,
}

impl KvFormat {
    pub fn parse(s: &str) -> Result<KvFormat, String> {
        match s {
            "f32" => Ok(KvFormat::F32),
            "half" => Ok(KvFormat::Half),
            _ => Err(format!("--kv takes f32 or half, not {s:?}")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            KvFormat::F32 => "f32",
            KvFormat::Half => "half",
        }
    }

    /// Bytes of one stored value.
    pub fn bytes(self) -> usize {
        match self {
            KvFormat::F32 => 4,
            KvFormat::Half => 2,
        }
    }
}

/// IEEE half bits to f32, exactly (the host's view of a half KV cache).
pub fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = ((h as u32 & 0x8000) << 16, (h >> 10) as u32 & 0x1f, h as u32 & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: man · 2^-24, normalised.
            let shift = man.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | ((man << shift) & 0x3ff) << 13
        }
        (31, _) => sign | 0x7f80_0000 | man << 13,
        _ => sign | (exp + 112) << 23 | man << 13,
    };
    f32::from_bits(bits)
}

#[derive(Clone, Copy, Debug)]
pub struct KvAt {
    pub k: u32,
    pub v: u32,
    pub cap: usize,
    pub window: Option<usize>,
    pub kvd: usize,
}

/// A sequence in progress: KV caches and convolution states for the 48 visits, the next position,
/// and any expert choice to force.
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    /// The KV caches, `kv_format` elements; `kv_at` offsets count elements.
    pub kv: Buffer,
    pub kv_format: KvFormat,
    pub conv: Buffer,
    pub kv_at: Vec<KvAt>,
    /// Per visit, the base of each convolution state (k, v, after attention, after the MoE); parity
    /// q of state j is at base + q · 3 · C_j.
    pub conv_at: Vec<[u32; 4]>,
    pub conv_c: Vec<[usize; 4]>,
    /// (visit, position) → experts to use instead of the router's choice.
    pub forced: RouteMap,
    /// S1c: the draft's taps, off (None) by default; off adds no dispatch and no buffer.
    pub taps: Option<TapsRing>,
}

/// S1c: the rows of the forward the DFlash2 draft reads (reference/taps.rs): per position, `[4][hidden]` f32,
/// the `h` handed to visits 5, 23 and 41 (the stream after visits 4, 22 and 40, raw) and the final hidden
/// (the head's input, after the final norm). A ring of `rows` positions: position p is in row p % rows, so the
/// rows of one step of several sessions (each its own ring) and the rows of one session at consecutive
/// positions (a verify) land apart, under any replay. Every decode step (`Engine::encode`) and prefill chunk
/// writes its positions' rows; the ring holds the last `rows` positions written.
pub struct TapsRing {
    pub buf: Buffer,
    pub rows: usize,
    pub hidden: usize,
}

/// S1c: the taps ring's default rows: the draft's window (2,048) and a verify's 8 rows.
pub const TAPS_RING: usize = 2048 + 8;

impl Session {
    /// Bytes of keys and values held (the positions a later query can still see) and allocated.
    pub fn kv_bytes(&self) -> (usize, usize) {
        let e = self.kv_format.bytes();
        let held = self.kv_at.iter().map(|k| 2 * self.pos.min(k.cap) * k.kvd * e).sum();
        let alloc = self.kv_at.iter().map(|k| 2 * k.cap * k.kvd * e).sum();
        (held, alloc)
    }

    /// The convolution state j of visit `vi` in parity q (3 rows of C).
    pub fn conv_state(&self, vi: usize, j: usize, q: usize) -> &[f32] {
        let c = self.conv_c[vi][j];
        let base = self.conv_at[vi][j] as usize + q * 3 * c;
        &metal::buffer_slice::<f32>(&self.conv, base + 3 * c)[base..]
    }

    /// S1c: the taps of positions `first..first + n`, `[n][4][hidden]` f32 (reference/taps.rs's layout). They
    /// must still be in the ring: written, and not overwritten by a position `rows` or more later.
    pub fn taps_rows(&self, first: usize, n: usize) -> Result<Vec<f32>, String> {
        let t = self.taps.as_ref().ok_or("this session's taps are off")?;
        if n > t.rows {
            return Err(format!("{n} taps rows from a ring of {}", t.rows));
        }
        let row = 4 * t.hidden;
        let all = metal::buffer_slice::<f32>(&t.buf, t.rows * row);
        let mut out = Vec::with_capacity(n * row);
        for p in first..first + n {
            let r = p % t.rows;
            out.extend_from_slice(&all[r * row..(r + 1) * row]);
        }
        Ok(out)
    }

    /// Keys and values of visit `vi` at position j (must still be in the ring), as f32.
    pub fn kv_row(&self, vi: usize, j: usize) -> (Vec<f32>, Vec<f32>) {
        let k = &self.kv_at[vi];
        let slot = j % k.cap;
        let n = (k.v as usize).max(k.k as usize) + k.cap * k.kvd;
        let (ko, vo) = (k.k as usize + slot * k.kvd, k.v as usize + slot * k.kvd);
        match self.kv_format {
            KvFormat::F32 => {
                let all = metal::buffer_slice::<f32>(&self.kv, n);
                (all[ko..ko + k.kvd].to_vec(), all[vo..vo + k.kvd].to_vec())
            }
            KvFormat::Half => {
                let all = metal::buffer_slice::<u16>(&self.kv, n);
                let f = |o: usize| all[o..o + k.kvd].iter().map(|&h| f16_to_f32(h)).collect();
                (f(ko), f(vo))
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Recording: one command buffer per token, or (profile) one per run of the same group.

type Cb = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type Enc = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;

pub(crate) struct Rec<'q> {
    queue: &'q ProtocolObject<dyn MTLCommandQueue>,
    profile: bool,
    /// Profile by kernel: every dispatch its own command buffer (INKPOT_PROFILE_KERNELS=1 with
    /// --profile); `kernels` holds each one's pipeline.
    per_kernel: bool,
    kernels: Vec<usize>,
    cur: Option<(Cb, Enc, Group)>,
    done: Vec<(Group, Cb)>,
    dispatches: usize,
    bytes: BTreeMap<Group, u64>,
    dispatch_count: BTreeMap<Group, usize>,
    /// B1: capture the dispatches instead of encoding them (`gpu::rows` replays them for several rows).
    pub(crate) capture: Option<Vec<Dispatch>>,
}

/// B1: one dispatch as `Rec::go` (or `go2`) received it.
pub(crate) struct Dispatch {
    pub(crate) g: Group,
    pub(crate) pl: Pipeline,
    pub(crate) p: Vec<u8>,
    pub(crate) binds: Vec<(usize, Buffer, usize)>,
    pub(crate) groups: (usize, usize),
    pub(crate) threads: usize,
    pub(crate) bytes: usize,
}

impl Dispatch {
    fn of<P: Copy>(g: Group, pl: &Pipeline, p: &P, binds: &[(usize, &Buffer, usize)], groups: (usize, usize), threads: usize, bytes: usize) -> Dispatch {
        // SAFETY: P is a plain #[repr(C)] parameter struct; its bytes are what `set_bytes` would copy.
        let pb = unsafe { std::slice::from_raw_parts(p as *const P as *const u8, std::mem::size_of::<P>()) }.to_vec();
        Dispatch { g, pl: pl.clone(), p: pb, binds: binds.iter().map(|&(i, b, o)| (i, b.clone(), o)).collect(), groups, threads, bytes }
    }
}

/// What one token cost.
#[derive(Clone, Debug, Default)]
pub struct StepStats {
    /// Encode + commit + wait, on the host.
    pub wall_s: f64,
    pub encode_s: f64,
    /// Σ GPUEndTime − GPUStartTime over the token's command buffers.
    pub gpu_s: f64,
    pub command_buffers: usize,
    pub dispatches: usize,
    /// Host waits on the GPU in this token.
    pub syncs: usize,
    /// Per group: GPU seconds (profile mode only: the sum over its command buffers), dispatches and
    /// bytes of weights and KV its kernels read.
    pub group_gpu_s: BTreeMap<Group, f64>,
    pub group_dispatches: BTreeMap<Group, usize>,
    pub group_bytes: BTreeMap<Group, u64>,
    /// The GPU's argmax (ties to the lower index) and its logit, when the head ran.
    pub argmax: Option<(u32, f32)>,
    /// Per-kernel profile: GPU seconds and dispatches per kernel name.
    pub kernel_gpu_s: BTreeMap<String, (f64, usize)>,
}

impl<'q> Rec<'q> {
    pub(crate) fn new(queue: &'q ProtocolObject<dyn MTLCommandQueue>, profile: bool) -> Rec<'q> {
        let per_kernel = profile && std::env::var("INKPOT_PROFILE_KERNELS").is_ok();
        Rec { queue, profile, per_kernel, kernels: Vec::new(), cur: None, done: Vec::new(), dispatches: 0, bytes: BTreeMap::new(), dispatch_count: BTreeMap::new(), capture: None }
    }

    fn encoder(&mut self, g: Group) -> Result<&Enc, String> {
        let switch = match &self.cur {
            None => true,
            Some((_, _, cg)) => self.per_kernel || (self.profile && *cg != g),
        };
        if switch {
            if let Some((cb, enc, cg)) = self.cur.take() {
                enc.endEncoding();
                cb.commit();
                self.done.push((cg, cb));
            }
            let cb = self.queue.commandBuffer().ok_or("commandBuffer failed")?;
            let enc = cb.computeCommandEncoder().ok_or("computeCommandEncoder failed")?;
            self.cur = Some((cb, enc, g));
        }
        Ok(&self.cur.as_ref().unwrap().1)
    }

    /// One dispatch: pipeline, parameters at buffer(0), the given bindings (index, buffer, byte
    /// offset), `groups` threadgroups of `threads`. `bytes`: weights and KV it reads, for the profile.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn go<P: Copy>(&mut self, g: Group, pl: &Pipeline, p: &P, binds: &[(usize, &Buffer, usize)], groups: usize, threads: usize, bytes: usize) -> Result<(), String> {
        if groups == 0 {
            return Ok(());
        }
        if let Some(c) = self.capture.as_mut() {
            c.push(Dispatch::of(g, pl, p, binds, (groups, 1), threads, bytes));
            return Ok(());
        }
        let enc = self.encoder(g)?;
        enc.setComputePipelineState(pl);
        metal::set_bytes(enc, p, 0);
        for &(i, b, off) in binds {
            metal::set_buffer_at(enc, b, off, i);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(metal::size1(groups), metal::size1(threads));
        if self.per_kernel {
            self.kernels.push(Retained::as_ptr(pl) as *const () as usize);
        }
        self.dispatches += 1;
        *self.bytes.entry(g).or_default() += bytes as u64;
        *self.dispatch_count.entry(g).or_default() += 1;
        Ok(())
    }

    /// As `go`, on a 2-D grid of threadgroups.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn go2<P: Copy>(&mut self, g: Group, pl: &Pipeline, p: &P, binds: &[(usize, &Buffer, usize)], groups: (usize, usize), threads: usize, bytes: usize) -> Result<(), String> {
        if groups.0 == 0 || groups.1 == 0 {
            return Ok(());
        }
        if let Some(c) = self.capture.as_mut() {
            c.push(Dispatch::of(g, pl, p, binds, groups, threads, bytes));
            return Ok(());
        }
        let enc = self.encoder(g)?;
        enc.setComputePipelineState(pl);
        metal::set_bytes(enc, p, 0);
        for &(i, b, off) in binds {
            metal::set_buffer_at(enc, b, off, i);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(metal::size2(groups.0, groups.1), metal::size1(threads));
        if self.per_kernel {
            self.kernels.push(Retained::as_ptr(pl) as *const () as usize);
        }
        self.dispatches += 1;
        *self.bytes.entry(g).or_default() += bytes as u64;
        *self.dispatch_count.entry(g).or_default() += 1;
        Ok(())
    }

    /// B1: one dispatch from its parts (a captured one, rebound or with other parameters).
    pub(crate) fn go_raw(&mut self, g: Group, pl: &Pipeline, p: &[u8], binds: &[(usize, &Buffer, usize)], groups: (usize, usize), threads: usize, bytes: usize) -> Result<(), String> {
        let enc = self.encoder(g)?;
        enc.setComputePipelineState(pl);
        metal::set_bytes_raw(enc, p, 0);
        for &(i, b, off) in binds {
            metal::set_buffer_at(enc, b, off, i);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(metal::size2(groups.0, groups.1), metal::size1(threads));
        if self.per_kernel {
            self.kernels.push(Retained::as_ptr(pl) as *const () as usize);
        }
        self.dispatches += 1;
        *self.bytes.entry(g).or_default() += bytes as u64;
        *self.dispatch_count.entry(g).or_default() += 1;
        Ok(())
    }

    /// Dispatches recorded so far.
    pub(crate) fn dispatched(&self) -> usize {
        self.dispatches
    }

    /// The pipelines of the dispatches, in order (per-kernel profile only).
    pub(crate) fn take_kernels(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.kernels)
    }

    pub(crate) fn finish(mut self) -> Result<(Vec<(Group, f64)>, usize, usize, BTreeMap<Group, u64>, BTreeMap<Group, usize>), String> {
        if let Some((cb, enc, cg)) = self.cur.take() {
            enc.endEncoding();
            cb.commit();
            self.done.push((cg, cb));
        }
        let mut times = Vec::with_capacity(self.done.len());
        for (g, cb) in &self.done {
            cb.waitUntilCompleted();
            if cb.status() != MTLCommandBufferStatus::Completed {
                let why = cb.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
                return Err(format!("command buffer status {:?}: {why}", cb.status()));
            }
            times.push((*g, cb.GPUEndTime() - cb.GPUStartTime()));
        }
        Ok((times, self.done.len(), self.dispatches, self.bytes, self.dispatch_count))
    }
}

// ---------------------------------------------------------------------------------------------

pub struct Engine<'a> {
    pub gpu: Gpu,
    pub w: GpuWeights,
    pub cfg: TextConfig,
    pub plan: Plan,
    pub arena: Buffer,
    pub ints: Buffer,
    pub(crate) dummy: Buffer,
    pub(crate) k: Kernels,
    pub(crate) pk: super::prefill::PfKernels,
    pub msl_compile_s: f64,
    pub math_fast: bool,
    /// Decode attention: keys a threadgroup takes (ATTN_KEYS; the tests force small splits).
    pub attn_keys: usize,
    /// Decode attention with a KV head's query heads in one threadgroup (`attention_gqa`, the same
    /// bits as `attention_split`); INKPOT_ATTN=split runs attention_split.
    pub attn_gqa: bool,
    /// Z1: with attn_gqa, run `attention_gqa0` and `attention_merge0` (G2's core as it was before Z1's E1 and E5;
    /// the same bits) instead: INKPOT_ATTN=gqa0.
    pub attn_gqa0: bool,
    /// INKPOT_KV_ROUND: 0 f32, 1 half, 2 BF16 values written to the KV cache (M2's measurement); 1
    /// whenever the cache stores half.
    pub kv_round: u32,
    /// What the KV cache stores (`--kv`).
    pub kv: KvFormat,
    pub(crate) kernel_names: Vec<(usize, &'static str)>,
    _st: &'a SafeTensors,
    /// M3: the pack the BF16 tensors come from (`--pack`).
    pub pack: Option<&'a crate::pack::Pack>,
}

pub(crate) fn rsqrt_div(n: usize) -> f32 {
    // The reference's divisor: ((n) as f64).sqrt() as f32.
    (n as f64).sqrt() as f32
}

impl<'a> Engine<'a> {
    pub fn new(st: &'a SafeTensors, rw: &Weights) -> Result<Engine<'a>, String> {
        Engine::with_kv(st, rw, KvFormat::F32)
    }

    /// As `new`, with the KV cache in `kv` (the kernels that read and write it are compiled for it).
    pub fn with_kv(st: &'a SafeTensors, rw: &Weights, kv: KvFormat) -> Result<Engine<'a>, String> {
        Engine::with_pack(st, rw, kv, None)
    }

    /// As `with_kv`, the BF16 tensors from `pack` (M3): checked against the model first.
    pub fn with_pack(st: &'a SafeTensors, rw: &Weights, kv: KvFormat, pack: Option<&'a crate::pack::Pack>) -> Result<Engine<'a>, String> {
        Engine::with_pf_tensor(st, rw, kv, pack, &std::env::var("INKPOT_PF_TENSOR").unwrap_or_default())
    }

    /// As `with_pack`, with the prefill's tensor-op mode given (INKPOT_PF_TENSOR's value; "" = off) rather
    /// than read from the environment (the tests: they run in threads of one process).
    pub fn with_pf_tensor(st: &'a SafeTensors, rw: &Weights, kv: KvFormat, pack: Option<&'a crate::pack::Pack>, pf_tensor: &str) -> Result<Engine<'a>, String> {
        if let Some(pk) = pack {
            pk.check_model(st)?;
            if pk.widths != crate::pack::codec::SIP {
                return Err(format!("{}: the packed kernels decode sip (3, 8), the pack is {:?}", pk.path.display(), pk.widths));
            }
        }
        let c = rw.cfg.clone();
        if c.conv_k != 4 {
            return Err(format!("the convolution kernels assume K = 4, the config has {}", c.conv_k));
        }
        let (hd_max, dims_ok) = (0..c.n_layers).fold((0, true), |(m, ok), l| {
            let (hq, hkv, hd) = c.attn_dims(l);
            (m.max(hd), ok && hq % hkv == 0)
        });
        if hd_max > 128 || !dims_ok || c.n_experts > 128 || c.top_k > 8 || c.hidden % 32 != 0 || c.intermediate % 32 != 0 {
            return Err("a kernel limit is exceeded (head size ≤ 128, experts ≤ 128, top-k ≤ 8, sizes multiples of 32)".into());
        }
        let gpu = Gpu::new()?;
        let t0 = Instant::now();
        // MTLMathModeSafe unless INKPOT_MATH=fast.
        let mode = match std::env::var("INKPOT_MATH").as_deref() {
            Ok("fast") => MTLMathMode::Fast,
            Ok("safe") | Err(_) => MTLMathMode::Safe,
            Ok(m) => return Err(format!("INKPOT_MATH takes fast or safe, not {m:?}")),
        };
        // The NVFP4 decode GEMVs' E2M1 decode: table-free (the same bits), or INKPOT_NV_TABLE=1 the table.
        let nv_table = if std::env::var("INKPOT_NV_TABLE").is_ok() { "#define INKPOT_NV_TABLE 1\n" } else { "" };
        let kv_def = if kv == KvFormat::Half { "#define INKPOT_KV_HALF 1\n" } else { "" };
        let pf_src = if pf_tensor.is_empty() { "" } else { super::prefill::PF_TENSOR_SOURCE };
        let lib = gpu.library_with(&format!("{kv_def}{nv_table}{SOURCE}{pf_src}"), mode)?;
        let kv_round = match (std::env::var("INKPOT_KV_ROUND").as_deref(), kv) {
            (Ok("half"), _) | (Ok("f32") | Err(_), KvFormat::Half) => 1,
            (Ok("bf16"), KvFormat::F32) => 2,
            (Ok("f32") | Err(_), KvFormat::F32) => 0,
            (Ok(m), _) => return Err(format!("INKPOT_KV_ROUND takes half, bf16 or f32 (half or f32 with --kv half), not {m:?}")),
        };
        let msl_compile_s = t0.elapsed().as_secs_f64();
        let names = std::cell::RefCell::new(Vec::new());
        let p = |n: &'static str| -> Result<Pipeline, String> {
            let pl = gpu.pipeline(&lib, n)?;
            names.borrow_mut().push((Retained::as_ptr(&pl) as *const () as usize, n));
            let (max, width) = metal::pipeline_limits(&pl);
            if width != 32 || max < TPG {
                return Err(format!("kernel {n}: simd width {width}, at most {max} threads per group; it needs 32 and {TPG}"));
            }
            Ok(pl)
        };
        let k = Kernels {
            embed: p("embed")?,
            rms_norm: p("rms_norm")?,
            depth_mix: p("depth_mix")?,
            gemv: p("gemv_bf16")?,
            route: p("route_topk")?,
            w13_nv: p("experts_w13_nvfp4")?,
            w13_mx: p("experts_w13_mxfp8")?,
            w2_nv: p("experts_w2_nvfp4")?,
            w2_mx: p("experts_w2_mxfp8")?,
            bias: p("bias_table")?,
            bias16: p("pf_bias16")?,
            arg_part: p("argmax_part")?,
            arg_final: p("argmax_final")?,
            dec_nv: p("decode_nvfp4")?,
            dec_mx: p("decode_mxfp8")?,
            gemv_multi: p("gemv_multi")?,
            attn_rows: p("attn_rows")?,
            ctl_down: p("ctl_down")?,
            ctl_out: p("ctl_out")?,
            mix_n: p("depth_mix_n")?,
            gemv_conv: p("gemv_conv")?,
            attn_split: p("attention_split")?,
            attn_gqa: p("attention_gqa")?,
            attn_gqa0: p("attention_gqa0")?,
            attn_merge: p("attention_merge")?,
            attn_merge0: p("attention_merge0")?,
            norm_gemv: p("norm_gemv")?,
            gemv_px: p("gemv_px")?,
            gemv_multi_px: p("gemv_multi_px")?,
            ctl_down_px: p("ctl_down_px")?,
            ctl_out_px: p("ctl_out_px")?,
            gemv_conv_px: p("gemv_conv_px")?,
            norm_gemv_px: p("norm_gemv_px")?,
            embed_px: p("embed_px")?,
            px_decode: p("px_decode_rows")?,
            taps_copy: p("taps_copy")?,
            lora_a_bf16: p("lora_a_bf16")?,
            lora_a_f32: p("lora_a_f32")?,
            lora_b_bf16: p("lora_b_add_bf16")?,
            lora_b_f32: p("lora_b_add_f32")?,
            short_conv_resid_1: p("short_conv_resid_1")?,
            gate_combine_1: p("gate_combine_1")?,
            rows: super::rows::RowKernels::new(&gpu, &lib)?,
        };
        let pk = super::prefill::PfKernels::new(&gpu, &lib, pf_tensor)?;
        if pack.is_some() && pk.tensor_gemm() && !pk.tensor_gemm_staged() {
            // pf_gemm_tmm reads BF16 W; under --pack the dense weights are coded, and only the staged path
            // (T2: px_stage decodes a coded W into a BF16 staging buffer that pf_gemm_tmm reads) runs what
            // the mode says. A tensor-op GEMM without it would read BF16 in place, which --pack does not map.
            return Err("INKPOT_PF_TENSOR=1 and 2 under --pack need the staged tensor-op GEMM (px_stage), which this build \
                        did not compile: run without the pack (inkpot run: no --pack; inkpot serve: --no-pack)"
                .into());
        }
        let w = GpuWeights::new(&gpu, st, rw, pack, rw.edit)?;
        let plan = Plan::new(&c);
        let arena = gpu.buffer(plan.arena_floats * 4)?;
        let ints = gpu.buffer(plan.ints * 4)?;
        let dummy = gpu.buffer(64)?;
        let kernel_names = names.into_inner();
        Ok(Engine { gpu, w, cfg: c, plan, arena, ints, dummy, k, pk, msl_compile_s, math_fast: mode == MTLMathMode::Fast, attn_keys: ATTN_KEYS, attn_gqa: std::env::var("INKPOT_ATTN").map_or(true, |v| v != "split"), attn_gqa0: std::env::var("INKPOT_ATTN").is_ok_and(|v| v == "gqa0"), kv_round, kv, kernel_names, _st: st, pack })
    }

    /// A fresh sequence with room for `max_ctx` positions.
    pub fn session(&self, max_ctx: usize) -> Result<Session, String> {
        self.session_with(max_ctx, 0)
    }

    /// S1a: a fresh sequence for the verify of up to `nmax` rows (`gpu::verify`): its sliding visits' rings hold
    /// window + nmax − 1 positions (the window stays), so a verify's rows can all write their KV before any reads and
    /// a rejected row evicts nothing a later window needs. Full visits as `session`.
    pub fn session_verify(&self, max_ctx: usize, nmax: usize) -> Result<Session, String> {
        self.session_with(max_ctx, nmax.saturating_sub(1))
    }

    /// `session` with the sliding rings `slack` positions longer than the window (0: `session`'s, byte for byte).
    fn session_with(&self, max_ctx: usize, slack: usize) -> Result<Session, String> {
        let c = &self.cfg;
        let mut kv_at = Vec::new();
        let mut conv_at = Vec::new();
        let mut conv_c = Vec::new();
        let (mut kvn, mut cn) = (0usize, 0usize);
        for vs in &self.plan.visits {
            let (_, hkv, hd) = c.attn_dims(vs.layer);
            let kvd = hkv * hd;
            let window = vs.sliding.then_some(c.window);
            let cap = window.map_or(max_ctx, |w| (w + slack).min(max_ctx)).max(1);
            let k = kvn;
            kvn += cap * kvd;
            let v = kvn;
            kvn += cap * kvd;
            kv_at.push(KvAt { k: u32::try_from(k).map_err(|_| "KV too large")?, v: u32::try_from(v).map_err(|_| "KV too large")?, cap, window, kvd });
            let cs = [kvd, kvd, c.hidden, c.hidden];
            let mut at = [0u32; 4];
            for (j, &ch) in cs.iter().enumerate() {
                at[j] = cn as u32;
                cn += 2 * 3 * ch;
            }
            conv_at.push(at);
            conv_c.push(cs);
        }
        u32::try_from(kvn).map_err(|_| "KV too large")?; // the kernels' u32 offsets reach the last visit's end
        let kv = self.gpu.buffer(kvn * self.kv.bytes())?;
        let conv = self.gpu.buffer(cn * 4)?;
        metal::buffer_slice_mut::<f32>(&conv, cn).fill(0.0);
        let mut s = Session { pos: 0, max_ctx, kv, kv_format: self.kv, conv, kv_at, conv_at, conv_c, forced: RouteMap::new(), taps: None };
        // S1c's proofs: INKPOT_TAPS=1 turns the taps on in every session (`inkpot run`, `scripts/b1/tf.sh`).
        if std::env::var("INKPOT_TAPS").is_ok_and(|v| v == "1") {
            self.taps_on(&mut s, TAPS_RING)?;
        }
        Ok(s)
    }

    /// Allocate a standalone `TapsRing` of `rows` positions (4 × hidden floats per row).
    pub fn taps_ring(&self, rows: usize) -> Result<TapsRing, String> {
        let d = self.cfg.hidden;
        if rows == 0 || u32::try_from(rows * 4 * d).is_err() {
            return Err(format!("a taps ring of {rows} rows"));
        }
        for &v in &crate::reference::taps::INKLING2_TAP_VISITS {
            if v >= self.plan.visits.len() {
                return Err(format!("the taps read visit {v}'s input; the model has {} visits", self.plan.visits.len()));
            }
        }
        let buf = self.gpu.buffer(rows * 4 * d * 4)?;
        metal::buffer_slice_mut::<f32>(&buf, rows * 4 * d).fill(0.0);
        Ok(TapsRing { buf, rows, hidden: d })
    }

    /// Turn the session's taps on, a ring of `rows` positions (`TAPS_RING` for the draft).
    pub fn taps_on(&self, s: &mut Session, rows: usize) -> Result<(), String> {
        s.taps = Some(self.taps_ring(rows)?);
        Ok(())
    }

    /// S1c: one taps copy: `rows` rows from the arena (`a`), each job (source offset, slot), into the ring rows
    /// of positions `pos0..`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn taps_copy(&self, rec: &mut Rec, a: &Buffer, t: &TapsRing, pos0: usize, rows: usize, stride: usize, jobs: &[(u32, usize)]) -> Result<(), String> {
        assert!(!jobs.is_empty() && jobs.len() <= 4);
        let mut p = TapsP { d: t.hidden as u32, jobs: jobs.len() as u32, ring: t.rows as u32, pos0: (pos0 % t.rows) as u32, stride: stride as u32, src: [0; 4], slot: [0; 4] };
        for (j, &(src, slot)) in jobs.iter().enumerate() {
            (p.src[j], p.slot[j]) = (src, slot as u32);
        }
        rec.go2(Group::Other, &self.k.taps_copy, &p, &[(1, a, 0), (2, &t.buf, 0)], (jobs.len(), rows), TPG, 0)
    }

    pub fn read(&self, off: u32, n: usize) -> &[f32] {
        let o = off as usize;
        &metal::buffer_slice::<f32>(&self.arena, o + n)[o..]
    }

    pub fn read_ints(&self, off: u32, n: usize) -> &[u32] {
        let o = off as usize;
        &metal::buffer_slice::<u32>(&self.ints, o + n)[o..]
    }

    /// The softcapped logits (unpadded) of the last token that ran the head.
    pub fn logits(&self) -> &[f32] {
        self.read(self.plan.head.logits, self.cfg.unpadded_vocab)
    }

    /// The experts chosen at visit `vi` in the last token, in rank order.
    pub fn chosen(&self, vi: usize) -> Vec<usize> {
        self.read_ints(self.plan.visits[vi].ids, self.cfg.top_k).iter().map(|&e| e as usize).collect()
    }

    /// 1 + α · ln(max((pos + 1) / n_floor, 1)), as `Reference::tau`.
    pub fn tau(&self, pos: usize) -> f32 {
        let c = &self.cfg;
        1.0 + c.log_alpha * ((pos as f32 + 1.0) / c.log_n_floor).max(1.0).ln()
    }

    /// Run one token at position `s.pos`; `head`: also the head and the argmax.
    pub fn step(&self, s: &mut Session, token: u32, head: bool, profile: bool) -> Result<StepStats, String> {
        self.step_with_adapter(s, token, head, profile, None)
    }

    /// As `step`, with an optional active low-rank character cartridge / live knobs.
    /// When `adapter` is `None` or empty, executes zero extra dispatches (bit-identical to `step`).
    pub fn step_with_adapter(
        &self,
        s: &mut Session,
        token: u32,
        head: bool,
        profile: bool,
        adapter: Option<&super::cartridge::GpuActiveAdapter>,
    ) -> Result<StepStats, String> {
        if s.pos >= s.max_ctx {
            return Err(format!("position {} is past the session's {} positions", s.pos, s.max_ctx));
        }
        if token as usize >= self.cfg.vocab {
            return Err(format!("token {token} is outside the vocabulary"));
        }
        let t0 = Instant::now();
        let ints = metal::buffer_slice_mut::<u32>(&self.ints, self.plan.ints);
        ints[self.plan.token as usize] = token;
        for (vi, vs) in self.plan.visits.iter().enumerate() {
            let f = vs.forced as usize;
            match s.forced.get(&(vi, s.pos)) {
                Some(e) => {
                    if e.len() != self.cfg.top_k || e.iter().any(|&x| x >= self.cfg.n_experts) {
                        return Err(format!("forced routes at visit {vi}, position {}: {e:?}", s.pos));
                    }
                    for (j, &x) in e.iter().enumerate() {
                        ints[f + j] = x as u32;
                    }
                }
                None => ints[f] = NONE,
            }
        }
        let mut rec = Rec::new(&self.gpu.queue, profile);
        self.encode_with_adapter(&mut rec, s, head, adapter)?;
        let encode_s = t0.elapsed().as_secs_f64();
        let kernels = rec.take_kernels();
        let (times, cbs, dispatches, bytes, dcount) = rec.finish()?;
        let mut kernel_gpu_s: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        if kernels.len() == times.len() {
            for (k, t) in kernels.iter().zip(&times) {
                let name = self.kernel_names.iter().find(|x| x.0 == *k).map_or("?", |x| x.1);
                let e = kernel_gpu_s.entry(name.to_string()).or_default();
                e.0 += t.1;
                e.1 += 1;
            }
        }
        let wall_s = t0.elapsed().as_secs_f64();
        let mut st = StepStats {
            wall_s,
            encode_s,
            gpu_s: times.iter().map(|t| t.1).sum(),
            command_buffers: cbs,
            dispatches,
            syncs: 1,
            group_bytes: bytes,
            group_dispatches: dcount,
            kernel_gpu_s,
            ..Default::default()
        };
        if profile {
            for (g, t) in times {
                *st.group_gpu_s.entry(g).or_default() += t;
            }
        }
        if head {
            let i = self.read_ints(self.plan.head.argmax, 1)[0];
            st.argmax = Some((i, self.read(self.plan.head.argmax_v, 1)[0]));
        }
        s.pos += 1;
        Ok(st)
    }

    /// P1: emit `y += sum_j scale_j * B_j @ (A_j @ x)` for `rows` rows on `arena` if `(layer, target)` has active terms.
    /// Executes zero dispatches when `adapter` is `None` or has no active terms on `(layer, target)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lora_add_rows(
        &self,
        rec: &mut Rec,
        arena: &Buffer,
        tmp_off: u32,
        adapter: Option<&super::cartridge::GpuActiveAdapter>,
        layer: usize,
        target: crate::cartridge::Target,
        x: u32,
        ldx: usize,
        y: u32,
        ldy: usize,
        rows: usize,
        group: Group,
    ) -> Result<(), String> {
        let Some(ad) = adapter else { return Ok(()) };
        let terms = ad.terms(layer, target);
        if terms.is_empty() {
            return Ok(());
        }
        for t in terms {
            if t.scale == 0.0 {
                continue;
            }
            let p = t.pair;
            let pa = LoraAP {
                rows: rows as u32,
                rank: p.rank as u32,
                in_dim: p.in_dim as u32,
                x,
                ldx: ldx as u32,
                tmp: tmp_off,
                tmp_stride: p.rank as u32,
            };
            let pl_a = if p.a_f32 { &self.k.lora_a_f32 } else { &self.k.lora_a_bf16 };
            let a_bytes = p.rank * p.in_dim * if p.a_f32 { 4 } else { 2 };
            rec.go2(
                group,
                pl_a,
                &pa,
                &[(1, arena, 0), (2, &ad.buf, p.a_off)],
                (p.rank.div_ceil(RPG), rows),
                TPG,
                a_bytes,
            )?;
            let pb = LoraBP {
                rows: rows as u32,
                rank: p.rank as u32,
                out_dim: p.out_dim as u32,
                tmp: tmp_off,
                tmp_stride: p.rank as u32,
                y,
                ldy: ldy as u32,
                scale: t.scale,
            };
            let pl_b = if p.b_f32 { &self.k.lora_b_f32 } else { &self.k.lora_b_bf16 };
            let b_bytes = p.out_dim * p.rank * if p.b_f32 { 4 } else { 2 };
            rec.go2(
                group,
                pl_b,
                &pb,
                &[(1, arena, 0), (2, &ad.buf, p.b_off)],
                (p.out_dim.div_ceil(TPG), rows),
                TPG,
                b_bytes,
            )?;
        }
        Ok(())
    }

    pub(crate) fn wb(&self, t: &T) -> (&Buffer, usize) {
        (self.w.buf(t), t.off)
    }

    /// The embedding kernel for the table as stored (BF16, or coded: one row decoded inside), and
    /// the bytes one row reads.
    pub(crate) fn embed_kernel<'k>(&self, raw: &'k Pipeline, packed: &'k Pipeline) -> Result<(&'k Pipeline, usize), String> {
        let (w, d) = (&self.w.embed, self.cfg.hidden);
        match w.px {
            Some(px) if px.cols == d && px.seg == d && d <= 4096 => Ok((packed, px.payload / px.rows)),
            Some(px) => Err(format!("a coded embedding {}×{} (the kernel decodes whole rows of at most 4096)", px.rows, px.cols)),
            None => Ok((raw, d * 2)),
        }
    }

    fn norm(&self, rec: &mut Rec, jobs: &[(u32, u32, Option<&T>)], group: Group) -> Result<(), String> {
        assert!(!jobs.is_empty() && jobs.len() <= 4);
        let mut p = NormP { d: self.cfg.hidden as u32, eps: self.cfg.eps, weighted: 0, src: [0; 4], dst: [0; 4] };
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &self.arena, 0)];
        let mut bytes = 0;
        for j in 0..4 {
            match jobs.get(j) {
                Some(&(src, dst, w)) => {
                    p.src[j] = src;
                    p.dst[j] = dst;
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
        rec.go(group, &self.k.rms_norm, &p, &binds, jobs.len(), TPG, bytes)
    }

    fn mix(&self, rec: &mut Rec, sources: &[u32], queries: &[T], out: u32, group: Group) -> Result<(), String> {
        assert!(!sources.is_empty() && sources.len() <= 8 && !queries.is_empty() && queries.len() <= 4);
        let d = self.cfg.hidden;
        let mut p = MixP { n: sources.len() as u32, d: d as u32, out, scale: (d as f32).powf(-0.5), src: [0; 8] };
        p.src[..sources.len()].copy_from_slice(sources);
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &self.arena, 0)];
        for j in 0..4 {
            let (b, o) = self.wb(&queries[j.min(queries.len() - 1)]);
            binds.push((2 + j, b, o));
        }
        rec.go(group, &self.k.depth_mix, &p, &binds, queries.len(), TPG, queries.iter().map(|q| q.bytes).sum())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, rec: &mut Rec, group: Group, w: &T, rows: usize, cols: usize, x: u32, y: u32, cap: f32) -> Result<(), String> {
        let p = GemvP { rows: rows as u32, cols: cols as u32, x, y, cap };
        let (b, o) = self.wb(w);
        match w.px {
            Some(px) => {
                assert!(px.cols == cols && px.seg == cols && rows <= px.rows, "gemv {rows} × {cols} on a coded {}×{}", px.rows, px.cols);
                let bytes = (px.payload as f64 * rows as f64 / px.rows as f64) as usize;
                rec.go(group, &self.k.gemv_px, &p, &[(1, &self.arena, 0), (2, b, o)], rows.div_ceil(RPG), TPG, bytes)
            }
            None => {
                assert!(cols % 8 == 0 && rows * cols * 2 <= w.bytes, "gemv {rows} × {cols} on a tensor of {} bytes", w.bytes);
                rec.go(group, &self.k.gemv, &p, &[(1, &self.arena, 0), (2, b, o)], rows.div_ceil(RPG), TPG, rows * cols * 2)
            }
        }
    }

    /// Convolution state j of visit `vi`: (the parity this position reads, the one it writes).
    fn parities(&self, s: &Session, pos: usize, vi: usize, j: usize) -> (u32, u32) {
        let ch = s.conv_c[vi][j];
        let par = pos % 2;
        let base = s.conv_at[vi][j];
        (base + (par * 3 * ch) as u32, base + ((1 - par) * 3 * ch) as u32)
    }

    /// The depth mix over `blocks` and rms(h) (formed inside, and written to `nout`).
    fn mix_n(&self, rec: &mut Rec, blocks: &[u32], h: u32, nout: u32, queries: &[T], out: u32) -> Result<(), String> {
        assert!(blocks.len() < RPG && !queries.is_empty() && queries.len() <= 4, "depth_mix_n takes a simdgroup per source");
        let d = self.cfg.hidden;
        let mut p = MixNP { n: blocks.len() as u32 + 1, d: d as u32, out, h, nout, scale: (d as f32).powf(-0.5), eps: self.cfg.eps, src: [0; 8] };
        p.src[..blocks.len()].copy_from_slice(blocks);
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &self.arena, 0)];
        for j in 0..4 {
            let (b, o) = self.wb(&queries[j.min(queries.len() - 1)]);
            binds.push((2 + j, b, o));
        }
        rec.go(Group::Other, &self.k.mix_n, &p, &binds, queries.len(), TPG, queries.iter().map(|q| q.bytes).sum())
    }

    /// The attention input norms and several BF16 GEMVs of `cols` columns in one dispatch: (matrix,
    /// rows, the norm's input, its weight (of `norms`), x (the norm's output), y) each; every row as
    /// `gemv`.
    #[allow(clippy::type_complexity)]
    fn gemv_multi(&self, rec: &mut Rec, group: Group, jobs: &[(&T, usize, u32, usize, u32, u32)], norms: &[&T], cols: usize) -> Result<(), String> {
        assert!(!jobs.is_empty() && jobs.len() <= 8 && cols % 8 == 0 && !norms.is_empty() && norms.len() <= 3);
        let mut p = GemvMP { cols: cols as u32, n: jobs.len() as u32, start: [0; 9], rows: [0; 8], src: [0; 8], x: [0; 8], y: [0; 8], wsel: [0; 8], eps: self.cfg.eps };
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &self.arena, 0)];
        let mut bytes = 0;
        let mut at = 0usize;
        let mut packed = 0u32;
        for (j, &(w, rows, src, wsel, x, y)) in jobs.iter().enumerate() {
            match w.px {
                Some(px) => {
                    assert!(px.cols == cols && px.seg == cols && rows == px.rows, "gemv {rows} × {cols} on a coded {}×{}", px.rows, px.cols);
                    packed |= 1 << j;
                    bytes += px.payload;
                }
                None => {
                    assert!(rows * cols * 2 <= w.bytes, "gemv {rows} × {cols} on a tensor of {} bytes", w.bytes);
                    bytes += rows * cols * 2;
                }
            }
            (p.start[j], p.rows[j], p.src[j], p.wsel[j], p.x[j], p.y[j]) = (at as u32, rows as u32, src, wsel as u32, x, y);
            at += rows.div_ceil(RPG) * RPG;
            let (b, o) = self.wb(w);
            binds.push((2 + j, b, o));
        }
        for j in jobs.len()..8 {
            binds.push((2 + j, &self.dummy, 0));
        }
        for j in jobs.len()..9 {
            p.start[j] = at as u32;
        }
        for k in 0..3 {
            let (b, o) = self.wb(norms[k.min(norms.len() - 1)]);
            binds.push((10 + k, b, o));
        }
        if packed != 0 {
            return rec.go(group, &self.k.gemv_multi_px, &GemvMPx { m: p, packed }, &binds, at / RPG, TPG, bytes);
        }
        rec.go(group, &self.k.gemv_multi, &p, &binds, at / RPG, TPG, bytes)
    }

    /// `MessageGate`: [rms(x), rms(m)] → down → forget, gain → (1 − tanh f) · x + tanh g · m.
    /// Up to three controllers (independent ones: the q, k and v of a visit) in two dispatches: the
    /// norms with the down projections (ctl_down), then forget, gain and the combinations (ctl_out).
    /// Each job: (controller, x, m, slots).
    fn controllers(
        &self,
        rec: &mut Rec,
        jobs: &[(&Ctl, u32, u32, &CtlSlots)],
        layer: usize,
        slots: &[crate::cartridge::CtlSlot],
        adapter: Option<&super::cartridge::GpuActiveAdapter>,
    ) -> Result<(), String> {
        let (d, rank) = (self.cfg.hidden, self.cfg.gate_rank);
        assert!(!jobs.is_empty() && jobs.len() <= 3 && jobs.len() == slots.len());
        if rank % 8 != 0 || !(rank / 8).is_power_of_two() || rank > 256 || rank % 2 != 0 {
            return Err(format!("ctl_out assumes rank / 8 a power of two ≤ 32, the rank is {rank}"));
        }
        if (2 * d / 8) % 4 != 0 {
            return Err("ctl_down splits a row of 2d in four: d must be a multiple of 16".into());
        }
        let n = jobs.len();
        let mut p = CtlDownP { d: d as u32, rank: rank as u32, jobs: n as u32, x: [0; 3], m: [0; 3], cat: [0; 3], s: [0; 3], eps: self.cfg.eps };
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &self.arena, 0)];
        let mut bytes = 0;
        let mut packed = 0u32;
        for j in 0..3 {
            let (ctl, x, m, sl) = jobs[j.min(n - 1)];
            (p.x[j], p.m[j], p.cat[j], p.s[j]) = (x, m, sl.cat, sl.s);
            let (b, o) = self.wb(&ctl.down);
            binds.push((2 + j, b, o));
            if let Some(px) = ctl.down.px {
                if px.rows != rank || px.cols != 2 * d || px.seg * 4 != 2 * d {
                    return Err(format!("a coded controller down projection {}×{} in segments of {}; ctl_down_px wants {rank}×{} in quarters", px.rows, px.cols, px.seg, 2 * d));
                }
                packed |= 1 << j;
            }
            if j < n {
                bytes += ctl.down.read_bytes();
            }
        }
        if packed != 0 {
            rec.go(Group::Other, &self.k.ctl_down_px, &CtlDownPx { m: p, packed }, &binds, n * rank.div_ceil(2), TPG, bytes)?;
        } else {
            rec.go(Group::Other, &self.k.ctl_down, &p, &binds, n * rank.div_ceil(2), TPG, bytes)?;
        }
        if let Some(ad) = adapter {
            for (j, &slot) in slots.iter().enumerate() {
                let (_, _, _, sl) = jobs[j];
                self.lora_add_rows(rec, &self.arena, self.plan.lora_tmp, Some(ad), layer, crate::cartridge::Target::CtrlDown(slot), sl.cat, 2 * d, sl.s, rank, 1, Group::Other)?;
            }
        }
        let per_sg = 32 / (rank / 8);
        let tgs = d.div_ceil(per_sg * RPG);
        let mut p = CtlOutP { d: d as u32, rank: rank as u32, jobs: n as u32, tgs: tgs as u32, s: [0; 3], f: [0; 3], g: [0; 3], x: [0; 3], m: [0; 3], out: [0; 3] };
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &self.arena, 0)];
        let mut bytes = 0;
        let mut packed = 0u32;
        for j in 0..3 {
            let (ctl, x, m, sl) = jobs[j.min(n - 1)];
            (p.s[j], p.f[j], p.g[j], p.x[j], p.m[j], p.out[j]) = (sl.s, sl.f, sl.g, x, m, sl.out);
            let (fb, fo) = self.wb(&ctl.forget);
            let (gb, go) = self.wb(&ctl.gain);
            binds.push((2 + 2 * j, fb, fo));
            binds.push((3 + 2 * j, gb, go));
            for (bit, t) in [(2 * j, &ctl.forget), (2 * j + 1, &ctl.gain)] {
                if let Some(px) = t.px {
                    if px.rows != d || px.cols != rank || px.seg != rank {
                        return Err(format!("a coded controller forget/gain {}×{}; ctl_out_px wants {d}×{rank}", px.rows, px.cols));
                    }
                    packed |= 1 << bit;
                }
            }
            if j < n {
                bytes += ctl.forget.read_bytes() + ctl.gain.read_bytes();
            }
        }
        if packed != 0 {
            rec.go(Group::Other, &self.k.ctl_out_px, &CtlOutPx { m: p, packed }, &binds, n * tgs, TPG, bytes)?;
        } else {
            rec.go(Group::Other, &self.k.ctl_out, &p, &binds, n * tgs, TPG, bytes)?;
        }
        if let Some(ad) = adapter {
            for (j, &slot) in slots.iter().enumerate() {
                let (_, x, m, sl) = jobs[j];
                let has_f = !ad.terms(layer, crate::cartridge::Target::CtrlForget(slot)).is_empty();
                let has_g = !ad.terms(layer, crate::cartridge::Target::CtrlGain(slot)).is_empty();
                if has_f || has_g {
                    if has_f {
                        self.lora_add_rows(rec, &self.arena, self.plan.lora_tmp, Some(ad), layer, crate::cartridge::Target::CtrlForget(slot), sl.s, rank, sl.f, d, 1, Group::Other)?;
                    }
                    if has_g {
                        self.lora_add_rows(rec, &self.arena, self.plan.lora_tmp, Some(ad), layer, crate::cartridge::Target::CtrlGain(slot), sl.s, rank, sl.g, d, 1, Group::Other)?;
                    }
                    let gp = Gate1P { d: d as u32, x, m, f: sl.f, g: sl.g, out: sl.out };
                    rec.go(Group::Other, &self.k.gate_combine_1, &gp, &[(1, &self.arena, 0)], d.div_ceil(TPG), TPG, 0)?;
                }
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn encode(&self, rec: &mut Rec, s: &Session, head: bool) -> Result<(), String> {
        self.encode_at_with_adapter(rec, s, s.pos, head, None)
    }

    pub(crate) fn encode_with_adapter(&self, rec: &mut Rec, s: &Session, head: bool, adapter: Option<&super::cartridge::GpuActiveAdapter>) -> Result<(), String> {
        self.encode_at_with_adapter(rec, s, s.pos, head, adapter)
    }

    /// `encode` at position `pos` of `s` (S1a: the verify's rows, each at its own position of one session).
    pub(crate) fn encode_at(&self, rec: &mut Rec, s: &Session, pos: usize, head: bool) -> Result<(), String> {
        self.encode_at_with_adapter(rec, s, pos, head, None)
    }

    pub(crate) fn encode_at_with_adapter(&self, rec: &mut Rec, s: &Session, pos: usize, head: bool, adapter: Option<&super::cartridge::GpuActiveAdapter>) -> Result<(), String> {
        let c = &self.cfg;
        let w = &self.w;
        let pl = &self.plan;
        let (eb, eo) = self.wb(&w.embed);
        let (nb, no) = self.wb(&w.embed_norm);
        let p = EmbedP { d: c.hidden as u32, tok: pl.token, out: pl.emb, eps: c.eps };
        let (embed, row_bytes) = self.embed_kernel(&self.k.embed, &self.k.embed_px)?;
        rec.go(Group::Other, embed, &p, &[(1, &self.arena, 0), (2, eb, eo), (3, nb, no), (8, &self.ints, 0)], 1, TPG, row_bytes + c.hidden * 2)?;
        for (vi, vs) in pl.visits.iter().enumerate() {
            for part in pl.partials.iter().filter(|x| x.before == vi) {
                self.norm(rec, &[(part.src, part.dst, None)], Group::Other)?;
            }
            self.encode_visit(rec, s, pos, vi, vs, adapter)?;
        }
        // The final hidden: with the head, and (S1c) for the taps without it.
        if head || s.taps.is_some() {
            let h = &pl.head;
            let d = c.hidden;
            self.norm(rec, &[(h.h, h.n, None)], Group::Head)?;
            let mut src = h.blocks.clone();
            src.push(h.n);
            self.mix(rec, &src, std::slice::from_ref(&w.final_query), h.f, Group::Head)?;
            self.norm(rec, &[(h.f, h.y, Some(&w.norm))], Group::Head)?;
            if head {
                self.gemv(rec, Group::Head, &w.unembed, c.unpadded_vocab, d, h.y, h.logits, c.final_softcap)?;
                let p = ArgP { n: c.unpadded_vocab as u32, src: h.logits, chunk: ARG_CHUNK as u32, pv: h.pv, pi: h.pi, out: h.argmax, outv: h.argmax_v };
                rec.go(Group::Head, &self.k.arg_part, &p, &[(1, &self.arena, 0), (8, &self.ints, 0)], h.parts, TPG, 0)?;
                let p = ArgP { n: h.parts as u32, ..p };
                rec.go(Group::Head, &self.k.arg_final, &p, &[(1, &self.arena, 0), (8, &self.ints, 0)], 1, TPG, 0)?;
            }
        }
        // S1c: the taps of this position (the arena is the row's under a replay; the ring row is the position's).
        if let Some(t) = &s.taps {
            let tv = crate::reference::taps::INKLING2_TAP_VISITS;
            let jobs = [(pl.visits[tv[0]].h_in, 0), (pl.visits[tv[1]].h_in, 1), (pl.visits[tv[2]].h_in, 2), (pl.head.y, 3)];
            self.taps_copy(rec, &self.arena, t, pos, 1, 0, &jobs)?;
        }
        Ok(())
    }

    fn encode_visit(&self, rec: &mut Rec, s: &Session, pos: usize, vi: usize, vs: &VisitSlots, adapter: Option<&super::cartridge::GpuActiveAdapter>) -> Result<(), String> {
        let c = &self.cfg;
        let l = &self.w.layers[vs.layer];
        let d = c.hidden;
        let (hq, hkv, hd) = c.attn_dims(vs.layer);
        let kvd = hkv * hd;
        let r_len = c.rel_len(vs.layer);
        let a = &self.arena;

        // The block's partial state, and the attention input mixed over depth (the norm inside the
        // mix; layer 0 has no mix and needs n_in as its block state).
        match vs.att {
            Some(att) => self.mix_n(rec, &vs.blocks, vs.h_in, vs.n_in, &l.attn_query, att)?,
            None => self.norm(rec, &[(vs.h_in, vs.n_in, None)], Group::Other)?,
        }
        // Passes 2..: the messages, and the q, k, v controllers.
        let bases = match (vs.att, vs.sliding) {
            (None, _) => [vs.h_in; 3],
            (Some(x), true) => [x; 3],
            (Some(x), false) => [x, x + d as u32, x + 2 * d as u32],
        };
        if let Some(m) = &vs.msgs {
            self.mix(rec, &m.bank, &self.w.message_queries[m.core], m.m, Group::Other)?;
            let ctl = l.controllers.as_ref().ok_or("messages reach only core layers")?;
            let jobs: Vec<(&Ctl, u32, u32, &CtlSlots)> = (0..3).map(|j| (&ctl[j], bases[j], m.m + (j * d) as u32, &vs.ctl[j])).collect();
            self.controllers(rec, &jobs, vs.layer, &[crate::cartridge::CtlSlot::Attn, crate::cartridge::CtlSlot::K, crate::cartridge::CtlSlot::V], adapter)?;
        }
        // The attention norms and the projections (q, r, gate, sink, k, v and the dynamic-conv taps):
        // one dispatch.
        let aw = Group::AttnWeights;
        let (ws, nk, nv) = if vs.sliding { (vec![&l.input_norms[0]], 0, 0) } else { (vec![&l.input_norms[0], &l.input_norms[1], &l.input_norms[2]], 1, 2) };
        let mut jobs: Vec<(&T, usize, u32, usize, u32, u32)> = vec![(&l.wq, hq * hd, vs.s[0], 0, vs.xq, vs.q), (&l.wr, hq * c.d_rel, vs.s[0], 0, vs.xq, vs.r),
            (&l.wgate, hq * hd, vs.s[0], 0, vs.xq, vs.gate), (&l.wsink, hq, vs.s[0], 0, vs.xq, vs.sinks), (&l.wk, kvd, vs.s[1], nk, vs.xk, vs.k), (&l.wv, kvd, vs.s[2], nv, vs.xv, vs.v)];
        for (conv, src, wsel, x, dynw) in [(&l.k_conv, vs.s[1], nk, vs.xk, vs.dynk), (&l.v_conv, vs.s[2], nv, vs.xv, vs.dynv)] {
            if let Conv::Dynamic { proj, .. } = conv {
                jobs.push((proj, hkv * c.conv_k, src, wsel, x, dynw));
            }
        }
        self.gemv_multi(rec, aw, &jobs, &ws, d)?;
        if let Some(ad) = adapter.filter(|ad| !ad.is_empty()) {
            use crate::cartridge::Target;
            let tmp = self.plan.lora_tmp;
            self.lora_add_rows(rec, a, tmp, Some(ad), vs.layer, Target::AttnWq, vs.xq, d, vs.q, hq * hd, 1, aw)?;
            self.lora_add_rows(rec, a, tmp, Some(ad), vs.layer, Target::AttnWr, vs.xq, d, vs.r, hq * c.d_rel, 1, aw)?;
            self.lora_add_rows(rec, a, tmp, Some(ad), vs.layer, Target::AttnGate, vs.xq, d, vs.gate, hq * hd, 1, aw)?;
            self.lora_add_rows(rec, a, tmp, Some(ad), vs.layer, Target::AttnSink, vs.xq, d, vs.sinks, hq, 1, aw)?;
            self.lora_add_rows(rec, a, tmp, Some(ad), vs.layer, Target::AttnWk, vs.xk, d, vs.k, kvd, 1, aw)?;
            self.lora_add_rows(rec, a, tmp, Some(ad), vs.layer, Target::AttnWv, vs.xv, d, vs.v, kvd, 1, aw)?;
            if !vs.sliding {
                self.lora_add_rows(rec, a, tmp, Some(ad), vs.layer, Target::AttnKConvProj, vs.xk, d, vs.dynk, hkv * c.conv_k, 1, aw)?;
                self.lora_add_rows(rec, a, tmp, Some(ad), vs.layer, Target::AttnVConvProj, vs.xv, d, vs.dynv, hkv * c.conv_k, 1, aw)?;
            }
        }
        // The k and v convolutions with the k clip and the v norm into the KV ring, the q and r clips
        // (τ on full layers) and the relative bias table: one dispatch, a simdgroup per head.
        let tau = if vs.sliding { 1.0 } else { self.tau(pos) };
        let kva = s.kv_at[vi];
        let slot = (pos % kva.cap) * kvd;
        let par = pos % 2;
        let (dynamic, ktaps, vtaps, div) = match (&l.k_conv, &l.v_conv) {
            (Conv::Static(k), Conv::Static(v)) => (false, k, v, rsqrt_div(c.conv_k + 1)),
            (Conv::Dynamic { static_w: k, .. }, Conv::Dynamic { static_w: v, .. }) => (true, k, v, rsqrt_div(2 * c.conv_k + 1)),
            _ => return Err("the k and v convolutions of a layer are of different kinds".into()),
        };
        let (kb, vb) = (s.conv_at[vi][0], s.conv_at[vi][1]);
        let p = AttnRowsP {
            hq: hq as u32,
            hkv: hkv as u32,
            hd: hd as u32,
            drel: c.d_rel as u32,
            r_len: r_len as u32,
            dynamic: dynamic as u32,
            k: vs.k,
            v: vs.v,
            kconv: vs.kconv,
            vconv: vs.vconv,
            dynk: vs.dynk,
            dynv: vs.dynv,
            ks_in: kb + (par * 3 * kvd) as u32,
            ks_out: kb + ((1 - par) * 3 * kvd) as u32,
            vs_in: vb + (par * 3 * kvd) as u32,
            vs_out: vb + ((1 - par) * 3 * kvd) as u32,
            kv_k: kva.k + slot as u32,
            kv_v: kva.v + slot as u32,
            q: vs.q,
            qc: vs.qc,
            r: vs.r,
            rc: vs.rc,
            kv_round: self.kv_round,
            thr_qk: c.qk_clip,
            thr_r: c.rel_clip,
            tau,
            eps: c.eps,
            div,
        };
        if c.d_rel > 16 || hd > 128 {
            return Err("attn_rows assumes d_rel ≤ 16 and head size ≤ 128".into());
        }
        let binds = [(1, a, 0), (2, self.wb(ktaps).0, self.wb(ktaps).1), (3, self.wb(vtaps).0, self.wb(vtaps).1), (4, self.wb(&l.q_clip).0, l.q_clip.off),
            (5, self.wb(&l.rel_clip).0, l.rel_clip.off), (9, &s.conv, 0), (10, &s.kv, 0)];
        let bytes = ktaps.bytes + vtaps.bytes + l.q_clip.bytes + l.rel_clip.bytes;
        rec.go(Group::Other, &self.k.attn_rows, &p, &binds, (2 * hkv + 2 * hq).div_ceil(RPG), TPG, bytes)?;
        let p = BiasP { heads: hq as u32, drel: c.d_rel as u32, r_len: r_len as u32, r: vs.rc, out: vs.bias };
        let (b, o) = self.wb(&l.rel_proj);
        if c.d_rel == 16 && r_len % 4 == 0 {
            rec.go(Group::Other, &self.k.bias16, &p, &[(1, a, 0), (2, b, o)], (hq * r_len / 4).div_ceil(TPG), TPG, l.rel_proj.bytes)?;
        } else {
            rec.go(Group::Other, &self.k.bias, &p, &[(1, a, 0), (2, b, o)], (hq * r_len).div_ceil(TPG), TPG, l.rel_proj.bytes)?;
        }
        let lo = kva.window.map_or(0, |w| (pos + 1).saturating_sub(w));
        let nkeys = pos + 1 - lo;
        let nsplit = nkeys.div_ceil(self.attn_keys.max(1)).min(ATTN_SPLITS);
        let keys_per = nkeys.div_ceil(nsplit);
        let p = AttnDP {
            heads: hq as u32,
            group: (hq / hkv) as u32,
            d: hd as u32,
            kvd: kvd as u32,
            r_len: r_len as u32,
            pos: pos as u32,
            lo: lo as u32,
            cap: kva.cap as u32,
            q: vs.qc,
            bias: vs.bias,
            sinks: vs.sinks,
            gate: vs.gate,
            out: vs.attn,
            gated: vs.gated,
            kbase: kva.k,
            vbase: kva.v,
            nsplit: nsplit as u32,
            keys_per: keys_per as u32,
            part: self.plan.attn_part,
            scale: (hd as f32).powf(-0.5),
        };
        if self.attn_gqa && hq / hkv <= 3 && hq % hkv == 0 {
            let gqa = if self.attn_gqa0 { &self.k.attn_gqa0 } else { &self.k.attn_gqa };
            rec.go2(Group::AttnCore, gqa, &p, &[(1, a, 0), (10, &s.kv, 0)], (hkv, nsplit), TPG * (hq / hkv), 2 * nkeys * kvd * self.kv.bytes())?;
        } else {
            rec.go2(Group::AttnCore, &self.k.attn_split, &p, &[(1, a, 0), (10, &s.kv, 0)], (hq, nsplit), TPG, 2 * nkeys * kvd * self.kv.bytes())?;
        }
        if nsplit > 1 {
            let merge = if self.attn_gqa && self.attn_gqa0 { &self.k.attn_merge0 } else { &self.k.attn_merge };
            rec.go(Group::AttnCore, merge, &p, &[(1, a, 0)], hq, 32, 0)?;
        }
        // o, with the post-attention convolution and the residual (restarted at a block boundary).
        let (s_in, s_out) = self.parities(s, pos, vi, 2);
        let p = GemvConvP {
            rows: d as u32,
            cols: (hq * hd) as u32,
            x: vs.gated,
            y: vs.o,
            yc: vs.oconv,
            s_in,
            s_out,
            resid: vs.h_in,
            sum: vs.resid,
            has_resid: (!vs.boundary) as u32,
            div: rsqrt_div(c.conv_k + 1),
        };
        let (wb, wo) = self.wb(&l.wo);
        let (tb, to) = self.wb(&l.attn_post_conv);
        if adapter.is_some_and(|ad| !ad.terms(vs.layer, crate::cartridge::Target::AttnWo).is_empty()) {
            // P1: wo_ud has an active low-rank delta — compute base o, add low-rank delta into vs.o,
            // then run the exact post-attention short-conv + residual epilogue.
            self.gemv(rec, aw, &l.wo, d, hq * hd, vs.gated, vs.o, 0.0)?;
            self.lora_add_rows(rec, a, self.plan.lora_tmp, adapter, vs.layer, crate::cartridge::Target::AttnWo, vs.gated, hq * hd, vs.o, d, 1, aw)?;
            rec.go(Group::Other, &self.k.short_conv_resid_1, &p, &[(1, a, 0), (3, tb, to), (9, &s.conv, 0)], d.div_ceil(TPG), TPG, l.attn_post_conv.bytes)?;
        } else {
            let gemv_conv = match l.wo.px {
                Some(px) if px.rows == d && px.cols == hq * hd && px.seg == px.cols => &self.k.gemv_conv_px,
                Some(px) => return Err(format!("a coded o projection {}×{}", px.rows, px.cols)),
                None => &self.k.gemv_conv,
            };
            rec.go(aw, gemv_conv, &p, &[(1, a, 0), (2, wb, wo), (3, tb, to), (9, &s.conv, 0)], d.div_ceil(RPG), TPG, l.wo.read_bytes() + l.attn_post_conv.bytes)?;
        }
        // The MLP input: mixed over depth, the mlp controller on passes 2.., the norm.
        self.mix_n(rec, &vs.blocks_after, vs.resid, vs.n2, std::slice::from_ref(&l.mlp_query), vs.mixm)?;
        if let (Some(m), Some(cs)) = (&vs.msgs, &vs.mlp_ctl) {
            let ctl = l.controllers.as_ref().ok_or("messages reach only core layers")?;
            self.controllers(rec, &[(&ctl[3], vs.mixm, m.m + (3 * d) as u32, cs)], vs.layer, &[crate::cartridge::CtlSlot::Mlp], adapter)?;
        }
        // The MoE: the MLP norm with the router (one dispatch), top-8 on the GPU, the 8 experts
        // decoded in place, the combination.
        let ex = Group::Experts;
        let p = NormGemvP { d: d as u32, rows: c.n_experts as u32, src: vs.mlp_in, x: vs.x, y: vs.logits, eps: c.eps };
        let (nb, no) = self.wb(&l.mlp_norm);
        let (rb, ro) = self.wb(&l.router);
        let norm_gemv = match l.router.px {
            Some(px) if px.rows == c.n_experts && px.cols == d && px.seg == d => &self.k.norm_gemv_px,
            Some(px) => return Err(format!("a coded router {}×{}", px.rows, px.cols)),
            None => &self.k.norm_gemv,
        };
        rec.go(ex, norm_gemv, &p, &[(1, a, 0), (2, rb, ro), (3, nb, no)], c.n_experts.div_ceil(RPG), TPG, l.router.read_bytes() + l.mlp_norm.bytes)?;
        self.lora_add_rows(rec, a, self.plan.lora_tmp, adapter, vs.layer, crate::cartridge::Target::MlpRouter, vs.x, d, vs.logits, c.n_experts, 1, ex)?;
        let p = RouteP { ne: c.n_experts as u32, k: c.top_k as u32, logits: vs.logits, wts: vs.wts, ids: vs.ids, forced: vs.forced, route_scale: c.route_scale };
        let (b, o) = self.wb(&l.router_bias);
        rec.go(ex, &self.k.route, &p, &[(1, a, 0), (2, b, o), (8, &self.ints, 0)], 1, 32, l.router_bias.bytes)?;
        let inter = c.intermediate;
        let p = W13P {
            rows: (2 * inter) as u32,
            cols: d as u32,
            inter: inter as u32,
            k: c.top_k as u32,
            x: vs.x,
            gu: vs.gu,
            act: vs.act,
            ids: vs.ids,
            gc: c.gate_softcap,
            uc: c.up_softcap,
        };
        let (db, dof) = self.wb(&l.w13.data);
        let (sb, sof) = self.wb(&l.w13.scales);
        // NVFP4: a simdgroup per four rows (two gate/up pairs); MXFP8: per row pair.
        let groups = match l.w13.format {
            ExpertFormat::Nvfp4 => (c.top_k * inter / 2).div_ceil(RPG),
            ExpertFormat::Mxfp8 => (c.top_k * inter).div_ceil(RPG),
        };
        match l.w13.format {
            ExpertFormat::Nvfp4 => rec.go(ex, &self.k.w13_nv, &p, &[(1, a, 0), (2, db, dof), (3, sb, sof), (4, &self.w.gs, l.w13.gs as usize * 4), (8, &self.ints, 0)], groups, TPG, c.top_k * l.w13.expert_bytes)?,
            ExpertFormat::Mxfp8 => rec.go(ex, &self.k.w13_mx, &p, &[(1, a, 0), (2, db, dof), (3, sb, sof), (8, &self.ints, 0)], groups, TPG, c.top_k * l.w13.expert_bytes)?,
        }
        // w2 and the combination, then (in the same dispatch) the convolution after the MoE and the
        // stream out of the visit.
        let (s_in, s_out) = self.parities(s, pos, vi, 3);
        let p = W2P {
            rows: d as u32,
            cols: inter as u32,
            k: c.top_k as u32,
            act: vs.act,
            down: vs.down,
            out: vs.moe,
            ids: vs.ids,
            wts: vs.wts,
            conv: 1,
            y: vs.y,
            s_in,
            s_out,
            resid: vs.resid,
            sum: vs.out,
            div: rsqrt_div(c.conv_k + 1),
        };
        let (db, dof) = self.wb(&l.w2.data);
        let (sb, sof) = self.wb(&l.w2.scales);
        let (tb, to) = self.wb(&l.mlp_post_conv);
        // A threadgroup per 8 output rows, a simdgroup per expert slot.
        let (groups, threads) = (d.div_ceil(8), 32 * c.top_k);
        let bytes = c.top_k * l.w2.expert_bytes + l.mlp_post_conv.bytes;
        match l.w2.format {
            ExpertFormat::Nvfp4 => rec.go(ex, &self.k.w2_nv, &p, &[(1, a, 0), (2, db, dof), (3, sb, sof), (4, &self.w.gs, l.w2.gs as usize * 4), (5, tb, to), (8, &self.ints, 0), (9, &s.conv, 0)], groups, threads, bytes),
            ExpertFormat::Mxfp8 => rec.go(ex, &self.k.w2_mx, &p, &[(1, a, 0), (2, db, dof), (3, sb, sof), (5, tb, to), (8, &self.ints, 0), (9, &s.conv, 0)], groups, threads, bytes),
        }
    }

    // -----------------------------------------------------------------------------------------
    // Tests of single kernels on synthetic data (no model).

    /// Decode NVFP4 codes (n/2 bytes) and scales (n/16) with the in-kernel decoder; n % 32 == 0.
    pub fn decode_nvfp4_on_gpu(&self, codes: &[u8], scales: &[u8], gs: f32) -> Result<Vec<f32>, String> {
        let n = codes.len() * 2;
        assert!(n % 32 == 0 && scales.len() * 16 == n);
        self.decode_on_gpu(&self.k.dec_nv, codes, scales, gs, n, n / 32)
    }

    /// Decode MXFP8 values (n bytes) and E8M0 scales (n/32); n % 32 == 0.
    pub fn decode_mxfp8_on_gpu(&self, vals: &[u8], scales: &[u8]) -> Result<Vec<f32>, String> {
        let n = vals.len();
        assert!(n % 32 == 0 && scales.len() * 32 == n);
        self.decode_on_gpu(&self.k.dec_mx, vals, scales, 0.0, n, n / 16)
    }

    fn decode_on_gpu(&self, pl: &Pipeline, data: &[u8], scales: &[u8], gs: f32, n: usize, threads: usize) -> Result<Vec<f32>, String> {
        let db = self.gpu.buffer(data.len())?;
        metal::buffer_slice_mut::<u8>(&db, data.len()).copy_from_slice(data);
        let sb = self.gpu.buffer(scales.len())?;
        metal::buffer_slice_mut::<u8>(&sb, scales.len()).copy_from_slice(scales);
        let ob = self.gpu.buffer(n * 4)?;
        let p = DecP { n: threads as u32, gs };
        let mut rec = Rec::new(&self.gpu.queue, false);
        rec.go(Group::Other, pl, &p, &[(1, &ob, 0), (2, &db, 0), (3, &sb, 0)], threads.div_ceil(TPG), TPG, 0)?;
        rec.finish()?;
        Ok(metal::buffer_slice::<f32>(&ob, n).to_vec())
    }

    /// route_topk on given logits and bias (no model): (experts, weights).
    pub fn route_on_gpu(&self, logits: &[f32], bias: &[f32], k: usize, forced: Option<&[usize]>, route_scale: f32) -> Result<(Vec<usize>, Vec<f32>), String> {
        let ne = logits.len();
        let arena = self.gpu.buffer(4 * (ne + 16))?;
        metal::buffer_slice_mut::<f32>(&arena, ne)[..ne].copy_from_slice(logits);
        let bb = self.gpu.buffer(4 * ne)?;
        metal::buffer_slice_mut::<f32>(&bb, ne).copy_from_slice(bias);
        let ib = self.gpu.buffer(4 * 16)?;
        let iv = metal::buffer_slice_mut::<u32>(&ib, 16);
        iv.fill(0);
        match forced {
            Some(f) => {
                for (j, &e) in f.iter().enumerate() {
                    iv[8 + j] = e as u32;
                }
            }
            None => iv[8] = NONE,
        }
        let p = RouteP { ne: ne as u32, k: k as u32, logits: 0, wts: ne.div_ceil(4) as u32 * 4, ids: 0, forced: 8, route_scale };
        let mut rec = Rec::new(&self.gpu.queue, false);
        rec.go(Group::Experts, &self.k.route, &p, &[(1, &arena, 0), (2, &bb, 0), (8, &ib, 0)], 1, 32, 0)?;
        rec.finish()?;
        let ids = metal::buffer_slice::<u32>(&ib, k).iter().map(|&e| e as usize).collect();
        let wo = p.wts as usize;
        let wts = metal::buffer_slice::<f32>(&arena, wo + k)[wo..].to_vec();
        Ok((ids, wts))
    }

    /// The two-stage argmax on given values (no model).
    pub fn argmax_on_gpu(&self, v: &[f32]) -> Result<(u32, f32), String> {
        let n = v.len();
        let parts = n.div_ceil(ARG_CHUNK);
        let arena = self.gpu.buffer(4 * (n + parts + 16))?;
        metal::buffer_slice_mut::<f32>(&arena, n).copy_from_slice(v);
        let ib = self.gpu.buffer(4 * (parts + 16))?;
        let pv = (n.div_ceil(4) * 4) as u32;
        let p = ArgP { n: n as u32, src: 0, chunk: ARG_CHUNK as u32, pv, pi: 4, out: 0, outv: pv + parts as u32 };
        let mut rec = Rec::new(&self.gpu.queue, false);
        rec.go(Group::Head, &self.k.arg_part, &p, &[(1, &arena, 0), (8, &ib, 0)], parts, TPG, 0)?;
        rec.go(Group::Head, &self.k.arg_final, &ArgP { n: parts as u32, ..p }, &[(1, &arena, 0), (8, &ib, 0)], 1, TPG, 0)?;
        rec.finish()?;
        Ok((metal::buffer_slice::<u32>(&ib, 1)[0], metal::buffer_slice::<f32>(&arena, p.outv as usize + 1)[p.outv as usize]))
    }

    /// Tests (no model): a coded tensor's region (`pack::region_words`) decoded on the GPU back to
    /// BF16 patterns, every block by px_decode_rows.
    pub fn px_decode_on_gpu(&self, region: &[u32], rows: usize, cols: usize, seg: usize) -> Result<Vec<u16>, String> {
        let rb = self.gpu.buffer(region.len() * 4)?;
        metal::buffer_slice_mut::<u32>(&rb, region.len()).copy_from_slice(region);
        let ob = self.gpu.buffer(rows * cols * 2)?;
        metal::buffer_slice_mut::<u16>(&ob, rows * cols).fill(0xDEAD);
        let p = PxDecP { rows: rows as u32, cols: cols as u32, seg: seg as u32 };
        let mut rec = Rec::new(&self.gpu.queue, false);
        rec.go(Group::Other, &self.k.px_decode, &p, &[(1, &ob, 0), (2, &rb, 0)], rows * region[3] as usize, 32, 0)?;
        rec.finish()?;
        Ok(metal::buffer_slice::<u16>(&ob, rows * cols).to_vec())
    }

    /// Tests (no model): gemv_px on a coded region: y = W · x.
    pub fn gemv_px_on_gpu(&self, region: &[u32], rows: usize, cols: usize, x: &[f32], cap: f32) -> Result<Vec<f32>, String> {
        let wb = self.gpu.buffer(region.len() * 4)?;
        metal::buffer_slice_mut::<u32>(&wb, region.len()).copy_from_slice(region);
        let yo = cols.div_ceil(4) * 4;
        let arena = self.gpu.buffer(4 * (yo + rows + 4))?;
        metal::buffer_slice_mut::<f32>(&arena, cols)[..cols].copy_from_slice(x);
        let p = GemvP { rows: rows as u32, cols: cols as u32, x: 0, y: yo as u32, cap };
        let mut rec = Rec::new(&self.gpu.queue, false);
        rec.go(Group::Other, &self.k.gemv_px, &p, &[(1, &arena, 0), (2, &wb, 0)], rows.div_ceil(RPG), TPG, 0)?;
        rec.finish()?;
        Ok(metal::buffer_slice::<f32>(&arena, yo + rows)[yo..].to_vec())
    }

    /// Tests (no model): ctl_down (raw `wbits`, or packed `region`) on given x and m, one controller:
    /// the rank outputs.
    pub fn ctl_down_on_gpu(&self, wbits: Option<&[u16]>, region: Option<&[u32]>, x: &[f32], m: &[f32], rank: usize) -> Result<Vec<f32>, String> {
        let d = x.len();
        let wb = match (wbits, region) {
            (Some(w), _) => {
                let b = self.gpu.buffer(w.len() * 2)?;
                metal::buffer_slice_mut::<u16>(&b, w.len()).copy_from_slice(w);
                b
            }
            (None, Some(r)) => {
                let b = self.gpu.buffer(r.len() * 4)?;
                metal::buffer_slice_mut::<u32>(&b, r.len()).copy_from_slice(r);
                b
            }
            _ => return Err("ctl_down_on_gpu: weights".into()),
        };
        let (xo, mo, co, so) = (0usize, d, 2 * d, 4 * d);
        let arena = self.gpu.buffer(4 * (so + rank + 4))?;
        let a = metal::buffer_slice_mut::<f32>(&arena, 2 * d);
        a[..d].copy_from_slice(x);
        a[d..].copy_from_slice(m);
        let p = CtlDownP { d: d as u32, rank: rank as u32, jobs: 1, x: [xo as u32; 3], m: [mo as u32; 3], cat: [co as u32; 3], s: [so as u32; 3], eps: self.cfg.eps };
        let binds = [(1, &arena, 0), (2, &wb, 0), (3, &wb, 0), (4, &wb, 0)];
        let mut rec = Rec::new(&self.gpu.queue, false);
        if region.is_some() {
            rec.go(Group::Other, &self.k.ctl_down_px, &CtlDownPx { m: p, packed: 1 }, &binds, rank.div_ceil(2), TPG, 0)?;
        } else {
            rec.go(Group::Other, &self.k.ctl_down, &p, &binds, rank.div_ceil(2), TPG, 0)?;
        }
        rec.finish()?;
        Ok(metal::buffer_slice::<f32>(&arena, so + rank)[so..].to_vec())
    }

    /// One BF16 GEMV on given data (no model): y = W · x, W rows × cols BF16 bits.
    pub fn gemv_on_gpu(&self, wbits: &[u16], rows: usize, cols: usize, x: &[f32], cap: f32) -> Result<Vec<f32>, String> {
        let wb = self.gpu.buffer(wbits.len() * 2)?;
        metal::buffer_slice_mut::<u16>(&wb, wbits.len()).copy_from_slice(wbits);
        let xo = 0usize;
        let yo = cols.div_ceil(4) * 4;
        let arena = self.gpu.buffer(4 * (yo + rows + 4))?;
        metal::buffer_slice_mut::<f32>(&arena, cols)[..cols].copy_from_slice(x);
        let p = GemvP { rows: rows as u32, cols: cols as u32, x: xo as u32, y: yo as u32, cap };
        let mut rec = Rec::new(&self.gpu.queue, false);
        rec.go(Group::Other, &self.k.gemv, &p, &[(1, &arena, 0), (2, &wb, 0)], rows.div_ceil(RPG), TPG, 0)?;
        rec.finish()?;
        Ok(metal::buffer_slice::<f32>(&arena, yo + rows)[yo..].to_vec())
    }
}
