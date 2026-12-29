//! DFlash2 draft (`incoai/Inkling-2-Mini-DFlash2`, Apache-2.0) on the GPU as speculative proposer.
//! Its specification is our CPU port, `reference/dflash2.rs`: the same forward, step for step,
//! in f32 activations on the checkpoint's BF16 weights read in place (no re-quantization), with our kernels
//! (shaders/dflash2.metal). Not bit-exact with the port (summation orders differ): the draft only proposes.
//!
//! A cycle (`propose`) is ONE command buffer and one wait: the pending context push (the committed positions' taps
//! through `fc`, `hidden_norm` and every layer's k and v into a ring of 2,048 slots a layer, position p in slot
//! p % 2048), the block of 8 rows (the anchor's normed embedding and 7 mask rows) through the 5 layers and the final
//! norm, the target's head (the engine's packed B-row twin `gemv_px_rowsp8`, or our BF16 GEMV without the pack) on the
//! 7 proposal rows, RAW (no softcap), each row's top 16, and the selector's projection H. Then the host walks the
//! greedy chain with the port's own `Draft::chain` over the codebooks (7 + 112 rows of 512 bytes).
//!
//! Only committed rows are pushed (`stage`): rejected rows never reach the ring.

use std::time::Instant;

use objc2::rc::Retained;
use objc2_metal::{MTLBuffer, MTLMathMode};

use super::engine::{Engine, Group, RPG, Rec, TPG};
use super::weights::PAGE;
use crate::metal::{self, Buffer, Pipeline};
use crate::reference::dflash2::{Draft, DraftConfig, Proposal};
use crate::safetensors::SafeTensors;

/// `inkpot draft2`: the proofs and rulers of stage C (a file of its own beside this one).
#[path = "dflash2_cmd.rs"]
pub mod cmd;

/// `impl Proposer` (S1 §4), `S/spec/dflash2.rs`: declared here so the spec module (S1a's) is not edited.
#[path = "../spec/dflash2.rs"]
pub mod proposer;

const D2_SOURCE: &str = include_str!("../shaders/dflash2.metal");
/// The block's rows (the anchor and 7 mask rows) and the GEMV's row limit.
const NR: usize = 8;
/// The GEMV's column tile.
const KT: usize = 256;
/// Floats of an attention partial (max, sum, 2 pad, 128 acc).
const PART: usize = 132;
/// Attention splits at most, and keys a split aims at.
const NSMAX: usize = 32;
const KEYS_PER: usize = 64;
/// The top-k pass 1 chunk (shaders/dflash2.metal d2_topk).
const TOPC: usize = 2048;
/// Rows a push can stage at once: the window and a verify's 8 (more is cut to the last window − 1).
pub const PUSH_MAX: usize = 2048 + 8;

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvP {
    n: u32,
    k: u32,
    nr: u32,
    x: u32,
    xs: u32,
    ring: u32,
    pos0: u32,
    s1: u32,
    s2: u32,
    rmask: u32,
    y: [u32; 3],
    ys: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy)]
struct RmsP {
    w: u32,
    src: u32,
    ss: u32,
    dst: u32,
    ds: u32,
    eps: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct QkP {
    src: u32,
    ss: u32,
    dst: u32,
    ds: u32,
    ring: u32,
    pos0: u32,
    cs: u32,
    eps: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct ConvP {
    h: u32,
    g: u32,
    stage: u32,
    u: u32,
    d: u32,
    dw: u32,
    out: u32,
    res: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct AttnP {
    m: u32,
    lo0: u32,
    c: u32,
    ring: u32,
    win1: u32,
    q: u32,
    k: u32,
    v: u32,
    kc: u32,
    vc: u32,
    part: u32,
    nsplit: u32,
    kp: u32,
    out: u32,
    scale: f32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct TopP {
    n: u32,
    src: u32,
    ss: u32,
    cand: u32,
    nchunk: u32,
    pv: u32,
    pi: u32,
    ov: u32,
    oi: u32,
}
/// The engine's `embed` / `embed_px` parameters (inkpot.metal EmbedP).
#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedP {
    d: u32,
    tok: u32,
    out: u32,
    eps: f32,
}
/// The engine's head twin's parameters (rows.metal GemvRowsP).
#[repr(C)]
#[derive(Clone, Copy)]
struct GemvRowsP {
    rows: u32,
    cols: u32,
    x: u32,
    y: u32,
    cap: f32,
    nr: u32,
    base: [u32; 8],
}

struct Kernels {
    gemv: Pipeline,
    glu: Pipeline,
    rms: Pipeline,
    qk: Pipeline,
    conv: Pipeline,
    attn: Pipeline,
    merge: Pipeline,
    topk: Pipeline,
    embed: Pipeline,
    embed_px: Pipeline,
    /// The engine's head twins for 8 rows (two weight rows a simdgroup with side-by-side epilogues; one).
    head_p: Pipeline,
    head_1: Pipeline,
}

/// Byte offsets of a layer's tensors in the wrapped draft file.
struct Layer {
    input_norm: usize,
    attn_base: usize,
    attn_dyn: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    q_norm: usize,
    k_norm: usize,
    wo: usize,
    post_norm: usize,
    mlp_base: usize,
    mlp_dyn: usize,
    gate: usize,
    up: usize,
    down: usize,
}

/// Float offsets in the draft's arena (`ints`: u32 offsets in its integer buffer).
struct Plan {
    cs: u32,
    cs_push: u32,
    x0: u32,
    xa: u32,
    xb: u32,
    n: u32,
    dd: u32,
    d2: u32,
    a: u32,
    q: u32,
    k: u32,
    v: u32,
    qn: u32,
    kn: u32,
    att: u32,
    o: u32,
    n2: u32,
    bb: u32,
    act: u32,
    f: u32,
    part: u32,
    /// The head's 7 blocks: x (hidden) then y (the head's rows), `hblk` floats each.
    hb: u32,
    hblk: usize,
    sel: u32,
    tpv: u32,
    top_v: u32,
    c: u32,
    cn: u32,
    pk: u32,
    /// The context ring: per layer the keys then the values, `window` slots of kv_heads × head_dim.
    ring: u32,
    floats: usize,
    tok: u32,
    tpi: u32,
    top_i: u32,
    ints: usize,
}

/// What one `propose` cost.
#[derive(Clone, Debug, Default)]
pub struct CycleStats {
    /// GPU time of the cycle's command buffer (push + block + head + top-k).
    pub gpu_s: f64,
    /// Host wall from encode to the chain's end.
    pub wall_s: f64,
    /// The chain on the host.
    pub chain_s: f64,
    pub push_rows: usize,
    /// Context keys the block's attention read (row 0's).
    pub ctx_keys: usize,
    pub dispatches: usize,
    /// Bytes of weights and context read (push, block, head, selector).
    pub bytes: usize,
    /// With `profile`: GPU seconds by kernel group (a command buffer a run of one group: GEMVs are AttnWeights, the
    /// head Head, the top-k Experts, the attention AttnCore, the rest Other).
    pub groups: Vec<(Group, f64)>,
    /// With `profile` and INKPOT_PROFILE_KERNELS=1: every dispatch its own command buffer, (kernel, GPU seconds) in
    /// order.
    pub kernels: Vec<(&'static str, f64)>,
}

pub struct Dflash2<'e> {
    pub eng: &'e Engine<'e>,
    pub cfg: DraftConfig,
    /// The port's views of the checkpoint: its config, the codebooks and `chain`.
    pub cpu: Draft<'e>,
    wbuf: Buffer,
    layers: Vec<Layer>,
    fc: usize,
    hidden_norm: usize,
    norm: usize,
    sel_proj: usize,
    k: Kernels,
    p: Plan,
    arena: Buffer,
    ints: Buffer,
    /// Staged taps, PUSH_MAX rows of 4 × hidden.
    taps: Buffer,
    /// The committed positions in the ring, [lo, hi).
    pub ctx: (usize, usize),
    /// Staged rows (taps rows 0..n) for positions [first, first + n), pushed at the next `propose` (or `flush`).
    pending: Option<(usize, usize)>,
    /// The head's rows the selector reads (the target's unpadded vocabulary).
    valid: usize,
    pub last: CycleStats,
    pub msl_compile_s: f64,
    /// Split each cycle into a command buffer a run of one kernel group, and time each (C3's profile).
    pub profile: bool,
}

/// The checkpoint and its config (`config.json` beside it unless given): what `Dflash2::new` borrows. For S1d's
/// `--draft2 <path>`: `let (dst, cfg) = open(path, None)?; let d = Dflash2::new(&eng, &dst, cfg)?;`.
pub fn open(path: &std::path::Path, config: Option<&std::path::Path>) -> Result<(SafeTensors, DraftConfig), String> {
    let dst = SafeTensors::open(path).map_err(|e| e.to_string())?;
    let cp = config.map(|c| c.to_path_buf()).unwrap_or_else(|| path.parent().unwrap_or(std::path::Path::new(".")).join("config.json"));
    let cfg = DraftConfig::from_json(&std::fs::read_to_string(&cp).map_err(|e| format!("{}: {e}", cp.display()))?)?;
    Ok((dst, cfg))
}

fn round_up(n: usize, m: usize) -> usize {
    n.div_ceil(m) * m
}

impl<'e> Dflash2<'e> {
    /// The draft over `eng`'s target, from the opened checkpoint `dst` (its config `cfg`): the file wrapped as one
    /// no-copy buffer, our kernels compiled with the engine's source (its embedding and head twins), the mask rows made.
    pub fn new(eng: &'e Engine<'e>, dst: &'e SafeTensors, cfg: DraftConfig) -> Result<Dflash2<'e>, String> {
        let c = &eng.cfg;
        let d = cfg.hidden;
        let nv = eng.plan.visits.len();
        let ids = &cfg.target_layer_ids;
        if d != c.hidden || ids.len() != 4 || ids[3] != nv || ids[..3] != crate::reference::taps::INKLING2_TAP_VISITS {
            return Err(format!("draft target_layer_ids {ids:?} / hidden {d}: this target has {nv} visits, hidden {}, taps of visits {:?}", c.hidden, crate::reference::taps::INKLING2_TAP_VISITS));
        }
        if cfg.block != NR || cfg.head_dim != 128 || cfg.heads != 4 * cfg.kv_heads || cfg.kv_heads * cfg.head_dim != 1024 || cfg.top_k != 16 {
            return Err(format!("the kernels assume a block of 8, head_dim 128, 4 query heads a KV head, KV width 1024, top 16; the draft has {:?}", cfg));
        }
        if d % KT != 0 || cfg.intermediate % KT != 0 || (cfg.heads * cfg.head_dim) % KT != 0 || cfg.hidden % cfg.conv_group != 0 {
            return Err("the GEMV's tile needs widths that are multiples of 256".into());
        }
        if (cfg.mask_token as usize) >= c.unpadded_vocab || cfg.vocab != c.vocab {
            return Err(format!("draft vocab {} / mask token {} against the target's {} ({} valid)", cfg.vocab, cfg.mask_token, c.vocab, c.unpadded_vocab));
        }
        let valid = c.unpadded_vocab;
        if valid.div_ceil(TOPC) * 16 > 8 * 256 {
            return Err("the top-k's second pass holds 2,048 candidates".into());
        }
        let cpu = Draft::new(dst, cfg.clone())?;
        let gpu = &eng.gpu;
        // The file as one no-copy buffer (the safetensors mapping starts on a page; the last page is mapped whole).
        let len = round_up(dst.map.len(), PAGE);
        let ptr = std::ptr::NonNull::new(dst.map.as_ptr() as *mut std::ffi::c_void).unwrap();
        // SAFETY: a page-aligned live mapping, whole pages, and `dst` outlives `self` (the 'e borrow).
        let wbuf = unsafe { gpu.buffer_no_copy(ptr, len)? };
        let off = |n: &str| -> Result<usize, String> {
            let t = dst.header.get(n).ok_or(format!("draft checkpoint: no {n}"))?;
            let o = dst.bytes(t).as_ptr() as usize - dst.map.as_ptr() as usize;
            if o % 16 != 0 {
                return Err(format!("draft checkpoint: {n} is not 16-byte aligned in the file"));
            }
            Ok(o)
        };
        let layers = (0..cfg.layers)
            .map(|l| {
                let p = |n: &str| off(&format!("layers.{l}.{n}"));
                Ok(Layer {
                    input_norm: p("input_layernorm.weight")?,
                    attn_base: p("attention_conv.base_kernel")?,
                    attn_dyn: p("attention_conv.kernel_projection.weight")?,
                    wq: p("self_attn.q_proj.weight")?,
                    wk: p("self_attn.k_proj.weight")?,
                    wv: p("self_attn.v_proj.weight")?,
                    q_norm: p("self_attn.q_norm.weight")?,
                    k_norm: p("self_attn.k_norm.weight")?,
                    wo: p("self_attn.o_proj.weight")?,
                    post_norm: p("post_attention_layernorm.weight")?,
                    mlp_base: p("mlp_conv.base_kernel")?,
                    mlp_dyn: p("mlp_conv.kernel_projection.weight")?,
                    gate: p("mlp.gate_proj.weight")?,
                    up: p("mlp.up_proj.weight")?,
                    down: p("mlp.down_proj.weight")?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let t0 = Instant::now();
        let mode = if eng.math_fast { MTLMathMode::Fast } else { MTLMathMode::Safe };
        let lib = gpu.library_with(&format!("{}{D2_SOURCE}", super::engine::SOURCE), mode)?;
        let msl_compile_s = t0.elapsed().as_secs_f64();
        let pl = |n: &str| gpu.pipeline(&lib, n);
        let k = Kernels {
            gemv: pl("d2_gemv")?,
            glu: pl("d2_glu")?,
            rms: pl("d2_rms")?,
            qk: pl("d2_qk")?,
            conv: pl("d2_conv")?,
            attn: pl("d2_attn")?,
            merge: pl("d2_attn_merge")?,
            topk: pl("d2_topk")?,
            embed: pl("embed")?,
            embed_px: pl("embed_px")?,
            head_p: pl("gemv_px_rowsp8")?,
            head_1: pl("gemv_px_rows8")?,
        };
        // The arena.
        let (inter, qd, kvd, dw) = (cfg.intermediate, cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim, cfg.dyn_width());
        let mut at = 0usize;
        let mut take = |n: usize| -> u32 {
            let o = at;
            at += round_up(n, 4);
            o as u32
        };
        let hblk = round_up(d, 4) + round_up(valid, 4);
        let nchunk = valid.div_ceil(TOPC);
        let mut p = Plan {
            cs: take(NR * 128),
            cs_push: take(PUSH_MAX * 128),
            x0: take(NR * d),
            xa: take(NR * d),
            xb: take(NR * d),
            n: take(NR * d),
            dd: take(NR * dw),
            d2: take(NR * dw),
            a: take(NR * d),
            q: take(NR * qd),
            k: take(NR * kvd),
            v: take(NR * kvd),
            qn: take(NR * qd),
            kn: take(NR * kvd),
            att: take(NR * qd),
            o: take(NR * d),
            n2: take(NR * d),
            bb: take(NR * d),
            act: take(NR * inter),
            f: take(NR * d),
            part: take(cfg.heads * NR * NSMAX * PART),
            hb: take((NR - 1) * hblk),
            hblk,
            sel: take((NR - 1) * cfg.rank),
            tpv: take((NR - 1) * nchunk * 16),
            top_v: take((NR - 1) * 16),
            c: take(NR * d),
            cn: take(NR * d),
            pk: take(NR * kvd),
            ring: take(cfg.layers * 2 * cfg.window * kvd),
            floats: 0,
            tok: 0,
            tpi: 4,
            top_i: (4 + (NR - 1) * nchunk * 16) as u32,
            ints: 0,
        };
        p.floats = at;
        p.ints = p.top_i as usize + (NR - 1) * 16;
        u32::try_from(p.floats).map_err(|_| "the draft's arena outgrew u32 offsets")?;
        let arena = gpu.buffer(p.floats * 4)?;
        metal::buffer_slice_mut::<f32>(&arena, p.floats).fill(0.0);
        let ints = gpu.buffer(p.ints * 4)?;
        let taps = gpu.buffer(PUSH_MAX * 4 * d * 4)?;
        let me = Dflash2 {
            eng,
            cpu,
            wbuf,
            layers,
            fc: off("fc.weight")?,
            hidden_norm: off("hidden_norm.weight")?,
            norm: off("norm.weight")?,
            sel_proj: off("candidate_selector.hidden_projection.weight")?,
            k,
            p,
            arena,
            ints,
            taps,
            ctx: (0, 0),
            pending: None,
            valid,
            last: CycleStats::default(),
            msl_compile_s,
            profile: false,
            cfg,
        };
        // The mask rows: the target's normed embedding of mask_token_id (the engine's embed kernel), block rows 1..7.
        metal::buffer_slice_mut::<u32>(&me.ints, me.p.ints)[me.p.tok as usize] = me.cfg.mask_token;
        let mut rec = Rec::new(&eng.gpu.queue, false);
        for r in 1..NR {
            me.embed(&mut rec, me.p.x0 + (r * d) as u32)?;
        }
        rec.finish()?;
        Ok(me)
    }

    /// Forget the stream (a new one starts with its prefill's commit).
    pub fn reset(&mut self) {
        self.ctx = (0, 0);
        self.pending = None;
    }

    fn embed(&self, rec: &mut Rec, out: u32) -> Result<(), String> {
        let e = self.eng;
        let (pl, row_bytes) = e.embed_kernel(&self.k.embed, &self.k.embed_px)?;
        let (eb, eo) = e.wb(&e.w.embed);
        let (nb, no) = e.wb(&e.w.embed_norm);
        let p = EmbedP { d: e.cfg.hidden as u32, tok: self.p.tok, out, eps: e.cfg.eps };
        rec.go(Group::Other, pl, &p, &[(1, &self.arena, 0), (2, eb, eo), (3, nb, no), (8, &self.ints, 0)], 1, TPG, row_bytes + e.cfg.hidden * 2)
    }

    /// The cos and sin of positions `pos..pos + n` at `at` (rows of 128: cos 0..63, sin 64..127), as the port forms them
    /// (`Draft::rope`: angle = position × inv_freq in f32, its cos and sin in f64 rounded to f32).
    fn rope_table(&self, at: u32, pos: usize, n: usize) {
        let half = self.cfg.head_dim / 2;
        let a = metal::buffer_slice_mut::<f32>(&self.arena, self.p.floats);
        for r in 0..n {
            let row = &mut a[at as usize + r * 128..at as usize + (r + 1) * 128];
            for i in 0..half {
                let angle = (pos + r) as f32 * self.cpu.inv_freq[i];
                row[i] = (angle as f64).cos() as f32;
                row[half + i] = (angle as f64).sin() as f32;
            }
        }
    }

    /// The context ring's keys and values of layer l (arena offsets).
    fn ring_kv(&self, l: usize) -> (u32, u32) {
        let kvd = self.cfg.kv_heads * self.cfg.head_dim;
        let k = self.p.ring + (l * 2 * self.cfg.window * kvd) as u32;
        (k, k + (self.cfg.window * kvd) as u32)
    }

    /// One BF16 GEMV dispatch over `nr` rows of x (X[x + r·xs], `k` wide): up to three jobs sharing it, each (weights
    /// at byte `wo` of `wb`, `n` rows, y, y's row stride, in the ring), job j's y[r] at A[y + yr·ys] with yr = r, or in
    /// the ring the slot of position pos0 + r.
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, rec: &mut Rec, (xb, x, xs): (&Buffer, u32, usize), wb: &Buffer, jobs: &[(usize, usize, u32, usize, bool)], k: usize, nr: usize, pos0: usize) -> Result<(), String> {
        assert!(k % KT == 0 && (1..=NR).contains(&nr) && x % 4 == 0 && xs % 4 == 0 && (1..=3).contains(&jobs.len()));
        let mut p = GemvP { n: 0, k: k as u32, nr: nr as u32, x, xs: xs as u32, ring: self.cfg.window as u32, pos0: pos0 as u32, s1: 0, s2: 0, rmask: 0, y: [0; 3], ys: [0; 3] };
        let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, xb, 0), (3, &self.arena, 0)];
        let mut n = 0usize;
        for (j, &(wo, rows, y, ys, ring)) in jobs.iter().enumerate() {
            assert!(j + 1 == jobs.len() || rows % 2 == 0, "a job's rows are even (a simdgroup's two rows in one job)");
            if j == 1 {
                p.s1 = n as u32;
            }
            if j == 2 {
                p.s2 = n as u32;
            }
            (p.y[j], p.ys[j]) = (y, ys as u32);
            p.rmask |= (ring as u32) << j;
            binds.push(([2, 4, 5][j], wb, wo));
            n += rows;
        }
        p.n = n as u32;
        if jobs.len() < 2 {
            p.s1 = n as u32;
        }
        if jobs.len() < 3 {
            p.s2 = n as u32;
        }
        for j in jobs.len()..3 {
            binds.push(([2, 4, 5][j], wb, jobs[0].0));
        }
        rec.go(Group::AttnWeights, &self.k.gemv, &p, &binds, n.div_ceil(2 * RPG), TPG, n * k * 2)
    }

    #[allow(clippy::too_many_arguments)]
    fn rms(&self, rec: &mut Rec, src: u32, ss: usize, dst: u32, ds: usize, w: usize, wo: usize, nvec: usize) -> Result<(), String> {
        let p = RmsP { w: w as u32, src, ss: ss as u32, dst, ds: ds as u32, eps: self.cfg.eps };
        rec.go(Group::Other, &self.k.rms, &p, &[(1, &self.arena, 0), (2, &self.wbuf, wo), (3, &self.arena, 0)], nvec, TPG, w * 2)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, rec: &mut Rec, stage: usize, base: usize, u: u32, dd: u32, out: u32, res: Option<u32>) -> Result<(), String> {
        let c = &self.cfg;
        let p = ConvP { h: c.hidden as u32, g: c.conv_group as u32, stage: stage as u32, u, d: dd, dw: c.dyn_width() as u32, out, res: res.unwrap_or(u32::MAX) };
        rec.go2(Group::Other, &self.k.conv, &p, &[(1, &self.arena, 0), (2, &self.wbuf, base)], (c.hidden.div_ceil(TPG), NR), TPG, 0)
    }

    /// Queue the taps of positions `first..first + rows` (`[rows][4][hidden]`) for the context. They must follow the
    /// ring's (and the queue's) last position, or start a new range of at least window − 1 rows (only the last
    /// window − 1 of a longer one are kept: no later block sees further back).
    pub fn stage(&mut self, first: usize, taps: &[f32]) -> Result<(), String> {
        let w = 4 * self.cfg.hidden;
        if taps.len() % w != 0 {
            return Err(format!("taps of {} floats are not rows of {w}", taps.len()));
        }
        let mut rows = taps.len() / w;
        let mut first = first;
        let mut taps = taps;
        let keep = self.cfg.window - 1;
        if rows >= keep {
            // A fresh range: the last window − 1 rows.
            let cut = rows - keep;
            first += cut;
            taps = &taps[cut * w..];
            rows = keep;
            self.ctx = (first, first);
            self.pending = None;
        }
        if rows == 0 {
            return Ok(());
        }
        let hi = self.pending.map_or(self.ctx.1, |(f, n)| f + n);
        if first != hi && !(self.ctx == (0, 0) && self.pending.is_none()) {
            return Err(format!("taps of positions {first}.. do not follow the draft's context, which ends at {hi}"));
        }
        if self.ctx == (0, 0) && self.pending.is_none() {
            self.ctx = (first, first);
        }
        let n0 = self.pending.map_or(0, |x| x.1);
        if n0 + rows > PUSH_MAX {
            self.flush()?;
        }
        let n0 = self.pending.map_or(0, |x| x.1);
        let t = metal::buffer_slice_mut::<f32>(&self.taps, PUSH_MAX * w);
        t[n0 * w..(n0 + rows) * w].copy_from_slice(taps);
        let f0 = self.pending.map_or(first, |x| x.0);
        self.pending = Some((f0, n0 + rows));
        Ok(())
    }

    /// Push the queued rows now, alone (one command buffer); returns its GPU seconds.
    pub fn flush(&mut self) -> Result<f64, String> {
        let mut rec = Rec::new(&self.eng.gpu.queue, false);
        let mut bytes = 0;
        self.encode_push(&mut rec, &mut bytes)?;
        let (times, ..) = rec.finish()?;
        Ok(times.iter().map(|t| t.1).sum())
    }

    /// The queued rows through fc, hidden_norm and every layer's k (k_norm, RoPE) and v, into the ring.
    fn encode_push(&mut self, rec: &mut Rec, bytes: &mut usize) -> Result<usize, String> {
        let Some((first, n)) = self.pending.take() else { return Ok(0) };
        let c = &self.cfg;
        let (d, kvd) = (c.hidden, c.kv_heads * c.head_dim);
        let w = 4 * d;
        self.rope_table(self.p.cs_push, first, n);
        let a = &self.arena;
        for b0 in (0..n).step_by(NR) {
            let nr = NR.min(n - b0);
            let pos0 = first + b0;
            self.gemv(rec, (&self.taps, (b0 * w) as u32, w), &self.wbuf, &[(self.fc, d, self.p.c, d, false)], w, nr, 0)?;
            self.rms(rec, self.p.c, d, self.p.cn, d, d, self.hidden_norm, nr)?;
            *bytes += d * w * 2;
            for (l, ly) in self.layers.iter().enumerate() {
                let (kbase, vbase) = self.ring_kv(l);
                // k (to be normed and roped into the ring) and v (straight into the ring), one dispatch.
                self.gemv(rec, (a, self.p.cn, d), &self.wbuf, &[(ly.wk, kvd, self.p.pk, kvd, false), (ly.wv, kvd, vbase, kvd, true)], d, nr, pos0)?;
                let p = QkP { src: self.p.pk, ss: kvd as u32, dst: kbase, ds: kvd as u32, ring: c.window as u32, pos0: pos0 as u32, cs: self.p.cs_push + (b0 * 128) as u32, eps: c.eps };
                rec.go2(Group::Other, &self.k.qk, &p, &[(1, a, 0), (2, &self.wbuf, ly.k_norm), (3, a, 0)], (c.kv_heads, nr), 64, 0)?;
                *bytes += 2 * kvd * d * 2;
            }
        }
        self.ctx.1 = first + n;
        Ok(n)
    }

    /// The draft's proposal for the anchor `anchor` at position `m`: its 7 drafts, q, and the chain's inputs (the port's
    /// `Proposal`). The context must hold positions max(0, m − window + 1) .. m − 1 (pushed or queued).
    pub fn propose(&mut self, anchor: u32, m: usize) -> Result<Proposal, String> {
        let t0 = Instant::now();
        let hi = self.pending.map_or(self.ctx.1, |(f, n)| f + n);
        let c = self.cfg.clone();
        let win1 = c.window - 1;
        let lo0 = m.saturating_sub(win1);
        if hi != m || self.ctx.0 > lo0 {
            return Err(format!("the anchor at {m} needs the context {lo0}..{m}; the draft holds {}..{hi}", self.ctx.0));
        }
        if anchor as usize >= self.eng.cfg.vocab {
            return Err(format!("anchor {anchor} is outside the vocabulary"));
        }
        let (d, qd, kvd, dw) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim, c.dyn_width());
        let mut rec = Rec::new(&self.eng.gpu.queue, self.profile);
        let mut bytes = 0usize;
        let push_rows = self.encode_push(&mut rec, &mut bytes)?;
        metal::buffer_slice_mut::<u32>(&self.ints, self.p.ints)[self.p.tok as usize] = anchor;
        self.rope_table(self.p.cs, m, NR);
        let (pp, a) = (&self.p, &self.arena);
        self.embed(&mut rec, pp.x0)?;
        let ctx_keys = m - lo0;
        let total = ctx_keys + NR;
        let nsplit = total.div_ceil(KEYS_PER).clamp(1, NSMAX);
        let kp = total.div_ceil(nsplit);
        for (l, ly) in self.layers.iter().enumerate() {
            let xin = if l == 0 { pp.x0 } else { pp.xb };
            self.rms(&mut rec, xin, d, pp.n, d, d, ly.input_norm, NR)?;
            self.gemv(&mut rec, (a, pp.n, d), &self.wbuf, &[(ly.attn_dyn, dw, pp.dd, dw, false)], d, NR, 0)?;
            self.conv(&mut rec, 0, ly.attn_base, pp.n, pp.dd, pp.a, None)?;
            self.gemv(&mut rec, (a, pp.a, d), &self.wbuf, &[(ly.wq, qd, pp.q, qd, false), (ly.wk, kvd, pp.k, kvd, false), (ly.wv, kvd, pp.v, kvd, false)], d, NR, 0)?;
            let p = QkP { src: pp.q, ss: qd as u32, dst: pp.qn, ds: qd as u32, ring: 0, pos0: 0, cs: pp.cs, eps: c.eps };
            rec.go2(Group::Other, &self.k.qk, &p, &[(1, a, 0), (2, &self.wbuf, ly.q_norm), (3, a, 0)], (c.heads, NR), 64, 0)?;
            let p = QkP { src: pp.k, ss: kvd as u32, dst: pp.kn, ds: kvd as u32, ring: 0, pos0: 0, cs: pp.cs, eps: c.eps };
            rec.go2(Group::Other, &self.k.qk, &p, &[(1, a, 0), (2, &self.wbuf, ly.k_norm), (3, a, 0)], (c.kv_heads, NR), 64, 0)?;
            let (kbase, vbase) = self.ring_kv(l);
            let p = AttnP {
                m: m as u32,
                lo0: lo0 as u32,
                c: ctx_keys as u32,
                ring: c.window as u32,
                win1: win1 as u32,
                q: pp.qn,
                k: pp.kn,
                v: pp.v,
                kc: kbase,
                vc: vbase,
                part: pp.part,
                nsplit: nsplit as u32,
                kp: kp as u32,
                out: pp.att,
                scale: 1.0 / (c.head_dim as f32).sqrt(),
            };
            rec.go2(Group::AttnCore, &self.k.attn, &p, &[(1, a, 0), (4, a, 0)], (c.kv_heads, nsplit), TPG, 2 * ctx_keys * kvd * 4)?;
            rec.go2(Group::AttnCore, &self.k.merge, &p, &[(1, a, 0)], (c.heads, NR), 32, 0)?;
            self.gemv(&mut rec, (a, pp.att, qd), &self.wbuf, &[(ly.wo, d, pp.o, d, false)], qd, NR, 0)?;
            self.conv(&mut rec, 1, ly.attn_base, pp.o, pp.dd, pp.xa, Some(xin))?;
            self.rms(&mut rec, pp.xa, d, pp.n2, d, d, ly.post_norm, NR)?;
            self.gemv(&mut rec, (a, pp.n2, d), &self.wbuf, &[(ly.mlp_dyn, dw, pp.d2, dw, false)], d, NR, 0)?;
            self.conv(&mut rec, 0, ly.mlp_base, pp.n2, pp.d2, pp.bb, None)?;
            let ni = c.intermediate as u32;
            let gp = GemvP { n: ni, k: d as u32, nr: NR as u32, x: pp.bb, xs: d as u32, ring: 0, pos0: 0, s1: ni, s2: ni, rmask: 0, y: [pp.act, 0, 0], ys: [ni, 0, 0] };
            rec.go(Group::AttnWeights, &self.k.glu, &gp, &[(1, a, 0), (2, &self.wbuf, ly.gate), (3, a, 0), (4, &self.wbuf, ly.up)], c.intermediate.div_ceil(RPG), TPG, 2 * c.intermediate * d * 2)?;
            self.gemv(&mut rec, (a, pp.act, c.intermediate), &self.wbuf, &[(ly.down, d, pp.f, d, false)], c.intermediate, NR, 0)?;
            self.conv(&mut rec, 1, ly.mlp_base, pp.f, pp.d2, pp.xb, Some(pp.xa))?;
            bytes += 2 * (2 * dw * d + qd * d + 2 * kvd * d + d * qd + 3 * c.intermediate * d) + 2 * ctx_keys * kvd * 4;
        }
        // The final norm of rows 1..7, into the head's blocks.
        let np = NR - 1;
        self.rms(&mut rec, pp.xb + d as u32, d, pp.hb, pp.hblk, d, self.norm, np)?;
        // The head, raw, on the 7 rows.
        let e = self.eng;
        let unembed = &e.w.unembed;
        let (ub, uo) = e.wb(unembed);
        let hy = round_up(d, 4) as u32;
        match unembed.px {
            Some(px) if px.cols == d && px.seg == d && px.rows >= self.valid => {
                let mut base = [0u32; 8];
                for (kk, b) in base.iter_mut().enumerate().take(np) {
                    *b = pp.hb + (kk * pp.hblk) as u32;
                }
                let p = GemvRowsP { rows: self.valid as u32, cols: d as u32, x: 0, y: hy, cap: 0.0, nr: np as u32, base };
                let hbytes = (px.payload as f64 * self.valid as f64 / px.rows as f64) as usize;
                if std::env::var("INKPOT_D2_HEAD").is_ok_and(|v| v == "one") {
                    rec.go(Group::Head, &self.k.head_1, &p, &[(1, a, 0), (2, ub, uo)], self.valid.div_ceil(RPG), TPG, hbytes)?;
                } else {
                    rec.go(Group::Head, &self.k.head_p, &p, &[(1, a, 0), (2, ub, uo)], self.valid.div_ceil(2 * RPG), TPG, hbytes)?;
                }
                bytes += hbytes;
            }
            Some(px) => return Err(format!("a coded head {}×{} in segments of {}", px.rows, px.cols, px.seg)),
            None => {
                self.gemv(&mut rec, (a, pp.hb, pp.hblk), ub, &[(uo, self.valid, pp.hb + hy, pp.hblk, false)], d, np, 0)?;
                bytes += self.valid * d * 2;
            }
        }
        // H_p = hidden_projection · h[p + 1].
        self.gemv(&mut rec, (a, pp.hb, pp.hblk), &self.wbuf, &[(self.sel_proj, c.rank, pp.sel, c.rank, false)], d, np, 0)?;
        bytes += c.rank * d * 2;
        // Each row's top 16 of the valid ids.
        let nchunk = self.valid.div_ceil(TOPC);
        let p = TopP { n: self.valid as u32, src: pp.hb + hy, ss: pp.hblk as u32, cand: 0, nchunk: nchunk as u32, pv: pp.tpv, pi: pp.tpi, ov: pp.top_v, oi: pp.top_i };
        // (In the Experts group, which the draft has none of, so the profile shows the top-k apart from the head.)
        rec.go2(Group::Experts, &self.k.topk, &p, &[(1, a, 0), (8, &self.ints, 0)], (nchunk, np), TPG, 0)?;
        let p = TopP { n: (nchunk * 16) as u32, cand: 1, ..p };
        rec.go2(Group::Experts, &self.k.topk, &p, &[(1, a, 0), (8, &self.ints, 0)], (1, np), TPG, 0)?;
        let dispatches = rec.dispatched();
        let kptrs = rec.take_kernels();
        let (times, ..) = rec.finish()?;
        let kernels: Vec<(&'static str, f64)> = if kptrs.len() == times.len() {
            let k = &self.k;
            let names = [(&k.gemv, "d2_gemv"), (&k.glu, "d2_glu"), (&k.rms, "d2_rms"), (&k.qk, "d2_qk"), (&k.conv, "d2_conv"), (&k.attn, "d2_attn"),
                (&k.merge, "d2_attn_merge"), (&k.topk, "d2_topk"), (&k.embed, "embed"), (&k.embed_px, "embed_px"), (&k.head_p, "gemv_px_rowsp8"), (&k.head_1, "gemv_px_rows8")];
            kptrs.iter().zip(&times).map(|(p, t)| (names.iter().find(|x| Retained::as_ptr(x.0) as *const () as usize == *p).map_or("?", |x| x.1), t.1)).collect()
        } else {
            Vec::new()
        };
        let gpu_s = times.iter().map(|t| t.1).sum();
        let mut groups: Vec<(Group, f64)> = Vec::new();
        if self.profile {
            for g in Group::ALL {
                groups.push((g, times.iter().filter(|t| t.0 == g).map(|t| t.1).sum()));
            }
        }
        // The chain on the host, the port's own walk.
        let tc = Instant::now();
        let k16 = c.top_k;
        let tv = &metal::buffer_slice::<f32>(&self.arena, self.p.floats)[self.p.top_v as usize..][..np * k16];
        let ti = &metal::buffer_slice::<u32>(&self.ints, self.p.ints)[self.p.top_i as usize..][..np * k16];
        let sel = &metal::buffer_slice::<f32>(&self.arena, self.p.floats)[self.p.sel as usize..][..np * c.rank];
        if let Some(&bad) = ti.iter().find(|&&x| x as usize >= self.valid) {
            return Err(format!("the top-k returned id {bad} (valid ids are under {})", self.valid));
        }
        let (cand, unary, sel) = (ti.to_vec(), tv.to_vec(), sel.to_vec());
        let (ids, q, path) = self.cpu.chain(anchor, &cand, &unary, &sel);
        let chain_s = tc.elapsed().as_secs_f64();
        self.last = CycleStats { gpu_s, wall_s: t0.elapsed().as_secs_f64(), chain_s, push_rows, ctx_keys, dispatches, bytes, groups, kernels };
        Ok(Proposal { ids, q, cand, unary, sel, path, pad_hits: 0 })
    }

    /// The draft's resident bytes beyond the engine's: the wrapped file, the arena (with the ring) and the taps staging.
    pub fn buffer_bytes(&self) -> usize {
        [&self.wbuf, &self.arena, &self.ints, &self.taps].iter().map(|b| b.length()).sum()
    }
}

#[cfg(test)]
mod tests {
    //! The draft's kernels on synthetic data (no model): the top 16 equal the port's `top_k` exactly (ties to the lower
    //! id), and the 8-row GEMV equals an f64 sum to f32 rounding, rows and ring slots in their places.
    use super::*;
    use crate::metal::Gpu;

    fn lib(gpu: &Gpu) -> crate::metal::Library {
        gpu.library_with(&format!("{}{D2_SOURCE}", super::super::engine::SOURCE), MTLMathMode::Safe).unwrap()
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn f(&mut self) -> f32 {
            self.next() as f32 / (1u64 << 31) as f32 * 2.0 - 1.0
        }
    }

    #[test]
    fn gpu_s1c_topk_is_the_ports_top_k() {
        let gpu = Gpu::new().unwrap();
        let pl = gpu.pipeline(&lib(&gpu), "d2_topk").unwrap();
        for (n, rows, levels) in [(200_058usize, 7usize, 0u32), (200_058, 3, 50), (5000, 2, 7), (2048, 1, 0), (16, 1, 3)] {
            let nchunk = n.div_ceil(TOPC);
            let ss = round_up(n, 4);
            let (pv, ov) = (rows * ss, rows * ss + rows * nchunk * 16);
            let arena = gpu.buffer(4 * (ov + rows * 16 + 4)).unwrap();
            let ints = gpu.buffer(4 * (rows * nchunk * 16 + rows * 16 + 4)).unwrap();
            let mut r = Lcg(n as u64 + levels as u64);
            let a = metal::buffer_slice_mut::<f32>(&arena, ov);
            for row in 0..rows {
                for i in 0..n {
                    // levels > 0: few distinct values, so ties decide the order.
                    a[row * ss + i] = if levels > 0 { (r.next() % levels) as f32 * 0.5 - 3.0 } else { r.f() * 20.0 };
                }
            }
            let p = TopP { n: n as u32, src: 0, ss: ss as u32, cand: 0, nchunk: nchunk as u32, pv: pv as u32, pi: 0, ov: ov as u32, oi: (rows * nchunk * 16) as u32 };
            let mut rec = Rec::new(&gpu.queue, false);
            rec.go2(Group::Head, &pl, &p, &[(1, &arena, 0), (8, &ints, 0)], (nchunk, rows), TPG, 0).unwrap();
            let p2 = TopP { n: (nchunk * 16) as u32, cand: 1, ..p };
            rec.go2(Group::Head, &pl, &p2, &[(1, &arena, 0), (8, &ints, 0)], (1, rows), TPG, 0).unwrap();
            rec.finish().unwrap();
            let av = metal::buffer_slice::<f32>(&arena, ov + rows * 16);
            let iv = metal::buffer_slice::<u32>(&ints, rows * nchunk * 16 + rows * 16);
            for row in 0..rows {
                let (ids, vals) = crate::reference::dflash2::top_k(&av[row * ss..row * ss + n], 16);
                let gi = &iv[rows * nchunk * 16 + row * 16..][..16];
                let gv = &av[ov + row * 16..][..16];
                assert_eq!(gi, &ids[..], "n {n}, levels {levels}, row {row}: ids");
                assert_eq!(gv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), vals.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "n {n} row {row}: values");
            }
        }
    }

    #[test]
    fn gpu_s1c_gemv_rows_and_ring() {
        let gpu = Gpu::new().unwrap();
        let pl = gpu.pipeline(&lib(&gpu), "d2_gemv").unwrap();
        let mut r = Lcg(7);
        for (n, k, nr, ring) in [(37usize, 512usize, 8usize, None), (576, 2304, 3, None), (33, 256, 5, Some((6usize, 4usize)))] {
            let w: Vec<u16> = (0..n * k).map(|_| (r.f().to_bits() >> 16) as u16).collect();
            let x: Vec<f32> = (0..nr * k).map(|_| r.f()).collect();
            let wb = gpu.buffer(w.len() * 2).unwrap();
            metal::buffer_slice_mut::<u16>(&wb, w.len()).copy_from_slice(&w);
            let xo = 0usize;
            let yo = round_up(nr * k, 4);
            let slots = ring.map_or(nr, |(s, _)| s);
            let arena = gpu.buffer(4 * (yo + slots * n + 4)).unwrap();
            metal::buffer_slice_mut::<f32>(&arena, yo + slots * n).fill(f32::NAN);
            metal::buffer_slice_mut::<f32>(&arena, nr * k)[..nr * k].copy_from_slice(&x);
            let nu = n as u32;
            let p = GemvP { n: nu, k: k as u32, nr: nr as u32, x: xo as u32, xs: k as u32, ring: ring.map_or(0, |x| x.0 as u32), pos0: ring.map_or(0, |x| x.1 as u32), s1: nu, s2: nu, rmask: ring.is_some() as u32, y: [yo as u32, 0, 0], ys: [nu, 0, 0] };
            let mut rec = Rec::new(&gpu.queue, false);
            rec.go(Group::AttnWeights, &pl, &p, &[(1, &arena, 0), (2, &wb, 0), (3, &arena, 0), (4, &wb, 0), (5, &wb, 0)], n.div_ceil(2 * RPG), TPG, 0).unwrap();
            rec.finish().unwrap();
            let y = metal::buffer_slice::<f32>(&arena, yo + slots * n);
            for row in 0..nr {
                let slot = ring.map_or(row, |(s, p0)| (p0 + row) % s);
                for i in 0..n {
                    let want: f64 = (0..k).map(|c| crate::formats::bf16_to_f32(w[i * k + c]) as f64 * x[row * k + c] as f64).sum();
                    let got = y[yo + slot * n + i] as f64;
                    let scale: f64 = (0..k).map(|c| (crate::formats::bf16_to_f32(w[i * k + c]) as f64 * x[row * k + c] as f64).abs()).sum();
                    assert!((got - want).abs() <= 1e-5 * scale + 1e-30, "n {n} k {k} row {row} out {i}: {got} against {want}");
                }
            }
        }
    }

    #[test]
    fn gpu_s1c_gemv_three_jobs() {
        // q, k, v of one x in one dispatch; job 1 into ring slots: each job equals its own one-job dispatch, bit for bit.
        let gpu = Gpu::new().unwrap();
        let pl = gpu.pipeline(&lib(&gpu), "d2_gemv").unwrap();
        let mut r = Lcg(11);
        let (k, nr, ring, pos0) = (512usize, 6usize, 7usize, 5usize);
        let rows = [10usize, 6, 37];
        let wn: usize = rows.iter().sum::<usize>() * k;
        let w: Vec<u16> = (0..wn).map(|_| (r.f().to_bits() >> 16) as u16).collect();
        let wb = gpu.buffer(wn * 2).unwrap();
        metal::buffer_slice_mut::<u16>(&wb, wn).copy_from_slice(&w);
        let woff = [0usize, rows[0] * k * 2, (rows[0] + rows[1]) * k * 2];
        let x: Vec<f32> = (0..nr * k).map(|_| r.f()).collect();
        let y0 = round_up(nr * k, 4);
        let ylen = [nr * rows[0], ring * rows[1], nr * rows[2]];
        let yoff = [y0, y0 + ylen[0], y0 + ylen[0] + ylen[1]];
        let total = yoff[2] + ylen[2];
        let run = |jobs: &[usize]| -> Vec<f32> {
            let arena = gpu.buffer(4 * (total + 4)).unwrap();
            metal::buffer_slice_mut::<f32>(&arena, total).fill(0.0);
            metal::buffer_slice_mut::<f32>(&arena, nr * k)[..nr * k].copy_from_slice(&x);
            let mut p = GemvP { n: 0, k: k as u32, nr: nr as u32, x: 0, xs: k as u32, ring: ring as u32, pos0: pos0 as u32, s1: 0, s2: 0, rmask: 0, y: [0; 3], ys: [0; 3] };
            let mut binds: Vec<(usize, &Buffer, usize)> = vec![(1, &arena, 0), (3, &arena, 0)];
            let mut n = 0;
            for (j, &job) in jobs.iter().enumerate() {
                if j == 1 {
                    p.s1 = n;
                }
                if j == 2 {
                    p.s2 = n;
                }
                p.y[j] = yoff[job] as u32;
                p.ys[j] = rows[job] as u32;
                p.rmask |= ((job == 1) as u32) << j;
                binds.push(([2, 4, 5][j], &wb, woff[job]));
                n += rows[job] as u32;
            }
            p.n = n;
            if jobs.len() < 2 {
                p.s1 = n;
            }
            if jobs.len() < 3 {
                p.s2 = n;
            }
            for j in jobs.len()..3 {
                binds.push(([2, 4, 5][j], &wb, 0));
            }
            let mut rec = Rec::new(&gpu.queue, false);
            rec.go(Group::AttnWeights, &pl, &p, &binds, (n as usize).div_ceil(2 * RPG), TPG, 0).unwrap();
            rec.finish().unwrap();
            metal::buffer_slice::<f32>(&arena, total).to_vec()
        };
        let all = run(&[0, 1, 2]);
        for job in 0..3 {
            let one = run(&[job]);
            let (o, l) = (yoff[job], ylen[job]);
            assert_eq!(all[o..o + l].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), one[o..o + l].iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "job {job}");
        }
        // The ring job's rows sit in slots (pos0 + r) % ring; the slot no row reaches stays 0.
        let used: Vec<usize> = (0..nr).map(|r| (pos0 + r) % ring).collect();
        for slot in 0..ring {
            let z = all[yoff[1] + slot * rows[1]..][..rows[1]].iter().all(|&v| v == 0.0);
            assert_eq!(z, !used.contains(&slot), "slot {slot}");
        }
    }
}
